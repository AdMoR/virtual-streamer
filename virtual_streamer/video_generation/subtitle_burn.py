"""Burn word-by-word subtitles onto a generated clip.

H3 renders speech but no captions, and asking it for on-screen text is
unreliable (short strings work, longer ones stutter or run off frame — see
.claude/skills/video-h3-prompting). Subtitles are therefore composited
afterwards, deterministically, with libass.

The problem this module solves is *timing*: the subtitle is a translation, so
its words do not correspond one-to-one with the spoken ones and no aligner can
match them directly. The approach is two-stage:

1. **Find the speech span in the audio** — Whisper word timestamps give the
   first and last moment of speech in the clip, in whatever language was
   actually spoken (Japanese, here).
2. **Distribute the subtitle's own words across that span**, weighted by word
   length, so the caption starts when the voice starts, finishes when the voice
   finishes, and reveals at roughly speaking pace in between.

The result is a karaoke-style reveal: the whole line stays readable in a dim
colour, and each word lights up as it is spoken. That is more legible for a
translation than a one-word-at-a-time flash, and it degrades gracefully if the
distribution is a little off.

Typical use::

    from virtual_streamer.video_generation.subtitle_burn import burn_line

    burn_line("take.mp4", "take_sub.mp4", "Le but du siècle.", spoken_language="ja")

Everything is offline: `ffmpeg`/`ffprobe` on PATH and the locally cached
faster-whisper model.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

_DEFAULT_FONT = "DejaVu Sans"
_MIN_WORD_SECONDS = 0.12

# Loaded once per process: the model is a few hundred MB and re-loading it per
# clip dominates the runtime of a 40-clip batch.
_WHISPER_MODEL = None


@dataclass
class TimedWord:
    text: str
    start: float
    end: float


def probe_duration(path: str) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", path],
        capture_output=True, text=True, check=True,
    )
    return float(out.stdout.strip())


def _get_model(model_size: str = "small"):
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        from faster_whisper import WhisperModel

        _WHISPER_MODEL = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _WHISPER_MODEL


def extract_audio(video_path: str, wav_path: str) -> str:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", video_path,
         "-vn", "-ac", "1", "-ar", "16000", wav_path],
        check=True,
    )
    return wav_path


def transcribe(video_path: str, language: str = "ja", model_size: str = "small") -> tuple[str, list[TimedWord]]:
    """Return the ASR transcript and its word timings for *video_path*."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = extract_audio(video_path, os.path.join(tmp, "audio.wav"))
        segments, _ = _get_model(model_size).transcribe(
            wav, language=language, vad_filter=True, word_timestamps=True
        )
        text_parts: list[str] = []
        words: list[TimedWord] = []
        for seg in segments:
            text_parts.append(seg.text)
            for w in seg.words or []:
                words.append(TimedWord(w.word.strip(), float(w.start), float(w.end)))
    return "".join(text_parts).strip(), words


def speech_span(
    video_path: str,
    language: str = "ja",
    model_size: str = "small",
    fallback: tuple[float, float] = (0.15, 0.92),
) -> tuple[float, float, str]:
    """(start, end, transcript) of the spoken part of *video_path*.

    Falls back to a fraction of the clip duration when ASR finds nothing —
    a silent or unintelligible take still gets a readable subtitle.
    """
    duration = probe_duration(video_path)
    transcript, words = transcribe(video_path, language=language, model_size=model_size)
    if not words:
        return duration * fallback[0], duration * fallback[1], transcript
    start = max(0.0, words[0].start - 0.15)
    end = min(duration, words[-1].end + 0.20)
    if end - start < 0.5:  # degenerate detection; trust the clip instead
        return duration * fallback[0], duration * fallback[1], transcript
    return start, end, transcript


def split_words(text: str) -> list[str]:
    return [w for w in re.split(r"\s+", text.strip()) if w]


def distribute(text: str, start: float, end: float) -> list[TimedWord]:
    """Spread *text*'s words over [start, end], weighted by word length.

    Longer words are given proportionally more time, which tracks speaking
    pace far better than an even split, and every word keeps a readable
    minimum duration.
    """
    words = split_words(text)
    if not words:
        return []
    span = max(end - start, len(words) * _MIN_WORD_SECONDS)
    weights = [len(w) + 1 for w in words]
    total = sum(weights)
    out: list[TimedWord] = []
    t = start
    for word, weight in zip(words, weights):
        dt = max(_MIN_WORD_SECONDS, span * weight / total)
        out.append(TimedWord(word, t, t + dt))
        t += dt
    # Renormalise so the last word ends exactly on *end*.
    drift = out[-1].end - end
    if abs(drift) > 1e-3 and out[-1].end > start:
        scale = (end - start) / (out[-1].end - start)
        out = [TimedWord(w.text, start + (w.start - start) * scale, start + (w.end - start) * scale)
               for w in out]
    return out


def _ts(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")")


def build_ass(
    timed: Sequence[TimedWord],
    width: int,
    height: int,
    duration: float,
    title: Optional[str] = None,
    title_seconds: float = 2.6,
    font: str = _DEFAULT_FONT,
    font_size: Optional[int] = None,
    margin_v: Optional[int] = None,
) -> str:
    """An ASS file with a karaoke reveal of *timed* plus an optional title card.

    Sizes are derived from the frame width so the same call works for a 480px
    preview and a 704px master.
    """
    font_size = font_size or max(18, round(width * 0.062))
    title_size = max(20, round(width * 0.072))
    margin_v = margin_v or round(height * 0.09)
    margin_h = round(width * 0.07)
    outline = max(2, round(width * 0.006))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,{font},{font_size},&H0000FFFF,&H00E8E8E8,&H00101010,&H80000000,-1,0,0,0,100,100,0,0,1,{outline},2,2,{margin_h},{margin_h},{margin_v},1
Style: Title,{font},{title_size},&H00FFFFFF,&H00FFFFFF,&H00101010,&H80000000,-1,0,0,0,100,100,0,0,1,{outline},2,8,{margin_h},{margin_h},{round(height * 0.06)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines: list[str] = []
    if title:
        lines.append(
            f"Dialogue: 0,{_ts(0.15)},{_ts(title_seconds)},Title,,0,0,0,,"
            f"{{\\fad(300,400)}}{_escape(title)}"
        )

    if timed:
        plain = " ".join(_escape(w.text) for w in timed)
        first, last = timed[0].start, timed[-1].end
        # Before the voice starts, the whole line is already readable, dimmed.
        if first > 0.05:
            lines.append(
                f"Dialogue: 0,{_ts(0.0)},{_ts(first)},Sub,,0,0,0,,{{\\1c&H00E8E8E8&}}{plain}"
            )
        # The karaoke pass: each word lights up as it is spoken.
        karaoke = "".join(
            f"{{\\k{max(1, round((w.end - w.start) * 100))}}}{_escape(w.text)} " for w in timed
        ).rstrip()
        lines.append(f"Dialogue: 0,{_ts(first)},{_ts(last)},Sub,,0,0,0,,{karaoke}")
        # After the line lands, it stays fully lit until the clip ends.
        if duration > last + 0.05:
            lines.append(f"Dialogue: 0,{_ts(last)},{_ts(duration)},Sub,,0,0,0,,{plain}")

    return header + "\n".join(lines) + "\n"


def probe_size(path: str) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", path],
        capture_output=True, text=True, check=True,
    )
    w, h = out.stdout.strip().split("x")[:2]
    return int(w), int(h)


def burn_ass(video_in: str, video_out: str, ass_path: str, crf: int = 18) -> str:
    """Composite *ass_path* onto *video_in*, copying the audio untouched."""
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", video_in,
         "-vf", f"ass={ass_path}",
         "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
         "-c:a", "copy", video_out],
        check=True,
    )
    return video_out


def burn_line(
    video_in: str,
    video_out: str,
    text: str,
    spoken_language: str = "ja",
    title: Optional[str] = None,
    model_size: str = "small",
    keep_ass: Optional[str] = None,
) -> tuple[str, str]:
    """Time *text* against the speech in *video_in* and burn it in.

    Returns (output_path, ASR transcript) — the transcript is handed back so the
    caller can gate the take on what was actually said (a clip whose dialogue
    was replaced by the voice reference's own words should never be shipped).
    """
    width, height = probe_size(video_in)
    duration = probe_duration(video_in)
    start, end, transcript = speech_span(video_in, language=spoken_language, model_size=model_size)
    timed = distribute(text, start, end)
    ass_text = build_ass(timed, width, height, duration, title=title)

    ass_path = keep_ass or os.path.join(tempfile.mkdtemp(), "subs.ass")
    os.makedirs(os.path.dirname(ass_path), exist_ok=True)
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(ass_text)
    burn_ass(video_in, video_out, ass_path)
    return video_out, transcript


def concat(paths: Iterable[str], output_path: str) -> str:
    """Concatenate clips that share codec settings (re-encoded for safety)."""
    paths = list(paths)
    listing = os.path.join(tempfile.mkdtemp(), "concat.txt")
    with open(listing, "w") as f:
        for p in paths:
            f.write(f"file '{os.path.abspath(p)}'\n")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", listing,
         "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "192k", output_path],
        check=True,
    )
    return output_path

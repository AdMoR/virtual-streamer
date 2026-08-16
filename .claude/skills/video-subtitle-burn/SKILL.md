---
name: video-subtitle-burn
description: Burn word-by-word (karaoke-reveal) subtitles onto a generated clip with libass, including the case where the subtitle language differs from the spoken language. Use when asked to add/burn subtitles or captions on a generated video, to caption dialogue the model spoke in another language, or to add a title card overlay.
---

# Burning word-by-word subtitles

H3 speaks but does not caption, and asking it to render a caption is a bad
trade: short strings work, longer ones stutter, duplicate words, or run off
frame (see [[video-h3-prompting]] → "On-screen text"). Subtitles are therefore
composited **after** generation, where they are deterministic, pixel-accurate,
and free to be in a different language from the dialogue.

The implementation is `virtual_streamer/video_generation/subtitle_burn.py`.
Import it; don't hand-roll `drawtext` chains.

```python
from virtual_streamer.video_generation.subtitle_burn import burn_line

out, transcript = burn_line(
    "take.mp4", "take_sub.mp4",
    "Le but du siècle. Maradona devient un dieu.",  # what the viewer reads
    spoken_language="ja",                            # what the model said
    title="La Main de Dieu — 1986",                  # optional, top of frame, first 2.6s
)
```

Run it from the repo root — importing `virtual_streamer` from another cwd
fails on `configs/agents/*.yaml` lookups.

## Why timing is the whole problem

The subtitle is a *translation*: its words do not correspond one-to-one with
the spoken ones, so no forced aligner can match them. The module works around
that in two stages:

1. **Find the speech span** — faster-whisper word timestamps (`vad_filter=True`)
   in the *spoken* language give the first and last moment of voice in the
   clip. If ASR finds nothing (silent or unintelligible take) it falls back to
   15%–92% of the clip duration, so a subtitle still appears.
2. **Distribute the subtitle's own words across that span**, weighted by
   `len(word) + 1` with a 0.12s floor per word, then renormalised so the last
   word lands exactly on the end of the speech.

That yields a reveal that starts with the voice, ends with the voice, and
tracks speaking pace closely enough to read as synchronised.

## What it renders

Three ASS events per line, in one `Sub` style:

| when | appearance |
|---|---|
| before the voice starts | the whole line, dimmed (`&H00E8E8E8`) — the viewer can start reading |
| while speaking | karaoke `{\k}` per word: spoken words turn yellow (`&H0000FFFF`), the rest stay dim |
| after the last word | the whole line, fully lit, until the clip ends |

Full-line-with-highlight beats one-word-at-a-time flashing for a translation:
the reader gets the whole sentence, and still sees which word is landing.

Sizes derive from frame width (`font_size ≈ 0.062·W`, `MarginV ≈ 0.09·H`,
outline `0.006·W`), so the same call is correct at 480x832 and at 704x1248.
Use `DejaVu Sans` (accents fine) or `Noto Sans CJK` if the caption itself is
Japanese/Chinese — DejaVu has no CJK glyphs and renders them as tofu.

## Gate the take on the returned transcript

`burn_line` returns the ASR transcript alongside the output path. Use it —
generated speech fails silently, and a ref2va take can speak the *voice
reference's* own words instead of the scripted line while looking perfect
(see [[video-h3-prompting]] → "Verify dialogue by transcript"). Burning a
correct subtitle over wrong audio ships the defect with a stamp of approval.
Score on content keys (name, number, club) rather than word overlap, and treat
proper-noun mangling by the `small` model as inconclusive rather than a
failure.

## Gotchas

- **`{` and `}` are ASS override syntax.** The module escapes them (to
  parentheses) along with backslashes — don't bypass `_escape` by writing
  events yourself.
- **The `ass` filter re-encodes.** Video is re-encoded at CRF 18 while
  `-c:a copy` leaves H3's soundtrack untouched — never re-encode the audio, the
  dialogue is the expensive part of the take.
- **Burn before concatenating, not after.** Timing is derived per clip from
  that clip's own speech; a concatenated file gives one span for many lines.
  `concat()` in the same module joins the burned clips.
- **A title card costs no extra frames** — it is an overlay on the first 2.6s
  of the clip (top-aligned `Title` style, with a fade), not a spliced-in card,
  so a four-beat story stays exactly four beats long.

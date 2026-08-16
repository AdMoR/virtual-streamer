"""
MiniMax H3 Video+Audio Client (WanGP REST API — /jobs/raw endpoint)

Self-contained client for generating synchronized video + native stereo audio
via a remote WanGP server, using the MiniMax H3 model family — two families
(FL2VA / Ref2VA) × two sizes (33B / 20B "pruned"), plus two 4-step Turbo
variants of FL2VA:

  - minimax_h3_fl2va                 (33B, first/last-frame → video+audio, ~20 steps)
  - minimax_h3_fl2va_pruned          (20B, same, ~20 steps)
  - minimax_h3_fl2va_turbo           (33B, 4-step distilled FL2VA, ~5x faster)
  - minimax_h3_fl2va_pruned_turbo    (20B, 4-step distilled FL2VA — the model the
                                       server preloads at startup)
  - minimax_h3_ref2va                (33B, reference images/videos/audio → video+audio, ~20 steps)
  - minimax_h3_ref2va_pruned         (20B, same, ~20 steps)

The FL2VA Turbo variants take exactly the same inputs/settings as non-Turbo
FL2VA (image_start/image_end, image_prompt_type, sliding window) — only
model_type and num_inference_steps change.

Ref2VA has no Turbo *model_type*: its 4-step distillation ships as a LoRA
(H3_REF2VA_TURBO_LORA) applied on top of the ordinary Ref2VA checkpoint —
see H3_QUALITY_PRESETS['ref2va']['fast'] and from_preset(quality='fast').

H3 generates video and a synchronized 32 kHz stereo soundtrack in a single
pass — a completed job's output file already carries its audio, no remux
step is needed.

Supported modes (caller sets `mode` on H3GenerationParams):
  - "fl2va": first/last-frame → video+audio (sliding-window model).
             Set image_start / image_end + image_prompt_type ('S', 'E', 'SE').
  - "ref2va": reference-driven → video+audio (single pass, no sliding window).
              Requires at least one reference (image_refs, video_guide[/2],
              audio_guide[/2]).

Upload media with POST /files/upload, then reference it via "file:<file_id>".
This client handles uploads and reference substitution automatically.

Usage::

    params = H3GenerationParams(
        mode="fl2va",
        model_type="minimax_h3_fl2va_pruned",
        prompt="A cinematic close-up of a jazz duo in a softly lit club",
        image_start="path/to/start.jpg",
        image_prompt_type="S",
        resolution="832x480",
        video_length=124,
    )
    async with WanGPH3Client(H3VideoConfig()) as client:
        result = await client.generate_video(params, output_dir="./output")
        print(result.video_path)  # audio is already embedded

    # Ref2VA with image + audio references::

    params = H3GenerationParams(
        mode="ref2va",
        model_type="minimax_h3_ref2va_pruned",
        prompt="The referenced performer sings on a softly lit stage",
        video_prompt_type="I",
        image_refs=["ref.jpg"],
        audio_prompt_type="A",
        audio_guide="voice.wav",
        resolution="832x480",
        video_length=124,
    )

    # Same Ref2VA job at 4 steps (Turbo LoRA) instead of ~20::

    params = H3GenerationParams.from_preset(
        "ref2va",
        prompt="The referenced performer sings on a softly lit stage",
        quality="fast",
        video_prompt_type="I",
        image_refs=["ref.jpg"],
        audio_prompt_type="A",
        audio_guide="voice.wav",
    )
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

import requests
from pydantic import BaseModel, Field, model_validator


# =============================================================================
# Constants (model-imposed grids — see Wan2GP/docs/WEB_API.md § MiniMax H3)
# =============================================================================

FRAMES_MINIMUM = 107
FRAMES_STEPS = 17
BLOCK_SIZE = 32  # resolution dimensions must be multiples of this

H3_MODEL_TYPES = frozenset({
    "minimax_h3_fl2va",
    "minimax_h3_fl2va_pruned",
    "minimax_h3_fl2va_turbo",
    "minimax_h3_fl2va_pruned_turbo",
    "minimax_h3_ref2va",
    "minimax_h3_ref2va_pruned",
})

# FL2VA-only Turbo model_types — Ref2VA reaches 4 steps through a LoRA
# instead (H3_REF2VA_TURBO_LORA), not through a dedicated model_type.
H3_FL2VA_TURBO_MODEL_TYPES = frozenset({
    "minimax_h3_fl2va_turbo",
    "minimax_h3_fl2va_pruned_turbo",
})

# Base FL2VA model_type -> matching 4-step Turbo checkpoint, same size tier.
# Ref2VA has no entry here (its Turbo is a LoRA, see H3_REF2VA_TURBO_LORA).
H3_FL2VA_TO_TURBO: dict[str, str] = {
    "minimax_h3_fl2va": "minimax_h3_fl2va_turbo",
    "minimax_h3_fl2va_pruned": "minimax_h3_fl2va_pruned_turbo",
}

H3_REF2VA_MODEL_TYPES = frozenset({
    "minimax_h3_ref2va",
    "minimax_h3_ref2va_pruned",
})

# lightx2v's 4-step Ref2VA distillation LoRA, applied on top of either Ref2VA
# checkpoint (WanGP converts the AdaLN blocks onto the pruned rank itself).
# The file must exist in the server's H3 LoRA directory (loras/minimax_h3/) —
# a missing file fails the job at validation, naming the LoRA.
H3_REF2VA_TURBO_LORA = "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors"

# Multiplier WanGP's own H3 Turbo model definitions use for the lightx2v
# distillation LoRAs. This is *not* 1.0: at 1.0 the LoRA overwhelms the model
# and every frame comes back as uniform brown noise (measured, ref2va 4 steps).
H3_TURBO_LORA_MULTIPLIER = "0.0625"

DEFAULT_NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted"


def snap_resolution(resolution: str) -> str:
    """Round a 'WxH' resolution to the nearest multiple of BLOCK_SIZE per side.

    Callers often source resolution from LTX-oriented defaults/UI fields
    (e.g. 1280x720) which H3 rejects outright (720 isn't a multiple of 32) —
    this snaps to the nearest value H3's own validator will accept.
    """
    try:
        w_str, h_str = resolution.lower().split("x")
        w, h = int(w_str), int(h_str)
    except (ValueError, AttributeError):
        return resolution
    snapped_w = max(BLOCK_SIZE, round(w / BLOCK_SIZE) * BLOCK_SIZE)
    snapped_h = max(BLOCK_SIZE, round(h / BLOCK_SIZE) * BLOCK_SIZE)
    return f"{snapped_w}x{snapped_h}"

# H3-mandated constants — these are not knobs, the model only works with these values
_H3_FIXED: dict = {
    "guidance_scale": 1.0,       # guidance_max_phases = 0, CFG unused
    "sample_solver": "euler",    # the only solver H3 exposes
    "flow_shift": 12.0,          # model default
}

_H3_OUTPUT_FPS = 24  # fixed by the model

_DEFAULTS_FL2VA: dict = {
    "model_type": "minimax_h3_fl2va_pruned",
    "resolution": "832x480",
    "video_length": 124,
    "num_inference_steps": 20,
}

_DEFAULTS_REF2VA: dict = {
    "model_type": "minimax_h3_ref2va_pruned",
    "resolution": "832x480",
    "video_length": 124,
    "num_inference_steps": 20,
}

# Named presets exposed to callers (API, UI, etc.) — keyed by mode.
# This is the 'quality' tier: ~20 steps on the non-Turbo checkpoint. Two
# distinct model_types are used here depending on whether references are
# present — mode='fl2va' (no references, or start/end frames only) uses the
# FL2VA checkpoint; mode='ref2va' (image_refs/video_guide/audio_guide
# present) uses the Ref2VA checkpoint. Callers pick the mode by whether they
# have references to pass — see WanGPH3Client module docstring.
H3_PRESETS: dict[str, dict] = {
    "fl2va": _DEFAULTS_FL2VA,
    "ref2va": _DEFAULTS_REF2VA,
}

# Quality-tier overrides layered on top of a mode preset (see from_preset()),
# keyed by mode then tier. 'fast' is the 4-step lightx2v distillation in both
# modes — measured ~3.5x faster than the default ~20-step model on ref2va
# (120s vs 430s, 480x832 / 107 frames), at a real cost in framing and fine
# detail — but the two modes reach it differently:
#
#   fl2va : a dedicated Turbo model_type. Defaults to the pruned/20B Turbo
#           checkpoint (the model the WanGP server preloads at startup); pass
#           model_type='minimax_h3_fl2va_turbo' as an override for the 33B.
#   ref2va: the same base checkpoint plus H3_REF2VA_TURBO_LORA, since no
#           Ref2VA Turbo model_type exists. flow_shift stays at 12.0 — that is
#           the schedule the LoRA was distilled on.
_QUALITY_FAST_FL2VA: dict = {
    "model_type": "minimax_h3_fl2va_pruned_turbo",
    "num_inference_steps": 4,
}

_QUALITY_FAST_REF2VA: dict = {
    "model_type": "minimax_h3_ref2va_pruned",
    "num_inference_steps": 4,
    "activated_loras": [H3_REF2VA_TURBO_LORA],
    "loras_multipliers": H3_TURBO_LORA_MULTIPLIER,
    "flow_shift": 12.0,
}

H3_QUALITY_PRESETS: dict[str, dict[str, dict]] = {
    "fl2va": {"fast": _QUALITY_FAST_FL2VA},
    "ref2va": {"fast": _QUALITY_FAST_REF2VA},
}

# Client-side file path fields — uploaded before submission, excluded from the JSON payload
_PATH_FIELDS: frozenset[str] = frozenset({
    "image_start", "image_end", "audio_guide", "audio_guide2",
    "video_guide", "video_guide2", "image_refs",
})

# Convenience-only fields — used to compute API params but not sent themselves
_CONVENIENCE_FIELDS: frozenset[str] = frozenset({"mode", "duration_seconds"})

# String fields that should be omitted from the payload when empty
_STRIP_EMPTY_STRINGS = ("video_prompt_type", "image_prompt_type", "audio_prompt_type", "loras_multipliers")


# =============================================================================
# Configuration
# =============================================================================

class H3VideoConfig(BaseModel):
    """Connection settings for the remote WanGP REST server."""

    server_url: str = Field(
        default="http://localhost:8082",
        description="URL of the running WanGP REST server (wangp_server.py)",
    )
    timeout: float = Field(
        default=600.0,
        description="HTTP timeout in seconds for uploads and downloads",
    )
    stream_timeout: float = Field(
        default=12 * 3600.0,
        description="Timeout in seconds for polling",
    )
    api_key: Optional[str] = Field(
        default=None,
        description="API key for X-API-Key header (matches WANGP_API_KEY env var on server)",
    )


# =============================================================================
# User-facing Parameters
# =============================================================================

class H3GenerationParams(BaseModel):
    """
    Parameters for MiniMax H3 video+audio generation via WanGP POST /jobs/raw.

    H3 always produces video with an embedded synchronized soundtrack — there
    is no separate audio output to track.

    `guidance_scale`, `sample_solver`, and `flow_shift` are fixed by the model
    (CFG is unused, only 'euler' is supported, flow_shift defaults to 12.0)
    and are applied automatically; overriding them is possible but discouraged.
    """

    # ── Mode selector (convenience, not sent to API) ──────────────────────────

    mode: Literal["fl2va", "ref2va"] = Field(
        default="fl2va",
        description=(
            "'fl2va': first/last-frame → video+audio (sliding-window model). "
            "'ref2va': reference images/videos/audio → video+audio (single pass)."
        ),
    )

    # ── File paths (local FS, not sent to API) ────────────────────────────────

    image_start: Optional[str] = Field(
        default=None,
        description="Local path to start/first-frame image (fl2va). Enable with 'S' in image_prompt_type.",
    )
    image_end: Optional[str] = Field(
        default=None,
        description="Local path to end/last-frame image (fl2va). Enable with 'E' in image_prompt_type.",
    )
    image_refs: List[str] = Field(
        default_factory=list,
        description="Local paths to reference images (ref2va, ≤9). Enable with 'I' in video_prompt_type.",
    )
    video_guide: Optional[str] = Field(
        default=None,
        description="Local path to first reference video (ref2va). Set video_prompt_type='VG' or 'V+G'.",
    )
    video_guide2: Optional[str] = Field(
        default=None,
        description="Local path to second reference video (ref2va). Requires video_prompt_type='V+G'.",
    )
    audio_guide: Optional[str] = Field(
        default=None,
        description="Local path to first reference audio (ref2va). Set audio_prompt_type='A' or 'AB'.",
    )
    audio_guide2: Optional[str] = Field(
        default=None,
        description="Local path to second reference audio (ref2va). Requires audio_prompt_type='AB'.",
    )

    # ── Core settings (1:1 API fields) ───────────────────────────────────────

    model_type: str = Field(default="minimax_h3_fl2va_pruned")
    prompt: str = Field(default="", description="Text prompt describing the video+audio content")
    negative_prompt: str = Field(default=DEFAULT_NEGATIVE_PROMPT)
    resolution: str = Field(
        default="832x480",
        description=f"WxH string. Both dimensions must be multiples of {BLOCK_SIZE}.",
    )
    video_length: int = Field(
        default=124,
        description=(
            f"Frame count. Must satisfy {FRAMES_MINIMUM} + {FRAMES_STEPS}n "
            f"(107, 124, 141, …). Out-of-grid values are rounded down by the server. "
            "Output fps is fixed at 24, so 4–15s is the documented duration range."
        ),
    )
    num_inference_steps: int = Field(default=20, ge=1, le=200)
    seed: int = Field(default=-1, description="-1 for random")

    # ── Fixed-by-model fields (sent, but not meant to be tuned) ───────────────

    guidance_scale: float = Field(default=1.0, description="H3 has guidance_max_phases=0 — CFG unused, must be 1.0")
    sample_solver: str = Field(default="euler", description="The only solver H3 exposes")
    flow_shift: float = Field(default=12.0, description="Model default")

    # ── Conditioning flags (explicit, no auto-defaults) ───────────────────────

    image_prompt_type: str = Field(
        default="",
        description="fl2va only: 'S' (start image), 'E' (end image), 'SE' (both). Empty string = not sent.",
    )
    video_prompt_type: str = Field(
        default="",
        description=(
            "ref2va only: '' (no ref video), 'VG' (one ref video), 'V+G' (two), "
            "'I' (image refs), combine e.g. 'I' with video refs is not applicable — "
            "set explicitly, never rely on server defaults (which assume LTX depth-map "
            "conditioning for video_guide and are wrong for H3)."
        ),
    )
    audio_prompt_type: str = Field(
        default="",
        description=(
            "ref2va only: '' (no ref audio), 'A' (one ref audio), 'AB' (two), "
            "'K' (reuse ref videos' soundtracks — requires those videos to have audio)."
        ),
    )

    # ── Sliding window (fl2va only) ────────────────────────────────────────────

    sliding_window_size: Optional[int] = Field(
        default=None,
        description="fl2va: must be ≥124. Set equal to video_length for single-window jobs.",
    )
    sliding_window_overlap: Optional[int] = Field(
        default=None,
        description="fl2va: set to 1 for single-window jobs.",
    )

    # ── Step-skipping (optional speed knob) ────────────────────────────────────

    skip_steps_cache_type: Optional[str] = Field(
        default=None,
        description="Only 'spectrum' (Spectrum Feature Forecasting) is accepted by H3; any other value raises.",
    )
    skip_steps_start_step_perc: Optional[int] = Field(
        default=None,
        description="% of steps before skip-caching kicks in, e.g. 25.",
    )

    # ── LoRAs (optional speed/style knob) ──────────────────────────────────────

    activated_loras: List[str] = Field(
        default_factory=list,
        description=(
            "LoRA filenames from the server's H3 loras directory (loras/minimax_h3/). "
            "fl2va 4-step Turbo is selected via model_type instead "
            "('minimax_h3_fl2va[_pruned]_turbo'); ref2va 4-step Turbo *is* a LoRA — "
            "H3_REF2VA_TURBO_LORA at H3_TURBO_LORA_MULTIPLIER, see "
            "H3_QUALITY_PRESETS['ref2va']['fast']."
        ),
    )
    loras_multipliers: str = Field(
        default="",
        description=(
            "Space-separated multipliers, one per entry in activated_loras. The "
            "lightx2v Turbo distillation LoRAs want 0.0625, not 1.0 "
            "(H3_TURBO_LORA_MULTIPLIER)."
        ),
    )

    # ── Convenience (not sent to API) ──────────────────────────────────────────

    duration_seconds: Optional[float] = Field(
        default=None,
        description=(
            "Convenience: compute video_length as the nearest value on the "
            f"{FRAMES_MINIMUM}+{FRAMES_STEPS}n grid to duration_seconds × 24fps. "
            "Ignored when video_length has been set explicitly (i.e. differs from default 124)."
        ),
    )

    # ── Validators ───────────────────────────────────────────────────────────

    @model_validator(mode="after")
    def _compute_video_length(self) -> "H3GenerationParams":
        """Override video_length from duration_seconds when duration is provided."""
        if self.duration_seconds is not None:
            raw = self.duration_seconds * _H3_OUTPUT_FPS
            n = max(round((raw - FRAMES_MINIMUM) / FRAMES_STEPS), 0)
            self.video_length = FRAMES_MINIMUM + FRAMES_STEPS * n
        return self

    @model_validator(mode="after")
    def _validate_resolution_grid(self) -> "H3GenerationParams":
        w_str, h_str = self.resolution.split("x")
        w, h = int(w_str), int(h_str)
        if w % BLOCK_SIZE != 0 or h % BLOCK_SIZE != 0:
            raise ValueError(
                f"H3 resolution {self.resolution!r} invalid: both dimensions must be "
                f"multiples of {BLOCK_SIZE} (block_size)"
            )
        return self

    @model_validator(mode="after")
    def _validate_video_length_grid(self) -> "H3GenerationParams":
        if self.video_length < FRAMES_MINIMUM or (self.video_length - FRAMES_MINIMUM) % FRAMES_STEPS != 0:
            raise ValueError(
                f"H3 video_length {self.video_length!r} invalid: must satisfy "
                f"{FRAMES_MINIMUM} + {FRAMES_STEPS}·n (107, 124, 141, …)"
            )
        return self

    @model_validator(mode="after")
    def _validate_ref2va_has_a_reference(self) -> "H3GenerationParams":
        if self.mode == "ref2va":
            has_ref = bool(
                self.image_refs or self.video_guide or self.video_guide2
                or self.audio_guide or self.audio_guide2
            )
            if not has_ref:
                raise ValueError(
                    "ref2va requires at least one reference (image_refs, video_guide[/2], "
                    "or audio_guide[/2]) — a job with none is rejected by the server"
                )
        return self

    @model_validator(mode="after")
    def _apply_sliding_window_default(self) -> "H3GenerationParams":
        """fl2va single-window convenience: tie sliding_window_size to video_length."""
        if self.mode == "fl2va" and self.sliding_window_size is None:
            self.sliding_window_size = self.video_length
            if self.sliding_window_overlap is None:
                self.sliding_window_overlap = 1
        return self

    # ── Computed properties ──────────────────────────────────────────────────

    @property
    def effective_resolution(self) -> str:
        return self.resolution

    @property
    def actual_duration(self) -> float:
        """Approximate duration of the generated video in seconds (fixed 24fps)."""
        return self.video_length / _H3_OUTPUT_FPS

    @property
    def frame_count(self) -> int:
        return self.video_length

    @property
    def width(self) -> int:
        return int(self.resolution.split("x")[0])

    @property
    def height(self) -> int:
        return int(self.resolution.split("x")[1])

    @property
    def fps(self) -> int:
        return _H3_OUTPUT_FPS

    # ── Class method ─────────────────────────────────────────────────────────

    @classmethod
    def from_preset(
        cls,
        mode: Literal["fl2va", "ref2va"] = "fl2va",
        prompt: str = "",
        quality: Optional[Literal["fast"]] = None,
        **overrides,
    ) -> "H3GenerationParams":
        """Create H3GenerationParams from a named preset ('fl2va' or 'ref2va').

        `quality`: optional tier layered on top of the mode preset. 'fast'
        drops num_inference_steps to 4 in both modes — fl2va by switching
        model_type to the Turbo checkpoint, ref2va by activating the 4-step
        distillation LoRA on the ordinary Ref2VA checkpoint. See
        H3_QUALITY_PRESETS.
        """
        preset = dict(H3_PRESETS[mode])
        if quality is not None:
            preset.update(H3_QUALITY_PRESETS[mode][quality])
        preset.update(overrides)
        return cls(mode=mode, prompt=prompt, **preset)


# =============================================================================
# Result Model
# =============================================================================

class H3GenerationResult(BaseModel):
    """Result returned after successful H3 generation.

    The output video already carries its synchronized audio track — there is
    no separate audio_path.
    """

    video_path: str = Field(description="Local path to the downloaded video file (audio embedded)")
    duration_seconds: float
    width: int
    height: int
    fps: int
    prompt_id: str = Field(description="Identifier for this generation (basename of video file)")


# =============================================================================
# Interface
# =============================================================================

class H3ClientInterface(ABC):
    """Abstract interface for MiniMax H3 video+audio generation clients."""

    @abstractmethod
    async def generate_video(
        self,
        params: H3GenerationParams,
        output_dir: str = "./output",
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> H3GenerationResult:
        """Generate a video+audio clip from *params* and return the result."""
        ...

    @abstractmethod
    async def close(self) -> None:
        """Release any held resources."""
        ...

    async def __aenter__(self) -> "H3ClientInterface":
        return self

    async def __aexit__(self, *_args) -> None:
        await self.close()


# =============================================================================
# WanGP REST Implementation
# =============================================================================

class WanGPH3Client(H3ClientInterface):
    """
    MiniMax H3 video+audio generation backed by the WanGP REST server
    (POST /jobs/raw). Self-contained: does not share state or types with
    the LTX client.

    Workflow:
      1. Health check (GET /health)
      2. Upload local files (POST /files/upload) → file_ids
      3. Submit job (POST /jobs/raw) with explicit settings
      4. Poll (GET /jobs/{job_id}) until completion
      5. Download output (GET /files/{filename}) — video with embedded audio
    """

    def __init__(self, config: Optional[H3VideoConfig] = None) -> None:
        self.config = config or H3VideoConfig()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _headers(self) -> Dict[str, str]:
        h: Dict[str, str] = {}
        if self.config.api_key:
            h["X-API-Key"] = self.config.api_key
        return h

    def _check_health(self) -> None:
        url = f"{self.config.server_url.rstrip('/')}/health"
        r = requests.get(url, headers=self._headers(), timeout=10)
        body = r.json()
        if r.status_code != 200 or not body.get("runtime_loaded"):
            raise RuntimeError(f"WanGP server not ready: {body}")
        print(f"[health] status={body.get('status')}  queue_depth={body.get('queue_depth')}")

    def _upload_file(self, path: str) -> str:
        """Upload *path* to the server and return the ``file_id``."""
        url = f"{self.config.server_url.rstrip('/')}/files/upload"
        p = Path(path)
        with p.open("rb") as fh:
            r = requests.post(
                url,
                files={"file": (p.name, fh)},
                headers=self._headers(),
                timeout=self.config.timeout,
            )
        r.raise_for_status()
        file_id: str = r.json()["file_id"]
        print(f"  uploaded {p.name} → {file_id}")
        return file_id

    @staticmethod
    def _get_mode_label(params: H3GenerationParams) -> str:
        if params.mode == "fl2va":
            if params.image_start and params.image_end:
                return "fl2va SE (start+end)"
            if params.image_start:
                return "fl2va S (start only)"
            if params.image_end:
                return "fl2va E (end only)"
            return "fl2va T (text only)"
        # ref2va
        parts = []
        if params.image_refs:
            parts.append(f"{len(params.image_refs)} image ref(s)")
        if params.video_guide or params.video_guide2:
            parts.append("video ref(s)")
        if params.audio_guide or params.audio_guide2:
            parts.append("audio ref(s)")
        return "ref2va (" + ", ".join(parts) + ")" if parts else "ref2va"

    def _build_settings(
        self,
        params: H3GenerationParams,
        image_start_id: Optional[str] = None,
        image_end_id: Optional[str] = None,
        image_ref_ids: Optional[List[str]] = None,
        video_guide_id: Optional[str] = None,
        video_guide2_id: Optional[str] = None,
        audio_guide_id: Optional[str] = None,
        audio_guide2_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Build the ``/jobs/raw`` settings payload.

        Serialises *params* (excluding file path and convenience fields), injects
        uploaded file references, and drops sliding-window fields for ref2va (the
        server-side validator would zero them anyway — doing it client-side keeps
        the submitted payload self-explanatory).
        """
        settings: Dict[str, Any] = params.model_dump(
            exclude=_PATH_FIELDS | _CONVENIENCE_FIELDS,
            exclude_none=True,
        )

        # Drop empty string flags — server rejects empty strings for flag fields
        for key in _STRIP_EMPTY_STRINGS:
            if not settings.get(key):
                settings.pop(key, None)

        # Drop activated_loras when empty — mirrors the LTX client's behaviour
        if not settings.get("activated_loras"):
            settings.pop("activated_loras", None)

        # ref2va is a single pass — no sliding window
        if params.mode == "ref2va":
            settings.pop("sliding_window_size", None)
            settings.pop("sliding_window_overlap", None)

        # Inject uploaded file references
        if image_start_id:
            settings["image_start"] = f"file:{image_start_id}"
        if image_end_id:
            settings["image_end"] = f"file:{image_end_id}"
        if image_ref_ids:
            settings["image_refs"] = [f"file:{fid}" for fid in image_ref_ids]
        if video_guide_id:
            settings["video_guide"] = f"file:{video_guide_id}"
        if video_guide2_id:
            settings["video_guide2"] = f"file:{video_guide2_id}"
        if audio_guide_id:
            settings["audio_guide"] = f"file:{audio_guide_id}"
        if audio_guide2_id:
            settings["audio_guide2"] = f"file:{audio_guide2_id}"

        return settings

    def _submit_job(self, settings: Dict[str, Any]) -> tuple[str, int]:
        """Submit a raw job and return *(job_id, queue_position)*."""
        url = f"{self.config.server_url.rstrip('/')}/jobs/raw"
        r = requests.post(
            url,
            json={"settings": settings},
            headers=self._headers(),
            timeout=30,
        )
        if r.status_code != 202:
            raise RuntimeError(f"Job submission failed ({r.status_code}): {r.json()}")
        body = r.json()
        job_id: str = body["job_id"]
        queue_pos: int = body.get("queue_position", 0)
        print(f"[submit] job_id={job_id}  queue_position={queue_pos}")
        return job_id, queue_pos

    def _poll_job(
        self,
        job_id: str,
        progress_callback: Optional[Callable[[float, str], None]],
        poll_interval: float = 5.0,
    ) -> List[str]:
        """Poll ``GET /jobs/{job_id}`` until done. Returns list of output file URLs."""
        url = f"{self.config.server_url.rstrip('/')}/jobs/{job_id}"
        print(f"[poll] polling {url} …")
        deadline = time.time() + self.config.stream_timeout

        while time.time() < deadline:
            r = requests.get(url, headers=self._headers(), timeout=30)
            if r.status_code == 404:
                raise RuntimeError(f"Job {job_id!r} not found (evicted or invalid)")
            r.raise_for_status()
            body = r.json()
            status = body.get("status")

            if status in ("queued", "running"):
                pct = float(body.get("progress") or 0.0)
                phase = body.get("phase") or status
                pos = body.get("queue_position")
                bar = "#" * int(pct * 10) + "-" * (10 - int(pct * 10))
                if status == "queued":
                    print(f"\r  [queue] position={pos}    ", end="", flush=True)
                else:
                    print(f"\r  [{bar}] {pct:5.1%}  {phase}    ", end="", flush=True)
                if progress_callback:
                    progress_callback(pct, phase)
                time.sleep(poll_interval)
                continue

            print()
            files = body.get("generated_files", [])
            errors = body.get("errors", [])
            success = body.get("success", False)

            if status == "completed" and success:
                print(f"  [completed] files={files}")
                return files

            raise RuntimeError(
                f"WanGP job {status}: success={success}  errors={errors}"
            )

        raise TimeoutError(
            f"Timed out waiting for job {job_id!r} after {self.config.stream_timeout}s"
        )

    def _download_output(self, file_url: str, output_dir: str) -> str:
        """Download *file_url* and save to *output_dir*. Returns local path."""
        from virtual_streamer.utils.file_manager import get_file_manager
        fm = get_file_manager()
        filename = file_url.rstrip("/").rsplit("/", 1)[-1]
        dst = Path(output_dir) / fm.naming.final_output_filename(filename)
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {filename} …")
        with requests.get(
            file_url,
            headers=self._headers(),
            stream=True,
            timeout=self.config.timeout,
        ) as r:
            r.raise_for_status()
            with dst.open("wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
        print(f"  saved → {dst}")
        return str(dst)

    def _run_generation_sync(
        self,
        params: H3GenerationParams,
        output_dir: str,
        progress_callback: Optional[Callable[[float, str], None]],
    ) -> List[str]:
        """Execute the full REST generation pipeline synchronously."""
        base = self.config.server_url.rstrip("/")
        mode_label = self._get_mode_label(params)

        print(f"[1] Health check ({base})")
        self._check_health()

        # ── Upload files ───────────────────────────────────────────────────────
        image_start_id: Optional[str] = None
        image_end_id: Optional[str] = None
        image_ref_ids: List[str] = []
        video_guide_id: Optional[str] = None
        video_guide2_id: Optional[str] = None
        audio_guide_id: Optional[str] = None
        audio_guide2_id: Optional[str] = None

        if params.image_start:
            print("[2a] Uploading start image")
            image_start_id = self._upload_file(params.image_start)
        if params.image_end:
            print("[2b] Uploading end image")
            image_end_id = self._upload_file(params.image_end)
        if params.image_refs:
            print(f"[2c] Uploading {len(params.image_refs)} reference image(s)")
            for ref_path in params.image_refs:
                image_ref_ids.append(self._upload_file(ref_path))
        if params.video_guide:
            print("[2d] Uploading reference video 1")
            video_guide_id = self._upload_file(params.video_guide)
        if params.video_guide2:
            print("[2e] Uploading reference video 2")
            video_guide2_id = self._upload_file(params.video_guide2)
        if params.audio_guide:
            print("[2f] Uploading reference audio 1")
            audio_guide_id = self._upload_file(params.audio_guide)
        if params.audio_guide2:
            print("[2g] Uploading reference audio 2")
            audio_guide2_id = self._upload_file(params.audio_guide2)

        # ── Submit job ─────────────────────────────────────────────────────────
        print(f"[3] Submitting job  model={params.model_type}  mode={mode_label}")
        settings = self._build_settings(
            params,
            image_start_id=image_start_id,
            image_end_id=image_end_id,
            image_ref_ids=image_ref_ids or None,
            video_guide_id=video_guide_id,
            video_guide2_id=video_guide2_id,
            audio_guide_id=audio_guide_id,
            audio_guide2_id=audio_guide2_id,
        )
        job_id, _ = self._submit_job(settings)

        # ── Poll ───────────────────────────────────────────────────────────────
        print("[4] Polling job status …")
        t0 = time.time()
        filenames = self._poll_job(job_id, progress_callback)
        print(f"    finished in {time.time() - t0:.1f}s")

        if not filenames:
            raise RuntimeError("WanGP H3 generation produced no output files")

        # ── Download ───────────────────────────────────────────────────────────
        print("[5] Downloading output file(s)")
        local_paths: List[str] = []
        for name in filenames:
            local_paths.append(self._download_output(name, output_dir))

        return local_paths

    # ------------------------------------------------------------------
    # H3ClientInterface implementation
    # ------------------------------------------------------------------

    async def close(self) -> None:
        pass

    async def generate_video(
        self,
        params: H3GenerationParams,
        output_dir: str = "./output",
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> H3GenerationResult:
        """
        Generate a video+audio clip via the WanGP REST server (POST /jobs/raw).

        All HTTP calls run in a thread so this coroutine stays non-blocking.

        Args:
            params: Generation parameters. Set `mode` ('fl2va' or 'ref2va') plus
                the matching file path fields and flag fields.
            output_dir: Local directory to save the downloaded video.
            progress_callback: Optional ``callback(fraction, message)``.

        Returns:
            :class:`H3GenerationResult` with local video path (audio embedded)
            and metadata.

        Raises:
            RuntimeError: If the server is not ready, inference fails, or no
                files were produced.
        """
        if params.model_type not in H3_MODEL_TYPES:
            raise ValueError(
                f"model_type {params.model_type!r} is not a MiniMax H3 model; "
                f"expected one of {sorted(H3_MODEL_TYPES)}"
            )

        if progress_callback:
            progress_callback(0.0, "Starting WanGP H3 generation…")

        output_files = await asyncio.to_thread(
            self._run_generation_sync, params, output_dir, progress_callback
        )

        if not output_files:
            raise RuntimeError("WanGP H3 generation produced no output files")

        if progress_callback:
            progress_callback(1.0, "Done!")

        return H3GenerationResult(
            video_path=output_files[0],
            duration_seconds=params.actual_duration,
            width=params.width,
            height=params.height,
            fps=params.fps,
            prompt_id=Path(output_files[0]).stem,
        )


# =============================================================================
# Convenience async function
# =============================================================================

async def generate_video(
    prompt: str,
    mode: Literal["fl2va", "ref2va"] = "fl2va",
    image_start: Optional[str] = None,
    image_end: Optional[str] = None,
    image_refs: Optional[List[str]] = None,
    video_guide: Optional[str] = None,
    audio_guide: Optional[str] = None,
    output_dir: str = "./output",
    server_url: str = "http://localhost:8082",
    image_prompt_type: str = "",
    video_prompt_type: str = "",
    audio_prompt_type: str = "",
    **kwargs,
) -> H3GenerationResult:
    """
    Generate an H3 video+audio clip with a single async call.

    Args:
        prompt: Text prompt.
        mode: 'fl2va' (first/last frame) or 'ref2va' (references).
        image_start: fl2va start-frame image path (add 'S' to image_prompt_type).
        image_end: fl2va end-frame image path (add 'E' to image_prompt_type).
        image_refs: ref2va identity-reference image paths (set video_prompt_type='I').
        video_guide: ref2va reference video path (set video_prompt_type='VG').
        audio_guide: ref2va reference audio path (set audio_prompt_type='A').
        output_dir: Directory to save the output video.
        server_url: URL of the remote WanGP REST server.
        image_prompt_type / video_prompt_type / audio_prompt_type: conditioning flags.
        **kwargs: Additional :class:`H3GenerationParams` fields.

    Returns:
        :class:`H3GenerationResult`
    """
    config = H3VideoConfig(server_url=server_url)
    params = H3GenerationParams(
        mode=mode,
        prompt=prompt,
        image_start=image_start,
        image_end=image_end,
        image_refs=image_refs or [],
        video_guide=video_guide,
        audio_guide=audio_guide,
        image_prompt_type=image_prompt_type,
        video_prompt_type=video_prompt_type,
        audio_prompt_type=audio_prompt_type,
        **kwargs,
    )
    async with WanGPH3Client(config) as client:
        return await client.generate_video(params, output_dir=output_dir)

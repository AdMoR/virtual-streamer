"""
Tests for h3_client.py — H3GenerationParams validation and _build_settings
serialisation logic (pure Pydantic + dict, no network I/O).
"""

import pytest
from unittest.mock import patch

from virtual_streamer.video_generation.h3_client import (
    H3GenerationParams,
    WanGPH3Client,
    H3VideoConfig,
    H3_MODEL_TYPES,
    H3_FL2VA_TURBO_MODEL_TYPES,
    H3_FL2VA_TO_TURBO,
    H3_QUALITY_PRESETS,
    H3_REF2VA_MODEL_TYPES,
    H3_REF2VA_TURBO_LORA,
    H3_TURBO_LORA_MULTIPLIER,
    _PATH_FIELDS,
    _CONVENIENCE_FIELDS,
    FRAMES_MINIMUM,
    FRAMES_STEPS,
)


# ---------------------------------------------------------------------------
# H3GenerationParams — field defaults and validation
# ---------------------------------------------------------------------------

class TestH3GenerationParams:

    def test_defaults(self):
        params = H3GenerationParams(prompt="test")
        assert params.mode == "fl2va"
        assert params.model_type == "minimax_h3_fl2va_pruned"
        assert params.resolution == "832x480"
        assert params.video_length == 124
        assert params.num_inference_steps == 20

    def test_fixed_model_constants(self):
        params = H3GenerationParams(prompt="test")
        assert params.guidance_scale == 1.0
        assert params.sample_solver == "euler"
        assert params.flow_shift == 12.0

    def test_fps_fixed_24(self):
        params = H3GenerationParams(prompt="test")
        assert params.fps == 24

    def test_video_length_grid_valid(self):
        for vl in (107, 124, 141, 158):
            params = H3GenerationParams(prompt="test", video_length=vl)
            assert params.video_length == vl

    def test_video_length_grid_invalid_raises(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            H3GenerationParams(prompt="test", video_length=100)

    def test_video_length_below_minimum_raises(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            H3GenerationParams(prompt="test", video_length=50)

    def test_resolution_block_size_valid(self):
        params = H3GenerationParams(prompt="test", resolution="832x480")
        assert params.resolution == "832x480"

    def test_resolution_block_size_invalid_raises(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            H3GenerationParams(prompt="test", resolution="831x480")

    def test_duration_seconds_computes_video_length(self):
        # 5.0s * 24fps = 120 raw → n=round((120-107)/17)=1 → 107+17=124
        params = H3GenerationParams(prompt="test", duration_seconds=5.0)
        assert params.video_length == 124

    def test_duration_seconds_minimum_frames(self):
        params = H3GenerationParams(prompt="test", duration_seconds=0.1)
        assert params.video_length == FRAMES_MINIMUM

    def test_ref2va_requires_a_reference(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            H3GenerationParams(prompt="test", mode="ref2va")

    def test_ref2va_with_image_refs_ok(self):
        params = H3GenerationParams(prompt="test", mode="ref2va", image_refs=["ref.jpg"])
        assert params.image_refs == ["ref.jpg"]

    def test_ref2va_with_audio_guide_ok(self):
        params = H3GenerationParams(prompt="test", mode="ref2va", audio_guide="voice.wav")
        assert params.audio_guide == "voice.wav"

    def test_fl2va_sliding_window_defaulted_to_video_length(self):
        params = H3GenerationParams(prompt="test", mode="fl2va", video_length=141)
        assert params.sliding_window_size == 141
        assert params.sliding_window_overlap == 1

    def test_fl2va_sliding_window_explicit_not_overridden(self):
        params = H3GenerationParams(
            prompt="test", mode="fl2va", video_length=141,
            sliding_window_size=481, sliding_window_overlap=17,
        )
        assert params.sliding_window_size == 481
        assert params.sliding_window_overlap == 17

    def test_ref2va_sliding_window_not_defaulted(self):
        params = H3GenerationParams(
            prompt="test", mode="ref2va", image_refs=["ref.jpg"],
        )
        assert params.sliding_window_size is None

    def test_actual_duration(self):
        params = H3GenerationParams(prompt="test", video_length=124)
        assert abs(params.actual_duration - 124 / 24) < 0.01

    def test_width_height(self):
        params = H3GenerationParams(prompt="test", resolution="832x480")
        assert params.width == 832
        assert params.height == 480

    def test_from_preset_fl2va(self):
        params = H3GenerationParams.from_preset("fl2va", prompt="test")
        assert params.model_type == "minimax_h3_fl2va_pruned"
        assert params.mode == "fl2va"

    def test_from_preset_ref2va(self):
        params = H3GenerationParams.from_preset(
            "ref2va", prompt="test", image_refs=["ref.jpg"]
        )
        assert params.model_type == "minimax_h3_ref2va_pruned"
        assert params.mode == "ref2va"

    def test_no_loras_by_default(self):
        params = H3GenerationParams(prompt="test")
        assert params.activated_loras == []
        assert params.loras_multipliers == ""

    def test_from_preset_fast_quality_switches_to_turbo_model(self):
        params = H3GenerationParams.from_preset("fl2va", prompt="test", quality="fast")
        assert params.model_type == "minimax_h3_fl2va_pruned_turbo"
        assert params.model_type in H3_FL2VA_TURBO_MODEL_TYPES
        assert params.activated_loras == []
        assert params.num_inference_steps == 4

    def test_from_preset_fast_quality_ref2va_uses_turbo_lora(self):
        params = H3GenerationParams.from_preset(
            "ref2va", prompt="test", quality="fast", image_refs=["ref.jpg"]
        )
        # Ref2VA has no Turbo checkpoint — the distillation is a LoRA.
        assert params.model_type == "minimax_h3_ref2va_pruned"
        assert params.activated_loras == [H3_REF2VA_TURBO_LORA]
        assert params.loras_multipliers == H3_TURBO_LORA_MULTIPLIER
        assert params.num_inference_steps == 4
        assert params.flow_shift == 12.0

    def test_from_preset_no_quality_no_loras(self):
        params = H3GenerationParams.from_preset("fl2va", prompt="test")
        assert params.activated_loras == []
        assert params.num_inference_steps == 20

    def test_explicit_overrides_beat_quality_preset(self):
        params = H3GenerationParams.from_preset(
            "fl2va", prompt="test", quality="fast", num_inference_steps=10,
        )
        assert params.num_inference_steps == 10
        assert params.model_type == "minimax_h3_fl2va_pruned_turbo"  # unaffected override


# ---------------------------------------------------------------------------
# WanGPH3Client._build_settings — payload serialisation
# ---------------------------------------------------------------------------

class TestBuildSettings:

    def _client(self) -> WanGPH3Client:
        return WanGPH3Client(H3VideoConfig(server_url="http://localhost:9999"))

    def test_core_fields_always_in_settings(self):
        client = self._client()
        params = H3GenerationParams(prompt="test")
        settings = client._build_settings(params)
        for key in ("model_type", "prompt", "negative_prompt", "resolution",
                    "video_length", "num_inference_steps", "guidance_scale",
                    "flow_shift", "sample_solver", "seed"):
            assert key in settings, f"Expected {key!r} in settings"

    def test_path_fields_not_in_settings(self):
        client = self._client()
        params = H3GenerationParams(
            prompt="test",
            image_start="/tmp/img.png",
            image_end="/tmp/img2.png",
        )
        settings = client._build_settings(params)
        for path_field in _PATH_FIELDS:
            assert path_field not in settings

    def test_convenience_fields_not_in_settings(self):
        client = self._client()
        params = H3GenerationParams(prompt="test", duration_seconds=5.0)
        settings = client._build_settings(params)
        for conv_field in _CONVENIENCE_FIELDS:
            assert conv_field not in settings

    def test_empty_flags_excluded(self):
        client = self._client()
        params = H3GenerationParams(prompt="test")
        settings = client._build_settings(params)
        assert "video_prompt_type" not in settings
        assert "audio_prompt_type" not in settings
        assert "image_prompt_type" not in settings

    def test_fl2va_keeps_sliding_window(self):
        client = self._client()
        params = H3GenerationParams(prompt="test", mode="fl2va", video_length=124)
        settings = client._build_settings(params)
        assert settings["sliding_window_size"] == 124
        assert settings["sliding_window_overlap"] == 1

    def test_ref2va_strips_sliding_window(self):
        client = self._client()
        params = H3GenerationParams(
            prompt="test", mode="ref2va", image_refs=["ref.jpg"],
            sliding_window_size=124,
        )
        settings = client._build_settings(params)
        assert "sliding_window_size" not in settings
        assert "sliding_window_overlap" not in settings

    def test_image_start_ref_injected(self):
        client = self._client()
        params = H3GenerationParams(prompt="test", image_prompt_type="S")
        settings = client._build_settings(params, image_start_id="abc123")
        assert settings["image_start"] == "file:abc123"

    def test_image_refs_injected(self):
        client = self._client()
        params = H3GenerationParams(
            prompt="test", mode="ref2va", image_refs=["a.jpg", "b.jpg"],
            video_prompt_type="I",
        )
        settings = client._build_settings(params, image_ref_ids=["ida", "idb"])
        assert settings["image_refs"] == ["file:ida", "file:idb"]

    def test_video_guide_refs_injected(self):
        client = self._client()
        params = H3GenerationParams(
            prompt="test", mode="ref2va", video_guide="v1.mp4", video_guide2="v2.mp4",
            video_prompt_type="V+G",
        )
        settings = client._build_settings(
            params, video_guide_id="vg1", video_guide2_id="vg2",
        )
        assert settings["video_guide"] == "file:vg1"
        assert settings["video_guide2"] == "file:vg2"

    def test_activated_loras_omitted_when_empty(self):
        client = self._client()
        params = H3GenerationParams(prompt="test")
        settings = client._build_settings(params)
        assert "activated_loras" not in settings
        assert "loras_multipliers" not in settings

    def test_fast_preset_settings_use_turbo_model(self):
        client = self._client()
        params = H3GenerationParams.from_preset("fl2va", prompt="test", quality="fast")
        settings = client._build_settings(params)
        assert settings["model_type"] == "minimax_h3_fl2va_pruned_turbo"
        assert "activated_loras" not in settings
        assert settings["num_inference_steps"] == 4

    def test_ref2va_fast_preset_sends_turbo_lora(self):
        client = self._client()
        params = H3GenerationParams.from_preset(
            "ref2va", prompt="test", quality="fast", image_refs=["ref.jpg"],
            video_prompt_type="I",
        )
        settings = client._build_settings(params, image_ref_ids=["ir1"])
        assert settings["model_type"] == "minimax_h3_ref2va_pruned"
        assert settings["activated_loras"] == [H3_REF2VA_TURBO_LORA]
        assert settings["loras_multipliers"] == H3_TURBO_LORA_MULTIPLIER
        assert settings["num_inference_steps"] == 4

    def test_audio_guide_refs_injected(self):
        client = self._client()
        params = H3GenerationParams(
            prompt="test", mode="ref2va", audio_guide="a1.wav", audio_guide2="a2.wav",
            audio_prompt_type="AB",
        )
        settings = client._build_settings(
            params, audio_guide_id="ag1", audio_guide2_id="ag2",
        )
        assert settings["audio_guide"] == "file:ag1"
        assert settings["audio_guide2"] == "file:ag2"


# ---------------------------------------------------------------------------
# _submit_job endpoint
# ---------------------------------------------------------------------------

class TestSubmitJobEndpoint:

    def test_submit_uses_jobs_raw(self):
        client = WanGPH3Client(H3VideoConfig(server_url="http://mock-server:8082"))
        with patch("requests.post") as mock_post:
            mock_post.return_value.status_code = 202
            mock_post.return_value.json.return_value = {
                "job_id": "test_job_id",
                "queue_position": 0,
            }
            job_id, queue_pos = client._submit_job({"model_type": "minimax_h3_fl2va_pruned"})
        called_url = mock_post.call_args[0][0]
        assert called_url.endswith("/jobs/raw")
        assert job_id == "test_job_id"


# ---------------------------------------------------------------------------
# generate_video — model_type guard
# ---------------------------------------------------------------------------

class TestGenerateVideoGuard:

    async def test_rejects_non_h3_model_type(self):
        client = WanGPH3Client(H3VideoConfig(server_url="http://mock-server:8082"))
        params = H3GenerationParams(prompt="test", model_type="ltx2_22B")
        with pytest.raises(ValueError, match="not a MiniMax H3 model"):
            await client.generate_video(params)

    def test_all_h3_model_types_accepted_in_params(self):
        for model_type in H3_MODEL_TYPES:
            params = H3GenerationParams(prompt="test", model_type=model_type)
            assert params.model_type == model_type

    def test_six_model_types_declared(self):
        assert H3_MODEL_TYPES == {
            "minimax_h3_fl2va",
            "minimax_h3_fl2va_pruned",
            "minimax_h3_fl2va_turbo",
            "minimax_h3_fl2va_pruned_turbo",
            "minimax_h3_ref2va",
            "minimax_h3_ref2va_pruned",
        }

    def test_fl2va_to_turbo_mapping_has_no_ref2va(self):
        assert set(H3_FL2VA_TO_TURBO) == {"minimax_h3_fl2va", "minimax_h3_fl2va_pruned"}
        assert set(H3_FL2VA_TO_TURBO.values()) == H3_FL2VA_TURBO_MODEL_TYPES
        # Ref2VA reaches 4 steps through a LoRA, so it has no Turbo model_type.
        assert not (H3_REF2VA_MODEL_TYPES & set(H3_FL2VA_TO_TURBO))

    def test_quality_presets_keyed_by_mode(self):
        assert set(H3_QUALITY_PRESETS) == {"fl2va", "ref2va"}
        assert "fast" in H3_QUALITY_PRESETS["fl2va"]
        assert "fast" in H3_QUALITY_PRESETS["ref2va"]

"""
Unit and integration tests for video generation script.

Tests cover:
- Configuration loading and validation
- Interface implementations with mocks
- Core logic functions
- Async workflow
- Config dump completeness
- Recreation from config dump
"""

import pytest
import asyncio
import tempfile
import os
import json
from pathlib import Path
from typing import Optional, List, Any
from unittest.mock import patch, MagicMock, AsyncMock

# Mock implementations for testing
from virtual_streamer.video_generation.interfaces import (
    LLMInterface,
    TTSInterface,
    STTInterface,
    VideoRetrieverInterface,
    PromptProviderInterface,
)
from virtual_streamer.video_generation.config import (
    VideoGenerationConfig,
    LLMConfig,
    TTSConfig,
    STTConfig,
    VideoRetrievalConfig,
    PromptConfig,
    ConfigDump,
)
from virtual_streamer.video_generation.core import (
    separation_fn,
    generate_story,
)
from virtual_streamer.video_search.client import VideoSearchResult, TagInfo


# ============================================================================
# Mock Implementations
# ============================================================================


class MockLLM(LLMInterface):
    """Mock LLM for testing."""

    def __init__(self, responses: Optional[List[str]] = None):
        self.responses = responses or ["Mock story", "Mock keyword", "CONTEXTUAL"]
        self.call_count = 0

    async def complete(self, prompt: str, **kwargs) -> str:
        response = self.responses[min(self.call_count, len(self.responses) - 1)]
        self.call_count += 1
        return response

    async def complete_structured(self, prompt: str, response_model, **kwargs):
        """Mock structured completion."""
        from virtual_streamer.video_generation.config import StoryOutput, DialogLine
        from virtual_streamer.image_generation.models import FluxPrompt, Camera

        if response_model == StoryOutput:
            return StoryOutput(
                title="Fred se lance dans l'IA (Version complète)",
                story_plan="Fred va découvrir l'IA et créer FredGPT avec un ton humoristique et absurde.",
                dialog=[
                    DialogLine(character_id="fred", text="Eh dis donc Jamy!", scene_description=FluxPrompt(scene="Fred talks to camera in a lab setting", subjects=[], lighting="Natural", camera=Camera(angle="eye level", distance="medium shot"))),
                    DialogLine(character_id="fred", text="J'ai découvert l'IA!", scene_description=FluxPrompt(scene="Fred looks excited in the same lab", subjects=[], lighting="Natural", camera=Camera(angle="eye level", distance="medium shot")))
                ],
            )
        # Default fallback
        return response_model()

    async def complete_with_vision(
        self, prompt: str, image_base64: str, **kwargs
    ) -> str:
        return "Rating: CONTEXTUAL\nGrade: 8\nReasoning: Mock judgement"


class MockTTS(TTSInterface):
    """Mock TTS for testing."""

    def __init__(self):
        self.generated_files = []

    def generate_speech(
        self, text: str, output_path: Optional[str] = None, **kwargs
    ) -> str:
        if output_path is None:
            output_path = tempfile.mktemp(suffix=".wav")

        # Create empty file
        with open(output_path, "wb") as f:
            f.write(b"MOCK_AUDIO")

        self.generated_files.append(output_path)
        return output_path

    def get_audio_duration(self, audio_path: str) -> float:
        return 3.5


class MockSTT(STTInterface):
    """Mock STT for testing."""

    def __init__(self):
        self.transcriptions = []

    def transcribe(self, audio_path: str, **kwargs) -> Any:
        return {"text": "Mock transcription"}

    def transcribe_to_srt(self, audio_path: str, srt_output_path: str, **kwargs) -> str:
        # Create mock SRT file
        with open(srt_output_path, "w") as f:
            f.write("1\n00:00:00,000 --> 00:00:03,500\nMock transcription\n")

        self.transcriptions.append(srt_output_path)
        return srt_output_path


class MockVideoRetriever(VideoRetrieverInterface):
    """Mock video retriever for testing."""

    def __init__(self):
        self.mock_videos = ["/mock/video1.mp4", "/mock/video2.mp4", "/mock/video3.mp4"]

    def search(
        self,
        query: str,
        collection: str,
        top_k: int = 10,
        tags: Optional[List[str]] = None,
    ) -> List[VideoSearchResult]:
        """Return mock VideoSearchResult objects."""
        results = []
        for i, path in enumerate(self.mock_videos[:top_k]):
            results.append(
                VideoSearchResult(
                    segment_id=f"seg_{i}",
                    video_id=f"vid_{i}",
                    segment_index=i,
                    duration=5.0,
                    path=path,
                    tags=[],
                    similarity=0.9 - (i * 0.1),
                )
            )
        return results

    def get_video_metadata(self, video_path: str) -> dict:
        return {"duration": 5.0, "who": "fred"}


class MockPromptProvider(PromptProviderInterface):
    """Mock prompt provider for testing."""

    def __init__(self):
        self.prompts = {"story_generation": "Generate a story about: {title}"}

    def get_prompt(self, prompt_name: str, **kwargs) -> str:
        template = self.prompts.get(prompt_name, "")
        if kwargs:
            return template.format(**kwargs)
        return template

    def list_prompts(self) -> List[str]:
        return list(self.prompts.keys())

    def get_raw_prompt(self, prompt_name: str) -> str:
        return self.prompts.get(prompt_name, "")


# ============================================================================
# Configuration Tests
# ============================================================================


class TestConfiguration:
    """Test configuration loading and validation."""

    def test_default_config(self):
        """Test that default config initializes correctly."""
        config = VideoGenerationConfig()

        assert config.llm.provider == "anthropic"
        assert config.tts.provider == "fish"
        assert config.stt.provider == "whisper"
        assert config.max_sentence_length == 35
        assert config.enable_config_dump is True

    def test_config_from_yaml(self):
        """Test loading config from YAML file."""
        yaml_content = """
llm:
  provider: openai
  model: gpt-4
  temperature: 0.5
tts:
  provider: solero
  port: 9000
max_sentence_length: 50
"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(yaml_content)
            yaml_path = f.name

        try:
            config = VideoGenerationConfig.from_yaml(yaml_path)

            assert config.llm.provider == "openai"
            assert config.llm.model == "gpt-4"
            assert config.llm.temperature == 0.5
            assert config.tts.provider == "solero"
            assert config.tts.port == 9000
            assert config.max_sentence_length == 50
        finally:
            os.unlink(yaml_path)

    def test_config_to_dict(self):
        """Test converting config to dictionary."""
        config = VideoGenerationConfig()
        config_dict = config.to_dict()

        assert isinstance(config_dict, dict)
        assert "llm" in config_dict
        assert "tts" in config_dict
        assert "stt" in config_dict

    def test_config_paths(self):
        """Test output and temp path generation."""
        config = VideoGenerationConfig(
            output_dir="./test_output", temp_dir="./test_temp"
        )

        output_path = config.get_output_path("test.mp4")
        temp_path = config.get_temp_path("temp.wav")

        assert "test_output" in output_path
        assert "test.mp4" in output_path
        assert "test_temp" in temp_path
        assert "temp.wav" in temp_path


# ============================================================================
# Text Processing Tests
# ============================================================================


class TestTextProcessing:
    """Test text processing and sentence separation.
    
    Note: separation_fn only splits by punctuation when text exceeds max_length.
    If text is shorter than max_length, it stays as a single segment.
    """

    def test_separation_fn_splits_when_over_max_length(self):
        """Test that text is split when it exceeds max_length."""
        # This text is 44 characters, so with max_length=30 it should split
        text = "Sentence one. Sentence two. Sentence three."
        sentences = separation_fn(text, max_length=30)

        # Should split by first punctuation found (.)
        assert len(sentences) == 3
        assert "Sentence one" in sentences[0]
        assert "Sentence two" in sentences[1]

    def test_separation_fn_no_split_when_under_max_length(self):
        """Test that text stays whole when under max_length."""
        text = "Short text."
        sentences = separation_fn(text, max_length=50)

        assert len(sentences) == 1
        assert sentences[0] == "Short text."

    def test_separation_fn_newlines(self):
        """Test separation respects newlines."""
        text = "Line one\nLine two\nLine three"
        sentences = separation_fn(text, max_length=50)

        assert len(sentences) == 3

    def test_separation_fn_empty(self):
        """Test empty input."""
        text = ""
        sentences = separation_fn(text, max_length=35)

        assert len(sentences) == 0


# ============================================================================
# Story Generation Tests
# ============================================================================


class TestStoryGeneration:
    """Test story generation functionality."""

    @pytest.mark.asyncio
    async def test_generate_story(self):
        """Test story generation with mock LLM returns structured output."""
        mock_llm = MockLLM()
        mock_prompt = MockPromptProvider()
        config = VideoGenerationConfig()

        story_output = await generate_story(
            title="Fred test", llm=mock_llm, prompt_provider=mock_prompt, config=config
        )

        # Check it returns StoryOutput
        from virtual_streamer.video_generation.config import StoryOutput

        assert isinstance(story_output, StoryOutput)
        assert len(story_output.title) > 0
        assert len(story_output.story_plan) > 0
        assert len(story_output.dialog) > 0


# ============================================================================
# Interface Tests
# ============================================================================


class TestInterfaces:
    """Test interface implementations."""

    def test_mock_llm(self):
        """Test mock LLM implementation."""
        llm = MockLLM()

        assert isinstance(llm, LLMInterface)

    def test_mock_tts(self):
        """Test mock TTS implementation."""
        tts = MockTTS()

        audio_path = tts.generate_speech("Test text")
        assert os.path.exists(audio_path)
        assert tts.get_audio_duration(audio_path) == 3.5

        # Cleanup
        os.unlink(audio_path)

    def test_mock_stt(self):
        """Test mock STT implementation."""
        stt = MockSTT()

        with tempfile.NamedTemporaryFile(suffix=".srt", delete=False) as f:
            srt_path = f.name

        try:
            result = stt.transcribe_to_srt("/mock/audio.wav", srt_path)
            assert os.path.exists(result)

            with open(result, "r") as f:
                content = f.read()
                assert "Mock transcription" in content
        finally:
            if os.path.exists(srt_path):
                os.unlink(srt_path)

    def test_mock_video_retriever(self):
        """Test mock video retriever implementation."""
        retriever = MockVideoRetriever()

        results = retriever.search("test query", collection="test_collection", top_k=5)
        assert len(results) <= 5
        assert all("/mock/" in r.path for r in results)
        assert all(isinstance(r, VideoSearchResult) for r in results)

        metadata = retriever.get_video_metadata(results[0].path)
        assert "duration" in metadata

    def test_mock_prompt_provider(self):
        """Test mock prompt provider implementation."""
        provider = MockPromptProvider()

        prompts = provider.list_prompts()
        assert len(prompts) > 0

        prompt = provider.get_prompt("story_generation", title="Test")
        assert "Test" in prompt


# ============================================================================
# Config Dump Tests
# ============================================================================


class TestConfigDump:
    """Test config dump creation and loading."""

    # Note: test_config_dump_creation removed because it requires ffprobe
    # to run on real video files, which is not suitable for unit tests

    def test_config_dump_save_load(self):
        """Test saving and loading config dump."""
        config_dump = ConfigDump(
            timestamp="2025-01-01T00:00:00",
            input={"story": "Test"},
            config={},
            execution={},
            output={},
            models={},
        )

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            dump_path = f.name

        try:
            config_dump.save(dump_path)
            assert os.path.exists(dump_path)

            loaded = ConfigDump.load(dump_path)
            assert loaded.version == config_dump.version
            assert loaded.timestamp == config_dump.timestamp
        finally:
            if os.path.exists(dump_path):
                os.unlink(dump_path)


# ============================================================================
# Integration Tests
# ============================================================================


class TestIntegration:
    """Integration tests for the complete workflow."""

    @pytest.mark.asyncio
    async def test_full_workflow_mock(self):
        """Test complete workflow with all mocks (no actual video generation)."""
        # This is a simplified test that doesn't actually create videos
        # but validates the workflow logic

        mock_llm = MockLLM(
            responses=[
                "Test story sentence one. Test story sentence two.",
                "Rating: CONTEXTUAL\nGrade: 8",
                "Rating: NEUTRAL\nGrade: 5",
            ]
        )
        mock_tts = MockTTS()
        mock_stt = MockSTT()
        mock_retriever = MockVideoRetriever()

        config = VideoGenerationConfig(
            output_dir=tempfile.mkdtemp(),
            temp_dir=tempfile.mkdtemp(),
            enable_config_dump=False,
        )

        # Test story generation
        story_output = await generate_story(
            title="Test",
            llm=mock_llm,
            prompt_provider=MockPromptProvider(),
            config=config,
        )

        from virtual_streamer.video_generation.config import StoryOutput

        assert isinstance(story_output, StoryOutput)
        assert len(story_output.dialog) > 0

    def test_mock_workflow_synchronous(self):
        """Test synchronous parts of the workflow."""
        # Test sentence separation - use newlines to create multiple segments
        story = "First sentence\nSecond sentence\nThird sentence"
        sentences = separation_fn(story, max_length=50)
        assert len(sentences) == 3

        # Test TTS
        tts = MockTTS()
        audio_path = tts.generate_speech(sentences[0])
        assert os.path.exists(audio_path)
        os.unlink(audio_path)

        # Test STT
        stt = MockSTT()
        with tempfile.NamedTemporaryFile(suffix=".srt", delete=False) as f:
            srt_path = f.name
        stt.transcribe_to_srt("/mock/audio.wav", srt_path)
        assert os.path.exists(srt_path)
        os.unlink(srt_path)


# ============================================================================
# Subtitle Step Tests
# ============================================================================


class TestApplySubtitles:
    """Tests for the _apply_subtitles helper in video_generation."""

    def _make_mock_segment(self, index: int, video_path: str, audio_path: Optional[str]):
        """Build a minimal SegmentResult-like mock."""
        seg = MagicMock()
        seg.index = index
        seg.video_path = video_path
        seg.audio_path = audio_path
        return seg

    def test_subtitles_applied_when_audio_present(self, tmp_path):
        """Audio is extracted from the video segment (not seg.audio_path), then transcribed."""
        import os

        # Create a dummy video file (audio_path is no longer the source of truth)
        video_file = tmp_path / "seg_000.mp4"
        video_file.write_bytes(b"FAKE_VIDEO")

        mock_result = MagicMock()
        mock_result.segments = [
            self._make_mock_segment(0, str(video_file), None),
        ]
        mock_result.final_video_path = str(video_file)

        def fake_ffmpeg_extract(cmd, **kwargs):
            """Simulate ffmpeg successfully extracting audio by writing the output file."""
            # The extracted audio path is the last positional argument in the command
            out_path = cmd[-1]
            with open(out_path, "wb") as fh:
                fh.write(b"FAKE_EXTRACTED_AUDIO")
            proc = MagicMock()
            proc.returncode = 0
            return proc

        with (
            patch("virtual_streamer.api.high_level.video_generation.add_subtitle_from_srt") as mock_sub,
            patch("virtual_streamer.utils.transcription.transcribe_to_srt") as mock_srt,
            patch("virtual_streamer.api.high_level.video_generation.concatenate_videos") as mock_concat,
            patch("subprocess.run", side_effect=fake_ffmpeg_extract),
        ):
            mock_concat.return_value = str(tmp_path / "final_with_subtitles.mp4")

            from virtual_streamer.api.high_level.video_generation import _apply_subtitles

            _apply_subtitles(mock_result, str(tmp_path), fontsize=14)

            mock_sub.assert_called_once()
            mock_concat.assert_called_once()

    def test_subtitles_skipped_when_no_audio(self, tmp_path):
        """Segments whose video has no audio track are passed through without subtitles."""
        video_file = tmp_path / "seg_000.mp4"
        video_file.write_bytes(b"FAKE_VIDEO")

        mock_result = MagicMock()
        mock_result.segments = [
            self._make_mock_segment(0, str(video_file), None),
        ]
        mock_result.final_video_path = str(video_file)

        def fake_ffmpeg_no_audio(cmd, **kwargs):
            """Simulate ffmpeg failing to extract audio (video has no audio track)."""
            proc = MagicMock()
            proc.returncode = 1  # extraction failed
            return proc

        with (
            patch("virtual_streamer.api.high_level.video_generation.add_subtitle_from_srt") as mock_sub,
            patch("virtual_streamer.api.high_level.video_generation.concatenate_videos") as mock_concat,
            patch("subprocess.run", side_effect=fake_ffmpeg_no_audio),
        ):
            mock_concat.return_value = str(tmp_path / "final_with_subtitles.mp4")

            from virtual_streamer.api.high_level.video_generation import _apply_subtitles

            _apply_subtitles(mock_result, str(tmp_path), fontsize=14)

            mock_sub.assert_not_called()


# ============================================================================
# Pytest Configuration
# ============================================================================


def pytest_configure(config):
    """Configure pytest."""
    config.addinivalue_line("markers", "asyncio: mark test as async")


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])


# ===========================================================================
# Single-clip persistence (POST /video-generation/single-clip)
# ===========================================================================


def _single_clip_job(**overrides):
    """A _SingleClipJob with only the fields persistence reads."""
    from virtual_streamer.api.high_level.video_generation import _SingleClipJob

    kwargs = dict(
        prompt="a brief", negative_prompt="", image_bytes=None, audio_bytes=None,
        video_bytes=None, end_image_bytes=None, wangp_url="http://gpu:8082",
        wangp_timeout=600.0, model_type="minimax_h3_ref2va_pruned", resolution="480x832",
        duration_seconds=5.0, fps=24, num_inference_steps=20, guidance_scale=1.0,
        flow_shift=12.0, seed=1234, audio_scale=1.0, audio_guidance_scale=1.0,
        denoising_strength=1.0, video_prompt_type="I", image_prompt_type="",
        audio_prompt_type="A",
    )
    kwargs.update(overrides)
    return _SingleClipJob(**kwargs)


def _fake_result(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    return MagicMock(video_path=str(video), duration_seconds=5.17, width=480, height=832)


@pytest.mark.asyncio
async def test_single_clip_persistence_is_opt_in(tmp_path):
    """Without persist_story_id nothing is written — the endpoint's old behaviour."""
    from virtual_streamer.api.high_level import video_generation as vg

    repo = MagicMock(get_story=AsyncMock(return_value=None), create_story=AsyncMock())
    with patch.object(vg, "_persist_single_clip", wraps=vg._persist_single_clip):
        with patch("virtual_streamer.utils.story_repository.get_story_repository", return_value=repo):
            out = await vg._persist_single_clip("job1", _single_clip_job(), _fake_result(tmp_path))

    assert out == {}
    repo.create_story.assert_not_awaited()


@pytest.mark.asyncio
async def test_single_clip_persists_story_scene_candidate_and_references(tmp_path):
    """With a story id, the clip lands in all three levels, references included.

    The candidate must carry the prompt and settings: a stored take that cannot
    be reproduced is the failure mode this persistence exists to prevent.
    """
    from virtual_streamer.api.high_level import video_generation as vg

    repo = MagicMock(
        get_story=AsyncMock(return_value=None),
        create_story=AsyncMock(),
        create_scene=AsyncMock(),
        update_scene_artifacts=AsyncMock(),
        create_candidate=AsyncMock(),
        create_reference_artifact=AsyncMock(),
        update_story_status=AsyncMock(),
    )
    storage = MagicMock(upload_file=AsyncMock(), put_object=AsyncMock())
    job = _single_clip_job(
        persist_story_id="s1",
        persist_story_title="My clip",
        persist_scene_index=2,
        image_ref_bytes=b"png-bytes",
        audio_bytes=b"wav-bytes",
    )

    with patch("virtual_streamer.utils.story_repository.get_story_repository", return_value=repo), \
         patch("virtual_streamer.utils.minio_client.get_storage_client", return_value=storage):
        out = await vg._persist_single_clip("job2", job, _fake_result(tmp_path))

    assert out["story_id"] == "s1"
    assert out["video_key"].startswith("stories/s1/scenes/")

    # Story created without a template — a single clip is not template-driven.
    assert repo.create_story.await_args.kwargs["story_template_id"] is None
    assert repo.create_scene.await_args.kwargs["scene_index"] == 2

    params = repo.create_candidate.await_args.kwargs["generation_params"]
    assert params["prompt"] == "a brief"
    assert params["model_type"] == "minimax_h3_ref2va_pruned"
    assert params["num_inference_steps"] == 20
    assert repo.create_candidate.await_args.kwargs["seed"] == 1234

    roles = {c.kwargs["reference_role"] for c in repo.create_reference_artifact.await_args_list}
    assert roles == {"image_ref", "audio_guide"}
    repo.update_story_status.assert_awaited()


@pytest.mark.asyncio
async def test_single_clip_persistence_failure_does_not_break_generation(tmp_path):
    """A DB outage must not fail a generation that already produced a video."""
    from virtual_streamer.api.high_level import video_generation as vg

    repo = MagicMock(get_story=AsyncMock(side_effect=RuntimeError("db down")))
    with patch("virtual_streamer.utils.story_repository.get_story_repository", return_value=repo):
        out = await vg._persist_single_clip(
            "job3", _single_clip_job(persist_story_id="s1"), _fake_result(tmp_path)
        )

    assert "persistence_error" in out

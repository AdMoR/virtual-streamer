"""
Frame Prompt Generator Agent.

A single-step vision-capable LLM agent that generates a Flux-compatible
image prompt describing the first frame of a video scene.

Inputs (via session state):
    FRAME_PROMPT_LTX_PROMPT    — the LTX action description for the video
    FRAME_PROMPT_IMAGE_PATHS   — list of local image paths (location + characters)

Output (via session state):
    FRAME_PROMPT_RESULT        — the generated Flux prompt string

Usage:
    from virtual_streamer.agents.frame_prompt_generator.agent import run_frame_prompt_generator

    prompt = await run_frame_prompt_generator(
        ltx_prompt="Fred gestures toward a snowy slope, camera panning left",
        image_paths=["/tmp/location.png", "/tmp/character.png"],
    )
"""

import logging
import uuid
from typing import List, Optional

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from virtual_streamer.lib.agents import BaseLlmAgent
from virtual_streamer.agents.frame_prompt_generator.callback import (
    InjectImagesCallback,
    StoreFramePromptCallback,
)
from virtual_streamer.agents.frame_prompt_generator.prompt import FramePromptInstructionProvider
from virtual_streamer.agents.common.state_keys import (
    FRAME_PROMPT_LTX_PROMPT,
    FRAME_PROMPT_IMAGE_PATHS,
    FRAME_PROMPT_RESULT,
)

logger = logging.getLogger(__name__)

_APP_NAME = "frame_prompt_generator"


class FramePromptGeneratorAgent(BaseLlmAgent):
    """
    Single-step vision agent that generates a Flux prompt for the first frame
    of a video scene.

    The agent receives the LTX action description from its instruction (via
    FramePromptInstructionProvider) and the reference images are injected as
    vision parts by InjectImagesCallback before the model call.
    """

    def __init__(self) -> None:
        super().__init__(
            name="frame_prompt_generator",
            instruction=FramePromptInstructionProvider(),
            output_schema=None,   # plain-text output
            before_model_callback=[InjectImagesCallback()],
            after_model_callback=[StoreFramePromptCallback()],
        )


def get_frame_prompt_generator() -> FramePromptGeneratorAgent:
    """Factory function returning a configured FramePromptGeneratorAgent."""
    return FramePromptGeneratorAgent()


async def run_frame_prompt_generator(
    ltx_prompt: str,
    image_paths: Optional[List[str]] = None,
) -> str:
    """
    Run the FramePromptGeneratorAgent and return the generated Flux prompt string.

    Args:
        ltx_prompt:   The LTX action description for the video scene.
        image_paths:  Optional list of local image file paths (location base image
                      and/or character identity images) to inject as vision references.

    Returns:
        A Flux-compatible prompt string describing the first frame of the video.
        Falls back to *ltx_prompt* if the agent fails or returns an empty result.
    """
    agent = get_frame_prompt_generator()
    session_service = InMemorySessionService()

    user_id = f"fpg_{uuid.uuid4().hex[:8]}"
    session_id = f"run_{uuid.uuid4().hex[:8]}"

    initial_state = {
        FRAME_PROMPT_LTX_PROMPT: ltx_prompt,
        FRAME_PROMPT_IMAGE_PATHS: image_paths or [],
    }

    session = await session_service.create_session(
        app_name=_APP_NAME,
        user_id=user_id,
        session_id=session_id,
        state=initial_state,
    )

    runner = Runner(
        agent=agent,
        app_name=_APP_NAME,
        session_service=session_service,
    )

    # Trigger the agent with the ltx_prompt as the user message
    content = types.Content(role="user", parts=[types.Part(text=ltx_prompt)])

    try:
        async for _ in runner.run_async(
            user_id=user_id,
            session_id=session.id,
            new_message=content,
        ):
            pass
    except Exception as exc:
        logger.error(f"[run_frame_prompt_generator] Agent failed: {exc}", exc_info=True)
        return ltx_prompt

    final_session = await session_service.get_session(
        app_name=_APP_NAME,
        user_id=user_id,
        session_id=session_id,
    )

    result = final_session.state.get(FRAME_PROMPT_RESULT)
    if not result:
        logger.warning(
            "[run_frame_prompt_generator] No result in final state; returning ltx_prompt as fallback"
        )
        return ltx_prompt

    logger.info(
        f"[run_frame_prompt_generator] Generated Flux prompt ({len(result)} chars)"
    )
    return result


root_agent = get_frame_prompt_generator()

"""
Callbacks for FramePromptGeneratorAgent.

InjectImagesCallback     — reads local image paths from state and injects them
                           as vision parts into the LLM request.
StoreFramePromptCallback — stores the generated Flux prompt string in state.
"""

import logging
import os
from typing import Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmResponse, LlmRequest
from google.genai import types

from virtual_streamer.lib.agents import AfterModelCallback, BeforeModelCallback
from virtual_streamer.lib.agents.callbacks import extract_llm_response_text
from virtual_streamer.agents.common.state_keys import (
    FRAME_PROMPT_IMAGE_PATHS,
    FRAME_PROMPT_RESULT,
)

logger = logging.getLogger(__name__)

# Supported MIME types by file extension
_MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


class InjectImagesCallback(BeforeModelCallback):
    """
    Reads FRAME_PROMPT_IMAGE_PATHS (a List[str] of local absolute paths) from
    state and injects each image file as a vision part into the LLM request.

    Mirrors the pattern of InjectFramesCallback in scene_enricher/callback.py.
    Images that do not exist or cannot be read are silently skipped.
    """

    async def __call__(
        self,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> Optional[types.Content]:
        image_paths: list = callback_context.state.get(FRAME_PROMPT_IMAGE_PATHS) or []
        if not image_paths:
            logger.debug("[InjectImagesCallback] No image paths in state; skipping injection")
            return None

        injected = 0
        for path in image_paths:
            if not path or not os.path.exists(path):
                logger.warning(f"[InjectImagesCallback] Image not found, skipping: {path!r}")
                continue
            ext = os.path.splitext(path)[1].lower()
            mime_type = _MIME_BY_EXT.get(ext, "image/jpeg")
            try:
                with open(path, "rb") as fh:
                    img_bytes = fh.read()
                llm_request.contents[0].parts.append(
                    types.Part.from_bytes(data=img_bytes, mime_type=mime_type)
                )
                injected += 1
            except OSError as exc:
                logger.warning(f"[InjectImagesCallback] Could not read {path!r}: {exc}")

        logger.info(f"[InjectImagesCallback] Injected {injected}/{len(image_paths)} image(s)")
        return None


class StoreFramePromptCallback(AfterModelCallback):
    """Stores the generated Flux prompt string (agent output) in state."""

    async def __call__(
        self,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> None:
        text = extract_llm_response_text(llm_response)
        if not text:
            logger.warning("[StoreFramePromptCallback] Empty response from FramePromptGeneratorAgent")
        callback_context.state[FRAME_PROMPT_RESULT] = text
        logger.info(f"[StoreFramePromptCallback] Stored Flux prompt ({len(text or '')} chars)")

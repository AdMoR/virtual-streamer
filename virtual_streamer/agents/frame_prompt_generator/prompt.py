"""Prompts for FramePromptGeneratorAgent."""

from google.adk.agents.readonly_context import ReadonlyContext

from virtual_streamer.lib.providers.instruction import InstructionProvider
from virtual_streamer.agents.common.state_keys import FRAME_PROMPT_LTX_PROMPT

FRAME_PROMPT_TEMPLATE = """\
You are an expert prompt writer for Flux, a state-of-the-art image generation model.

You will receive one or more reference images showing the visual context of a scene \
(a location environment and optionally a character).
You are also given a video action description that describes what happens during the video.

Your task: write a single, rich Flux-compatible image generation prompt that describes \
the FIRST FRAME of the video.

Requirements:
- Describe a STATIC composition (this is a still image — no motion verbs, no descriptions of movement)
- The composition should make sense as the opening shot before the described action begins
- When a character is visible in the reference images, make them the clear FOCAL POINT:
  describe their appearance (clothing, hair, expression), pose, and position in the frame
- Always include: camera angle and distance, lighting quality, environment details, mood/atmosphere
- Be specific and richly descriptive — comma-separated phrases, no bullet points, no headers
- Write in English
- Output ONLY the prompt text — no explanation, no quotes, no preamble

Video action description (what happens in the video):
{ltx_prompt}

Now analyse the reference images above and write the Flux prompt for the first frame.\
"""


class FramePromptInstructionProvider(InstructionProvider):
    """
    Builds the system instruction for FramePromptGeneratorAgent by reading
    the ltx_prompt from session state.
    """

    async def __call__(self, ctx: ReadonlyContext) -> str:
        ltx_prompt = ctx.state.get(FRAME_PROMPT_LTX_PROMPT, "")
        return FRAME_PROMPT_TEMPLATE.format(ltx_prompt=ltx_prompt)

"""
Low-level API: Story and Scene access.

Read endpoints for analytics and replay:
  GET   /stories                              — list stories
  GET   /stories/{story_id}                   — get a single story
  GET   /stories/{story_id}/scenes            — list scenes for a story
  GET   /stories/{story_id}/scenes/{scene_id}/artifacts — conditioning image artifacts

Write endpoints, for registering a story produced outside the story pipeline
(a batch script, a manual edit, an import) so that it lands in the same tables
as pipeline output and is queryable the same way:
  POST  /stories                              — create a story row
  GET   /stories/{story_id}/scenes/{scene_id}/references — reference files used
  POST  /stories/{story_id}/scenes/{scene_id}/references — record reference files
  PATCH /stories/{story_id}                   — set status / final video key
  POST  /stories/{story_id}/upload-video      — upload the assembled video, set final_video_key
  POST  /stories/{story_id}/scenes            — create a scene row
  PATCH /stories/{story_id}/scenes/{scene_id} — set segment keys / duration
  POST  /stories/{story_id}/scenes/{scene_id}/upload-video — upload a scene segment
  DELETE /stories/{story_id}                  — delete a story and everything under it

The repository already had create/update methods for all of this; only the
HTTP surface was missing, so these are thin wrappers with the same validation
shape as the read endpoints (404 on unknown story/scene).
"""

from typing import Any, Dict, List, Optional
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from virtual_streamer.utils.minio_client import get_storage_client
from virtual_streamer.utils.story_repository import get_story_repository

router = APIRouter(prefix="/stories", tags=["Stories"])

PREFIX_STORIES = "stories/"

# Mirrors the reference_role ENUM in generation_reference_artifacts.
REFERENCE_ROLES = frozenset(
    {"image_ref", "audio_guide", "video_guide", "image_start", "image_end", "style_ref"}
)


class StoryCreate(BaseModel):
    story_template_id: Optional[str] = Field(
        None,
        description="Existing story template, when the story came from one. Optional: a story "
                    "generated outside the template-driven pipeline (a batch script, a one-off "
                    "clip) has no template and should not have to invent one.",
    )
    title: str
    story_plan: str = Field("", description="Human-readable plan/outline of the story")
    raw_agent_output: Dict[str, Any] = Field(
        default_factory=dict,
        description="Whatever produced the story — agent output, or a script's own record of it",
    )
    status: str = Field("PENDING", description="PENDING | GENERATING | COMPLETED | FAILED")
    story_id: Optional[str] = Field(None, description="Explicit id; generated when omitted")


class StoryUpdate(BaseModel):
    status: str = Field(..., description="PENDING | GENERATING | COMPLETED | FAILED")
    final_video_key: Optional[str] = None


class SceneCreate(BaseModel):
    scene_index: int
    prompt: str
    raw_scene_data: Dict[str, Any] = Field(default_factory=dict)
    spoken_line: Optional[str] = None
    speaker_id: Optional[str] = Field(None, description="Character id, when a known character speaks")
    location_id: Optional[str] = None
    scene_id: Optional[str] = Field(None, description="Explicit id; generated when omitted")


class ReferenceArtifact(BaseModel):
    reference_key: str = Field(..., description="Storage key of the reference file")
    reference_role: str = Field(
        ...,
        description="image_ref | audio_guide | video_guide | image_start | image_end | style_ref",
    )
    position: int = Field(0, description="Index within the role — H3 numbers references by order")
    notes: Optional[str] = None


class SceneReferences(BaseModel):
    references: List[ReferenceArtifact]
    replace: bool = Field(
        True, description="Clear the scene's existing references first (idempotent re-runs)"
    )


class SceneUpdate(BaseModel):
    prompt: Optional[str] = Field(
        None,
        description="Replacement generation prompt — set this whenever the scene is "
                    "re-generated from an edited brief, or the stored prompt describes an "
                    "older take than the stored video",
    )
    video_segment_key: Optional[str] = None
    audio_key: Optional[str] = None
    guiding_video_key: Optional[str] = None
    duration_seconds: Optional[float] = None


@router.get("", response_model=List[dict])
async def list_stories(
    story_template_id: Optional[str] = None,
    limit: int = 50,
):
    """List generated stories, optionally filtered by template."""
    repo = get_story_repository()
    return await repo.list_stories(story_template_id=story_template_id, limit=limit)


@router.get("/{story_id}", response_model=dict)
async def get_story(story_id: str):
    """Get a single story by ID, including its raw agent output for replay."""
    repo = get_story_repository()
    story = await repo.get_story(story_id)
    if story is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Story not found")
    return story


@router.get("/{story_id}/scenes", response_model=List[dict])
async def list_scenes(story_id: str):
    """List all scenes for a story, ordered by scene_index."""
    repo = get_story_repository()
    story = await repo.get_story(story_id)
    if story is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Story not found")
    return await repo.list_scenes_for_story(story_id)


@router.get("/{story_id}/scenes/{scene_id}/artifacts", response_model=List[dict])
async def get_scene_artifacts(story_id: str, scene_id: str):
    """Get conditioning image artifacts for a scene."""
    repo = get_story_repository()
    scene = await repo.get_scene(scene_id)
    if scene is None or scene["story_id"] != story_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Scene not found")
    return await repo.get_artifacts_for_scene(scene_id)


# =============================================================================
# Write side — registering stories produced outside the pipeline
# =============================================================================


async def _require_story(repo, story_id: str) -> dict:
    story = await repo.get_story(story_id)
    if story is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Story not found")
    return story


async def _require_scene(repo, story_id: str, scene_id: str) -> dict:
    scene = await repo.get_scene(scene_id)
    if scene is None or scene["story_id"] != story_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Scene not found")
    return scene


@router.post("", response_model=dict, status_code=status.HTTP_201_CREATED)
async def create_story(body: StoryCreate):
    """Create a story row.

    `story_template_id` is optional; when given it must reference an existing
    template, and the FK is enforced by the database, so an unknown template is
    reported as a 400 rather than surfacing as a driver error.
    """
    repo = get_story_repository()
    story_id = body.story_id or str(uuid4())
    if await repo.get_story(story_id) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=f"Story '{story_id}' already exists"
        )
    try:
        return await repo.create_story(
            story_id=story_id,
            story_template_id=body.story_template_id,
            title=body.title,
            story_plan=body.story_plan,
            raw_agent_output=body.raw_agent_output,
            status=body.status,
        )
    except Exception as exc:  # FK violation on an unknown template, bad enum, …
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.patch("/{story_id}", response_model=dict)
async def update_story(story_id: str, body: StoryUpdate):
    """Set a story's status and, optionally, the key of its assembled video."""
    repo = get_story_repository()
    await _require_story(repo, story_id)
    return await repo.update_story_status(
        story_id=story_id, status=body.status, final_video_key=body.final_video_key
    )


@router.post("/{story_id}/upload-video", response_model=dict)
async def upload_story_video(
    story_id: str,
    video_file: UploadFile = File(..., description="The assembled story video (MP4)"),
):
    """Upload the assembled video for a story and record it as final_video_key."""
    repo = get_story_repository()
    await _require_story(repo, story_id)

    content = await video_file.read()
    storage_key = f"{PREFIX_STORIES}{story_id}/final.mp4"
    storage = get_storage_client()
    await storage.put_object(storage_key, content, content_type="video/mp4")

    return await repo.update_story_status(
        story_id=story_id, status="COMPLETED", final_video_key=storage_key
    )


@router.post("/{story_id}/scenes", response_model=dict, status_code=status.HTTP_201_CREATED)
async def create_scene(story_id: str, body: SceneCreate):
    """Create a scene (one video segment) under a story."""
    repo = get_story_repository()
    await _require_story(repo, story_id)
    scene_id = body.scene_id or str(uuid4())
    try:
        return await repo.create_scene(
            scene_id=scene_id,
            story_id=story_id,
            scene_index=body.scene_index,
            prompt=body.prompt,
            raw_scene_data=body.raw_scene_data,
            speaker_id=body.speaker_id,
            spoken_line=body.spoken_line,
            location_id=body.location_id,
        )
    except Exception as exc:  # FK violation on speaker_id/location_id, …
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))


@router.patch("/{story_id}/scenes/{scene_id}", response_model=dict)
async def update_scene(story_id: str, scene_id: str, body: SceneUpdate):
    """Attach generated media keys, duration, or a corrected prompt to a scene."""
    repo = get_story_repository()
    await _require_scene(repo, story_id, scene_id)
    if body.prompt is not None:
        await repo.update_scene_prompt(scene_id, body.prompt)
    return await repo.update_scene_artifacts(
        scene_id=scene_id,
        video_segment_key=body.video_segment_key,
        audio_key=body.audio_key,
        duration_seconds=body.duration_seconds,
        guiding_video_key=body.guiding_video_key,
    )


@router.get("/{story_id}/scenes/{scene_id}/references", response_model=List[dict])
async def list_scene_references(story_id: str, scene_id: str):
    """The reference files that conditioned this scene, in the order they were passed."""
    repo = get_story_repository()
    await _require_scene(repo, story_id, scene_id)
    return await repo.get_reference_artifacts_for_scene(scene_id)


@router.post(
    "/{story_id}/scenes/{scene_id}/references",
    response_model=List[dict],
    status_code=status.HTTP_201_CREATED,
)
async def set_scene_references(story_id: str, scene_id: str, body: SceneReferences):
    """Record the reference files a reference-driven model conditioned on.

    This is H3's counterpart to `conditioning_image_artifacts`: `ref2va` takes
    `image_refs` / `audio_guide` / `video_guide` instead of one generated
    conditioning image, and without this the only record of what conditioned a
    take is prose inside the prompt.
    """
    repo = get_story_repository()
    await _require_scene(repo, story_id, scene_id)

    # Validate the whole payload BEFORE deleting anything: with replace=True a
    # single bad role would otherwise wipe the scene's existing references and
    # then fail, leaving it with none.
    bad = [r.reference_role for r in body.references if r.reference_role not in REFERENCE_ROLES]
    if bad:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown reference_role(s) {bad}; expected one of {sorted(REFERENCE_ROLES)}",
        )

    if body.replace:
        await repo.delete_reference_artifacts_for_scene(scene_id)
    for ref in body.references:
        try:
            await repo.create_reference_artifact(
                artifact_id=str(uuid4()),
                scene_id=scene_id,
                reference_key=ref.reference_key,
                reference_role=ref.reference_role,
                position=ref.position,
                notes=ref.notes,
            )
        except Exception as exc:  # oversized key, storage-level failure, …
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return await repo.get_reference_artifacts_for_scene(scene_id)


@router.delete("/{story_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_story(story_id: str):
    """Delete a story; its scenes, references, candidates and feedback cascade."""
    repo = get_story_repository()
    if not await repo.delete_story(story_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Story not found")


@router.post("/{story_id}/scenes/{scene_id}/upload-video", response_model=dict)
async def upload_scene_video(
    story_id: str,
    scene_id: str,
    video_file: UploadFile = File(..., description="The scene's video segment (MP4)"),
    duration_seconds: Optional[float] = None,
):
    """Upload one scene's video segment and record it as video_segment_key."""
    repo = get_story_repository()
    await _require_scene(repo, story_id, scene_id)

    content = await video_file.read()
    storage_key = f"{PREFIX_STORIES}{story_id}/scenes/{scene_id}.mp4"
    storage = get_storage_client()
    await storage.put_object(storage_key, content, content_type="video/mp4")

    return await repo.update_scene_artifacts(
        scene_id=scene_id,
        video_segment_key=storage_key,
        duration_seconds=duration_seconds,
    )

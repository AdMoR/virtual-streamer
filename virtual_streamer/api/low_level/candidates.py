"""
Low-level API: Segment candidates and judge feedback.

Every generated take of a scene (seed hunting) is a candidate. These endpoints
make the judge's decisions observable, allow a human to override the selected
take, and collect human preference labels to improve the judge.

  GET  /stories/{story_id}/scenes/{scene_id}/candidates — all takes + verdicts
  POST /stories/{story_id}/scenes/{scene_id}/candidates — record a take
  POST /candidates/{candidate_id}/upload-video           — upload that take's video
  GET  /candidates/{candidate_id}                        — one candidate
  POST /candidates/{candidate_id}/select                 — human override of selection
  POST /candidates/{candidate_id}/feedback               — human preference label
  GET  /judge-feedback/export                            — labelled data for judge training

The two POSTs that create candidates exist so that takes produced outside the
seed-hunting pipeline (a batch script, a manual re-roll) land in the same table
with the same provenance — seed, generation params, verdict — instead of being
flattened into the scene's single video_segment_key, which loses every take
that was not chosen and the reason it was not.
"""

import logging
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from virtual_streamer.utils.story_repository import get_story_repository

router = APIRouter(tags=["Candidates"])

logger = logging.getLogger(__name__)


def _with_video_url(candidate: dict) -> dict:
    """Attach a ready-to-play presigned URL so consumers never handle raw MinIO keys."""
    if candidate.get("video_key"):
        try:
            from virtual_streamer.utils.minio_client import get_storage_client
            candidate["video_url"] = get_storage_client().get_url(candidate["video_key"])
        except Exception as exc:
            logger.warning(f"presign failed for {candidate.get('video_key')}: {exc}")
            candidate["video_url"] = None
    else:
        candidate["video_url"] = None
    return candidate


PREFIX_CANDIDATES = "candidates/"


class CandidateCreate(BaseModel):
    seed: int = Field(..., description="Seed the take was generated with")
    prompt: Optional[str] = Field(
        None,
        description="The exact prompt THIS take was generated from. Record it always: a "
                    "re-rolled take often ran with an edited brief, so the scene's current "
                    "prompt no longer describes the earlier takes. Stored inside "
                    "generation_params.prompt.",
    )
    generation_params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Everything needed to reproduce the take (model, steps, resolution, references)",
    )
    video_key: Optional[str] = Field(None, description="Storage key, if already uploaded")
    image_key: Optional[str] = None
    judge_verdict: Optional[Dict[str, Any]] = Field(
        None, description="Verdict dict; its 'score'/'passed' keys are denormalised into columns"
    )
    duration_seconds: Optional[float] = None
    selected: bool = Field(False, description="Is this the take used in the final cut?")
    selection_source: str = Field("judge", description="judge | human | fallback")
    candidate_id: Optional[str] = Field(None, description="Explicit id; generated when omitted")


class SelectRequest(BaseModel):
    user: str = Field(default="anonymous", description="Who made the override")
    comment: Optional[str] = None


class FeedbackRequest(BaseModel):
    user: str = Field(default="anonymous")
    human_passed: Optional[bool] = Field(
        default=None, description="Human verdict: is this take usable?"
    )
    human_score: Optional[float] = Field(default=None, ge=0, le=10)
    artifact_tags: List[str] = Field(
        default_factory=list,
        description="Artifact categories the human saw (same vocabulary as the judge)",
    )
    comment: Optional[str] = None


@router.get("/stories/{story_id}/scenes/{scene_id}/candidates", response_model=List[dict])
async def list_candidates(story_id: str, scene_id: str):
    """List all generated takes for a scene, with judge verdicts and selection state."""
    repo = get_story_repository()
    scene = await repo.get_scene(scene_id)
    if scene is None or scene["story_id"] != story_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Scene not found")
    return [_with_video_url(c) for c in await repo.list_candidates_for_scene(scene_id)]


@router.post(
    "/stories/{story_id}/scenes/{scene_id}/candidates",
    response_model=dict,
    status_code=status.HTTP_201_CREATED,
)
async def create_candidate(story_id: str, scene_id: str, body: CandidateCreate):
    """Record one generated take of a scene.

    Selecting a take here unselects its siblings, so `selected` stays a
    single-winner flag per scene however many takes are recorded.
    """
    repo = get_story_repository()
    scene = await repo.get_scene(scene_id)
    if scene is None or scene["story_id"] != story_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Scene not found")

    candidate_id = body.candidate_id or str(uuid.uuid4())
    if await repo.get_candidate(candidate_id) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Candidate '{candidate_id}' already exists",
        )
    # The prompt rides inside generation_params — the one blob whose contract is
    # already "everything needed to reproduce this take" — so per-take prompt
    # history needs no schema change.
    generation_params = dict(body.generation_params)
    if body.prompt is not None:
        generation_params["prompt"] = body.prompt

    candidate = await repo.create_candidate(
        candidate_id=candidate_id,
        scene_id=scene_id,
        seed=body.seed,
        generation_params=generation_params,
        video_key=body.video_key,
        image_key=body.image_key,
        judge_verdict=body.judge_verdict,
        duration_seconds=body.duration_seconds,
        selected=body.selected,
        selection_source=body.selection_source,
    )
    if body.selected:
        candidate = await repo.set_selected_candidate(
            candidate_id, selection_source=body.selection_source
        )
    return _with_video_url(candidate)


class CandidateUpdate(BaseModel):
    prompt: Optional[str] = Field(
        None, description="The prompt this take was generated from (stored in generation_params)"
    )
    generation_params: Optional[Dict[str, Any]] = Field(
        None, description="Replaces the stored params; merged with `prompt` when both are given"
    )


@router.patch("/candidates/{candidate_id}", response_model=dict)
async def update_candidate(candidate_id: str, body: CandidateUpdate):
    """Backfill or correct a take's provenance.

    Exists because a take recorded without its prompt cannot be reproduced, and
    the alternative — deleting and re-creating the candidate — would throw away
    its judge verdict and selection history.
    """
    repo = get_story_repository()
    candidate = await repo.get_candidate(candidate_id)
    if candidate is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Candidate not found")

    params = dict(
        body.generation_params
        if body.generation_params is not None
        else candidate.get("generation_params") or {}
    )
    if body.prompt is not None:
        params["prompt"] = body.prompt
    return _with_video_url(
        await repo.update_candidate_generation_params(candidate_id, params)
    )


@router.post("/candidates/{candidate_id}/upload-video", response_model=dict)
async def upload_candidate_video(
    candidate_id: str,
    video_file: UploadFile = File(..., description="The take's video (MP4)"),
):
    """Upload a take's video and record it as the candidate's video_key."""
    repo = get_story_repository()
    candidate = await repo.get_candidate(candidate_id)
    if candidate is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Candidate not found")

    from virtual_streamer.utils.minio_client import get_storage_client

    content = await video_file.read()
    storage_key = f"{PREFIX_CANDIDATES}{candidate['scene_id']}/{candidate_id}.mp4"
    await get_storage_client().put_object(storage_key, content, content_type="video/mp4")

    return _with_video_url(await repo.set_candidate_video_key(candidate_id, storage_key))


@router.get("/candidates/{candidate_id}", response_model=dict)
async def get_candidate(candidate_id: str):
    repo = get_story_repository()
    cand = await repo.get_candidate(candidate_id)
    if cand is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Candidate not found")
    return _with_video_url(cand)


@router.post("/candidates/{candidate_id}/select", response_model=dict)
async def select_candidate(candidate_id: str, request: SelectRequest):
    """
    Human override: mark this take as the selected one for its scene.

    Implicitly records a positive preference label for this candidate so the
    override also feeds judge improvement. Recompose the story afterwards with
    POST /stories/{story_id}/recompose to rebuild the final video.
    """
    repo = get_story_repository()
    cand = await repo.set_selected_candidate(candidate_id, selection_source="human")
    if cand is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Candidate not found")
    await repo.create_judge_feedback(
        feedback_id=str(uuid.uuid4()),
        candidate_id=candidate_id,
        user=request.user,
        human_passed=True,
        comment=request.comment or "human override: selected this take",
    )
    return cand


@router.post("/candidates/{candidate_id}/feedback", response_model=dict)
async def submit_feedback(candidate_id: str, request: FeedbackRequest):
    """Record a human preference label on a candidate (agrees/disagrees with the judge)."""
    repo = get_story_repository()
    cand = await repo.get_candidate(candidate_id)
    if cand is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Candidate not found")
    return await repo.create_judge_feedback(
        feedback_id=str(uuid.uuid4()),
        candidate_id=candidate_id,
        user=request.user,
        human_passed=request.human_passed,
        human_score=request.human_score,
        artifact_tags=request.artifact_tags,
        comment=request.comment,
    )


@router.get("/judge-feedback/export", response_model=List[dict])
async def export_judge_feedback(limit: int = 1000):
    """
    Export human labels joined with judge verdicts and scene context.

    Use this dataset to evaluate the judge and tune its prompt/model
    (disagreements between judge_passed and human_passed are the signal).
    """
    repo = get_story_repository()
    return await repo.export_judge_feedback(limit=limit)

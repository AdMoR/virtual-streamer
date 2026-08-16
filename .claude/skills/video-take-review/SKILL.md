---
name: video-take-review
description: Operate the resilient video generation pipeline — seed hunting with LLM-judged takes, reviewing candidates, overriding the judge, regenerating scenes, and recomposing the final video. Use when asked to generate a video, fix a bad scene/take, review generation quality, or collect judge feedback.
---

# Video Review & Seed Hunting Workflow

For the full end-to-end generation recipe via the CLI (prerequisite checks,
template/script creation, regeneration cases) see the [[video-generation-cli]] skill.

## Concepts

- A **story** is a list of **scenes**; each scene becomes one LTX-2 video segment.
- With **seed hunting** enabled (default), each scene is generated up to N times
  with distinct seeds. Every take is a **candidate**, judged by a local vision
  LLM (`video_judge` agent, Qwen3-VL via `configs/agents/video_judge.yaml`) for:
  unrealistic movements, impossible bodies, object intersections, impossible
  settings, identity drift, visual glitches. Verdict: `passed`, `score` 0–10,
  `artifacts[]`.
- The best passing take is auto-selected (`selection_source=judge`). If none
  pass, the highest-scoring take is used (`fallback`). A human/agent can
  override (`human`). All takes are kept in MinIO + the `segment_candidates`
  table, so decisions are observable, replayable and re-composable.
- Human labels land in `judge_feedback` and are exportable to improve the judge.
- **The judge is not deterministic.** Re-running `run_video_judge` on the exact
  same video and scene description can return a materially different verdict
  (e.g. `score=4.0, passed=false` on one call vs `score=9.0, passed=true,
  artifacts=[]` on a re-run of the identical file) — small temperature plus
  coarse ~8-frame sampling means a low score isn't reliably reproducible after
  the fact. Capture the verdict at judge time; don't assume you can explain a
  low score later by re-judging the saved video.

## Traceability: register the prompt with every take, not just the scene

A stored video you cannot regenerate is an orphan. Three things have to be
written for a take to stay traceable, and each lives at a different level:

| What | Where | Route |
|---|---|---|
| The scene's current brief | `scenes.prompt` | `POST /stories/{id}/scenes`, updated by `PATCH /stories/{id}/scenes/{scene_id}` (`prompt` field) |
| **The brief THIS take ran with** | `segment_candidates.generation_params.prompt` | `POST /stories/{id}/scenes/{scene_id}/candidates` (`prompt` field) |
| Model settings, seed, references | `segment_candidates.seed` / `generation_params` | same call |
| Reference files and their roles | `generation_reference_artifacts` | `POST /stories/{id}/scenes/{scene_id}/references` |
| Provenance missing from an older take | — | `PATCH /candidates/{candidate_id}` backfills `prompt` / `generation_params` |

Backfill rather than delete-and-recreate: re-creating a candidate throws away
its judge verdict and selection history, which is usually the part worth
keeping.

**Recording the prompt only on the scene is not enough**, and the gap opens
exactly when it matters most. Scenes are re-generated *because the brief was
edited* — a garbled line gets rewritten, a shot gets restaged — so after the
re-roll the scene's prompt describes only the surviving take, and every
earlier candidate is left pointing at a brief it never ran with. That silently
inverts the most valuable record you have: the failures. A rejected take whose
prompt is wrong cannot tell you whether the fix was the seed or the wording.

Concretely, in one run a spoken line garbled its final word on two separate
seeds; the fix was rewriting the line, not re-rolling again. That conclusion is
only legible later if each rejected candidate carries the *old* line's prompt
and the new one carries the rewritten prompt.

So, whenever you register or re-roll a take:

- send `prompt` on **every** `POST .../candidates` call, including rejects —
  for a reject generated from a superseded brief, rebuild that brief rather
  than sending the current one;
- `PATCH` the scene's `prompt` whenever you regenerate it from an edited
  brief, or the scene will describe an older take than the video it stores;
- keep the seed you actually used (read it back from the job record — a
  re-roll with a seed offset will not match a recomputed seed);
- store the verdict at judge time in `judge_verdict` (see the
  non-determinism note above).

## Driving `hunt_segment` directly (bypassing the API/pipeline)

When calling `virtual_streamer.video_generation.seed_hunting.hunt_segment`
from a standalone script (e.g. to seed-hunt without conditioning
images/audio — see [[video-h3-prompting]]'s T2VA-on-fl2va gotcha), its
per-candidate verdict is emitted via Python's standard `logging` module
(`logger.info(...)` in `seed_hunting.py`), not `print()`. A bare script with
no `logging.basicConfig()` call has no handler attached, so those lines are
silently dropped — you'll see the final selected score but lose every
candidate's `artifacts`/`reasoning`/`judge_error`, which is exactly the
detail you need to explain a low score later (and, per the note above,
can't reliably recover by re-judging afterward). Always call
`logging.basicConfig(level=logging.INFO)` before running seed hunting from
a standalone driver, and prefer piping stdout+stderr to a log file you keep
rather than discarding it.

**Set `OPENAI_API_KEY` to any non-empty dummy before running the judge from a
bare script.** `configs/agents/video_judge.yaml` declares `provider: openai`
with `api_base` pointing at the local llama.cpp server, which ignores the key
— but litellm refuses to call an openai-provider model without one and raises
`AuthenticationError`. Because the judge **fails open** on any error (every
take recorded `passed=True, score=5.0`, with the exception text in
`judge_error`), the run does not crash: seed hunting silently degrades into
"keep the first take", early-accept never triggers, and the seed hunt buys
nothing while still paying full GPU cost for every candidate. `compose.yaml`
sets the variable for the API container, so this only bites standalone
drivers. It is also invisible to `vsctl_precheck.py`, which only checks that
the judge endpoint answers HTTP. Two defences: `os.environ.setdefault(
"OPENAI_API_KEY", "local")` at the top of the driver, and treat a run whose
candidates all scored exactly 5.0 as a judge outage rather than a tie.

## Three equivalent control surfaces

1. **HTML app**: `apps/seed_review.html` (linked from `apps/index.html`) —
   full review UX: per-scene candidate grid, verdicts, override, feedback,
   regenerate, recompose.
2. **MCP tools** (`python -m virtual_streamer.mcp_server.server`):
   `list_stories`, `get_story_scenes`, `list_scene_candidates`,
   `select_candidate`, `submit_judge_feedback`, `regenerate_scene`,
   `recompose_story`, `export_judge_feedback`, `get_job_status`.
3. **Discoverable CLI**: `python scripts/vsctl.py ops [filter]` lists a
   *curated* set of ~25 generic generation operations under short stable names
   (`generate-video`, `generate-script`, `generate-voice`, `generate-scene-image`,
   `generate-location`, `generate-story-template`, entity CRUD, review loop ops,
   `job-status`, `presign`). `describe <op>` pulls the live param/body schema
   from OpenAPI; `call <op> -p k=v --json '{}'` invokes. `ops --all` shows the
   raw API surface if something is missing. Set `VS_API_URL` or `--api`
   (default `http://localhost:8000`). Character-specific agents (jesus…),
   streaming/playlist/twitch and admin endpoints are deliberately excluded.

## Standard workflows

### Generate a video with seed hunting
POST `/api/v1/video-generation/generate` (or MCP `create_video_ltx`) with:
`enable_seed_hunt` (default true), `seed_hunt_max_candidates` (default 3),
`seed_hunt_accept_score` (default 7.5), `seed_hunt_seeds` (explicit seeds for
replay). Poll `/api/v1/jobs/{job_id}`.

### Fix a bad scene the judge got wrong
1. `list_stories` → pick story → `get_story_scenes`.
2. `list_scene_candidates(story_id, scene_id)` — inspect verdicts/scores.
3. If a better take already exists: `select_candidate(candidate_id)` —
   this also records a positive preference label.
4. If no take is good: `regenerate_scene(story_id, scene_id)` (new seed hunt,
   background job — poll `get_job_status`).
5. `recompose_story(story_id)` — rebuilds the final video from the currently
   selected take of every scene and updates `stories.final_video_key`.

### Collect / use judge feedback
- Label any candidate with `submit_judge_feedback(candidate_id, human_passed,
  human_score, artifact_tags, comment)`. Artifact tag vocabulary matches the
  judge: `unrealistic_movement`, `impossible_body`, `object_intersection`,
  `impossible_setting`, `identity_drift`, `visual_glitch`, `other`.
- `export_judge_feedback` / GET `/api/v1/judge-feedback/export` returns human
  labels joined with judge verdicts — disagreements (`human_passed !=
  judge_passed`) are the signal for tuning the judge prompt
  (`virtual_streamer/agents/video_judge/prompt.py`) or model
  (`configs/agents/video_judge.yaml`).

### Review a take that has spoken dialogue

Frames alone cannot review a talking clip — the visuals can be perfect while
the audio speaks the wrong words entirely (see [[video-h3-prompting]] on
Ref2VA replaying its voice reference). Gate on both:

1. **Transcript** — ASR the take and compare against the scripted line,
   scoring on content keys (name, number, amount) rather than word overlap,
   and separately flagging words from the *reference clip*. `faster_whisper`
   with the cached `small` model is already available in the venv;
   `check_top5_audio.py` at the repo root is a worked example. Expect proper
   nouns to transcribe phonetically ("Kilian Bapé") — a name-only mismatch
   is inconclusive, not a defect.
2. **Frames** — for a clip with on-screen text, sample a frame near the
   *end* of any camera move, not the middle: text that is occluded by the
   subject mid-shot is often fully legible once the move completes.

Keep rejected takes on disk (`rank5_rejected/`, `rank5_rejected2/`, …)
rather than deleting them. Re-rolls are not monotonic — a later seed can be
worse, and being able to fall back to an earlier take saves a full
regeneration.

## Gotchas

- The judge never blocks generation: on any judge failure it returns a
  permissive default (`passed=true, score=5.0, judge_error` set). Filter on
  `judge_error` when analyzing verdicts.
- Recompose uses MinIO candidate videos; scenes generated before seed hunting
  fall back to `scenes.video_segment_key`, or run
  `POST /stories/{id}/backfill-candidates` to turn existing segments into
  judged candidates. Recompose re-burns subtitles on request
  (`enable_subtitles: true` — transcribed from each segment's audio track).
- Candidate MinIO keys: `candidates/{story_id}/{scene_id}/seed_{seed}.mp4`;
  candidate API responses also include a presigned `video_url`.
- Jobs: long-poll `GET /api/v1/jobs/{id}/wait?timeout=600` instead of polling.
  GPU jobs are serialized through a single priority queue (interactive ahead
  of batch); `gpu_queue_depth` is on the video-generation health endpoint.
- LTX server: `LTX_SERVER_URL` (default `http://gx10-cbc5:8082`); SD server:
  `SD_SERVER_URL` (default `http://gx10-cbc5:1234`); local judge LLM:
  llama.cpp OpenAI endpoint at `http://100.114.182.89:8081`.

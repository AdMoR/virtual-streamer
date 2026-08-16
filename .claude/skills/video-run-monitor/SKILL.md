---
name: video-run-monitor
description: Supervise a running or finished video generation job — queue position while it runs, then a scene-by-scene audit of what actually rendered, visual review of the weak scenes, and the cheapest remediation. Use when asked whether a generation worked, to watch/monitor a job, to check a story after a run, or to find and fix the bad scenes in a finished video.
---

# Monitoring a generation run

The pipeline **fails soft and reports success**. A job returns `completed`, the
story reads `COMPLETED`, `final_video_key` is set — and the video can still be
missing scenes or built from takes the judge scored 2/10. Never report a run as
successful on job status alone. Audit it.

## 0. The one command that matters

```
vs_story_status story_id=<uuid> [accept_score=7.5] [show=flagged|all]
```

Fetches the story, every scene and every candidate; flags scenes that are
missing or that shipped a take below `accept_score`; renders contact sheets for
exactly those scenes so you can see the defect rather than infer it.

Without the pi extension, the same audit by hand:

```bash
vsctl call get-story        -p story_id=UUID     # status, final_video_key
vsctl call get-story-scenes -p story_id=UUID     # video_segment_key per scene
vsctl call list-candidates  -p story_id=UUID -p scene_id=SCENE   # per scene
```

Read three fields: `video_segment_key` (null ⇒ the scene never made the cut),
the number of candidates, and the `judge_score` of the candidate with
`selected: true`. The selected score is the one that matters — best-of is
irrelevant if a worse take was chosen.

## 1. While the job runs

`generate-video*`, `regenerate-scene`, `recompose-story` and
`backfill-candidates` are async and return a `job_id`.

```bash
vsctl call generate-video-from-script --json @request.json --wait --timeout 3600
vsctl call job-status -p job_id=JOB           # if you did not pass --wait
```

`--wait` uses the server long-poll (`GET /jobs/{id}/wait`) and exits non-zero on
failure — do not hand-roll a poll loop.

GPU work is serialized through one priority queue, so a job can sit before it
starts. `GET /api/v1/video-generation/health` reports `gpu_queue_depth` and
`active_jobs`; surface that rather than letting the user think it hung.

**Do not monitor `/health` to judge correctness.** The WanGP container restarts
itself, so a crash mid-run leaves a healthy-looking server afterwards. Health
tells you whether you can submit work now, nothing about the run that just
finished. Only the per-scene audit in §0 does that.

## 2. Reading the audit

| Symptom | What happened | Cheapest fix |
|---|---|---|
| `DROPPED` — no `video_segment_key` | Scene failed mid-run (usually the shared GPU box ran out of memory). It is silently absent from the final cut. | `regenerate-scene`, then `recompose-story` |
| `takes=0` | Story predates seed hunting | `backfill-candidates` once, then re-audit |
| `selected` score below accept | Seed hunting exhausted its candidates and shipped the least-bad one | See §3 — look before regenerating |
| `takes` ≥ 2 with all scores low | The scene prompt is the problem, not the seed | Edit the scene's `ltx_prompt`, not the seed |

`segment_count` on the job result should equal the number of scenes submitted.
A 6-scene job returning a 1-scene video is a *successful* job.

## 3. Look at the weak scenes before regenerating

A low judge score is a hypothesis, not a verdict — the judge samples only ~8
frames per take and is coarse on fast motion like lip-sync. Regenerating costs
GPU minutes; looking costs seconds.

```
vs_review_scene story_id=UUID scene_id=SCENE     # every take, side by side
vs_show_take candidate_id=UUID                   # one take, 4x2 contact sheet
```

Contact sheets make structural defects obvious at a glance — a hard cut to a
different set, a character swap mid-shot, a frozen frame — which a score alone
never tells you. Sampled across the clip's real duration, so a discontinuity
between the top and bottom rows of the grid *is* the defect.

Requires a terminal with a graphics protocol (Kitty, Ghostty, WezTerm, iTerm2).
Elsewhere the tools return a clickable presigned URL instead; without the
extension, `vsctl call presign -p key=KEY` or the ready `video_url` already on
every candidate.

Then decide:

- **Another take is better than the selected one** → §4, no GPU needed.
- **Every take is bad the same way** → the prompt is wrong. Fix `ltx_prompt` and
  rerun the scene; more seeds will not help.
- **Takes differ wildly** → seed variance. `regenerate-scene` is worth it.

## 4. Remediation, cheapest first

```bash
# a) a better take already exists — no generation at all
vsctl call select-candidate -p candidate_id=CAND --json '{"user":"human","comment":"why"}'
vsctl call recompose-story   -p story_id=STORY --json '{}'

# b) no good take exists — fresh seed hunt for that scene only
vsctl call regenerate-scene -p story_id=STORY -p scene_id=SCENE \
  --json '{"max_candidates": 3, "accept_score": 7.5}'
vsctl call job-status -p job_id=JOB
vsctl call recompose-story -p story_id=STORY --json '{}'

# c) the script is wrong — see [[video-generation-cli]] Case C
```

Recompose after **any** selection change; the final video is not rebuilt for you.
Pass `--json '{"enable_subtitles": true}'` to re-burn subtitles.

## 5. Close the loop on the judge

Whenever you overrode the judge or disagreed with it, say so — this is the only
source of training signal for improving it:

```bash
vsctl call submit-feedback -p candidate_id=CAND \
  --json '{"user":"human","human_passed":true,"human_score":8,"comment":"judge over-penalised motion blur"}'
```

`select-candidate` already records an implicit positive label. Add explicit
feedback for the take the judge wrongly *passed* — that half of the signal is
otherwise never captured. `export-feedback` is the resulting dataset; the rubric
lives in `virtual_streamer/agents/video_judge/prompt.py`.

## 6. Reporting to the user

State the audit, not the job status. Good:

> 8 scenes rendered, none dropped. Scenes 0 and 4 shipped takes scoring 3.0 and
> 2.0 — sheets above show a hard set change mid-shot in both. Two takes were
> tried for each, so this is a prompt problem, not seed variance. Recommend
> editing their `ltx_prompt` rather than another seed hunt.

Bad: *"The job completed successfully and the video is ready."*

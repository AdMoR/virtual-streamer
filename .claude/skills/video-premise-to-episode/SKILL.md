---
name: video-premise-to-episode
description: Turn a vague one-line episode premise/logline into a finished multi-scene video — story template and character setup, script generation, per-scene H3 prompt enrichment, submission, and review. Use when given a rough idea/title/logline (not a ready shot list) and asked for a finished multi-scene episode/video, as opposed to a single clip.
---

# From a vague premise to a finished episode

This skill is pure orchestration: it does not introduce any new API calls or
prompt rules of its own. It sequences three existing skills over the
existing story pipeline, and calls out the one gap none of them cover on
their own — H3 prompt enrichment doesn't happen automatically, so this skill
has to insert it.

- [[video-generation-cli]] — template/character setup, script generation, video
  submission, regeneration cases. Use its Case A/B/C decision tree as-is.
- [[video-reference-assets]] — check/fetch character identity images and
  voice samples, needed both to verify characters are ready and to write
  accurate reference descriptions.
- [[video-h3-prompting]] — per-scene prompt composition rules (the
  production-brief format H3 expects) and the `H3GenerationParams` field
  reference.
- [[video-take-review]] — post-generation QA: verdicts, override, regenerate,
  recompose.

## Why enrichment has to be a manual step here

The pipeline does **not** enrich prompts for you. `generate-script`
produces one short `ltx_prompt` per scene (a plain LTX-style action line),
and `story_to_video.py` passes that string straight through as H3's
`prompt` field with no rewriting in between
(`virtual_streamer/video_generation/story_to_video.py:494,511`). A raw
`ltx_prompt` under-specifies H3 exactly the way [[video-h3-prompting]]
warns about — no shots/timestamps, no camera motion, no `<d>` dialogue
tags — so scenes generated straight from `generate-script` output will be
noticeably worse than scenes whose `ltx_prompt` was rewritten as a proper
brief first. **This skill's actual value-add is doing that rewrite, scene by
scene, before submission.**

Two pipeline constraints shape how that rewrite has to look, because they
cap what "references" even means at this layer:

- **Only one image and one audio reference are wired per scene.** The
  pipeline resolves a single `conditioning_image_path` (identity image /
  location image via `generate_scene_image_from_input`) and a single
  `speaker_audio_path` (the scene's speaker's `voice_samples[0]`) and
  passes exactly those into H3 — never more
  (`story_to_video.py:858-931`). So a full-reference brief for a pipeline
  scene has at most `Picture 1` + `Audio 1`; don't invent additional
  `<Picture N>`/`<Audio N>` labels the pipeline has no matching file for.
- **`model_type` gates whether dialogue audio is even used.** `fl2va`
  checkpoints reject `audio_guide` outright (`story_to_video.py:505-519`),
  so a talking scene generated on the default `model_type`
  (`minimax_h3_fl2va_pruned` — see `VideoGenerationRequest` in
  `api/high_level/models.py`) silently drops the voice-timbre reference.
  **Any scene with `spoken_line` set needs an explicit `ref2va` model_type**
  (e.g. `minimax_h3_ref2va_pruned`) or the character's voice sample never
  reaches the model.

## Workflow

### 1. Resolve template + characters (Case A of [[video-generation-cli]])

From a bare premise like *"the office episode, Dwight wants to get rid of
Jim by cutting a hole to the warehouse under his chair because it makes him
less efficient"*, decide first whether a story template with the right tone
and character roster (Dwight, Jim, ...) already exists
(`vsctl call list-story-templates`) or needs creating
(`generate-story-template`). If characters don't exist yet, they must be
created with identity images and voice samples before anything else works —
check with `vsctl call get-character -p character_id=ID` per
[[video-reference-assets]]; a character with no `identity_images` /
`voice_samples` can't be conditioned on at all, script generation will
happily reference them anyway and generation will just fail or fall back to
weak/no conditioning at that scene.

### 2. Generate the script (Case B step 1)

```bash
vsctl call generate-script --timeout 600 --json '{
  "title": "The Office: Dwight cuts a hole under Jim'\''s chair to the warehouse, calling it an efficiency drain",
  "story_template_id": "TPL"}' > script.json
```

Put the whole premise in `title` (there's no separate `story_concept`
field — see [[video-generation-cli]]). This gives you `script.json` with
`detailed_scenes.scenes[]`, each scene carrying `speaker_id`, `spoken_line`,
`ltx_prompt`, `location`, `character_on_screen`,
`scene_visual_description` — this is the shot list this skill's earlier
scope assumed already existed.

### 3. Enrich each scene's prompt (the gap this skill fills)

For every scene in `script.json`:

1. Pick the model_type: `ref2va` (e.g. `minimax_h3_ref2va_pruned`) if
   `spoken_line` is non-empty, `fl2va` otherwise — per the constraint above.
2. Identify the scene's one image reference (the character's identity image
   or the location image, whichever `character_on_screen`/`location`
   implies is the conditioning source) and, for `ref2va` scenes, the
   speaking character's voice sample. Fetch via
   [[video-reference-assets]] if you need to look at the image or
   confirm the transcript; reuse its `transcript` field instead of
   transcribing the audio yourself.
3. Write the production brief following [[video-h3-prompting]]'s rules,
   using `ltx_prompt` + `scene_visual_description` + `spoken_line` as the
   raw creative request, and the one image/one audio as `Picture 1`/
   `Audio 1` (never more — see constraint above). `spoken_line` becomes the
   `<d>[Language]...</d>` content for that character's `(Sx)`.
4. Overwrite `scenes[i]["ltx_prompt"]` in `script.json` with the brief text,
   and add/overwrite `scenes[i]["model_type"]` with the chosen model_type
   if the request schema accepts a per-scene override — otherwise set it
   globally in `request.json` (check `vsctl describe generate-video-from-script`
   for the current field name/level before assuming).

Keep scenes with no meaningful visual/dialogue detail (a one-line
transition, a cutaway) un-enriched or lightly enriched — the shared timeline
rules in [[video-h3-prompting]] still apply per scene, but there's no need
to pad a two-second beat into a fabricated multi-shot brief.

### 4. Submit generation

```bash
python3 - <<'PY'
import json
d = json.load(open("script.json"))
json.dump({"story_title": d["title"], "story_template_id": "TPL",
           "scenes": d["detailed_scenes"]["scenes"],
           "locations": d["recurrent_locations"]["locations"]},
          open("request.json", "w"), ensure_ascii=False)
PY
vsctl call generate-video-from-script --json @request.json --wait --timeout 3600
```

Run `vsctl_precheck.py` first per [[video-generation-cli]]'s prerequisites
section — H3 needs the same WanGP server as LTX (`LTX_SERVER_URL` /
`/health`), it's the same shared GPU host.

### 5. Verify and review

Check `result.segment_count` equals the number of scenes submitted (soft
failures drop scenes silently — [[video-generation-cli]]). Then use
[[video-take-review]] to inspect candidates per scene, override any bad judge
call, and `regenerate-scene` for scenes with no acceptable take — if a
regenerated scene's text changed, redo step 3's enrichment for that scene
specifically before resubmitting, since `regenerate-scene` reuses whatever
`ltx_prompt` is currently stored (`raw_scene_data`).

### 6. Recompose and hand off

`vsctl call recompose-story -p story_id=STORY --json '{}'` once every scene
has an accepted take, then presign `metadata.minio_video_key` for a
watchable link.

## What this skill does not do

It does not invent the story beats, jokes, or scene count from the premise
— that's `generate-script`'s three-agent LLM pipeline, already in
[[video-generation-cli]]. It does not create characters/locations that don't
exist yet beyond pointing at where that happens (Case A). It assumes H3 is
the desired backend; for an LTX-backed episode, skip step 3 entirely and
follow [[video-generation-cli]] Case B unmodified — LTX's `ltx_prompt` field is
consumed as intentionally terse action description, not a production brief.

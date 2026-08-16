---
name: video-h3-prompting
description: Compose prompts and API calls for MiniMax H3 (via the WanGP REST server), the video+synchronized-audio generation model used for fl2va (first/last-frame) and ref2va (reference-driven) shots. Use when asked to write/enrich an H3 prompt, decide which references to pass, or wire up a call to WanGPH3Client / POST /jobs/raw.
---

# H3 video+audio generation

MiniMax H3 generates video with an embedded, synchronized stereo soundtrack
in one pass — there's no separate audio/remux step. This skill covers two
things: **how to write the `prompt` text H3 expects**, and **how the REST
call around it is structured**. The client implementation lives at
`virtual_streamer/video_generation/h3_client.py` (`WanGPH3Client`,
`H3GenerationParams`) — read that module's docstring for the full field
reference; this skill is about getting the content right, not the plumbing.

## The prompt: use the enrichment system prompt

Do not hand-write a terse H3 `prompt` string yourself. H3 expects a
structured "production brief" (shots with timestamps, explicit camera
motion, `<d>[Language]...</d>` dialogue tags, etc.) — a plain one-line
description under-specifies it and gives worse results.

**[prompt-enrichment-system-prompt.md](prompt-enrichment-system-prompt.md)**
is the verbatim system prompt (sourced from
https://gist.github.com/Naxdy/43b7422a1e4a79fb8b0489c6c39eaace) for an LLM
step that turns a raw creative request + any reference media into that
production brief. Use it as the system prompt of an LLM call — via a
frame-prompt-generator style agent — whenever you need to build or enrich an
H3 `prompt` field; don't retype its rules inline, load the file itself.

High-level shape of what it produces:

- **No media attached** → a *T2VA brief*: three fields
  (`integrated_multimodal_description`, `overall_soundscape`,
  `non_diegetic_music`).
- **Any image/video/audio reference attached** → a *full-reference brief*:
  six fields (`subject_definitions`, `summary`, `retention_analysis`,
  `detailed_description`, `overall_soundscape`, `non_diegetic_music`),
  labeling each reference as `<Picture N>` / `<Video N>` / `<Audio N>` /
  `<Subject N>` by input order.

Whichever brief comes out of that step is what you put verbatim into
`H3GenerationParams.prompt` — H3 parses the field structure itself, it is
not prose to be summarized down further.

## Well-known characters: name them, don't reconstruct them from description

If a character is a recognizable, well-known figure (a franchise/show
character like "Michael Scott", a public figure, a famous fictional
character), **open their description with the canonical full name** and use
that exact name as the primary identity anchor — don't paraphrase them into
generic physical traits ("a stocky balding man in his 40s") with the name
demoted to a trailing parenthetical. H3 (like most large video/image models)
carries a strong learned prior for well-known names; invoking the name
directly reuses that prior, while a generic physical description forces the
model to reconstruct an anonymous person from scratch on every single
generation call — with no cross-scene memory, that reconstruction re-rolls
independently each time, even when the wording is nearly identical, and is
the single biggest cause of character-consistency drift across a multi-scene
T2VA (no-media) episode.

Concretely: write `"Michael Scott, the regional manager from The Office
(US),"` — not `"A stocky man in his 40s (Michael), balding with a
comb-over, wearing a rumpled short-sleeve dress shirt..."`. Lead with the
name and keep the identity-anchor phrase **byte-identical across every
scene** that character appears in — don't redescribe them with slightly
different wording each time, since even small phrasing drift invites the
model to reinterpret the face. This applies whether the brief is T2VA (no
media) or full-reference; it does not replace an actual
`<Picture N>`/`image_start` anchor when one is available (real reference
media is still the stronger signal — see "Feeding references into the
brief" below) but it is the best available anchor when no reference media
exists at all, which is exactly the case a pure T2VA/Turbo (no-image,
no-audio) generation forces you into.

**Do not invent physical traits on top of the name.** The whole point of
naming a well-known character is to borrow the model's own accurate prior
for their appearance — adding guessed physical detail (hair, build,
baldness, age markers) on top of the name is redundant at best and actively
wrong at worst (e.g. asserting Michael Scott is "balding" — he is not),
and a wrong trait fights the name instead of reinforcing it. Only add
detail you actually know to be accurate (a costume the scene calls for, a
prop, a specific wardrobe change) — never pad the identity anchor with
unverified guesses just to make the brief feel more "detailed."

## Default a named character's dialogue to their original language

When a well-known character is named per the rule above, default their
`<d>[Language]...</d>` dialogue to that character's **original show/franchise
language** (Michael Scott and Jim Halpert speak English — *The Office (US)*,
not the UK original) unless the user has explicitly asked for a specific
language for the dialogue itself. This holds even when the surrounding
creative brief, target audience, or a reference document (a localization
style guide, a satire-site's house rules, etc.) is in a different
language — a French-market framing (e.g. applying `gorafi_rules.txt`'s
satire techniques) is a reason to make the on-screen text/headline French,
not a reason to make an American character default to French dialogue.
Only switch a named character's spoken language when the user states that
requirement directly ("make them speak French," "this is a dubbed/French
version"); don't infer it from the language of unrelated source material
or from the target audience's language.

The brief's structure also tells you which `mode` and reference fields to
set (see below): if the brief has frame-anchor language ("the shot begins
from `<Picture 1>`") that's `fl2va` with `image_start`/`image_end`; if it
has `<Subject N>`/`<Video N>`/`<Audio N>` reference labels with no frame
anchors, that's `ref2va` with `image_refs`/`video_guide`/`audio_guide`.

## Feeding references into the brief you write

This is an agent skill, not a multimodal-API wrapper: there is no separate
vision LLM call to construct. You (the agent) collect the reference files
(via [[video-reference-assets]] or local paths already on disk), look
at the images yourself with the Read tool, and *write the production brief
prose directly*, following `prompt-enrichment-system-prompt.md`'s rules as
your own instructions for that pass.

The system prompt is explicit that **ordering and role annotation are
semantic, not decorative** — `<Picture 1>` is whichever image you list
first, independently numbered per category (first image = `Picture 1`,
first video = `Video 1`, first audio = `Audio 1`, even if two come from the
same source file). Get the order wrong and the brief mislabels a reference,
which then mislabels the H3 job itself. So before writing the brief:

1. **Fix the reference list and its order first**, one entry per file, and
   don't reorder it afterward. A filename or storage key on its own doesn't
   tell you the role — that comes from what you're using the file *for* in
   this shot (see the mapping table below). Note both down together, e.g.:

   ```text
   1. identity_images/Fred/photo1.jpg   — first-frame anchor  -> Picture 1
   2. locations/streaming_desk/base.jpg — general reference   -> Picture 2
   3. audios/Fred/sample1.wav           — voice-timbre ref    -> Audio 1
   ```

2. **Prefer the metadata the API already gives you over re-inspecting the
   file.** Per [[video-reference-assets]], voice samples carry a
   `transcript` (what's actually said — use it verbatim in `<d>` tags rather
   than transcribing the audio yourself) and visual-detail sheets carry a
   `label`; character/location names and any prior scene description also
   tell you a lot for free. Only fetch and Read an image yourself (Read
   tool) when you need visual specifics the metadata doesn't cover —
   wardrobe, hair, framing for `subject_definitions` — or when no
   annotation exists for that asset at all.

3. **Write the brief using exactly those labels, in that fixed order** —
   `<Picture 1>`, `<Picture 2>`, `<Audio 1>`, etc. — matching what the
   system prompt's templates require (`subject_definitions` first for any
   full-reference brief, frame-anchor phrasing like "the shot begins from
   `<Picture 1>`" for fl2va-style anchors, and so on).

4. **Keep that same numbered file list for the API call.** The file at
   position `Picture 1` above is exactly the path you later pass to
   `image_start` (or the first entry of `image_refs`); `Audio 1` is exactly
   the path passed to `audio_guide`. Don't re-derive or re-order the file
   list when you build `H3GenerationParams` — reuse the list you already
   fixed in step 1, so the label in the prompt text and the file in the API
   payload are provably the same reference.

Mapping this repo's asset types onto the role vocabulary
(`first-frame anchor` / `last-frame anchor` / `keyframe` / `general
reference`):

| Source (see [[video-reference-assets]]) | Typical role |
|---|---|
| Character `identity_images[0]` used as the scene's starting frame | `first-frame anchor` (→ `Picture N`, feeds `image_start`) |
| A previously generated frame/keyframe used to land a shot | `last-frame anchor` or `keyframe` (→ `Picture N`, feeds `image_end`) |
| Other `identity_images` (character look, no frame role) | `general reference` (→ cited inside a `<Subject N>`, feeds `image_refs`) |
| Location `image_path`, prop/logo `visual-details` sheets | `general reference` (→ `Picture N` or `<Subject N>` depending on whether it anchors a shot) |
| `voice_samples[0].sample_storage_path` for a speaking character | `general reference` (voice-timbre) (→ `Audio N`, feeds `audio_guide`, bound to that character's `(Sx)` in the brief) |
| A prior generated clip being extended/edited | `general reference` (structural/continuation) (→ `Video N`, feeds `video_guide`) |

Never list a reference the shot doesn't actually need "for completeness" —
the system prompt explicitly forbids asserting media that wasn't given a
role, and every unused entry is a chance to invent a spurious
`<Subject N>`/`<Picture N>` that then shows up uncontrolled in
`detailed_description`.

## Audio binding 

Adding audio references adds extra changes in the prompt

 1. subject_definitions — reworded to the canonical "supplies the reference for … without copying" form:
  - was: <Audio 1> is the voice-timbre reference for the off-screen commentator (S1), a mature male 
  voice; only its timbre is referenced, not any words spoken in the source clip.
  - now: <Audio 1> supplies the reference for the off-screen commentator's (S1) mature male voice, its 
  timbre, measured broadcast pace, and confident delivery, without copying its original words or 
  background noise.

  2. summary task tag — [reference generation] → [reference generation + audio reference], and the
  trailing clause restated as an action (<Audio 1> is used as the reference for the commentator's 
  speaking voice) rather than a description.

  3. retention_analysis — added the shot anchor:
  - was: <Audio 1>: reference - …
  - now: <Audio 1> (heard in [Shot 1]): reference - vocal timbre, mature male register, and measured 
  broadcast delivery guide the new dialogue; source wording and ambience are not copied.

  4. detailed_description — the decisive one, citing <Audio 1> at the dialogue:
  - was: The commentator (S1) says in an off-screen voiceover, <d>[French] Numéro quatre : …</d>
  - now: The commentator (S1) speaks in an off-screen voiceover, in the mature male broadcast voice 
  referenced from <Audio 1>, saying <d>[French] Numéro quatre : …</d>


## On-screen text: short strings on a described surface

H3 renders text well when asked for little of it, and degrades in specific,
repeatable ways when asked for more.

- **Keep each string short.** `"#4"` + `"135 M€"` rendered crisply and
  correctly every time, € glyph included. The same fee as
  `"135 MILLIONS D'EUROS"` ran off the frame edge.
- **One text surface per shot**, described physically (a pitch-side LED
  perimeter board, a jumbotron above the stand) rather than as a floating
  graphic. H3 often renders it as a full-frame broadcast graphic anyway,
  which reads better than the literal board — don't fight it.
- **Repeated words stutter.** A title card reading "TOP 5 DES TRANSFERTS"
  came back as "TOP 5 DE DE DE TRANSFERTS" and "TOP 5 DES / DES TRANSFERTS"
  across three fl2va seeds, with layout and spelling instructions tightened
  each time. The same string rendered perfectly in **ref2va** on a jumbotron,
  first try — if a title garbles in fl2va, try ref2va before re-rolling.
- **The deterministic fallback is post-compositing**: generate the shot with
  no text at all ("No text, caption, letter or number appears anywhere on
  screen") and burn the title with `ffmpeg drawtext`. Size it against the
  frame width — 10 characters of DejaVu Sans Condensed Bold at 86px overflow
  a 480px-wide frame; 64px fits.
- **Subjects occlude text.** State that the subject stands clear of the
  lettering so no character is covered. A dolly-out helps structurally: the
  text lands fully legible at the wide end of the move.

## Resolution: the 32-grid, and what higher resolution buys

`resolution` dimensions must both be multiples of 32, which rules out the
nominal vertical format — **720x1280 is invalid** (720 is not a multiple of
32). Closest valid 9:16 points: `704x1248` (0.5641), `736x1312` (0.561),
`608x1088` (0.5588). `snap_resolution()` will round for you, but pick
deliberately: it snaps 720 down to 704 and leaves you off-ratio if you also
passed 1280.

Measured at 30 steps on `minimax_h3_ref2va_pruned`:

| resolution | ~time per 6s take | notes |
|---|---|---|
| 480x832 | ~15 min | model's comfortable size |
| 704x1248 | ~40 min | 2.2x pixels; no artifacts seen; noticeably better faces |

The quality gain is mostly **identity fidelity**: at 480x832 a well-known
face drifted into a generic look-alike after a cut; at 704x1248 the same
prompt and reference kept the likeness. Text rendering was already good at
480x832 and didn't visibly improve. Budget the time before committing a
batch — and review the first take rather than discovering a problem five
takes in.

## Frame count is the sharper cost lever, and it is non-linear

Resolution is the knob everyone reaches for; `video_length` matters more, and
badly. Measured on `minimax_h3_ref2va_pruned` at 480x832 / 20 steps, same
brief, same server, back to back:

| video_length | duration | wall clock |
|---|---|---|
| 124 frames | 5.17s | ~14 min (progress climbed ~7%/min) |
| 175 frames | 7.29s | ~85 min projected (progress climbed ~1.2%/min) |

That is roughly **6x the cost for 1.4x the frames** — the shape of a memory
cliff (offload/swap above some working-set size), not of linear scaling.

So when a script needs N seconds of video, **buy them with more beats, not
longer ones**: ten 30-second stories cost ~14 h as 6 beats of 124 frames and
would cost days as 4 beats of 175. Keep takes at or below 124 frames unless a
single unbroken shot is genuinely required, and if a longer take is needed,
time one before queueing a batch of them. (Note the older 175-frame takes in
`generate_top5_fr_v4.py` predate this measurement and were not timed — don't
read them as evidence that 175 is cheap.)

## Ref2VA Turbo is a LoRA, and its multiplier is 0.0625

Ref2VA has no `_turbo` model_type — lightx2v ships its 4-step Ref2VA
distillation as a LoRA that rides on the ordinary Ref2VA checkpoint:

```python
params = H3GenerationParams.from_preset(
    "ref2va", prompt=brief, quality="fast",       # 4 steps + the LoRA
    video_prompt_type="I", image_refs=[photo],
)
# equivalently, by hand:
#   activated_loras   = ["minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors"]
#   loras_multipliers = "0.0625"
#   num_inference_steps = 4, flow_shift = 12.0 (the distillation schedule)
```

**`loras_multipliers` must be `0.0625`, not `1.0`.** This is the value
WanGP's own H3 Turbo model definitions use for the lightx2v LoRAs
(`Wan2GP/defaults/minimax_h3_fl2va_pruned_turbo.json`). At `1.0` the job
runs to completion and returns a valid MP4 whose every frame is flat brown
noise — a silent, expensive failure mode, so check a frame before queueing a
batch.

Measured back to back, `minimax_h3_ref2va_pruned`, 480x832, 107 frames, same
brief/seed/references (times exclude queue wait):

| steps | LoRA | generation | result |
|---|---|---|---|
| 20 | none | ~430 s | medium shot as scripted, sharp, full-body framing |
| 4 | Turbo @ 0.0625 | ~120 s | coherent and identity-correct, but cropped much tighter than the brief asked and softer in fine detail |
| 4 | Turbo @ 1.0 | ~120 s | uniform brown noise |

So ~3.5x faster (not the ~5x the fl2va Turbo claims — the fixed text-encode
and VAE-decode overhead doesn't shrink), at a real cost in framing/prompt
adherence. Use it for seed-hunting and rough passes; render finals at ~20
steps. Both arms babbled the same way on a known-bad voice reference, so
Turbo does not make dialogue worse (see the audio-cut section above).

**The LoRA file has to exist in `loras/minimax_h3/` on the server**
(`Wan2GP/loras/minimax_h3/`, next to `minimax_h3_fl2v_turbo_4step_v0.1.safetensors`);
a file dropped in `loras/` itself is not found. A missing file fails the job
at the validation stage with `The following Loras files are missing or
invalid: [...]` — fast and explicit, so a one-off probe job is a cheap way to
check what the server actually has, since the REST API exposes no LoRA
listing.

## Persist what you generate — H3 output is not recorded by default

`WanGPH3Client.generate_video()` writes a file and nothing else, and
`POST /video-generation/single-clip` returns the clip as base64 in the job
store. Neither writes to `stories` / `scenes` / `segment_candidates`, so a
clip generated by following this skill is invisible to `GET /stories` and its
prompt, seed and references die with the process. Only the LTX story pipeline
persists on its own.

Two ways to keep the work:

- **Through the endpoint**: pass `persist_story_id` (plus optional
  `persist_story_title`, `persist_scene_index`) to `single-clip`. It creates
  the story if absent, uploads the video, and records the take as a candidate
  with prompt, seed and model settings, plus one
  `generation_reference_artifacts` row per uploaded reference. Best-effort — a
  DB failure never fails a generation that already succeeded. `story_template_id`
  is nullable, so a one-off clip needs no invented template.
- **From a script**: `POST /stories`, `POST /stories/{id}/scenes`,
  `POST /stories/{id}/scenes/{scene_id}/references`,
  `POST /stories/{id}/scenes/{scene_id}/candidates`, then the `upload-video`
  routes. See [[video-take-review]] → "Traceability" for what each level owes.

**Record the references, not just the prompt.** `ref2va` is conditioned by
`image_refs` / `audio_guide` / `video_guide`; there is no generated
conditioning image, so `conditioning_image_artifacts` has nothing to hold and
the reference files are otherwise mentioned only as prose inside the brief.
`generation_reference_artifacts` stores one row per file with its **role and
position** — position matters because H3 numbers references by input order
(`<Picture 1>`, `<Audio 1>`), so a reordered list silently mislabels the
prompt. Store storage keys, never descriptions: a take is only reproducible if
the exact reference bytes can be fetched back.

## The API call: WanGP REST server

Endpoints (base URL = `H3VideoConfig.server_url`, default
`http://localhost:8082`):

| Step | Endpoint | Purpose |
|---|---|---|
| 1 | `GET /health` | Confirm the server + model runtime are loaded before submitting |
| 2 | `POST /files/upload` | Upload each local reference file (multipart `file=`) → `{"file_id": "..."}` |
| 3 | `POST /jobs/raw` | Submit the generation job → `202` + `{"job_id": "...", "queue_position": N}` |
| 4 | `GET /jobs/{job_id}` | Poll until `status` is `completed`/`failed` → `generated_files` list |
| 5 | `GET /files/{filename}` | Download the finished video (audio already embedded) |

All calls send `X-API-Key: <api_key>` when `H3VideoConfig.api_key` is set
(matches the server's `WANGP_API_KEY` env var).

### `POST /jobs/raw` payload

```json
{"settings": { ...H3GenerationParams fields... }}
```

`settings` is `H3GenerationParams.model_dump()`, minus the convenience
fields (`mode`, `duration_seconds`) and local file-path fields — those are
uploaded first, then re-injected as `"file:<file_id>"` strings. Key fields:

- `model_type` — one of `minimax_h3_fl2va[_pruned][_turbo]` /
  `minimax_h3_ref2va[_pruned]`. `_pruned` = 20B, faster; unsuffixed = 33B.
  `_turbo` = 4-step distilled FL2VA (~5x faster, no quality-preset knobs to
  tune beyond that). There is no Ref2VA Turbo *model_type* — Ref2VA's 4-step
  distillation is a LoRA instead (see "Ref2VA Turbo is a LoRA" below). Use
  `H3GenerationParams.from_preset(mode, quality="fast")` to get 4 steps in
  either mode — it swaps the model_type on `fl2va` and activates the LoRA on
  `ref2va`; the plain `quality=None` preset picks `fl2va` vs `ref2va` for you
  based on whether references are being passed, at ~20 steps on the non-Turbo
  model.
- `prompt` — the production brief text (see above). `negative_prompt` has a
  sane default but H3 mostly ignores CFG-style negatives; prefer expressing
  exclusions as plain sentences inside the prompt itself.
- `resolution` — `"WxH"`, both dimensions multiples of 32 (`snap_resolution()`
  helper rounds arbitrary values onto that grid).
- `video_length` — frame count on the `107 + 17n` grid (107, 124, 141, …);
  fps is fixed at 24, so this is duration × 24 rounded to the grid. Callers
  can instead set `duration_seconds` and let the model compute it.
- `image_prompt_type` (`fl2va`) — `"S"` / `"E"` / `"SE"`, matching whichever
  of `image_start` / `image_end` are set.
- `video_prompt_type` / `audio_prompt_type` (`ref2va`) — explicit flags for
  which of `image_refs` / `video_guide[2]` / `audio_guide[2]` are active:
  `video_prompt_type` is `""` (none), `"V-"` (one reference video,
  `video_guide`), `"V+-"` (two, `video_guide`+`video_guide2`), `"DV"`
  (depth-control video), `"V"` (generic-control video — fed to H3
  directly), or `"I"` (reference images, `image_refs`); `audio_prompt_type`
  is `""` (none — H3 invents the voice), `"A"` (one `audio_guide`), `"AB"`
  (two), or `"K"` (reuse the reference videos' own soundtracks). Never rely
  on server defaults — they assume LTX-style depth-map conditioning and are
  wrong for H3. `control_video_mode` (`"none"`/`"reference"`/`"reference2"`/
  `"depth"`/`"generic"`) is a convenience the server expands into the
  matching `video_prompt_type` value if you'd rather not assemble the
  letters yourself.
- **Ref2VA reference budget** (server-enforced, violations error out before
  the job runs, not a bad generation): ≤ 9 reference images; ≤ 2 reference
  videos, each 2–15s, 15s total; ≤ 2 audio references, each 2–15s, 15s
  total; audio references can't outnumber images+videos combined (audio
  always needs a matching visual reference); ≤ 12 reference files overall.
  `"K"` (reusing a reference video's soundtrack) consumes an audio slot per
  selected video but no extra file slot, and requires that video to
  actually have an audio track.
- `image_refs_relative_size` (`ref2va`, `50`–`400`, percent) — pixel budget
  for reference images relative to the output resolution; the server
  defaults it to `100` when `image_refs` is present. Higher favors fidelity
  from a large source photo, lower is faster; aspect ratio and output
  resolution are unaffected.
- `guidance_scale` / `sample_solver` / `flow_shift` — fixed by the model
  (`1.0` / `"euler"` / `12.0`); sent automatically, don't tune them.
- `sliding_window_size` / `sliding_window_overlap` — `fl2va` only, defaulted
  to `video_length` / `1` for single-window jobs; dropped from the payload
  entirely for `ref2va` (single-pass model, no sliding window).

`WanGPH3Client._build_settings()` in `h3_client.py` does all of the above
assembly; call `WanGPH3Client.generate_video(params, output_dir=...)` (or
the module-level `generate_video()` convenience function) rather than
hand-rolling the HTTP sequence.

### fl2va vs ref2va at a glance

- **fl2va** (sliding-window, first/last-frame): set `image_start` and/or
  `image_end` + matching `image_prompt_type`. Good for continuing a
  specific shot from an exact frame.
- **ref2va** (single-pass, reference-driven): needs at least one of
  `image_refs` / `video_guide[2]` / `audio_guide[2]` — the server rejects a
  `ref2va` job with none. Good for "keep this character/voice/style,
  generate something new."

Both modes end with an already-encoded video whose audio track is the
model's own synchronized output — no ffmpeg remux needed downstream.

## Ref2VA voice cloning: bind `<Audio 1>` at the `<d>…</d>` line, and check the clip

When `audio_prompt_type` includes `"A"`/`"AB"`, **`audio_prompt_type` itself
has no timbre-vs-copy switch** — the waveform goes through one identical
path regardless of value. Whether H3 *clones the voice* (keeps the timbre,
speaks your scripted line) or *replays the clip* (keeps the timbre **and**
the clip's original words, discarding your `<d>…</d>` dialogue) is decided
entirely by how the `prompt` text binds the `<Audio N>` label — the text
encoder never hears the audio itself (it only ever sees the literal string
`"<Audio 1>: "` injected into the token stream), so an unbound reference
defaults to being *content* the model replays rather than a *style* it
imitates.

**Before blaming the prompt, check the reference clip itself** — see
"The audio reference cut matters at least as much as the binding" below. A
measured A/B found the binding wording did *not* separate a working take from
a failing one, while swapping the reference cut did.

**The binding is a four-part contract — write all four parts; part 4 is the
one most likely to matter when the wording is at fault:**

| # | Section | Required |
|---|---|---|
| 1 | `subject_definitions` | an `<Audio 1>` entry stating it *supplies the reference for* the voice, "without copying its original words or background noise" |
| 2 | `summary` | task-type tag includes `+ audio reference`, e.g. `[reference generation + audio reference]` |
| 3 | `retention_analysis` | `<Audio 1> (heard in [Shot N]): reference - …` — the `reference` keyword **and** a shot anchor |
| 4 | `detailed_description` | cite `<Audio 1>` **inline at the moment of speech**, in the same clause that introduces the `<d>…</d>` line |

Declaring intent in sections 1–3 while leaving `<Audio 1>` uncited right at
the dialogue line (part 4) has been observed alongside a real, shipped
failure — the scripted `<d>…</d>` line replaced by the reference clip's own
words, *and* visual prompt adherence collapsing elsewhere in the shot (the
video also lost its scripted kit color and the on-screen LED-board graphic,
defaulting to a generic stadium shot). Write all four parts. But that same
prompt pair was later re-run head-to-head and **both** the "bound" and
"unbound" versions spoke their scripted line correctly — so the wording was
not what separated them. Read the next section before spending a run on
prompt rewrites.

**DON'T** — intent declared in the headers, but `<Audio 1>` never appears
next to the actual `<d>…</d>` tag:

```text
summary:
[reference generation] … the commentator's voice references the timbre of <Audio 1>.

retention_analysis:
<Audio 1>: reference - only the mature male voice timbre is referenced; the spoken
French lines are newly generated, not copied from the source audio.

detailed_description:
… The commentator (S1) says in an off-screen voiceover, <d>[French] Numéro quatre :
le transfert de Philippe Coutinho au FC Barcelone, cent trente-cinq millions d'euros !</d>
```

Asserting the outcome ("not copied from the source audio") does not bind
the label — H3 ignored that sentence and replayed the source clip's words
anyway.

**DO** — same clip, same seed, words now obeyed: cite `<Audio 1>` in the
clause that introduces the dialogue itself, not just in the header
sections:

```text
subject_definitions:
<Audio 1> supplies the reference for the off-screen commentator's (S1) mature male
voice, its timbre, measured broadcast pace, and confident delivery, without copying
its original words or background noise.

summary:
[reference generation + audio reference] … <Subject 1>'s identity from <Picture 1> is
preserved, and <Audio 1> is used as the reference for the commentator's speaking voice.

retention_analysis:
<Audio 1> (heard in [Shot 1]): reference - vocal timbre, mature male register, and
measured broadcast delivery guide the new dialogue; source wording and ambience are
not copied.

detailed_description:
… The commentator (S1) speaks in an off-screen voiceover, in the mature male broadcast
voice referenced from <Audio 1>, saying <d>[French] Numéro quatre : le transfert de
Philippe Coutinho au FC Barcelone, cent trente-cinq millions d'euros !</d>
```

Use `fully_copy` / `partially_copy` in `retention_analysis` instead of
`reference` when the clip's audio (its actual words/ambience) should be
reproduced, not just its voice.

If you'd rather not depend on getting prompt wording right, the
deterministic alternative is `audio_prompt_type: ""` (no reference at
generation time) plus post-processing voice conversion
(`replace_voice_method: "seedvc_one_speaker"` with `replace_voice_sample`),
which separates words from timbre by construction — at the cost of
converting the whole soundtrack, so mixed-in crowd noise/music may degrade.

**The reference audio is not trimmed to the clip length** — Ref2VA reloads
the uploaded file in full and conditions on all of it even when the output
is much shorter (e.g. a 10s voice reference fully conditions a 5.9s clip).
Keep voice references short and clean rather than relying on the pipeline
to crop them for you.

## A voice reference clones across languages — say so in the binding

The reference clip does **not** have to speak the language of your dialogue.
Measured over 120 takes: a 10s cut of a *French* interview conditioned
*Japanese* narration, and the scripted Japanese line was spoken correctly in
every take, in the reference speaker's timbre. Not one take fell back to
French. This is what lets a series keep one recognisable narrator while the
characters speak whatever the script needs.

The condition is that the four-part binding names the language explicitly, not
just the words. Everywhere the binding says "without copying its original
words", say **"its original words, its original language or its background
noise"**, and add a sentence at the dialogue line itself:

```text
detailed_description:
… speaks in voiceover in the deep mature male voice referenced from <Audio 1>,
saying <d>[Japanese] 五十一分、跳んだ。そして神の手が、決めた。</d> He narrates in
Japanese only; the language and the wording heard in <Audio 1> are not reproduced.
```

Without that clause you are relying on the model to infer that the reference's
language is style rather than content — the same failure mode as words being
replayed, one level up.

## A style reference should carry no character

When `image_refs` is doing *style* work rather than identity work, pick a frame
with **no person in it**. A reference image conditions everything it contains,
so a character-bearing frame leaks that face into every scene that shares the
reference — fine for one character, ruinous across a series where each episode
has a different protagonist.

Worked example: 20 stories about 20 different footballers shared one
`image_refs` entry — a cel-animated stadium-and-pitch frame lifted from an
earlier generation, containing crowd, grass and speed lines but no face. It
held the 1980s anime look across all 120 takes while each player's identity
came from naming him (see "Well-known characters" above). Declare the split in
the brief so the model does not treat the frame as content:

```text
subject_definitions:
<Picture 1> supplies the reference for the drawing and rendering style of the target
video only … Its stadium, its framing, its camera angle and anything depicted in it
are not part of the target video.

retention_analysis:
<Picture 1> (appears in [Shot 1]): reference - only its hand-drawn cel-animation
rendering style, ink outlines, flat shading and colour treatment are carried over;
its stadium, its framing, its lighting and every object shown in it are replaced.
```

A character-free frame also satisfies `ref2va`'s "at least one visual
reference" requirement when all you actually want to condition is a voice —
audio references cannot outnumber visual ones, so an audio-only job is
rejected.

## The audio reference cut matters at least as much as the binding

**A voice reference that works is an asset — reuse the exact file, don't
re-cut it.** Two cuts of the *same* source mp3 (md5-identical) behaved
completely differently across ~15 takes:

| reference cut | result |
|---|---|
| 10.0s, mono 32 kHz, cut from the clip's start | scripted French line spoken correctly, every take |
| 10.1s, mono 44.1 kHz, `loudnorm` applied, cut starting mid-interview at 7.96s | replayed the reference's own words, or produced French-sounding babble |

The replayed words were **the opening words of the bad cut** ("Sur Batman,
en soi, un petit coup de fil…"), which is the tell: the model latches onto
how the reference clip *begins*. A 3.5s cut (shorter than the 4.5s output)
replayed even more readily than a 10s one.

The three properties changed together (start point, sample rate, loudness
normalisation), so which one dominates is **not** isolated — treat the whole
cut as the suspect variable, not any single property.

Practical rules:

- Keep a known-good voice cut per character and pass that exact file. Copy
  it into the run directory so it can't be lost with a scratch dir.
- If you must produce a new cut, start it at a natural sentence start, keep
  it ~10s, and avoid gratuitous post-processing.
- **Never trust a new cut on a full run.** Generate one cheap take and check
  the transcript first (see below) — a bad cut costs the whole batch.
- Symptom triage: if takes replay the reference's words *or* babble, suspect
  the audio file before rewriting the brief. Prompt length, prompt wording
  and step count were all varied against a bad cut without fixing it.

**Ref2VA with `audio_prompt_type: ""` (no reference at all) produced babble
too** in one 30-step test — so for spoken dialogue in ref2va, pass a good
voice reference rather than none. (fl2va with no media speaks its scripted
line fine, so this is a ref2va-specific observation.)

## Verify dialogue by transcript, never by assumption

Generated speech is the one output you cannot check from frames, and it
fails silently — a take with perfect visuals can be speaking the reference
clip's words. Gate every take with ASR before assembling:

```python
from faster_whisper import WhisperModel      # already in the venv; "small" is cached
model = WhisperModel("small", device="cpu", compute_type="int8")
segments, _ = model.transcribe(wav_path, language="fr", vad_filter=True)
```

Score on **content keys** (rank / name / club / amount), not raw word
overlap, and accept either spelled-out or digit form — Whisper writes
"Numéro 4 … 135 millions" where the script says "Numéro quatre … cent
trente-cinq millions", so plain word-recall badly under-reports a correct
take. Also keep a list of distinctive words from the *reference clip* and
flag any that appear: that separates "wrong dialogue" from "replayed the
reference", which have different fixes.

Expect false alarms on proper nouns: the small model writes "Kilian Bapé",
"Némar Jounior", "Humane d'Embellée" for correctly-pronounced names, and the
same audio can transcribe cleanly in one pass and phonetically in another.
Treat a name-only mismatch as inconclusive, not as a defect — and note that
no larger Whisper model can be downloaded on this host (no internet).

**Decode the same audio a second way before re-rolling on a low score.** A
wrong-looking transcript is usually the ASR, not the take, and a second decode
separates the two for free — a re-roll costs ten minutes and a script edit
costs a correct line. Two calls from one run:

| flagged transcript | second decode | verdict |
|---|---|---|
| `てしまだ!` (scripted `デシマだ！`, recall 0.25) | Spanish → `¡Dejimada!` | same phonemes both ways → **take is correct**, kana were wrong |
| `一度家に…プニジュに` (recall 0.62) | auto-language → identical | both decoders agree on the wrong words → **take is genuinely garbled** |

The rule: if two decoders disagree about the *characters* but agree about the
*sounds*, it is a transcription artefact; if they agree on wording that isn't
your script, the take is bad. Homophones in Japanese make this constant —
`準々決勝`→`純純決勝`, `主将`→`首相`, `拍手`→`100種`, `世紀`→`席`,
`欧州`→`押収` were all correct speech scored as failures.

`check_top5_audio.py` at the repo root is a worked example of this gate.

## Dialogue length must fit the clip

A line that only just fits gets rushed, and the first thing to slur is a
proper noun. One measured case: the longest line in a set, at 141 frames
(5.875s), slurred the name on two seeds; the same line at 175 frames (7.29s)
transcribed cleanly. Prefer giving a long line more frames over trimming it.

Also prefer spoken forms that don't collide with neighbouring words —
"Neymar Jr" is voiced "Neymar Junior" and ran into the preceding word;
plain "Neymar" was clean. Note that dropping a first name does **not**
reliably help (surname-only "Dembélé" transcribed no better than "Ousmane
Dembélé" across three seeds).

**When a line garbles on two seeds, rewrite the line — don't roll a third.**
Measured twice in one 120-take Japanese run:

| line | outcome |
|---|---|
| `これが、俺たちの街だ！` | seed A → `…のおもしなフェザー`, seed B → `…のチラッシュだ` |
| `この街は、俺たちのものだ！` (same meaning, restructured) | correct, first try |
| `彼は一度蹴り、国中に憎まれた` | `一度家に…プニジュに` — two words wrong |
| `彼は退場になり、国民に憎まれた` (everyday vocabulary) | correct, first try |

Both failures share a shape: a **short or uncommon word landing in the rushed
tail of the line**, especially right after a genitive `の`. Two seeds failing
identically is the signal that the phrasing is the variable, not the sampler —
at ~10 min a take, a rewrite is also the cheaper experiment. Prefer common,
concrete vocabulary (`退場`, `国民`) over terse literary forms (a bare
masu-stem `蹴り`, `国中`), and move the load-bearing word away from the end.

## Gotchas when calling `WanGPH3Client` directly (bypassing vsctl/the API)

- **`H3VideoConfig`'s Python default (`http://localhost:8082`) is not the
  real server.** The actual WanGP H3 server lives on the shared GPU host at
  `http://gx10-cbc5:8082` (same host as `LTX_SERVER_URL` in
  [[video-generation-cli]]). Calling `localhost:8082` from a dev machine either
  connects to nothing or to an unrelated local container and produces a
  misleading fast, generic failure (`'NoneType' object has no attribute
  'get'`) instead of a connection error — always pass
  `H3VideoConfig(server_url="http://gx10-cbc5:8082")` explicitly.
- **Turbo model_type alone does not set the step count.** Picking
  `minimax_h3_fl2va_pruned_turbo` (or `_fl2va_turbo`) without also setting
  `num_inference_steps=4` on `H3GenerationParams` silently runs the turbo
  checkpoint at the default 20 steps — use
  `H3GenerationParams.from_preset("fl2va", quality="fast")` (which bakes in
  both) or set `num_inference_steps=4` explicitly alongside the turbo
  `model_type`. The ref2va equivalent has the same trap in reverse: the LoRA
  alone doesn't drop the steps, so use
  `from_preset("ref2va", quality="fast")` rather than hand-listing it.
- **`generate_video()`'s built-in download can fail outside the Docker
  container.** `_download_output()` calls `get_file_manager()`, whose default
  `FilePathConfig.data_dir` is `/data` (the path inside the API container) —
  running the client from a bare host/venv hits `PermissionError: [Errno 13]
  Permission denied: '/data'` on every download, *after* generation already
  succeeded server-side (the job itself is not lost — its output stays on the
  server at `/files/<filename>` and can be fetched again). Set
  `DATA_DIR=<writable path>` in the environment before importing
  `h3_client` (or before the first `get_file_manager()` call) to avoid this.
- **`image_start` (fl2va) dictates the output aspect ratio, silently.**
  Passing a square identity photo produced a 640x640 clip despite
  `resolution="480x832"`. Crop the anchor frame to the target aspect first
  (crop, don't pad — letterbox bars get baked into every frame). `ref2va`'s
  `image_refs` do **not** do this, so reference photos can be passed as-is
  there.
- **fl2va's `image_start` is literally frame 0**, so the shot opens on the
  photograph and then transitions. Write that cut into the brief as an
  intentional beat ("holds on it briefly, then at 00:01.000 cuts to …")
  instead of letting it happen by accident. Identity is anchored only at
  that first frame — it drifts after the cut, which is the main reason to
  prefer ref2va when a character must stay recognizable throughout.
- **Camera direction is worth choosing deliberately.** Opening tight on the
  subject and dollying *out* reveals the scene and any on-screen fee/graphic
  as the frame opens, which lands the reveal on the move; opening wide and
  pushing in shows the graphic from frame 0 and wastes the beat.
- **Server jobs outlive the client process.** Killing the Python client does
  not cancel generation — the job keeps running and holds the GPU. Use
  `GET /jobs` to list and `DELETE /jobs/{job_id}` to cancel; to recover a
  job whose client died, poll the existing `job_id` with `_poll_job` and
  download it rather than resubmitting.
- **A T2VA (no-media) brief is documented for the ref2va workflow but works
  fine on fl2va too** — `mode="fl2va"` with no `image_start`/`image_end` and
  a T2VA-shaped prompt is a valid "type the dialogue, no visual anchor" call;
  the model still needs `image_prompt_type=""` (unset, the default) in that
  case, not `"S"`/`"E"`/`"SE"`.
- Treat one bare `HTTPConnectionPool ... Temporary failure in name
  resolution` mid-batch as transient network flake, not a code bug — retry
  just the failed items (track `ok`/`error` per item and re-run only the
  failures) rather than re-running the whole batch.
- **These connection flakes (DNS `Temporary failure in name resolution`,
  `ConnectTimeout`, `ReadTimeout` against `gx10-cbc5`) get much more
  frequent on full-quality (non-Turbo, ~20-step) jobs than on Turbo
  (4-step) jobs**, and they cluster in bursts of several consecutive
  failures rather than one-off blips — consistent with the WanGP server's
  HTTP handling briefly stalling while its single GPU worker is busy
  crunching a heavier step count, not a real network outage (a bare `curl
  .../health` from the same host during one of these bursts typically
  succeeds in milliseconds). Size retry budgets accordingly for non-Turbo
  jobs: more attempts and/or longer backoff than feels necessary for Turbo.
- **When retrying, retry only the polling step against the existing
  `job_id` — never retry by calling `generate_video()` (or any wrapper that
  re-submits) again.** `generate_video()` submits a brand-new `POST
  /jobs/raw` job every call; wrapping the *whole call* in a retry loop
  means every transient poll failure quietly stacks a duplicate GPU job
  behind the one still running, which lengthens the queue and makes the
  next flake more likely — a self-inflicted congestion spiral, worst on
  slow non-Turbo jobs where each duplicate costs real GPU minutes. Structure
  resilience as: submit once (`client._submit_job`), then wrap only the
  poll (`client._poll_job(job_id, ...)`) and download
  (`client._download_output`) calls in their own retry loop against that
  same `job_id` — reusing `WanGPH3Client`'s private helpers directly is the
  simplest way to get this granularity, since `generate_video()` doesn't
  expose submit and poll as separate awaitable steps.

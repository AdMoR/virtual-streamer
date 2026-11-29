---
name: video-h3-recipes
description: Pick the right H3 generation type (T2VA / ref2va / fl2va) for a shot, and avoid the failure each one has. Use when a shot needs a specific location, a specific face, or both, or when a generated shot ignored the location, framing or action you asked for.
---

# Which H3 generation type to use

Three ways to run H3, and the choice is decided by **what must be exact**.
See [[video-h3-prompting]] for how to write the brief and call the API; this
page is only about picking the mode and dodging its failure.

| You need | Mode | Media passed | Brief template |
|---|---|---|---|
| An exact **place / action / camera** | **T2VA** | none | 3 fields |
| An exact **face, voice or style** | **ref2va** | `image_refs` / `audio_guide` | 6 fields |
| An exact **first frame** to continue from | **fl2va** | `image_start` | 6 fields |

T2VA runs on `mode="fl2va"` with no media and `image_prompt_type` unset — it
is a mode of use, not a `model_type`.

**Once takes come back, [verifying-takes.md](verifying-takes.md) is how to
judge them** — reading a beat-pair contact sheet against the brief, the two
audio gates and why a relative one alone cannot see a silent clip, calibrating
thresholds against already-shipped work, and the accept / rewrite / re-roll
triage.

For a batch of short vertical clips on the T2VA path — two-beat construction,
holding an anonymous cast and setting across a cut, camera geometry, blank
surfaces, and the caption/burn-in mechanics — see
**[no-media-shorts.md](no-media-shorts.md)**. Its central claim has held across
three further series since it was written: **on the T2VA path a defect is a
sentence, not a seed.** Series 2 (20 clips) rejected 2 beats; series 3 (20
clips, five settings) rejected 19, in nine batches; series 5 (6 clips, six
settings, 19 beats) rejected 1 — and not one of those 22 was fixed by re-rolling
a seed. Every single one was a rewrite.

That page also covers the two things series 5 added: **buying sub-2s pacing with
timestamped cuts inside a take** (107 frames is H3's floor, so a short shot
cannot be its own generation), and the third route to a 90° rotation — **motion
travelling alongside a long object**.

```python
H3GenerationParams.from_preset("fl2va", prompt=brief,        # T2VA
                               resolution="704x1248", video_length=124,
                               num_inference_steps=20)
```

## The one rule that matters

**Whatever is in a reference image wins.** Identity photos of a footballer are
photos of a *stadium* containing a footballer, so ref2va renders a stadium —
and no amount of prose talks it out of that.

Measured on one shot ("two footballers dancing by a van on a Paris street"),
four ref2va attempts all returned pitch-side stadium footage with a crowd,
alternating tight portraits and no dancing:

| Attempt | Result |
|---|---|
| 4-step turbo, raw photos | stadium |
| 20-step, raw photos | stadium |
| 20-step, location stated first + explicit "no stadium" clause | stadium |
| 20-step, photos background-cut onto flat grey | stadium |

Dropping the references (T2VA, identity from the name) produced the scripted
street, van, tower, framing and dancing **first try**.

The tell that it is the reference and not the brief: **wardrobe transferred
every time**. If the model obeys your clothing but not your location, it is
reading the brief fine and the reference is outvoting it — switch to T2VA
instead of rewriting prose.

Note that cutting the background out of the photo does *not* rescue ref2va
(attempt 4). Don't spend time on it.

## Download the reference to *read* it, not to upload it

The rule above says a reference image costs you the location. It does not say
you have to work from memory — and the way to get an exact costume on the T2VA
path is to **fetch the image, look at it, and transcribe what it shows into
prose**. The file never goes near the server.

`shonen_fc.py` dresses footballers as anime characters this way: sixteen
character frames pulled from wiki APIs into `assets/anime_refs/`, opened, and
written out garment by garment. Every job stayed pure T2VA, so all six invented
locations rendered as briefed — and the costumes still came back right, because
the words were right.

Looking is not a formality. What a memory-written string gets wrong, checked
against the frames afterwards:

| | written from memory | what the frame shows |
|---|---|---|
| Naruto | "orange jumpsuit" | orange front, **black** shoulders and sleeves |
| Vegeta | "armour and boots" | one continuous navy bodysuit, white boots, **gold** toecaps |
| Mihawk | "black hat" | wide black brim with one long **white** plume |
| Akaza | "red demon markings" | **blue** geometric stripes, white trousers, green sash |

Each of those would have rendered as a plausible generic character. The model
draws the words; the image is how the words get correct.

Two rules that come with it:

- **Transcribe the surface, not the impression.** Name each garment, its
  colour, and where it sits on the body. "Armour" re-rolls into a different
  suit on every call; "two white winged shoulder plates, a white and red chest
  plate, a large plain oval gold buckle" does not.
- **Keep the string byte-identical across every beat.** Same reason as the
  identity anchor — H3 has no memory between calls, and rewording a costume for
  elegance is how one character quietly becomes two.

This pairs with the trait rule below: use photo references for the **people**
too, and give each named person one trait you actually verified. Names alone
swap traits between each other.

## So which one

- **Scene matters more than the face** → T2VA. Name the person; you get a good
  lookalike, not a photographic match.
- **Face matters more than the scene** → ref2va, and let the setting be
  whatever the reference implies.
- **Both** → ref2va with a **character-free plate of the setting** as the only
  `image_refs` entry, identity from the name. This is the pattern that held one
  style across 120 takes in [[video-h3-prompting]]. It needs a plate; if the SD
  server is down, generate one as a cheap T2VA/turbo shot and keep a frame.

## T2VA gotchas (all cheap to fix in the brief)

- **Traits get swapped between named people.** With names alone, Griezmann's
  bleached-blond hair landed on Neymar. Give each name **one trait you can
  verify** from their reference photo — never a guess — and keep the phrase
  byte-identical across shots.
- **Faces get hidden.** Hoods go up. Add: *"every man's head is bare and his
  face fully visible; no hood up, no cap, no sunglasses, no mask."*
- **Action stops.** Say *"they dance continuously without pause from
  00:01.000 to the last frame"*, not just "they dance".
- **Framing drifts tight and cuts between people.** Say *"both stay in frame
  together, full-body, the camera never isolates one face in close-up."*
- Put the **location first** in `integrated_multimodal_description`, before the
  camera move.

## Multi-shot continuity

Separately generated shots each invent their own music. Keep the
`non_diegetic_music` block **byte-identical** across shots, then dip 0.12s of
audio at each seam when concatenating so the beds don't click.

## Probes, and when Turbo is the final

A 4-step turbo probe **does** predict location/framing/action failures — all
four failures above showed identically at 4 and 20 steps. Use it to answer
"did the scene land", never "does it look good". On a contended server the
queue wait dwarfs the step count, so a probe saves GPU, not wall clock.

Measured on 13 A/B pairs where the brief, the seed, the resolution and the
frame count were held identical and only the model moved, so the difference
*is* the distillation (`experiment_turbo_vs_full.py`; clips and numbers in
`generated_videos/turbo_ab/`). The answer is different in the two modes.

**A note on what series 5 actually ran.** Its draft tier was
`minimax_h3_fl2va_pruned` at **8 plain steps**, not the 4-step Turbo, on the
reasoning that its beats are three timestamped shots whose framing is the point
and its frames are full of the surfaces that invent lettering — the two things
the distillation is measured below to cost. That was a choice, **not a
measurement**: no Turbo-vs-8-step A/B was run on that content, so it neither
confirms nor contradicts the numbers that follow. What it does establish is the
cost of the tier — 10.5-15.2 min per 124-frame beat at 704x1248 on one GPU
(mean ~12), with 18 of 19 beats accepted first time.

**T2VA: Turbo is a drop-in.** Four series-3 beats at 704x1248, 30 steps vs
4-step `minimax_h3_fl2va_pruned_turbo`, same seed — all four came back as the
same shot: same set, same wardrobe, same blocking, same gag on the same frames.
Two things the folklore gets wrong:

- **It does not soften the picture.** High-frequency energy was equal or
  *higher* in all four (44 → 106 on the pub beat, which holds more depth in
  focus). "Turbo loses fine detail" did not reproduce at publish resolution.
- **It costs framing discipline on crowded sets, not on simple ones.** The
  three living-room beats scored SSIM 0.55-0.61; the one busy pub interior
  scored 0.37, drifted wider than the brief and **invented lettering on the
  beer pumps** that the 30-step take kept blank. Static set, few people →
  ship the Turbo take. Crowded set → the [on-screen text](#on-screen-text)
  prohibitions get weaker, so re-render.

**ref2va: use 8 plain steps, not 4 distilled ones.** The Turbo LoRA and a
lowered step count fail in opposite directions, and the LoRA's failure is the
expensive one:

| what you run | SSIM vs 30-step | what it costs |
|---|---|---|
| 8 steps, **no LoRA** | **0.59** | texture — shirt lettering and crest wash out |
| 4 steps + LoRA @0.0625 | 0.53 | **composition** — subject slides off-centre, clipped by the frame edge |
| 8 steps + LoRA @0.05 / @0.08 | 0.54 / 0.51 | same, no better; 0.08 is worse |

Neither knob rescues the LoRA. **Steps do nothing**: `turbo4` and `turbo8` on
one case returned SSIM 0.442 and 0.443 — the same video, so do not pay for
extra steps on top of the LoRA. The multiplier does nothing either (three
values inside 0.03 SSIM). The LoRA rewrites the *camera schedule* — on one
shot it opened on a huge close-up and pulled out where the 30-step take held
wide for all 124 frames. Reach for it only when the shot has no framing to
protect.

**The exception that makes Turbo honest: when the reference dominates, both
tiers fail identically.** Two ordinary ref2va shots (background-free identity
cut-outs, location in prose only) rendered pitch-side stadium footage with
alternating tight portraits at 30 steps *and* at 4 — same wardrobe, same
framing, no van, no street, no dancing. That is the failure at the top of this
page, and a 4-step probe reproduces it faithfully. On one of the two the
30-step take was the *worse* one, leaking the cut-out's flat grey backdrop into
half the sampled frames.

**Gate the soundtrack separately, whatever tier you ship.** H3 renders picture
and sound in one pass and the two do not fail together: one Turbo beat matched
the 30-step take frame for frame and still ended on a **+25 dB blast over the
last 0.7 s**, invisible in every frame. One of four beats, so it is not
systematic and not predictable — measure it. Per-second RMS is enough:

```python
ffmpeg -i take.mp4 -af astats=metadata=1:reset=24,ametadata=print:\
key=lavfi.astats.Overall.RMS_level:file=- -f null -
```

Compare the last half-second against the body median and reject anything more
than a few dB hot. A clean take moves ±1 dB; the bad one moved +25.

## Running jobs without losing them

- **Server jobs outlive the client.** Killing Python does not cancel anything.
  Record the `job_id` at submit time and reattach on restart.
- **Never re-submit inside a retry loop** — wrap `_poll_job`, not
  `generate_video()`, or every flake stacks a duplicate GPU job.
- **The job store can be cleared** (server restart): a stored id then 404s
  forever. Check `GET /jobs/{id}` before resuming, and treat "not found" during
  polling as fatal-for-that-job → submit fresh. Count a *network* error as
  alive, so a flake never discards a live job.
- Long runs: launch with `setsid nohup …` so a harness task kill can't take the
  driver down mid-poll.
- **Cancel the in-flight job when you stop a driver to fix the brief.**
  `DELETE /jobs/{id}` returns `{"status":"cancelling"}` and frees the GPU
  immediately; killing the client alone leaves a job running for another
  half-hour to produce a take you already know you are throwing away. Find it
  with `GET /jobs` filtered on `"status":"running"`.
- `pkill -f "driver.py"` **matches the shell running your own command** if that
  command line also mentions the script — including the restart you appended
  after it. Kill in a separate step, with a self-excluding pattern
  (`pkill -f "driver[.]py"`), and confirm with `pgrep -fa`.

`generate_seknet_marseille.py` at the repo root is a worked example of all
four points.

**A finished run is not a finished job.** These drivers write takes to
`/tmp/<series>_run/` and nothing else, so a run ends with the mp4s on tmpfs and
the brief, the seed, the model settings and the audit verdicts dying with the
process — invisible to `GET /stories`, and gone at the next reboot. That is
hours of GPU sitting somewhere designed to be deleted.

Register the run through the API instead: one story per deliverable, one scene
per beat, one candidate per take, then `upload-video` at candidate, scene and
story level. `persist_shonen_fc.py` and `persist_paris_lens.py` are the two
worked examples. Three things make the record worth having rather than mere
bookkeeping:

- **Store the full brief as the scene `prompt`**, not a summary, so a scene can
  be regenerated from the API alone.
- **Register the rejected takes too**, with the reason, as non-selected
  candidates on the same scene. A failure and its repair sitting side by side is
  the evidence for whatever rule the repair taught you; a `rejected_v1/`
  directory under `/tmp` is not a place to keep evidence.
- **Keep the idempotency manifest outside `/tmp`.** Put it beside the delivered
  clips, or it evaporates along with exactly the takes it exists to protect, and
  the next run duplicates every story.

## On-screen text

Generate none and burn it with ffmpeg `drawtext` afterwards.

A bare prohibition (`"no text, caption, logo, letter or number anywhere on
screen"`) is **not** reliable on its own — it still produced a shirt reading
`TICULKN FX`. Describe the surface positively as blank ("flat solid-colour
fabric, bare and empty across the chest") and keep the prohibition as backup;
see [no-media-shorts.md](no-media-shorts.md).

Pass the caption via `textfile=`, never inline `text=` — `-vf` reaches ffmpeg
with no shell involved, so an apostrophe in the caption breaks the filtergraph.

Size the font by **measuring** it, not by counting characters — a per-character
estimate overflowed a 704px frame — and re-measure whenever the caption
language changes:

```python
from PIL import ImageFont
for size in range(cap, 19, -1):
    if ImageFont.truetype(FONT, size).getbbox(text)[2] <= width * 0.88:
        break
```

Expect number plates and shop signs to render anyway; that is usually fine.

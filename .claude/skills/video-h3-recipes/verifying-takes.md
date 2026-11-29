# Deciding whether a take is good

Generating is the cheap half. This page is the other half: how to look at what
came back, decide accept / rewrite / re-roll, and know when to stop.

Written from series 4 (`sport_memes_s4.py`, 40 beats, 4-step Turbo), where the
method caught one systemic defect at beat 1, one broken setup at beat 5, and a
batch-wide audio problem that no frame showed and that the previous gate was
built to miss.

## The unit of judgement is the pair, not the take

Look at beat A and beat B **side by side, as one image**, sampled across the
clip rather than from its opening:

```python
f"[{i}:v]select='not(mod(n\\,18))',scale=300:-1,setsar=1[s{i}]"   # 7 thumbs per beat
"[s0][s1]concat=n=2:v=1:a=0[cat]" ; "[cat]tile=7x2:padding=4[v]"  # A above B
```

Everything expensive is a *difference* between two takes that are each
individually fine: a sofa that changes colour, a man who swaps sides, a room
that becomes a different room, a framing that is tight in A and wide in B.
Watching the clips one at a time hides all of it, because each one looks
plausible on its own. Sampling across the clip matters too — a briefed sprint,
vault or whip pan costs two or three blurred frames, and a thumbnail taken
mid-motion looks like a broken take when nothing is wrong.

## Read the sheet against the brief, in this order

Cheapest and most fatal first. Stop at the first failure; there is no point
grading the acting on a take that is rotated.

1. **Orientation.** Is it portrait, heads to the top edge? A 90° rotation is
   wrong from frame 0 and is always a sentence bug.
2. **Geometry.** Is the camera where the brief put it, and is the face toward
   the lens? The back of a head for 124 frames means the brief asked for two
   incompatible things.
3. **Continuity across the cut.** Same person, same clothes, same room, same
   blocking, same framing distance. This is what the pair is for.
4. **The set.** Every anchored noun, by colour, size and shape.
5. **Surfaces.** Any invented lettering — and see "residuals" below for what
   actually counts.
6. **The action.** Did the briefed beats happen, roughly on their timestamps?
7. **Then, separately, the sound.** It fails independently of everything above.

## If the brief has cuts inside a take, count them — no sheet can show it

A contact sheet cannot tell you whether a beat honoured its shot list. Eleven
thumbnails of a beat that ignored its cuts and held one continuous shot look
perfectly fine, and if the brief specifies pacing ("average shot under two
seconds") then obeying the cuts *is* a delivery requirement, not a nicety.

Count them directly:

```python
"-filter_complex", f"select='gt(scene,{THRESHOLD})',metadata=print:file=-"
times = [float(m) for m in re.findall(r"pts_time:([\d.]+)", out)]
```

Three details that matter:

- **Threshold 0.35, not the usual 0.4.** Cuts that stay inside the same setting
  with the same cast score lower than a cut between locations, and 0.4 misses
  them.
- **Merge detections inside ~0.25s.** A snap-zoom punctuated by single-frame
  white flashes trips the detector two or three times in a few frames.
- **Parse the briefed times back out of the shot prose** rather than keeping
  them in a second field. Two places to state the same number is how a shot list
  and its audit quietly stop agreeing.

Compare against the briefed times, and expect **drift** more often than absence:
a cut landing at 2.4s instead of 1.4s still gives three shots but moves a
section boundary. Across 19 beats every briefed cut landed within ~0.35s.

**Read a flag against the sheet before acting on it.** This gate has one
predictable false positive: a climax beat that opens on a single-frame flash to
white and a black-and-white silhouette scores far above threshold and is counted
as a cut, while the real cut a second later goes *unseen*, because both sides of
it return to the same palette, the same setting and the same two figures. One
beat in 19 was flagged with all three of its briefed shots plainly present. Keep
the gate — it catches the expensive failure, a beat that came back as one
continuous shot — but treat a flag as a prompt to look, not a verdict.

### No automated gate in this pipeline can see a rotated take

Worth stating plainly, because a green board is persuasive: the beat that came
back with all 124 frames **rotated 90°** scored `cuts: ok, sound: ok`. Both
verdicts were correct. The cut detector counts cuts and does not care which way
up they are; the audio gates never look at the picture at all.

The same blind spot covers everything else that is a matter of *composition*:
orientation, wardrobe drift between beats, a framing that went wide on the
punchline, a face filmed from behind. The gates cover the two failure classes
that are cheap to measure and impossible to see — a cut that silently did not
happen, and a soundtrack defect no frame shows. They are not a substitute for
the contact sheet; they are the part of the job the contact sheet cannot do.

So when a verdict is recorded anywhere durable, record **which gates ran**
rather than "passed", or a later reader will take a green row as evidence the
take was looked at.

## Sound needs two gates, and one of them must be absolute

H3 renders picture and audio in one pass and they do not fail together: a take
can match a 30-step reference frame for frame and still be unusable. No contact
sheet will ever show it. Measure per-block RMS:

```
ffmpeg -i take.mp4 -af astats=metadata=1:reset=24000,\
ametadata=print:key=lavfi.astats.Overall.RMS_level:file=- -f null -
```

**A relative gate catches blasts.** Tail more than ~10 dB over the body median
= reject. Real example: body at -57 dB for 4.5 s, then +29 dB over the last
0.65 s.

**A relative gate alone is not enough, and this is the trap.** Comparing a clip
only against itself cannot see a clip that is uniformly wrong. In series 4,
`le_ballon_perdu_b` passed cleanly — its tail matched its body perfectly — at a
body median of **-60.0 dB with a peak of -57.9**, which is inaudible from the
first frame to the last. A silent take is a perfectly consistent take.

So gate the **absolute** level too: peak floor and body-median floor.

## Calibrate thresholds against shipped takes, never against intuition

This is the transferable part. Do not pick a dB number, a similarity score or a
frame count because it sounds right. Measure the corpus you have **already
shipped** and let it define "acceptable" — those clips went out, so by
definition they pass.

Series 3's 40 delivered takes, measured:

| | floor | median |
|---|---|---|
| body median | -48.2 dB | -23.8 dB |
| peak | -44.2 dB | -18.3 dB |
| inaudible beats | 0 of 40 | |
| body-to-tail movement | -1.9 … +3.7 dB, one outlier at +6.1 | |

That yields every number the gate needs, defensibly: `PEAK_FLOOR = -45`,
`BODY_FLOOR = -48`, `BLAST = 10 dB`. Note the blast threshold had to be *loosened*
from a guessed 6 dB, which was flagging a clip that had already shipped — a gate
that rejects your own delivered work is measuring your taste wrong, not the
model's output.

A shipped corpus also tells you when a whole tier has moved:

    series 3, 30-step, shipped   body -23.8 median, -48.2 floor, 0 inaudible
    series 4, 4-step Turbo       body -41.7 median, -64.0 floor, 3 inaudible of 40

That is not an occasional defect, it is the distilled model running ~18 dB quiet
and sometimes generating no soundtrack at all. Which reframes the remedy: don't
re-roll 13 beats, treat draft audio as *not yet rendered* and let the 30-step
pass produce it.

## Triage: rewrite, re-roll, or accept

The three defect classes have different remedies and confusing them is expensive.

| Class | Tell | Remedy |
|---|---|---|
| **Sentence bug** | two seeds fail the same way; the defect is *consistent* with the words | rewrite the brief |
| **Stochastic** | same brief, other beats are fine; nothing in the text asks for it | `VS_SEED_OFFSET` |
| **Residual** | present, small, and not what the format is actually protecting against | accept, record, move on |

**Almost everything visual is a sentence bug.** Across series 2, 3 and 4, every
rejected beat was repaired by a rewrite and **not one** by a re-roll. If a take
comes back wrong, the prior is overwhelmingly that the words are wrong. Two
seeds failing the same way is proof, not bad luck.

**Audio blasts are the exception** — genuinely stochastic, nothing in the brief
asks for one, no wording is known to prevent it. This is the one defect
`VS_SEED_OFFSET` is for.

### Residuals: knowing what you are actually protecting against

The blank-surface rules exist to stop **readable invented text** — the shirt
reading `TICULKN FX`, the hoarding reading `A GOAR`. They are not a campaign
against every mark on every surface.

Series 4 spent two rounds on kit branding. Naming the surfaces individually
(left chest, right chest, sleeves, shorts legs, jacket chest) as "one continuous
piece of the same bare cloth" cleared the shorts, the socks and most jackets —
but a small crest still appeared on roughly half the rolls, because a football
shirt has an overwhelming prior that *something* sits on the left breast. Note
what the earlier wording got wrong: it already said "entirely blank across the
chest … no crest, no badge" and lost anyway, because **a chest that is blank
apart from the crest satisfies "blank across the chest"**. Enumerate the
surface, don't repeat the prohibition.

Then stop. A small crest carries no readable text, reads as authentic amateur
kit, and is invisible under a burned caption on a phone. Chasing it further
costs GPU and buys nothing. **Write the residual down** — in a `WHY.txt` beside
the rejects — so the next series inherits the judgement rather than re-litigating
it.

## Validate per setup, and reorder the queue to do it early

The unit of validation is the **setup** (setting + camera + cast), not the
series, and a setup used once or twice reliably costs about double one used ten
times — it gets one chance to have its text corrected instead of ten.

A driver that renders in content order will reach a rare setup hours in. Fix
that by **front-loading a validation batch**, since the driver skips whatever is
already on disk:

```bash
uv run python generate_sport_memes_s4.py la_buvette l_arrivee_en_avance les_crampons_neufs
# inspect, repair the failures, then:
uv run python generate_sport_memes_s4.py        # skips the 8 already down
```

Series 4 did exactly this over four setups. Three passed their first pair; the
clubhouse counter — the only *crowded* set, used 3 times in 20 — failed all
three of: a landscape prior collapsing the room across the cut, invented brand
text on the crowd's training bibs, and room drift. One 11-minute re-render
instead of finding it three hours later with three finished-but-broken clips.

Both predictions that pointed at it were already written down: rare setups fail,
and Turbo costs framing discipline **on crowded sets specifically**. Re-read
what you already know before generating, and generate the risky setup first.

### Stopping a driver without losing work

To reorder mid-run: `pkill -f "driver[.]py"` with a self-excluding pattern, then
check `GET /jobs` for the in-flight job. **Look at what it is before cancelling
it.** If the running beat is one you want anyway, let it finish and recover it —
the client is gone but the GPU is not:

```bash
uv run python recover_h3_job.py <job_id> <takes_dir>   # then rename to <tag>.mp4
```

Cancel (`DELETE /jobs/{id}`) only a beat you are about to invalidate by rewriting
its brief. Note the job list keys on `job_id`, not `id` — a filter on the wrong
key silently reports nothing in flight.

## Re-render on the same grid so the draft means something

A draft is only worth generating if it predicts the final. Hold **prompt, seed,
resolution and frame count identical** and change only `model_type` and
`num_inference_steps` between tiers — a seed reproduces a shot only at the
resolution and frame count it was drawn at. Then picking a keeper off a draft
re-renders as the same set, the same blocking and the same gag on the same
frames.

What a 4-step draft does and does not tell you:

- **Does** predict location, framing, blocking, continuity, action, and every
  sentence bug. All four ref2va failures in the A/B experiment showed
  identically at 4 and 20 steps.
- **Does not** predict orientation on the non-distilled model (a 4-step probe
  does not reproduce the 90° rotation), and **does not** predict the soundtrack
  at all.

So: judge drafts on picture, gate sound only on the tier you ship.

# Recipe: short vertical clips, no references, no dialogue

The T2VA case pushed to its natural format: a batch of 10-second vertical
social clips with no reference media and nobody speaking. Measured over 31
takes (15 clips × 2 beats, plus re-rolls) at 480x832 / 124 frames / 20 steps on
`minimax_h3_fl2va_pruned`.

This is the cheapest H3 configuration that still looks like real footage, and
it needs **no Stable Diffusion server** — no location plate, no first frame, no
identity photo. When SD is down, this path still runs.

## Buy ten seconds with two beats, not one take

Ten seconds at 24fps is 240 frames, far past the frame-count cliff (124 frames
≈ 14 min, 175 ≈ 85 min — see [[video-h3-prompting]]). Two 124-frame beats
concatenated give 10.33s for ~2× the cost instead of ~10×.

The split is not a tax, it is the format: beat A is the setup, beat B is the
punchline, and the hard cut between them is what the joke wants anyway. Burn
one caption over each half.

## Buy fast pacing with cuts *inside* a take, not with shorter takes

A brief that asks for "average shot under two seconds" cannot be satisfied by
generating two-second clips: **107 frames (4.46s) is H3's floor**, so a 1.7s
shot cannot be its own generation. It has to be a timestamped cut *within* one.

H3 obeys those cuts. Measured over 19 beats of `shonen_fc.py` (six 15.5s clips,
three beats each, three shots per beat), every briefed cut landed **within
~0.35s of its stated time**, and no beat came back as one continuous shot.

```
[Shot 1] <style + composition + action …>
[Shot 2] At 00:01.700, the shot cuts to <…>
[Shot 3] At 00:03.400, the shot cuts to <…>
```

Cut times must fall inside the take or the later shots are simply never
rendered — assert it:

```python
assert float(stamp[3:]) < video_length / 24
```

This changes what a beat is for. In a two-beat joke a beat is one shot; here a
beat is a *unit of purchase*, and the edit lives inside it. Three beats of 124
frames give 15.5s and nine shots at 1.72s average.

**Put section boundaries inside a beat, not on a seam.** A 15s social format
usually specifies a hook, a body and a CTA at particular times. Land those
boundaries mid-beat: a hook that ends on a hard cut to a *different generation*
reads as two clips stitched together, and a CTA that starts on a seam arrives
after an audio dip rather than under the shot's own soundtrack. Assert the
boundaries against the real clock so a later caption edit cannot quietly break
the format:

```python
cta_start = 2 * BEAT_SECONDS + ep["beats"][2]["captions"][-1][0]
assert 12.7 <= cta_start <= 13.4
```

Two consequences worth expecting:

- **The delivered shot count is higher than the briefed one.** Single-frame
  white flashes and snap-zooms register as cuts to any scene detector, so the
  measured average shot on that series was 1.24s against 1.72s briefed. If a
  brief states a pacing number, say which one you are reporting.
- **Audio has to be gated per beat, not per clip.** Three beats still invent
  three ambiences; the cuts inside them do not change that. Keep the seam dips.

## Anonymous casts drift — anchor the people *and* the place

H3 has no memory between calls, and the drift is not subtle. In one 10-second
joke, generated as two beats from near-identical prose:

| | beat A | beat B |
|---|---|---|
| kit | all white | navy |
| venue | indoor hall, grey walls | outdoor pitch under trees |

The man changed clothes and buildings mid-gag. Named characters have the
byte-identical-anchor rule for exactly this reason; anonymous ones need the
same treatment, and they need it for the **setting** too, which the named-person
rule never has to cover.

Give each clip one `anchor` string — build, hair, **each garment by colour**,
the venue, and what the background people wear — and inject it verbatim into
every beat:

```python
ANCHOR = ("The recurring subject is a lean athletic man in his late twenties with short dark "
          "brown hair, wearing a plain all-white kit — plain white shirt, plain white shorts, "
          "long white socks — and brand-new spotless white boots. The recurring setting is a "
          "large indoor five-a-side hall with bright green artificial turf, pale grey walls and "
          "rows of ceiling lights. The other players are in plain black training tops.")

prompt = f"{STYLE_BLOCK} {ANCHOR} [Shot 1] {beat['action']} …"
```

After the anchor, the same pair came back matching on kit, boots, hall and
teammates. It is a strong nudge, not a guarantee — only real reference media
guarantees identity — but it is the difference between one clip and two.

Assert it, because a missing anchor fails silently at generation time:

```python
assert all(m.get("anchor") for m in MEMES)
```

### An anchor is only as strong as its least specific noun

Having an anchor is not the same as having a *sufficient* one. A series-3 anchor
read "a worn brown fabric sofa … a low wooden coffee table … drawn curtains",
and two beats of one ten-second joke satisfied it in two different ways:

| | beat A | beat B |
|---|---|---|
| sofa | dark chocolate | tan |
| curtains | cream | grey |
| table | small, dark, rectangular | large, pale, oval |

Both obeyed the text. Across a hard cut it reads as two apartments. Every noun
that must not change needs **a colour, a size and a shape** — "a worn dark
chocolate-brown fabric sofa with two loose cushions", "a small low rectangular
dark wood coffee table on four plain straight square legs, with no carving, no
curve and no shelf under it". That last clause exists because "dark wood coffee
table" was once satisfied by an ornate antique with carved cabriole legs.

Garments need the same treatment: "grey tracksuit bottoms" rendered as *shorts*
in one beat and trousers in the next, until it became "long and reaching all the
way down to his ankles".

### Pin the blocking too, not just the objects

H3 re-rolls **where people sit** from scratch along with everything else. One
pair put the hero on the left of the sofa in beat A and on the right in beat B;
across the cut the two men appear to swap places in the half-second the joke
turns on, which reads as a jump rather than an edit. One sentence fixes it:

> "Seating never changes between shots: he is always on the left half of the
> sofa as the camera sees it, and whoever is with him is always on the right
> half."

Continuity of *position* needs stating as explicitly as continuity of colour.

## Say what a surface *is*, not what it lacks

`"No sponsor mark, no shirt lettering, no printed text of any kind"` produced a
shirt reading **`TICULKN FX`** across the chest for most of the clip. One
negative sentence does not clear a surface.

What worked was describing the fabric positively, in the style block:

> "Every garment is plain and completely unbranded — flat solid-colour fabric,
> bare and empty across the chest and back, with no sponsor panel, no printed
> crest, no club badge, no squad number and no manufacturer mark anywhere on it."

Same seed, blank shirts. Keep the negative list as a backup clause and put the
load on the positive description. Enumerate the *surfaces* that tend to invent
lettering — shirts, walls, signs, boards, screen edges — rather than
prohibiting "text" in the abstract.

**And re-enumerate for every venue.** The list is not portable: each new setting
brings surfaces the last one did not have, and a prohibition that does not name
them does not bind them. A style block already saying "no manufacturer mark
anywhere on it" still produced a swoosh on a trouser leg and a logo on a shoe
the first time the cast left the living room.

| Venue | Surfaces that invented lettering |
|---|---|
| bar | beer pumps and **pump badges**, bottles, mirrors, scarves |
| stadium | pitch-side **hoardings** (one rendered `A GOAR` across the frame), seat backs, scarves, shirt crests |
| anywhere | trouser legs, shoes, laptop lids |

Fixes are always positive and specific: "the beer pumps standing along the
counter are plain bare metal with blank unmarked badges on them"; "scarves of
one flat solid colour, bare wool with no crest, no badge, no stripe and no
lettering woven into them"; "plain white trainers with no logo, no stripe and no
marking of any kind on them".

A picture-in-picture surface — a television showing the match — is the worst of
these, and the cheapest fix is to **take it out of the frame** rather than
describe it. See "Put the camera where the thing they are watching is".

## A geometry word near the subject can be applied to the frame

The most expensive lesson here. A beat read:

> "…he grips the rope with both hands and leans so far forward that he is
> **almost horizontal**."

Every one of the 124 frames rendered **rotated 90°** — horizon vertical, ground
along the side of the picture. A second seed failed identically, so it was not
the sampler.

Adding an explicit camera instruction to the shared style block —
*"held upright in portrait orientation throughout with the horizon level and
horizontal across the frame… the camera never rolls, tilts onto its side or
turns the image sideways"* — **did not fix it.** The word sitting next to the
subject outvoted the global camera clause.

The fix is to delete the word:

> "…he grips the rope with both hands and **bends forward at the waist, still
> upright in frame**, jabbing one finger toward the pitch."

Generalisation: **orientation words describing a person (`horizontal`,
`vertical`, `sideways`, `upside down`, `flat`, `tilted`) leak onto the camera.**
Describe the body's action instead (`bends at the waist`, `lies on his back`)
and reserve orientation vocabulary for the camera alone. This is the visual
twin of the dialogue rule in [[video-h3-prompting]] — two seeds failing the
same way means the phrasing is the variable, so rewrite rather than re-roll.

## A scene whose natural shape is landscape rotates too

The orientation rule above is about a *word* next to a person. There is a second
route to the same 90° failure that a banned-word assert cannot catch, because no
banned word is involved: **describing a scene whose natural composition is
landscape.**

Series 3 had a garden-lunch setting that read:

> "a **long table** laid for lunch … plates, glasses and dishes **down the
> middle** … and eight relatives seated **along both sides**."

Every clause there specifies a wide composition. A long table shown down its
length with people along both sides *is* a landscape photograph, and beat B
rendered exactly that — turned 90° to fit the portrait canvas, heads pointing to
the frame edge. The style block's positive portrait guarantee did not save it,
just as the global camera clause did not save the "almost horizontal" case.

The fix is to describe a portrait-shaped *scene*, not to argue with the camera:

> "shows only the near corner of the table and the two or three people
> immediately around him, with the hedge filling the background behind their
> heads. The picture is taller than it is wide."

Generalisation: when a setting rotates, look at what the **scene description**
implies about aspect before looking for a banned word or blaming the seed. Long
tables, rows of seats seen end-on, wide vistas and anything "down the middle" or
"along both sides" carry a landscape prior. Name the near corner, name what
fills the background *behind their heads*, and let the crop be portrait by
construction. Cheap tell: if you would naturally shoot the described scene in
landscape with a real camera, H3 will too.

### The third route: motion travelling *alongside* a long object

A static scene can be landscape-shaped. So can a **moving** one, and this is the
version the two rules above do not catch — the scene reads portrait when nobody
is moving, and rotates the moment someone runs.

`shonen_fc.py` briefed a fighter charging past a stopped steam locomotive:

> "a low tracking shot running backwards ahead of the challenger as he charges
> **along the embankment**"

against an arena where the locomotive "stands still on the rails
**alongside**". All 124 frames came back rotated 90°. No banned word was
involved, the arena named what stood behind the fighters' heads, and the style
block carried the positive portrait guarantee. What was wrong is that a runner
travelling along an embankment beside a train, filmed from the side, *is* a
landscape photograph: the camera is panning across the long axis of a long
object, which is the one camera move that only works wide.

The repair is not more portrait vocabulary. It is to **point the motion at the
lens**:

> "a low shot from grass level looking straight at the challenger as he charges
> **head-on directly toward the camera and grows in the frame** … with the black
> flank of the locomotive standing **across the background directly behind his
> head**"

Same seed, same everything else: upright, first try.

The negative evidence is what makes this a rule rather than an anecdote. The
other five arenas in that series — a clifftop, a temple floor, a corner flag, a
desert plateau, a flooded pitch — all put something tall directly behind the
fighters' heads and gave the camera **nothing to travel alongside**, and not one
of them rotated across 18 beats. The train was the only arena containing a long
object parallel to the action, and it was the only one that failed.

**Check for this before generating, not after.** If an arena contains a wall, a
train, a touchline, a counter, a fence or a row of anything running past the
subject, then any shot that moves *along* it will rotate. Turn that shot to face
the camera — subject approaching or receding rather than crossing — and put the
long object across the background behind the head, where it becomes a backdrop
instead of an axis.

## Silence deletes a whole failure class

With no `<d>…</d>` tags anywhere, there is no babble, no reference-replay, and
no ASR gate to run before assembly — the failure mode that costs the most
verification effort simply cannot occur. Physical comedy loses nothing: H3's
synchronized track still delivers studs on gravel, sock tape, sofa springs and
a dog barking, and non-verbal sound (groans, roars, a winded grunt) carries the
beat. State it explicitly so mouths still move:

> "No one speaks and no intelligible word is heard at any point… Mouths may open
> in wordless effort, groans, laughter or a shout, but no speech is produced."

Prefer this whenever the joke is physical.

## Put the camera where the thing they are watching is

A camera instruction cannot win an argument with geometry. Series 3 (twenty
clips about *watching* football) asked for both of these in one sentence:

> "…his face toward the lens and clearly visible from the first frame to the
> last, with the television he is watching also in the frame beyond him."

Those are incompatible, and H3 resolved the contradiction the physically
consistent way: it put the camera behind the sofa and filmed **the back of his
head for all 124 frames**. Everything else in that take was correct — room,
cast, wardrobe, orientation, no invented lettering — so nothing about the take
suggested the brief was the problem.

The fix is not more words about the face. It is to **stand the camera where the
thing he is reacting to is** — below the television, behind the bar counter, in
the row in front of him — and let the screen sit behind the lens, out of frame.
He then faces the camera for free, because he is facing the match. Same beat,
same seed, next take: face to lens throughout.

Three things fall out of it, all useful:

- `"he points at the screen"` resolves to *him pointing down the lens*, which is
  the framing a reaction meme wanted anyway.
- The screen leaves the frame, so a picture-in-picture surface — the likeliest
  place to render an invented scoreboard or channel logo — stops being a risk
  at all. Describe the light it throws instead of the picture it shows.
- On-screen events have to be carried by the light changing on the face and by
  the soundtrack, which is what makes them read at 704x1248 anyway.

This is the same lesson as series 2's `le_coup_franc` (an action that faces away
cannot be talked round with a camera clause), one level up: check the camera
string itself for a contradiction before blaming the seed. Two incompatible
requirements in one sentence is a *sentence* bug, and re-rolling never fixes it.

## Specify framing by frame-fill, never by distance

A distance is not something the model can measure, and a content list is an
invitation to go wide. This camera string —

> "…from about two and a half metres away at seated chest height, **framing the
> whole sofa and the coffee table in front of it**"

— produced a beat B that put two faces in the middle third of a 1080x1920 frame
on the shot carrying the punchline, while beat A of the same clip was tight.
Framing that differs across a cut also reads as a second location even when the
furniture agrees.

State how much of the frame the subject fills:

> "close enough that the sofa and the people on it fill the width of the frame
> and their faces are large and easily read … it is a medium shot, never a wide
> view of the whole room."

The same repair fixed a stadium beat that had come back as a broadcast wide from
across the pitch with the subject unidentifiable: *"close enough that he fills
the frame from the waist up … a shot taken from within the crowd, never a wide
view of the stand from a distance."*

### Expect the *establishing* shot to widen anyway

Frame-fill wording binds the shots that carry a face. It does not fully bind the
shot whose job is to show where you are.

In `shonen_fc.py` every beat asked for its subjects "framed from the knees up".
The two shots that establish — the third shot of the opening beat and the first
shot of the action beat — came back consistently **wider than that in all six
episodes**, closer to full-body with a lot of arena around them. The six
close-ups either side of them obeyed the same wording exactly.

Do not spend a validation cycle on it. A wider frame is what an establishing
shot wants, the faces are carried by the shots around it, and six for six means
it is systematic rather than a defect to chase. Budget for it instead: if a
brief needs a readable face in the shot that also shows the location, that is
two shots, not one.

## Whip pans are safe

A briefed whip-pan (`camera whips left to X … whips back`) cost only 2–3 blurred
transition frames out of 124; the beats either side were sharp and the gesture
read fine. Don't avoid them — but sample frames *across* the clip when auditing,
or a mid-whip thumbnail will look like a broken take.

## drawtext: pass captions with `textfile=`, never inline `text=`

`-vf` goes straight to `execve`, so **no shell quoting is involved** and
ffmpeg's own filter parser sees every reserved character: `:` separates options,
`,` separates filters, `'` quotes. A caption containing an apostrophe —
`WHO'S GOING` — closed the quoted string early and swallowed the
`enable=between(t,…)` expression that followed it, failing the entire graph with
a misleading `Missing ')' or too many args in 'between(t'`.

Write the caption to a file instead; it sidesteps every reserved character:

```python
between = f"between(t\\,{start}\\,{end})"        # commas still need escaping
f"drawtext=fontfile={FONT}:textfile={cap_file}:…:enable={between}"
```

And **re-measure the font when the caption language changes.** Sizing done
against English caps did not transfer: `PLAYER ON THE PITCH` overflowed a 1080px
frame at 92px, while French lowercase (`bon, qui va au but ?`) fit at 84px.
Measure with PIL as the parent skill shows, per language, not once.

## Validate beat 1, then walk away

Both systemic defects above (invented branding, cast drift) were visible in the
**first two takes**. Catching them there cost ~45 minutes of GPU; catching them
at the end would have cost 15 finished-but-flawed clips.

Structure the driver so this is cheap:

- **Resumable** — skip any beat already on disk, so a stop/fix/restart re-runs
  only what is missing.
- **Deterministic per-beat seeds** with an offset env var, so one bad beat is
  re-rolled without disturbing the other 29:
  ```python
  seed = 70000 + clip_index * 100 + beat_index * 11 + int(os.environ.get("VS_SEED_OFFSET", 0))
  ```
- **Per-beat try/except** — one failure must not cost the other 29; leave the
  file absent and let the re-run collect it.

Audit by contact sheet (`select='not(mod(n\,15))',tile=4x2`) rather than by
watching clips, and compare beat A against beat B side by side — drift is only
visible in the pair.

### Validate the first pair of *every setup*, not just the first pair overall

Across twenty clips in five settings, the defect rate was wildly uneven:

| Setting | Clips | Batches rejected |
|---|---|---|
| living room | 12 | 3 (all in the first two clips) |
| bar | 3 | 1 |
| kitchen | 1 | 1 |
| stadium stand | 2 | 2 |
| garden | 1 | 2 |

Every living-room clip after the third passed first time; **every setting used
only once or twice needed a repair.** That is not bad luck, it is sample size —
the living room got twelve chances to have its text corrected and the others
got one. So the unit of validation is the *setup* (setting + camera + cast), not
the series: budget a validation cycle for each new one, and expect a one-off
setting to cost roughly double a recurring one.

Nineteen beats were rejected across this series in nine batches, and **not one
was fixed by re-rolling a seed** — every defect was a sentence. Two seeds failing
the same way is proof of that, not bad luck.

#### But a one-off setup is not *inherently* expensive — an unguarded one is

Series 5 is the counter-example, and it narrows the rule usefully. It ran **six
episodes in six settings, every one used exactly once** — the worst possible
ratio by the table above, which predicts a repair in all six. It cost **one beat
out of nineteen**.

The difference was not luck or a better model; it was that the series-3 lessons
were applied to every arena *before* generating rather than discovered in each
one. Every setting was written to a fixed shape: something tall named directly
behind the subjects' heads, the camera low and tilted up, the wide view refused
by naming what fills the frame instead of arguing with it, and the surfaces that
invent lettering enumerated for that specific venue. The one setting that failed
was the one containing a long object parallel to the action — a stopped train —
which is a failure mode that had not been written down yet, and now is.

So the sharper version: **the per-setup validation cycle buys down the risk that
a new venue brings a defect nobody has met before.** It is not a tax on novelty
as such. A new setting built to a checklist of the known failures costs close to
a recurring one; a new setting improvised costs roughly double, as measured
above. Budget the cycle either way — you cannot know in advance which unmet
failure a venue is carrying — but spend it looking for what is *new* about the
place rather than re-finding the invented lettering and the wide framing.

### Reject at beat granularity, not pair granularity

Later fixes in this series rejected one beat and kept its partner, because the
driver skips whatever is already on disk — the difference between paying 30
minutes and 60 for the same correction. Move rejects to a `rejected_vN/`
directory rather than deleting them, and rotate the run log alongside; the pair
of them is the record of what the text used to say when it failed.

`football_memes.py` / `generate_football_memes.py` /
`assemble_football_memes.py` at the repo root are the worked example.

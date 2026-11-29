# Virtual Streamer

An **LLM video harness**: give it a title, and LLM agents write the script, a video
model renders each scene, an LLM judge checks the takes, and the result is assembled
into one video.

It started as the engine behind the Twitch channel
[AlloJesusChrist](https://www.twitch.tv/allojesuschrist).

## What is a "video harness"?

A video model only turns a prompt into a short clip. The harness is everything around
it that makes the output usable:

| The model is weak at... | The harness adds... |
|---|---|
| Writing a story | LLM agents that turn a title into scenes |
| Staying consistent | Reusable story templates, characters and locations |
| Succeeding every time | Several takes per scene, scored by an LLM judge |
| Remembering its work | Every take, seed and prompt stored and replayable |
| Being driven by an agent | A small CLI, MCP tools and written skills |

## How it works

```
title + story template
        │
        ▼
 1. Script        LLM agents: raw story → locations → detailed scenes
        │
        ▼
 2. Brief         an agent rewrites each scene into a detailed H3 prompt
        │
        ▼
 3. Render        MiniMax H3 produces video and sound together
        │
        ▼
 4. Judge         a vision LLM scores each take, new seeds are tried if needed
        │
        ▼
 5. Review        a human or an agent can override, regenerate, recompose
        │
        ▼
 6. Assemble      concatenate the selected takes, burn subtitles
```

Good to know:

- **Step 2 is not automatic.** The pipeline sends each scene prompt to H3 as written.
  A short one-line prompt gives noticeably worse results, so the coding agent rewrites
  it before submitting (see the `video-premise-to-episode` skill).
- **Seed hunting** is on by default, with up to 3 takes per scene. If the judge is
  unreachable, takes are accepted and generation carries on.
- **A "completed" job is not proof of a good video.** Scenes can be missing or have a
  low score. Audit the run (`video-run-monitor` skill).

## The agent is the operator

The harness is designed so a coding agent can run it from start to finish.
Its know-how lives in [`.claude/skills/`](.claude/skills):

| Skill | Use it to... |
|---|---|
| `video-premise-to-episode` | Go from a one-line idea to a finished episode |
| `video-generation-cli` | Create templates, scripts and videos with `vsctl` |
| `video-h3-prompting` | Write a prompt that H3 understands |
| `video-h3-recipes` | Choose the generation mode and avoid known failures |
| `video-reference-assets` | Fetch character images, voices and locations |
| `video-run-monitor` | Check whether a run really worked |
| `video-take-review` | Judge, override and regenerate takes |
| `video-subtitle-burn` | Add word-by-word subtitles |

Three ways to drive it:

- **CLI:** `scripts/vsctl.py`
- **MCP server:** `virtual_streamer/mcp_server/`
- **Web pages:** `apps/`, for example `seed_review.html` to compare takes

## MiniMax H3 in short

H3 is the current default model, served by a remote WanGP server. It generates the
picture and a synchronized stereo soundtrack **in a single pass**.

| You need an exact... | Mode | You provide |
|---|---|---|
| Place, action or camera move | Text only (T2VA) | A detailed prompt |
| Face, voice or style | `ref2va` | Reference images or audio |
| First frame | `fl2va` | A start image |

Lessons learned the hard way:

- **A reference image beats the prompt.** A photo of a footballer in a stadium gives
  you a stadium, whatever you wrote.
- **Without references, fix the sentence, not the seed.** Rewriting the prompt works
  where re-rolling does not.
- **Check the sound separately.** Good picture does not mean good audio.
- **It is slow and has a minimum length.** A clip is at least 107 frames (about 4.5 s),
  and a high-quality take can take over 10 minutes on one GPU.
- **Burn text afterwards.** On-screen text from the model is unreliable.

Details: [`video-h3-recipes`](.claude/skills/video-h3-recipes/SKILL.md).

## How we got here

Each early version worked around something video models could not do yet.

| Period | Approach | Idea | Limit |
|---|---|---|---|
| 2023 | **Wav2Lip** | Take existing footage, clone a voice (TTS), repaint the lips | Only the mouth moves; handling anything but exactly one face was a problem |
| 2025 | **Video search** | Cut shows into clips, find the one matching each sentence, let an LLM judge the match | You can only show what was already filmed |
| Early 2026 | **LTX-2** | Generate a clip when search finds nothing good, then for whole scenes, with audio-driven talking heads | Needs TTS, add-on weights (LoRA) and one setup per kind of shot |
| August 2026 | **MiniMax H3** | One model generates picture and sound together | Slow, and prompts must be carefully written |

### 1. Wav2Lip: moving lips on real footage

The project began as a fork of [Wav2Lip](https://github.com/Rudrabha/Wav2Lip), made
faster and cheaper to run. A Twitch viewer asked a question, an LLM answered, a TTS
voice read it, Wav2Lip synced the lips on a base video, and OBS streamed it. It was
cheap, but every video was the same shot with a different mouth.

### 2. Video search: editing instead of generating

To get variety, source shows were split into short clips and indexed by an embedding
server (VideoPrism embeddings stored in Qdrant). For each sentence of the script,
the system searched for candidate clips, and an LLM picked the best one. The result
depended entirely on the library: no matching clip, no good scene.

### 3. LTX-2: the first generation step

LTX-2 was first added as a fallback for bad search results, then became the main path.
Its talking-head mode generated lip movement directly from audio, so Wav2Lip was
removed in May 2026. The price was complexity: a separate strategy for each kind of
input. Seed hunting and the judge date from this period (July 2026).

### 4. MiniMax H3: the earlier tricks become obsolete

| Before H3 | With H3 |
|---|---|
| Search a clip library | Describe the shot |
| Generate a TTS voice | Dialogue is part of the generation |
| Repaint or drive the lips | Lips and voice come out together |
| Combine several tools and LoRAs | One model family and one prompt |

The hard part moved from **building the pipeline** to **writing the prompt and
checking the result**. That is why the harness and its skills are now the core of
the repo.

> **Legacy code is still in the tree.** The LTX-2 strategies remain selectable through
> `model_type`. The video search client and matcher agents, and parts of the TTS code,
> are also still there. Wav2Lip itself has been removed. Start with the H3 path.

## Getting started

### Requirements

- Python 3.11 and [uv](https://docs.astral.sh/uv/)
- Docker with Compose, and an NVIDIA GPU for the API container as configured
- A WanGP server with the MiniMax H3 models (`LTX_SERVER_URL`, also used for H3)
- A local vision LLM for the judge (`configs/agents/video_judge.yaml`)
- An image server for first frames and locations (`SD_SERVER_URL`)
- An Anthropic API key for the story agents

> The server addresses in the configs and the volume paths in `compose.yaml` point to
> the author's machines. Change them for yours.

### Run

```bash
cp env.example .env        # then add ANTHROPIC_API_KEY and your server URLs
uv sync
docker compose up -d minio mysql virtual_streamer_api

uv run python scripts/vsctl_precheck.py     # are all services up?
uv run python scripts/vsctl.py ops          # what can I do?
```

API documentation is at <http://localhost:8000/docs>.

### Make a video

```bash
# 1. Pick a story template
uv run python scripts/vsctl.py call list-story-templates

# 2. Write the script
uv run python scripts/vsctl.py call generate-script --timeout 1800 \
  --json '{"title": "Your episode idea", "story_template_id": "TEMPLATE_ID"}' > script.json

# 3. Improve each scene prompt, build request.json, then render
uv run python scripts/vsctl.py call generate-video-from-script \
  --json @request.json --wait --timeout 3600
```

Rendering several scenes can outlast `--timeout`; the job keeps running on the server.
The full walkthrough is in
[`video-generation-cli`](.claude/skills/video-generation-cli/SKILL.md).

Or simply ask your coding agent:
*"Make an episode about ... with the video-premise-to-episode skill."*

## Repository map

```
virtual_streamer/
  agents/             LLM agents: story writing, judge, matching
  video_generation/   H3 and LTX clients, scene pipeline, seed hunting, subtitles
  api/                FastAPI service
  mcp_server/         MCP tools for agents
  streaming/          Twitch chat, video server, OBS
  video_search/       Legacy clip search client
configs/agents/       Model and prompt settings for each agent
.claude/skills/       Operating manuals for the coding agent
scripts/              vsctl and helper scripts
apps/                 HTML tools for creation and review
tests/                Offline tests
*.py (root)           One-off production scripts for specific video series
```

## Tests

Model calls and remote services are mocked, so the unit tests run offline.

```bash
uv run python -m pytest tests/ -m "not integration" -x -q
uv run pre-commit install     # once per clone
```

## More documentation

- [Technical design](docs/technical_design/README.md)
- [Seed hunting and review](docs/technical_design/seed_hunting_and_review.md)
- [Streaming](docs/technical_design/streaming.md)
- [Usage documentation](docs/usage_documentation/README.md)

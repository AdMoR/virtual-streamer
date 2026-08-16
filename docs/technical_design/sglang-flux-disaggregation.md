# SGLang Diffusion: Disaggregated Flux.2-klein Setup (Experimental)

> **Status**: Not integrated into the application. This documents a standalone
> SGLang Diffusion deployment across the home GPU fleet, evaluated as a
> potential future backend for image generation. It does not replace
> `StableDiffusionCppClient` or `WanGPLTXClient` (see [Remote Services](./remote-services.md))
> unless/until adopted.

## Why

The current image/video backends (`StableDiffusionCppClient`, `WanGPLTXClient`)
are both hardcoded to a single host, `gx10-cbc5` (the DGX Spark), behind a
plain HTTP/OpenAI-compatible API. There is no per-GPU-model allocation logic —
the RTX 4080 and RTX 4060 hosts are idle for this workload.

SGLang Diffusion supports splitting a diffusion pipeline into independent
`encoder` / `denoiser` / `decoder` roles that can run as separate processes on
separate machines, coordinated by a `DiffusionServer` head process. This
lets pipeline stages be placed on whichever GPU fits them, instead of
requiring the whole model to fit on one card.

## Hardware

| Host | Tailscale hostname | Tailscale IP | GPU | VRAM |
|---|---|---|---|---|
| DGX Spark | `gx10-cbc5` | `100.114.182.89` | GB10 (Blackwell, ARM64/sm_121a) | 128 GB unified |
| Desktop | `amor-ms-7e02-1` | `100.82.249.12` | RTX 4080 | 16 GB |
| (unused for this setup) | — | — | RTX 4060 | 16 GB |

Inter-host transport is Tailscale (WireGuard overlay) — there is no RDMA/InfiniBand
fabric between these machines.

## Model: Flux.2-klein-9B

VRAM footprint per pipeline stage. The transformer/VAE numbers below are
confirmed against actual repo file sizes (see [Repo layout](#repo-layout));
the FP8/activation figures are still secondary-source estimates.

| Component | FP16 | FP8 |
|---|---|---|
| DiT transformer (9B, denoiser) | 18.16 GB (confirmed: repo file size) | ~9 GB (estimate) |
| Text encoder | 16.4 GB (confirmed: repo file size) | not used in this layout |
| VAE (decoder) | 0.17 GB (confirmed: repo file size) | not used in this layout |
| Activations @ 1024×1024 | ~1–2 GB (estimate, unverified) | ~1–2 GB (estimate, unverified) |

**Resolved**: the original table (secondary source) claimed T5-XXL + CLIP-L
text encoders (~10 GB combined). Checking the actual repo file listing shows
`text_encoder/` totals **16.4 GB** (4 shards: 4.90 + 4.92 + 4.98 + 1.58 GB) —
consistent with the HF model card's description of an "8B Qwen3 text
embedder" (8B params × 2 bytes ≈ 16 GB), not T5-XXL+CLIP-L. The secondary
source was wrong on this point.

## Role placement

Denoiser and decoder are colocated on the 4080; only the encoder runs on the
Spark. This is deliberate: the denoiser→decoder transfer carries the full
latent tensor (the heaviest payload in the pipeline) while encoder→denoiser
only carries small text-embedding vectors. Colocating the heavy transfer
keeps it off the network; only the cheap transfer crosses the Tailscale link.

| Role | Host | Precision | Why |
|---|---|---|---|
| `encoder` (8B text embedder) | Spark | FP16 | Spark has 128 GB, precision is irrelevant there |
| `denoiser` (DiT 9B) | RTX 4080 | **FP8** | FP16 (18.16 GB) does not fit in 16 GB; FP8 (~9 GB) does |
| `decoder` (VAE) | RTX 4080 | FP16 (unquantized) | Trivial footprint (0.17 GB) — no need to quantize |
| `server` (DiffusionServer head) | Spark | — | Lightweight control-plane router only |

Combined 4080 usage (denoiser FP8 + decoder FP16 VAE): ~9.2 GB, leaving
~6–7 GB headroom for a single request in flight. This headroom shrinks with
higher resolution or batch size — recheck the activations line before
scaling either up.

### Checkpoint composition: base repo + `--transformer-weights-path`

Confirmed via `sglang.multimodal_gen.runtime.launch_server --help`: there is
no per-role `--model-path` override. All roles in a given process share one
`--model-path`. Mixed precision is instead achieved with a separate flag:

```
--transformer-weights-path TRANSFORMER_WEIGHTS_PATH
    Path to pre-quantized transformer weights. Can be a single .safetensors
    file, a directory, or a HuggingFace repo ID. Used by Nunchaku (SVDQuant)
    and quantized single-file checkpoints.
```

So every role points `--model-path` at the base repo
(`black-forest-labs/FLUX.2-klein-9B`, which supplies text_encoder/VAE/
tokenizer/scheduler in FP16), and only the **denoiser** additionally passes
`--transformer-weights-path black-forest-labs/FLUX.2-klein-9b-fp8` to swap
in the quantized transformer. This is cleaner than the original plan (which
assumed the FP8 "repo" was a full alternate pipeline) — it turned out to be
a single 9.43 GB `.safetensors` file with no text_encoder/VAE/tokenizer at
all (see [Repo layout](#repo-layout)).

On the 4080, this means only ~0.2 GB (VAE + small config/tokenizer files)
needs to come from the base repo — the 18.16 GB FP16 transformer and the
16.4 GB text encoder are both skippable via `allow_patterns` in
`huggingface_hub.snapshot_download`, since neither is used by the
denoiser/decoder roles running there.

### Repo layout

Confirmed by listing actual files via the HF API
(`HfApi().model_info(..., files_metadata=True)`), not assumed from docs:

**`black-forest-labs/FLUX.2-klein-9B`** (base, diffusers-format):

| Path | Size |
|---|---|
| `transformer/diffusion_pytorch_model-0000{1,2}-of-00002.safetensors` | 9.80 + 8.36 = 18.16 GB |
| `text_encoder/model-0000{1..4}-of-00004.safetensors` | 4.90 + 4.92 + 4.98 + 1.58 = 16.4 GB |
| `vae/diffusion_pytorch_model.safetensors` | 0.17 GB |
| `tokenizer/`, `scheduler/`, `model_index.json` | negligible |

**`black-forest-labs/FLUX.2-klein-9b-fp8`** (quantized transformer only —
**not** a full pipeline, despite the repo name suggesting otherwise):

| Path | Size |
|---|---|
| `flux-2-klein-9b-fp8.safetensors` | 9.43 GB |

This repo is **gated separately** from the base repo — an `HF_TOKEN` valid
for the base repo returned `403 GatedRepoError` on this one. Requesting
access at the repo page is a separate manual approval step.

## Transport: TCP instead of RDMA

SGLang's diffusion disaggregation transfers tensors via Mooncake Transfer
Engine, which defaults to `protocol="rdma"`. Verified locally (see
[Verification](#verification) below) that Mooncake supports `protocol="tcp"`
and initializes cleanly with no RDMA hardware present. This is controlled via
an environment variable, read directly from
`sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py`:

```python
# Default is "rdma"; set MOONCAKE_PROTOCOL=efa on AWS EFA hardware.
protocol = envs.MOONCAKE_PROTOCOL.get()
```

Set `MOONCAKE_PROTOCOL=tcp` in the environment of **every** role process
(encoder, denoiser, decoder, head) — a mismatch leaves one side attempting
RDMA and hanging on handshake. `--disagg-ib-device` should be omitted
entirely under TCP.

## Launch commands

```bash
# --- Spark (gx10-cbc5, 100.114.182.89): text encoder role ---
MOONCAKE_PROTOCOL=tcp sglang serve --model-path black-forest-labs/FLUX.2-klein-9B \
    --disagg-role encoder \
    --disagg-server-addr tcp://100.114.182.89:19655 \
    --scheduler-port 19000 \
    --num-gpus 1 \
    --disagg-p2p-hostname 100.114.182.89

# --- RTX 4080 (amor-ms-7e02-1, 100.82.249.12): denoiser role, FP8 transformer ---
MOONCAKE_PROTOCOL=tcp sglang serve --model-path black-forest-labs/FLUX.2-klein-9B \
    --transformer-weights-path black-forest-labs/FLUX.2-klein-9b-fp8 \
    --disagg-role denoiser \
    --disagg-server-addr tcp://100.114.182.89:19655 \
    --scheduler-port 19001 \
    --num-gpus 1 \
    --disagg-p2p-hostname 100.82.249.12

# --- RTX 4080 (amor-ms-7e02-1, 100.82.249.12): decoder role ---
MOONCAKE_PROTOCOL=tcp sglang serve --model-path black-forest-labs/FLUX.2-klein-9B \
    --disagg-role decoder \
    --disagg-server-addr tcp://100.114.182.89:19655 \
    --scheduler-port 19002 \
    --num-gpus 1 \
    --disagg-p2p-hostname 100.82.249.12

# --- DiffusionServer head (Spark) ---
MOONCAKE_PROTOCOL=tcp sglang serve --model-path black-forest-labs/FLUX.2-klein-9B \
    --disagg-role server \
    --encoder-urls  "tcp://100.114.182.89:19000" \
    --denoiser-urls "tcp://100.82.249.12:19001" \
    --decoder-urls  "tcp://100.82.249.12:19002" \
    --host 0.0.0.0 --port 30000 \
    --scheduler-port 19655
```

ZMQ handshakes gracefully regardless of start order — the four processes can
be started in any sequence.

## Deployment environment (RTX 4080 host)

`deploy/sglang/` in this repo holds a dedicated `uv`-managed venv, isolated
from the project's own `.venv` (this project runs services in Docker
otherwise; this is a bare-metal GPU deployment by necessity).

```bash
uv venv deploy/sglang/.venv --python 3.11
uv pip install --python deploy/sglang/.venv/bin/python3 "sglang[diffusion]" --prerelease=allow
```

**Footgun**: `uv pip install` targets `$VIRTUAL_ENV` when that env var is
set, even if a different `.venv` exists in the current directory and even
if you `cd` into it first — a bare `cd deploy/sglang && uv venv && uv pip
install ...` will silently install into whatever `VIRTUAL_ENV` points at
instead (in this session, the project's own `.venv`, since it was inherited
from the parent shell). **Always pass `--python <path-to-target-venv>/bin/python3`
explicitly** to `uv pip install`/`uv sync` when working with a non-default
venv in this kind of session. This mistake happened once during setup —
recovered via `uv cache clean && uv sync --reinstall` in the project root,
verified by re-running the full unit test suite (322 passed) — no lasting
damage, but it cost real time and briefly clobbered `torch`/`transformers`/
several other pins in the project's venv.

Confirmed working: `torch 2.11.0+cu130`, `torch.cuda.is_available() ==
True`, device `NVIDIA GeForce RTX 4080`, `sglang 0.5.15`.

### Fetching only what the 4080 needs

```python
from huggingface_hub import snapshot_download

# Base repo: skip the 18.16 GB FP16 transformer and 16.4 GB text encoder —
# neither is used by the denoiser (uses --transformer-weights-path instead)
# or decoder (only needs vae/) roles running on this host.
snapshot_download(
    repo_id="black-forest-labs/FLUX.2-klein-9B",
    allow_patterns=[
        "model_index.json", "LICENSE.md",
        "scheduler/*", "tokenizer/*", "vae/*",
        "transformer/config.json",
    ],
)

# FP8 transformer (9.43 GB) — gated separately, needs manual access
# approval at https://huggingface.co/black-forest-labs/FLUX.2-klein-9b-fp8
# even with an HF_TOKEN already valid for the base repo.
snapshot_download(repo_id="black-forest-labs/FLUX.2-klein-9b-fp8")
```

## Open questions / not yet verified

1. ~~Per-role model path~~ — **resolved**: no per-role `--model-path`
   override exists; use `--transformer-weights-path` on the denoiser role
   instead (see [Checkpoint composition](#checkpoint-composition-base-repo---transformer-weights-path)).
2. ~~Text encoder architecture~~ — **resolved**: confirmed 16.4 GB / 8B
   Qwen3-class embedder from actual repo file sizes, not T5-XXL+CLIP-L.
3. **RTX 4060 host** is not currently part of this layout (not present in
   the Tailscale node list at time of writing — `tailscale status` showed no
   entry for it).
4. **Flux support for `--disagg-role`**: confirmed the flag exists and
   accepts `{monolithic,encoder,denoiser,decoder,server,denoising}` via
   `sglang.multimodal_gen.runtime.launch_server --help` on this install.
   Still not verified end-to-end against real Flux.2-klein weights across
   both hosts — blocked on the FP8 repo's gated-access approval (see below).
5. **End-to-end run**: not yet done. Base repo components (~0.2 GB) are
   downloaded on the 4080; the FP8 transformer download is blocked pending
   HF access approval. The Spark side (encoder + head) has not been touched
   at all — no shell access to `gx10-cbc5` from this session, so those two
   processes still need to be launched manually there using the commands
   above.

## Verification

Confirmed by installing `mooncake-transfer-engine` in an isolated venv and
calling `TransferEngine.initialize()` directly on the RTX 4080 host:

```python
from mooncake.engine import TransferEngine
engine = TransferEngine()
ret = engine.initialize("localhost:12345", "P2PHANDSHAKE", "tcp", "")
# ret == 0 (success)
# log: "No RDMA devices found, check your device installation" (non-fatal warning)
# log: "TcpTransport: listen on port 15623"
```

Note: importing `mooncake.engine` initially failed with
`ImportError: libibverbs.so.1: cannot open shared object file` — the compiled
extension links against the InfiniBand verbs userspace library unconditionally,
even for TCP-only usage. Installing `libibverbs1` (via `apt`, no RDMA hardware
required) resolved the import.

Then confirmed the `MOONCAKE_PROTOCOL` env var by reading SGLang's source
directly (`sglang/srt/distributed/device_communicators/mooncake_transfer_engine.py`
and `sglang/srt/environ.py:442`) rather than relying on docs, since earlier
web research had produced a stale/incorrect claim (an old RFC issue,
[sgl-project/sglang#19512](https://github.com/sgl-project/sglang/issues/19512),
was mistakenly read as "not implemented" when the feature had since shipped).

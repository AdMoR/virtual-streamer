---
name: video-reference-assets
description: Retrieve image references (character identity images, location images) and audio references (character voice samples) from the REST API, and turn their MinIO storage keys into downloadable/playable URLs. Use when asked to fetch, list, view, download, or inspect a character's identity photos/voice samples, a location's image, or any other binary asset stored via the API.
---

# Retrieving image and audio references from the API

References (identity images, voice samples, location images) are **not**
served as raw bytes from their own endpoints. The pattern everywhere in this
API is: metadata endpoints return **storage keys** (paths inside the MinIO
bucket), and a separate presign endpoint turns a key into a temporary
downloadable URL.

`scripts/vsctl.py` wraps both steps; `vsctl <cmd>` below means
`uv run python scripts/vsctl.py <cmd>` (`--api` / `VS_API_URL` default
`http://localhost:8000`). See [[video-generation-cli]] for the full CLI reference.

## 1. Character references (images + voice)

`GET /api/v1/characters/{character_id}` (`vsctl call get-character -p
character_id=ID`) returns a `Character` object
(`virtual_streamer/video_server/models.py`) with the reference fields:

- `identity_images: List[str]` — MinIO keys under `identity_images/{character_id}/...`,
  used as first-frame conditioning images for video generation.
- `voice_samples: List[VoiceSample]` — each has `sample_storage_path` (MinIO
  key under `audios/...`) and `transcript` (text of what's spoken in the
  sample), used for talking-head TTS/voice cloning.
- `video_clip_path: Optional[str]` — an optional representative clip
  (`clips/...`).

`GET /api/v1/characters` / `vsctl call list-characters` returns all of the
above for every character (`limit` query param, default 100).

Source: `virtual_streamer/api/low_level/characters.py:166-221`.

## 2. Location and visual-detail references (image)

`GET /api/v1/locations/{location_id}` (`vsctl call get-location -p
location_id=ID`, or `vsctl call list-locations`) returns a location with an
`image_path` field (single MinIO key) — see
`virtual_streamer/api/low_level/locations.py:24`. Same presign step as
below to view it.

`GET /api/v1/visual-details/{detail_id}` (and list) similarly returns
`image_path` + `label` for reusable prop/logo reference sheets —
`virtual_streamer/api/low_level/visual_details.py`.

## 3. Seed-hunt candidate video/audio

Generated takes (not uploaded references, but binary assets fetched the same
way) come from `vsctl call list-candidates -p story_id=STORY -p
scene_id=SCENE`; each candidate's response already includes a presigned
`video_url` — no separate presign call needed for those.

## 4. Turning a storage key into a URL

`GET /api/v1/storage/presign?key=KEY[&bucket=BUCKET]` →
`{"url": "..."}` (`virtual_streamer/api/low_level/storage.py:14-34`). Works
for any key regardless of which endpoint it came from (identity image, voice
sample, video clip, candidate asset).

```bash
vsctl call presign -p key=identity_images/Fred/photo1.jpg
# => {"url": "http://.../minio/BUCKET/identity_images/Fred/photo1.jpg?X-Amz-..."}
```

To download straight to a local file in one step (presign + GET), use the
built-in shortcut instead of doing it by hand:

```bash
vsctl fetch identity_images/Fred/photo1.jpg          # -> ./photo1.jpg
vsctl fetch audios/Fred/sample1.wav ./fred_voice.wav
```

## Full example: dump every reference for a character

```bash
vsctl call get-character -p character_id=Fred > fred.json
python3 - <<'PY'
import json
d = json.load(open("fred.json"))
print("identity images:", d["identity_images"])
print("voice samples:", [(v["sample_storage_path"], v["transcript"]) for v in d["voice_samples"]])
PY
# then fetch whichever keys are wanted:
vsctl fetch identity_images/Fred/photo1.jpg
```

## In-process (Python) access, no HTTP hop

If you're writing code that runs inside the API/pipeline process (an agent,
a script under `virtual_streamer/`) rather than calling the REST API,
skip HTTP and use the same singletons the endpoints use directly:

```python
from virtual_streamer.utils.entity_repository import get_entity_repository
from virtual_streamer.utils.minio_client import get_storage_client

repo = get_entity_repository()
character = await repo.get_character("Fred")
# character["identity_images"]  -> ["identity_images/Fred/photo1.jpg", ...]
# character["voice_samples"]    -> [{"sample_storage_path": "audios/Fred/s1.wav", "transcript": "..."}]

storage = get_storage_client()
await storage.download_file(character["identity_images"][0], "/tmp/ref.jpg")
url = storage.get_url(character["voice_samples"][0]["sample_storage_path"])  # presigned link
```

This is exactly the pattern `story_to_video.py` uses to pull identity images
and voice samples as scene-generation conditioning inputs (identity images →
Stable Diffusion `image_edit` refs; `voice_samples[0]` → TTS/voice-cloning
reference audio), and what `scene_reference_sheet.py`'s
`select_character_views()` uses to build a multi-angle reference sheet from
`labeled_images` (falling back to `identity_images`).

## Notes

- Keys are opaque MinIO paths (`identity_images/`, `audios/`, `clips/`
  prefixes) — never assume a filesystem layout beyond the prefix convention
  used at upload time (same file, `create_character`/`update_character` in
  `characters.py`).
- Presigned URLs point at the internal `minio:9000` host; browser apps must
  rewrite that host to `/minio` so nginx proxies with the correct `Host`
  header and preserves the SigV4 signature (see `storage.py` docstring) —
  `vsctl fetch`/`vsctl call presign` already do this correctly, only matters
  if you're constructing requests by hand from a browser context.
- Uploading new references (not covered here) is multipart
  (`voice_files`, `identity_files` form fields on `POST /api/v1/characters`
  or `POST /api/v1/characters/{id}/identity-images`) — easiest through
  `apps/creation_interface.html` rather than raw curl.

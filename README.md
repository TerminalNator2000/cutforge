# CutForge Video Studio (v2.4.0)

A local, CLI-first, deterministic **generative + capture + composite + assembly** video studio with a SQLite-backed **Voice & Avatar Bank / Character Registry** and a local browser **Capture Studio UI**.

CutForge extends the deterministic v1/v1.1 assembly engine with a guarded script-generation pipeline (v2.0), a validated SQLite Character Registry (`bank/bank.db`, v2.1/v2.2), a native CLI webcam/microphone **Capture** engine (v2.3.0), a local browser **Capture Screen** with a live viewfinder and Record button (v2.3.1), and 3-layer **Composite** scenes that place a keyed presenter inside a scene behind an optional alpha foreground plate (v2.4.0).

```
cutforge ui --project project.json                # open local Capture UI (http://127.0.0.1:8765/)
cutforge capture --list-devices                   # enumerate local cameras & microphones
cutforge capture --project project.json           # record clips/take-001.mp4 (+ provenance sidecar)
cutforge bank import bank/bank.example.json       # seed SQLite registry (bank/bank.db)
cutforge bank check                               # daily asset probe, TTS chain & frame check
cutforge generate request.json [--provider gemini|claude|mock]
  -> <request>.draft/ (request.json, script-plan.json, script.md, asset-plan.md, generation-report.json, status.json)
cutforge approve <draft>                          # required human gate (no bypass)
cutforge compile <draft>                          # -> compiled/project.json (+ chapters.txt for training)
cutforge build project.json                       # deterministic v1/v1.1 pipeline, unchanged
```

## Safety Guarantees

- **No hand-typed durations:** CutForge never accepts or uses a `"duration"` field in project JSON, generation requests, or LLM script plans. `target_minutes` only sizes script word counts (~130–150 wpm); every runtime, card window, caption offset, and YouTube chapter timestamp is probed directly via `ffprobe`.
- **Mandatory human approval gate:** `generate` writes `status.json` with `{"state": "draft"}`. `compile` refuses any unapproved draft with a non-zero exit and writes nothing. There is no `--auto` bypass.
- **Gender / voice guard:** Before any provider call, CutForge verifies that `presenter.gender` (including `female_defender`) and `voice.gender` do not conflict. Mismatched pairs error immediately.
- **Secrets hygiene:** API keys are read strictly from environment / provisioned headers, never hardcoded, never written to any draft or report file, and redacted (`[REDACTED]`) from error output.
- **Restart-safe segment cache & atomic outputs:** Per-segment SHA-256 caching in `<project>.cache/`, `.tmp` → probe-verify (`±0.5s`) → atomic `os.replace`, `-nostdin -y` on every `ffmpeg` call, and sequential encodes for small VMs.
- **Anti-loop discipline (loop-guard):** `check`, `probe`, and `build` mechanically warn on overlapping clip reuse or segments stretched past unique motion.

## Requirements

- Python 3.10+ (standard library only — LLM HTTP calls use stdlib `urllib`, zero external SDKs)
- [Pillow](https://python-pillow.org/) (`pip install pillow`)
- `ffmpeg` and `ffprobe` on `PATH`
- Liberation Sans fonts (`LiberationSans-Bold.ttf`, `LiberationSans-Regular.ttf`; Linux `fonts-liberation`), or set `CUTFORGE_FONT_DIR` / `CUTFORGE_FONT_BOLD` / `CUTFORGE_FONT_REGULAR`

## Generative Studio Workflow (v2.0)

### 1. Provider Configuration

| Provider | Flag | Auth Environment Variable | Model Override Env | Default Model |
| --- | --- | --- | --- | --- |
| **Gemini** *(default)* | `--provider gemini` | `GEMINI_API_KEY` (fallback `GOOGLE_API_KEY` or `GEMINI_ACCESS_TOKEN`) | `CUTFORGE_GEMINI_MODEL` | `gemini-4-hydrogen` |
| **Claude** *(alternate)* | `--provider claude` | `ANTHROPIC_API_KEY` | `CUTFORGE_CLAUDE_MODEL` | `claude-sonnet-4-6` |
| **Mock** *(offline/tests)* | `--provider mock` | *(none required)* | *(none)* | `cutforge-mock-v2` |

Optional base URL overrides for proxies or local stub testing: `CUTFORGE_GEMINI_BASE_URL`, `CUTFORGE_CLAUDE_BASE_URL`.
All HTTP calls enforce 30s connect / 120s read timeouts and retry once on HTTP 5xx.

### 2. Templates & Validation Rules

Editable per-template system prompts live in `cutforge/gen/prompts/<template>.md`:

- **`training`** (`cutforge/gen/rules_training.py`):
  - Enforces structure: title (`title_card`) → learning objectives → task chapters (each ending in a checkpoint/summary) → closing with next steps.
  - Every procedural step segment must show UI (`screen_recording`, `screenshot`, or `title_card`).
  - Card themes map automatically: `warning` → `red`, `summary`/`checkpoint` → `green`, default → `bluegreen`. Step cards are numbered per chapter at compile time.
  - `compile` synthesizes narration via existing `cutforge.narration`, probes every segment, and emits YouTube-formatted `chapters.txt` (`00:00 Title`, …) from probed starts.
- **`behind-the-mask`** (`cutforge/gen/rules_btm.py`):
  - Enforces exactly 5 chapters in locked order: `Cyber Threats & Attacks`, `Government Warnings` (empty only when `government_warnings == "none_found"`), `War Reports`, `Earthquakes`, `Positive / Good Vibes`.
  - Story segments require `severity` 1–5 (`>= 3` ⇒ `headline_card` with `source_name` + `source_url`; `< 3` ⇒ `globe` or `host_clip`) and `globe_marker` with section-locked `marker_theme`.
  - Anti-loop: no `host_clip` or `globe` segment over 22 words; adjacent segments must vary `treatment_hint` so compiled projects pass loop-guard with zero warnings.
  - Lane purity: `youtube.description_draft` and `youtube.tags` are validated against the blocked-terms config block in `cutforge/gen/prompts/behind-the-mask.md`.
- **`short`** & **`reel`**: vertical `1080x1920` variants (`short` enforces single-story scope, calm/composed host prompt with one measured gesture, source credit, anti-loop, and lane purity).

On validation or JSON parse failure, `generate` performs **one repair retry** sending the exact errors back to the same provider, then fails loudly and saves `validation-errors.json` in the draft folder.

### 3. Worked Generation Examples (`templates/`)

Schemas live in `schemas/generation-request.schema.json` and `schemas/script-plan.schema.json`.
Worked requests live in `templates/`:

```bash
# Training example (use --provider mock offline, or omit --provider for default Gemini)
python3 -m cutforge generate templates/training_example.request.json --provider mock
# Review templates/training_example.request.draft/script.md and asset-plan.md
python3 -m cutforge approve templates/training_example.request.draft --by "reviewer"
python3 -m cutforge compile templates/training_example.request.draft --tts-cmd "<your tts template>"
python3 -m cutforge check templates/training_example.request.draft/compiled/project.json
python3 -m cutforge build templates/training_example.request.draft/compiled/project.json

# Behind the Mask example
python3 -m cutforge generate templates/behind_the_mask_example.request.json --provider mock
python3 -m cutforge approve templates/behind_the_mask_example.request.draft --by "reviewer"
python3 -m cutforge compile templates/behind_the_mask_example.request.draft
```

Generated-card visuals (`title_card`, `headline_card`) are rendered automatically into `compiled/generated_assets/` using CutForge's PIL card renderer. Missing file visuals are never invented — they are flagged `"asset_missing": true` in `compile-report.json` and surfaced by `cutforge check`.

## Voice & Avatar Bank & Character Registry (v2.1 / v2.2)

### System of Record: `bank/bank.db`

- **SQLite (`bank/bank.db`, Python stdlib `sqlite3`) is the system of record.** The database is created automatically on first use of any `cutforge bank` command (override path via `--db` or `CUTFORGE_BANK_DB`).
- **JSON is import/export only.** `generate` and `compile` resolve `presenter_id` **exclusively** from `bank/bank.db` and never read `bank/bank.json`. If the database is missing when a request names `presenter_id`, CutForge fails loudly and instructs you to run the seed import.
- **Seed import (9 worked pairs):**
  ```bash
  python3 -m cutforge bank import bank/bank.example.json
  ```
  Uncast `TO CONFIRM` voices import with `voice_id = NULL` (never invented or guessed) and cannot be selected until casting is completed with `bank set-voice`. The two `behind-the-mask` pairs import with `canon = 1`; all other pairs import with `canon = 0`.

### Character Registration & Lifecycle Commands

```bash
# Register a new character from flags or a pair JSON file (validated atomically before writing)
python3 -m cutforge bank add-character --from character.json
python3 -m cutforge bank add-character \
  --id presenter-alex --name "Alex Rivera" --gender female --avatar-kind presenter \
  --lanes training,reel --voice avocado_v2:voice_123 --voice-gender female \
  --voice-name "Clear Studio" --accent "American English" \
  --asset front=bank/assets/presenter-alex/front.mp4 --rule "neutral studio framing"

# Compatibility alias for single-pair JSON registration
python3 -m cutforge bank add pair.json

# Assign or replace a primary voice (runs TTS reachability + gender consistency checks)
python3 -m cutforge bank set-voice btm-female-defender --voice avocado_v2:voice_f1 --voice-gender female

# Inspect active records (--all includes retired) and full character detail (including fallback approvals)
python3 -m cutforge bank list [--all]
python3 -m cutforge bank show btm-masked-host

# Daily pre-production check: probe assets, verify TTS + approved fallbacks, extract check frames
python3 -m cutforge bank check [--id btm-masked-host] [--tts-cmd "<tts template>"]

# Retire (kept in DB for audit, hidden from list, refused by generate/compile)
python3 -m cutforge bank retire presenter-alex

# Export / import JSON snapshots (portability & audit; includes retired records)
python3 -m cutforge bank export --out bank/bank.json
python3 -m cutforge bank import bank/bank.json [--update]
```

### Registration, Pair Lock & Fallback Rules

- **Add-time validation:** Rejects invalid/duplicate slug IDs (retired IDs are never recycled), case-insensitive duplicate names, missing/unprobeable assets (except `avatar_kind: none`), unreachable primary or fallback TTS voices, gender mismatches (including cross-record voice-ID gender conflicts), and invalid accent tags. Failed registrations write nothing.
- **Canon gate:** Registering a character with lane `behind-the-mask` via `add-character` requires explicit `--canon` (or `"canon": true`). Show canon is deliberate, never a default.
- **Pair lock:** Generation requests name `"presenter_id"` instead of raw voice + presenter. Specifying a conflicting raw `voice` or `presenter` alongside `presenter_id` fails immediately. `compile` re-checks the DB record before writing `project.json`.
- **Fallback approval discipline:** If a character's primary voice is unreachable during `bank check` or generation, a fallback voice may be used **only** if both `approved_by` and `approved_on` are recorded and its `scope` covers the lane. Unapproved fallbacks are inert data; if no approved fallback is reachable, generation holds (non-zero exit, nothing rendered).

## Webcam Capture Module (v2.3)

Record local webcam video and microphone audio directly into a CutForge project as standard H.264/AAC MP4 takes — never cropped or stretched during capture (framing stays in `visual_treatment` at build time), never run in the background, and always written atomically with probe verification.

### Capture Commands

```bash
# List detected cameras and microphones with 1-based selection numbers
python3 -m cutforge capture --list-devices

# Record interactively (press Enter or Ctrl-C to stop) into <project_dir>/clips/take-001.mp4
python3 -m cutforge capture --project my_episode.json --countdown 3

# Record a fixed-length take choosing camera #1 and mic #2 at 1920x1080 @ 30fps
python3 -m cutforge capture --project my_episode.json --camera 1 --mic 2 --resolution 1920x1080 --fps 30 --duration 5

# Exercise the full capture path with no physical webcam (synthetic testsrc2 + 440 Hz tone)
python3 -m cutforge capture --project my_episode.json --test-source --duration 5
```

- **Sequential take naming:** `--project` writes to `<project_dir>/clips/take-001.mp4`, `take-002.mp4`, … and never overwrites an existing take.
- **Native-mode fallback:** If a camera rejects the requested resolution/fps (default `1920x1080@30`), Capture retries once using the camera's native mode and records the actual probed dimensions/fps in both terminal output and the sibling `<take>.capture.json` provenance sidecar.
- **Graceful finalize & live indicator:** Capture prints a `[REC LIVE]` banner for the entire take. Stopping with Enter or Ctrl-C sends `q` to `ffmpeg` so the MP4 `moov` atom finalizes cleanly; every take is staged to `.tmp`, probe-verified, and atomically renamed (or fails loudly leaving `.tmp` for inspection).

### Presenter-Take Workflow (Record → Segment → Build)

A captured take works simultaneously as a segment's visual clip and its `narration_audio` (picture and recorded voice together):

```json
{
  "id": "presenter_intro",
  "narration_audio": "clips/take-001.mp4",
  "caption_text": "Welcome back to today's walkthrough.",
  "visual": { "source": "clips/take-001.mp4", "mode": "stretch" },
  "visual_treatment": { "crop": "tight_center", "zoom": { "mode": "push_in", "rate": 0.08 } },
  "theme": "bluegreen",
  "cards": [{ "start": 0.5, "end": 4.0, "lines": ["PRESENTER TAKE", "Recorded directly via cutforge capture"] }]
}
```

When `cutforge build` runs on that project, the build report (`.report.json` and `.report.txt`) automatically reads `clips/take-001.capture.json` and records the take's capture provenance (source file, camera, microphone, backend, actual resolution/fps, and timestamp) under each segment.

### Local Capture Studio UI — the Record Button (v2.3.1)

Because CutForge was CLI-only through v2.3.0, v2.3.1 adds a self-contained local web UI (`cutforge/capture_ui.py`, Python stdlib `http.server.ThreadingHTTPServer` bound strictly to `127.0.0.1`, zero external dependencies) wired directly over `cutforge/capture.py`:

```bash
# Open Capture Studio with a project pre-loaded (or omit --project to pick one in the UI)
python3 -m cutforge ui --project my_episode.json --port 8765
# Equivalent alias:
python3 -m cutforge capture --ui --project my_episode.json
```

- **Preview path implemented (§3 Option 1 — Browser Viewfinder + Engine Recorder):** The page uses `navigator.mediaDevices.getUserMedia` + Web Audio API (`AnalyserNode`) for the live camera viewfinder and real-time microphone level meter, displaying a plain local-privacy notice before the first preview. The **Capture engine (`cutforge/capture.py` `CaptureSession`) still owns all recording and graceful finalization via `ffmpeg`** so takes written from the UI are format- and probe-identical to CLI takes. On single-owner camera OS backends (Windows DirectShow / Linux V4L2), the browser releases its viewfinder lock right as `ffmpeg` claims the camera for recording.
- **No-project guard:** When no project is open, the Record button is disabled (and `/api/capture/start` rejects requests) with a plain-language prompt and project selector.
- **Take list & non-destructive Retake:** Every project take (`take-001`…) is tracked in `<project_dir>/clips/takes.json` with duration, resolution, a thumbnail frame (`clips/.thumbs/take-NNN.png`), and **Keep**, **Retake** (marks the old take `superseded` without deleting its file, then starts a fresh take), **Delete** (requires explicit confirmation and preserves the high-water mark so deleted take numbers are never reused), and **Add to Project** actions.
- **Mid-take exit safety:** Leaving the Capture view (`pagehide`) or switching projects triggers `/api/capture/exit`, which finalizes any in-progress take through the exact same `finalize_capture_session` / `_send_graceful_stop` path used by the CLI.
- **End-to-end presenter workflow:** Open project in `cutforge ui` → select camera/mic/resolution → Enable Live Preview → click **RECORD** (3-2-1 countdown) → click **STOP RECORDING** → review take (**Keep** / **Retake** / **Delete**) → click **Add to Project** → run `cutforge build my_episode.json`.

### Platform Notes & Known Limitations

- **Windows (`dshow`):** Uses `ffmpeg -list_devices true -f dshow -i dummy`. Both classic section-header and modern inline `(video)`/`(audio)` DirectShow formats are parsed; devices whose OS privacy settings block access may appear as `(none)` and are skipped.
- **macOS (`avfoundation`):** Uses `ffmpeg -f avfoundation -list_devices true -i ""`. Screen-capture pseudo-devices (`Capture screen N`) are excluded; macOS requires camera/microphone permissions for the terminal app.
- **Linux (`v4l2` + `pulse`/`alsa`):** Uses `v4l2-ctl --list-devices` (falling back to `/sys/class/video4linux`) for cameras and `pactl list short sources` (falling back to `arecord -l`) for microphones; PulseAudio `.monitor` loopback sources are excluded.
- **Device naming differences:** Device display names vary across OS backends and drivers; using the 1-based numbers from `--list-devices` avoids OS-specific raw device strings.
- **Scope note:** Webcam + microphone capture only (no screen capture, live streaming, virtual camera, or in-capture effects). In this repository tree, tests 1–29 are the pre-existing baseline suite (tests 31–36 cover Capture; `project_voice` / test 30 from the separate v1.2 voice-restore branch is not present in this tree, so capture provenance is attached directly to each `SegmentReportEntry` in `.report.json` and printed in `.report.txt`).

## Composite — Put the Presenter in the Scene (v2.4)

A **composite segment** places a presenter take shot against a solid-color backdrop inside a three-layer scene and renders it through the exact same CutForge pipeline (treatments, cards, captions, caching, verification frames, and reports).

> **Solid-backdrop requirement (plainly stated):** CutForge Composite uses classic `ffmpeg` chroma keying (`chromakey` + `despill`), **not** AI background removal. The presenter take **must** be shot against a single, evenly lit solid-color backdrop (green screen, blue screen, or an explicit hex color). Avoid shadows, uneven hotspots, or clothing matching the backdrop color.

### 1. Three-Layer Stack (back to front)

1. **`background` (required):** Image or video plate filling the frame. Shorter video plates loop (`background_mode: "loop"`, default), longer video plates trim to the segment's probed narration duration, and images hold (`"still"`).
2. **`presenter` (required):** Video take of the presenter against a solid-color backdrop (including kept takes recorded with `cutforge capture` / Capture UI — no conversion step). Keyed, despilled, scaled, and placed over `background`.
3. **`foreground` (optional):** Image plate **carrying an alpha channel** (e.g. RGBA PNG of a command-vehicle window frame, cockpit bezel, or desk edge), scaled to the project canvas and layered in front of the presenter. Supplying a foreground image without an alpha channel is a hard validation error naming the file.

Headline cards (`cards`), captions (`SRT`), and `visual_treatment` (crop, zoom, speed, mirror) apply on top of the composited scene through the existing segment pipeline.

### 2. Schema & Parameters

```json
{
  "id": "command_brief",
  "narration_audio": "audio/command_post_narration.wav",
  "visual": {
    "kind": "composite",
    "composite": {
      "background": "clips/battlefield_fixture.mp4",
      "background_mode": "loop",
      "presenter": "clips/presenter_fixture.mp4",
      "foreground": "clips/vehicle_frame_fixture.png",
      "key": {
        "color": "0x00FF00",
        "similarity": 0.25,
        "blend": 0.08,
        "despill": true
      },
      "placement": {
        "anchor": "center",
        "scale": 1.0
      }
    }
  },
  "theme": "amber",
  "cards": [{ "start": 0.5, "end": 5.5, "x": 150, "y": 82, "lines": ["MOBILE COMMAND POST"] }]
}
```

- **Keying (`key`):**
  - `color`: `"green"` (`0x00FF00`), `"blue"` (`0x0000FF`), or 6-digit hex (`"0xRRGGBB"` / `"#RRGGBB"`).
  - `similarity` (`(0.0, 1.0]`, default `0.25`): color match radius for `chromakey`.
  - `blend` (`[0.0, 1.0]`, default `0.08`): edge softness feathering.
  - `despill` (boolean, default `true` for green keys): runs `ffmpeg` `despill` to suppress backdrop color fringe on edges.
- **Placement (`placement`):**
  - `anchor`: `"center"` (default), `"left_third"`, `"right_third"`, or `"custom"` (requires numeric `x`, `y`).
  - `scale` (`(0, 4.0]`, default `1.0`): presenter height relative to the canvas height (preserving aspect ratio).
  - Placements that put the presenter completely outside the canvas frame fail validation loudly.
- **Caching & Reporting:** All layer file hashes, `background_mode`, keying settings, and placement parameters are folded into the segment SHA-256 cache key. Build reports (`.report.json` / `.report.txt`) record a per-segment `composite` summary (layers, key, placement) while leaving non-composite project reports unchanged.

### 3. Command Post Walkthrough (`examples/command_post.json`)

```bash
python3 examples/make_fixtures.py
python3 -m cutforge check examples/command_post.json
python3 -m cutforge build examples/command_post.json
python3 -m cutforge frames examples/command_post.json
```

Inspect the extracted PNGs in `examples/Command Post Composite Demo.frames/` to verify all three layers (vehicle frame border, keyed presenter inside the window, and looping tactical battlefield behind) plus the headline card overlay.

### 4. Known Scope Boundaries (v2.4)

- Classic chroma keying only (no AI person segmentation or backdrop-free removal).
- No motion tracking, 3D camera moves, live keying during webcam capture, or multi-presenter composites.
- Unreadable presenter files, missing alpha on foreground plates, malformed key colors, or off-frame placements fail loudly and never fall back to an un-keyed take.

## Assembly CLI Commands (v1 / v1.1, unchanged)

```bash
python3 -m cutforge check examples/zelle_mini.json
python3 -m cutforge probe examples/zelle_mini.json
python3 -m cutforge build examples/zelle_mini.json [--only seg1,seg2] [--skip-web] [--crossfade]
python3 -m cutforge frames examples/zelle_mini.json
python3 -m cutforge insert examples/zelle_mini.json --after hook --segment newseg.json
```

### Pluggable TTS Template

Segments using `narration_text` synthesize audio via a command template configured by (in priority order):
1. CLI `--tts-cmd "..."`
2. Project JSON `"tts_cmd"`
3. Environment variable `CUTFORGE_TTS_CMD`
4. Default: `/opt/hatch/bin/tts speak --voice {voice} --speed {speed} --text-stdin --output {out}`

## Worked Assembly Examples (`examples/`)

Generate deterministic fixtures once:

```bash
python3 examples/make_fixtures.py
```

1. **Zelle Mini Episode (`examples/zelle_mini.json`)** — 16:9 (`1280x720`, 109.20s across three 36.0s pre-recorded WAVs + `caption_text`, 6 cards, `loop`/`still`/`stretch`):
   ```bash
   python3 -m cutforge check examples/zelle_mini.json
   python3 -m cutforge build examples/zelle_mini.json
   ```
2. **DI Invitation Reel (`examples/di_reel.json`)** — Vertical (`1080x1920`, 25.00s cut-map narration across 5 short segments ≤ 5.0s with multi-angle treatments and zero loop-guard warnings):
   ```bash
   python3 -m cutforge check examples/di_reel.json
   python3 -m cutforge build examples/di_reel.json
   ```
3. **Command Post Composite Demo (`examples/command_post.json`)** — 16:9 (`1280x720`, 6.00s 3-layer composite scene placing a green-screen presenter take over a looping 3.0s battlefield plate and behind an RGBA vehicle-interior frame plate with a headline card):
   ```bash
   python3 -m cutforge check examples/command_post.json
   python3 -m cutforge build examples/command_post.json
   python3 -m cutforge frames examples/command_post.json
   ```

## Running Acceptance Tests

```bash
python3 tests/run_all.py
```

Runs all 46 acceptance tests completely offline (synthetic media + mock provider + local stub HTTP server + throwaway SQLite DBs):
- **Tests 1–6 (`tests/test_acceptance.py`, unmodified):** v1 core suite (240.84s Zelle rebuild, 60s splice, mid-render kill/restart, no-hand-duration, multi-error check, audio treatment/TTS/probe/`--only`/`--crossfade`/frames/fonts).
- **Tests 7–12 (`tests/test_v1_1_acceptance.py`, unmodified):** v1.1 Anti-Loop suite (`caption_text`, visual treatments + cache, shipped Zelle example, cut-map phrase timings, loop-guard Detectors A & B, vertical DI reel).
- **Tests 13–19 (`tests/test_v2_0_acceptance.py`, unmodified):** v2.0 Generative Studio suite (training end-to-end + `chapters.txt`, BTM 5-chapter + severity + anti-loop + zero loop-guard warnings, approval gate enforcement, provider contract tests against local stub HTTP server + single repair retry, gender/voice guard, secrets hygiene).
- **Tests 20–22 (`tests/test_v2_1_bank.py`):** v2.1 Voice & Avatar Bank suite (seed registry validation + named failures for gender mismatch / missing asset / unapproved active fallback, fallback discipline hold vs approved fallback recording, `presenter_id` pair lock + compile).
- **Tests 23–29 (`tests/test_v2_2_registry.py`):** v2.2 SQLite Character Registry suite (add → persist → restart → selectable, invalid voice rejected with zero DB trace, gender mismatch & cross-record conflict rejected, duplicate ID / case-insensitive name rejected, retire lifecycle, export/import round-trip + 9-pair seed import, canon gate enforcement).
- **Tests 31–36 (`tests/test_v2_3_capture.py`):** v2.3 Capture suite (DirectShow/AVFoundation/V4L2 device-list parsing, cross-platform ffmpeg command construction, `--test-source` end-to-end probe, sequential `take-001`/`take-002` non-overwrite naming, mid-record interrupt safety, and presenter-take project build + capture provenance in build report).
- **Tests 37–41 (`tests/test_v2_3_1_capture_ui.py`):** v2.3.1 Capture UI suite (UI-backend device enumeration contract, Record action engine wiring, TakeRegistry keep/retake-supersede/delete + confirmation + non-reusable take numbers, no-project guard, and mid-take view-exit finalize via the shared engine).
- **Tests 42–49 (`tests/test_v2_4_composite.py`):** v2.4 Composite suite (pixel-verified chroma keying + despill, 3-layer stack order with alpha foreground plate, cache-key sensitivity across key/placement/layer inputs, strict validation errors without fallback, background loop & trim duration handling, Capture `TakeRegistry` take compositing + `visual_treatment` compatibility, shipped `examples/command_post.json` end-to-end build & frame check, and non-composite v2.3.1 report-shape parity).

# CutForge Video Studio (v2.18.0)

A local, CLI-first, deterministic **Live Edit + Simple Studio + prompt-to-movie + hybrid local/cloud generative AI + capture + composite + measured-geometry speaking shots + long-form studio + assembly** video studio with a SQLite-backed **Voice & Avatar Bank / Character Registry** (asset integrity verification + designated-model locks) and a Family-Standard local browser **CutForge Studio UI** (Videos, Record, Presenters & Voices, Settings, with opt-in Tailscale tailnet access).

CutForge extends the deterministic v1/v1.1 assembly engine with a guarded script-generation pipeline (v2.0), a validated SQLite Character Registry (`bank/bank.db`, v2.1/v2.2), a native CLI webcam/microphone **Capture** engine (v2.3.0), a local browser **Capture Screen** with a live viewfinder and Record button (v2.3.1), 3-layer **Composite** scenes (v2.4.0), **Long-Form Prompt-to-Video & Webcam Studio** supporting 15-minute webcam-incorporated videos and multi-hour prompt-driven videos (30-minute baseline, scaling cleanly to 2+ hours, v2.5.0), an in-app **Preview Player + Export Dropdown** with direct downloads and guarded YouTube Data API v3 upload (v2.5.0), a single-source protected **14-pair Voice & Avatar Bank** with an **Add Avatar/Character** UI flow and built-in webcam capture (v2.6.0), offline **Speaking Shots** with plate-driven mouth animation and a calibrated hard-fail speaking verification check (v2.7.0), **Prompt-to-Movie** turning a single premise into a finished verified film (v2.8.0), **Project Delete/Trash/Restore, Settings → API Keys, No-Silent-Fallback Provider Enforcement, Bank-from-Clip, and Portable Bank Backups** (v2.9.0 / v2.9.1), opt-in token-gated **Tailscale Access for the Studio** (v2.10.0), **Hybrid Local-First Generative AI** supporting zero-API-key **Ollama**, **LM Studio**, and **ComfyUI** (v2.11.0), first-class **AMD Cloud & Google Cloud (Vertex AI)** providers (v2.12.0), **Plate Screening, Bank Integrity Verification, Measured-Geometry Speaking Shots, and Designated-Model Lock** (v2.13.0 / v2.13.1), and **Live Edit + Simple Studio** governed by the Family Standard and Content Neutrality (v2.14.0), plus **Reliable Local Ollama Qwen Discovery & `cutforge model check`** (v2.14.1), and **Home Card Delete / Undo / Recently Deleted & Same-Screen Play Overlay** (v2.14.2) backed by a **Unified Play + Download Finished-Video Finder & `cutforge videos check`** (v2.14.3), plus a **Parameter-Keyed Segment Render Cache** (v2.14.4) that keys every cached segment render to its duration and full zoom-ramp parameters (start/end/span/anchor) so a render made for one window can never be silently reused for another, plus a **Video Style Selector** (v2.15.0): a clearly labeled **Video style** switch (**Realistic** | **Animation**) in Simple Studio's new-video flow and in every video's workspace. The per-project `style` field defaults to `realistic` (legacy projects load unchanged), is stamped into the project record, generation metadata, and build report alongside the provider/model stamps, directs generated plates (realistic keeps today's photorealistic prompt word-for-word; animation appends a clean cel-shaded animation directive), and is part of the segment render cache key so styles can never share cached renders or plates. The **Presenter Pipeline** (v2.16.0) moves presenter quality from per-episode build scripts into CutForge itself: **measured-geometry enforcement** (a caller-supplied lip line is checked against the plate measurement and refused with `RegistrationMismatch` when it disagrees — rendering always proceeds on the measured line), **bank performance profiles** (`full` | `printed-mask` | `covered-mouth`) driving procedural performance motion (head sway, nods, breathing, blinks) with numerically verified warp-locks (locked-zone displacement exactly 0.0; a presenter with no profile fails closed, never a silent still plate), **blocking per-segment gates** inside the build (speaking motion, an independent darkening-profile positional check against the measured seam, face-motion SSIM, drift, lock integrity, performance presence) with bounded auto-repair — assembly never receives an unverified presenter segment — a **golden regression corpus** (`cutforge check --golden`) encoding the five real failure cases (CERN registration, Shy-class long line, Cyborg loud line, Ep. 11 cache keying, hinge/tuft screening), and **staged resumable builds** (`cutforge build --resume`) whose manifest names stages (scan → script → voices → shots → gates → assembly), the failure point, and the resume point. The **Envelope Shaping** fix (v2.16.1) retunes the speaking driver's mouth-openness envelope, which a 2026-12-15 measurement across Eps. 12+13 proved exact on TIMING (lag 0 frames on 44/44 segments) but wrong on SHAPE: a **linear amplitude map** replaces the dynamics-compressing `norm ** 0.72` power curve (driver 1.0 → full open, mid values proportional instead of pegged), a **silence floor** snaps sub-threshold openness to a true 0.0 so the mouth fully closes in pauses, **faster asymmetric attack/release plus a transient-emphasis lead** restores syllabic edges, and the fabricated 3.2 Hz rhythm modulation is removed; a sixth golden case (`sync_shape`, with a pre-fix shaping replica as its negative control) locks the measured shape in. The **Darkening-Profile Delta** fix (v2.16.2) corrects the WS3 darkening gate to profile the reference-vs-peak darkening DELTA (closed-mouth reference frames vs speech-peak frames) instead of absolute peak darkness: on plates carrying permanently dark sub-mouth features (the banked Cyborg plate's jaw hardware and neck struts), the absolute profile argmaxed on the hardware (y=368px) and false-failed a correct render; the delta cancels static features and argmaxes on the seam band (y=317px on the same render, measured 2026-12-15 during the White House fence minis), matching the hardened mouth-gate doctrine that the profile is a reference-vs-peak measurement. The **Center-Locked Zoom** fix (v2.17.0) replaces every output-resolution zoompan push-in/pull-out in the visual filter chain with a center-locked supersampled zoom — zoompan runs only at ×4 project resolution, followed by a lanczos downscale — after Mark caught residual zoom drift in Behind the Mask Ep. 14 (2026-12-16): the Dec 12 affine QC had proven the zoompan center formulas right, but zoompan's integer-pixel crop quantization at native/1.25× resolution stepped unevenly frame to frame, and episode build scripts hand-rolled zoompan outside the core entirely. An animated-crop mechanism and a scale-eval mechanism were both measured and rejected on the production ffmpeg build before the supersampled mechanism shipped with patch-track affine acceptance numbers (worst center drift 0.393px/4s, worst anchor offset 6.3px, against the old recipe's 1.222px/4s and anchor 607.6). The **Presenter Zoom Integrity Gate** (v2.18.0) closes the gap the center-locked zoom's acceptance never measured — a presenter's FACE under a zoom: after the 2026-12-18 fake-interview mini shipped push-ins whose decomposed desk-surface drift passed while the host's face grew 5–12% inside every segment, snapped back at every cut, and warped on a tight-crop segment (Mark caught it at his gate; the piece was burned down under the standing patch-the-code rule), any segment carrying a banked presenter (`presenter_id` on the segment or the project) that receives a zoom is now face-tracked through its treated render before assembly may receive it — the bank-registered mouth geometry expanded to the face box is template-tracked at five points along the ramp, with the presenter's own performance sway measured in the untreated source and compensated out — and delivery BLOCKS unless the zoom is a clean, centred, isotropic ramp: measured face scale tracks the nominal ramp (median error ≤0.03), anisotropy trend ≤0.025, face centre stays on the centre-locked radial path inside the standing 2px/4s drift budget, the ramp may not change face scale faster than 4%/s, and an untrackable face fails closed. A companion **presenter cut-continuity gate** runs at assembly over every pair of adjacent same-presenter segments and blocks when the face scale jumps more than 10% across a cut — the ramp-sawtooth and tight-crop punch-in (a ~1.5x face) can no longer pass as a sequence of individually nominal segments.

```
cutforge movie plan "make a movie about AI-driven cyborgs taking over the world" --tier trailer
  -> drafts/movie_<slug>/ (movie-plan.json, movie-plan.md, request.json, status.json)
cutforge movie cast <draft> <char_id> --pair <bank-pair-id>   # cast or --voice-only
cutforge approve <draft>                                      # mandatory human gate (no bypass)
cutforge movie compile <draft>                                # -> compiled/project.json
cutforge build <draft>/compiled/project.json                  # master + web + SRT + movie report
cutforge check <draft>/compiled/project.json                  # speaking + cycle-offset SSIM + fallback honesty
cutforge ui --project project.json                            # open local Studio UI (http://127.0.0.1:8765/)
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

## Voice & Avatar Bank & Character Registry (v2.1 / v2.2 / v2.6)

### System of Record: `bank/bank.db` & Single-Source Seed Protection

- **SQLite (`bank/bank.db`, Python stdlib `sqlite3`) is the system of record.** The database is created automatically on first use of any `cutforge bank` command or Studio UI startup (override path via `--db` or `CUTFORGE_BANK_DB`).
- **Single canonical seed (`bank/bank.example.json` — currently 14 pairs):** There is exactly ONE canonical seed file holding all 14 banked pairs (the original 9 + `presenter-cyborg-mark`, `presenter-efficiency-female`, `presenter-judge-female`, `presenter-failed-report-female`, and `presenter-russian-male`). Windows packaging stages a byte-identical copy directly from `bank/bank.example.json` via `packaging/windows/stage_seed.py`.
- **Seed initializes — never overwrites:** Seeding populates an empty registry, and upgrades may insert only newly introduced seed IDs absent from the database. Starting, upgrading, or reinstalling CutForge against a populated registry changes **zero** existing pairs (no user additions removed, no edits reverted).
- **JSON is import/export only.** `generate` and `compile` resolve `presenter_id` **exclusively** from `bank/bank.db` and never read `bank/bank.json`.
- **Manual seed import (all 14 canonical pairs):**
  ```bash
  python3 -m cutforge bank import bank/bank.example.json
  ```
  Uncast `TO CONFIRM` voices import with `voice_id = NULL` (never invented or guessed) and cannot be selected until casting is completed with `bank set-voice` or in the Bank UI. The two `behind-the-mask` pairs import with `canon = 1`; all other pairs import with `canon = 0`.

### Add Avatar/Character in the Studio UI (`Bank` Tab — v2.6)

Open `cutforge ui` and switch to the **Bank** tab (no project needs to be open) to inspect every banked pair, run `bank check`, edit existing pairs, or click **+ Add Avatar/Character**:

- **Identity & Notes:** Enter a unique **Name**, gender, lanes (with explicit canon gate for `behind-the-mask`), optional accent, and free-text **Role / Lane Notes** (signature traits such as accent rules that must never drift).
- **Voice (locked-pair rule — never guessed):**
  - Pick from the app's **known voice catalog**, OR
  - Leave as **TO CONFIRM** (saved `INCOMPLETE`), OR
  - Enter a voice ID manually — always stored flagged **`UNVERIFIED`** and **`INCOMPLETE`** until verified by **Test Voice** (TTS synthesis check) or an explicit **Confirm Voice** action in the UI.
- **Avatar — three sources:**
  1. **Record from webcam** — uses the exact same Capture engine (`cutforge/capture.py`) and local viewfinder/mic meter scoped to the character, with countdown, graceful finalize, non-destructive **Retake** (previous take marked `superseded`, file preserved), and a scrubbable player to **Use Current Frame as Avatar** or **Use Take Video as Avatar**. Footage stays 100% local inside `bank/assets/<character_id>/` so the pair is portable across all projects.
  2. **Upload an image** from disk (PNG/JPG/WebP saved into `bank/assets/<character_id>/front.png`).
  3. **Leave as TO CAST** — saves honestly as `INCOMPLETE (missing: avatar TO CAST)` and cannot be selected for production until completed.
- **Computed Completeness & Safe Delete:** A pair displays **`COMPLETE`** only when both a confirmed voice and a verified avatar (or `avatar_kind: none`) are present; otherwise it displays **`INCOMPLETE`** naming each missing piece in both the Bank UI and `cutforge bank check`. Deleting a pair requires explicit confirmation and is **refused** (with the referencing project named) if any existing project references that pair.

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

## Speaking Shots — Lip-Synced Character Segments & Hard-Fail Check (v2.7)

> **Rule:** *If a character presents on camera, the segment is a speaking segment; if his mouth doesn't move, the build does not pass.*

### 1. Speaking Segment Schema & Modes

Mark any standard image/video or composite segment with `"speaking": true` and a banked `"presenter_id"` (or inherit top-level `"presenter_id"`):

```json
{
  "id": "cohost_briefing",
  "speaking": true,
  "presenter_id": "presenter-cyborg-mark",
  "narration_audio": "audio/line.wav",
  "caption_text": "Welcome back to today's briefing.",
  "visual": { "source": "clips/cyborg_plate.png", "mode": "still" },
  "theme": "blue"
}
```

- **Plate-driven mode (`speaking_mode: "auto"` on still plates or `"plate"`):** Runs 100% offline using Python stdlib + Pillow + `ffmpeg` (zero model downloads or external services). Extracts the narration's audio RMS energy envelope and animates only the stored jaw/mouth region — mouth opens with speech energy, closes cleanly at pauses, subtle and composed with no performative head motion. The rendered clip feeds directly into CutForge's single existing treatment, composite, caption, and card pipeline.
- **Passthrough mode (`speaking_mode: "auto"` on video clips or `"passthrough"`):** Accepts a real recorded speaking video clip as-is; `cutforge check` still verifies that the mouth moves across speech.

### 2. Mouth Box & Missing-Box Refusal

Each speaking character pair stores a relative **mouth box** `(x, y, w, h)` in `[0.0, 1.0]` inside the SQLite bank (round-tripped in `bank export` / `bank import` and editable in the Studio UI **Bank → Add/Edit Avatar/Character** modal):

```bash
# Set a character's relative mouth box (x, y, width, height in [0.0, 1.0])
python3 -m cutforge bank set-mouth-box presenter-cyborg-mark 0.38,0.62,0.24,0.12
```

If a speaking segment references a banked pair with **no `mouth_box`** (and `mask_frozen` is false), both `cutforge check` and `cutforge build` **refuse with a hard error naming the segment and pair** — CutForge never silently renders a frozen mouth.

### 3. The Mask Exception (`mask_frozen: true`)

Printed-mask hosts whose mouths are frozen by design (such as `btm-masked-host` and `promo-di-host` in `bank/bank.example.json`) carry `"mask_frozen": true` on their bank record. Segments using a mask-frozen pair render as standard narration-over-plate and are automatically exempt from the speaking-shot mouth-motion check.

### 4. Calibrated Hard-Fail Check (`cutforge check`)

For every non-exempt speaking segment, `cutforge check` uses the narration's audio energy envelope to sample mouth-region crops across speech-active moments and pauses, normalizes each crop to `64×48` grayscale, and measures peak pairwise **Mean Absolute Difference (MAD, 0–255 scale)** on the mouth crop (`mouth_mad`) plus excess motion above a same-size rigid non-mouth face anchor (`excess_mad = mouth_mad - anchor_mad`).

- **Pass thresholds (calibrated against plate-driven vs frozen-plate fixtures):** `mouth_mad >= 3.5` **and** `excess_mad >= 2.0`.
- **Hard fail (exit non-zero, never a warning):** If the mouth region is static across speech (such as a frozen still plate or a static video clip mislabeled as speaking), `cutforge check` **fails** with an error naming both the segment and the banked character pair.

## Long-Form Prompt-to-Video & Webcam Studio (v2.5)

Create complete **15-minute videos incorporating your workstation webcam recording** or **long-form prompt-driven videos of any length** (30-minute baseline, scaling cleanly to **2 hours / 120 minutes** and beyond), using either the **CutForge Studio web UI** or the **CLI**.

### 1. Capabilities & Guardrails

- **`longform` template (no hard time cap):** 15–30 minutes is the baseline; multi-hour targets (e.g., `60` or `120` minutes) scale chapter count, segment count, and default `size_cap_mb` automatically. Long-form real LLM requests (`> 6` min) automatically run **2-stage chaptered generation** (outline pass → per-chapter segment passes) so 15-minute, 30-minute, and 2-hour scripts never truncate against single-response token ceilings.
- **Workstation webcam as presenter clips under AI/TTS narration:** Pass any recorded webcam take (`--webcam clips/take-001.mp4` or select a kept take in the Studio UI). CutForge weaves recurring `webcam_clip` beats across chapters using probed clip bounds, advancing start offsets, and diversified anti-loop treatments while AI/TTS narration drives the full audio track cleanly.
- **Dual visual engine (`--visual-gen local|gemini`):**
  - `local` *(default, 100% offline)*: Renders full-frame studio `title_card`, structured bullet `slide_card`, and focal `callout_card` visuals with varied Ken Burns motion (zero missing assets, zero loop-guard warnings).
  - `gemini` *(opt-in when `GEMINI_API_KEY` is set)*: Generates canvas-fitted PNG visual plates via Gemini Interactions API (`gemini-nano-banana-2.1`, `POST /v1beta/interactions`), SHA-256 cached in `compiled/generated_assets/` with strict secret redaction.
- **Built-in offline Windows SAPI TTS (`cutforge tts-speak`):** Zero-install local voice synthesis on Windows (`System.Speech`) usable directly via `--tts-cmd` or automatically inside the Studio web UI when `CUTFORGE_TTS_CMD` is not set.
- **Human approval gate preserved:** Every prompt-generated draft still requires explicit approval (`cutforge approve` or clicking **2. Approve Draft** in the UI) before compiling and building.

### 2. CLI Examples

```bash
# A) Record from workstation webcam, then generate a 15-minute video incorporating the webcam clip
python3 -m cutforge capture --project studio.json
python3 -m cutforge generate --prompt "Explain practical workstation security and backup drills." \
  --title "Workstation Security Briefing" --minutes 15 --webcam clips/take-001.mp4 \
  --visual-gen local --provider gemini
python3 -m cutforge approve "Workstation Security Briefing.request.draft"
python3 -m cutforge compile "Workstation Security Briefing.request.draft" \
  --tts-cmd "python -m cutforge tts-speak --voice {voice} --speed {speed} --output {out}"
python3 -m cutforge build "Workstation Security Briefing.request.draft/compiled/project.json"

# B) Generate a 30-minute baseline or 2-hour (120-minute) video purely from a prompt (optional: --visual-gen gemini)
python3 -m cutforge generate --prompt "Deep dive on deterministic video pipelines and reliability." \
  --title "Reliability Deep Dive" --minutes 120 --visual-gen local --provider gemini
```

A worked 15-minute request template ships at `templates/longform_webcam_example.request.json`.

### 3. Studio Web UI (`cutforge ui`)

Open `python3 -m cutforge ui` and switch to the **Prompt Studio** tab (or click **Use in Prompt Studio** on any kept take in the Capture tab):
1. Enter your **Title**, **Prompt**, **Target Length** (presets for `15 min`, `30 min`, `60 min`, `120 min`, or any custom length in minutes), optional **Webcam Recording**, **Provider**, **Visuals (`local` / `gemini`)**, and **Narration Voice**.
2. Click **1. Generate Draft** to inspect the full chaptered script and estimated runtime.
3. Click **2. Approve Draft**, then **3. Compile & Build Video** to render the final `.master.mp4`, `.srt`, `chapters.txt`, and build report.

## Preview & Export (v2.5)

Watch completed builds or individual rendered segments directly inside CutForge Studio, download exact output files, or upload directly to YouTube via the YouTube Data API v3 — **preview never re-encodes, export never re-encodes.**

### 1. In-App Preview Player

- Open the **Preview & Export** tab in `cutforge ui`. Every completed build output (`.web.mp4` and `.master.mp4`) and every rendered segment clip in `<project>.cache/segments/` has a **Preview** button backed by one reused native browser `<video controls>` element.
- **HTTP Range streaming:** `/api/preview/file` serves MP4 files with full RFC 9110 byte-range responses (`200`, `206 Partial Content` with exact `Content-Range`, and `416`), enabling instant play/pause, scrub/seek, elapsed/total time, volume, and fullscreen with standard browser controls.
- **Project-confined & read-only:** The backend serves only files inside the open project folder (any path traversal outside the project is refused with HTTP `403`). Missing files display a plain "file not found" state rather than a hung spinner. Preview never modifies, renames, or re-encodes files, and prior outputs remain playable even while another build is running.

### 2. Export ▾ Dropdown

One **Export ▾** control sits in the Preview & Export bar. It stays disabled with an explanatory tooltip until at least one build output exists, then offers:

1. **Download — Web encode** *(default download)* — downloads `<title>.web.mp4` as-is with `Content-Disposition: attachment` (no zipping, no re-encode).
2. **Download — Master** — downloads `<title>.master.mp4` as-is with `Content-Disposition: attachment` (no zipping, no re-encode).
3. **Upload to YouTube…** — opens the guarded YouTube upload flow.

### 3. Connecting & Uploading to YouTube

CutForge never ships or hardcodes Google OAuth client secrets. You connect your own Google Cloud OAuth 2.0 client once per machine:

1. In [Google Cloud Console](https://console.cloud.google.com/), create or select a project and enable **YouTube Data API v3**.
2. Configure the OAuth consent screen and create an **OAuth 2.0 Client ID** (*Web application*) with Authorized Redirect URI:
   ```
   http://127.0.0.1:8765/api/youtube/oauth/callback
   ```
   *(If you run `cutforge ui --port <PORT>`, add that matching port's callback URL as well.)*
3. In CutForge Studio → **Preview & Export** → **Export ▾** → **Upload to YouTube…**, enter your **Client ID** and **Client Secret**, save them, and click **Connect YouTube**.
4. Authorize your channel in the browser window. Once connected, CutForge displays the connected channel name and a **Disconnect** control. Until a channel is connected, zero YouTube upload API requests are sent.

#### Upload Defaults & Guardrails

- **Web encode first:** Uploads `<title>.web.mp4` by default. If only `<title>.master.mp4` exists, CutForge falls back to the master with an explicit notice in the dialog.
- **Pre-upload metadata:** Prefills `title`, `description`, and `tags` from the project/episode metadata, lets you pick an optional playlist from your channel, and checks **Upload English captions (.srt)** by default whenever a matching `.srt` file exists.
- **Visibility always defaults to Unlisted:** Every new upload resets visibility to **Unlisted** (you can explicitly choose `Private`, `Unlisted`, or `Public` per upload; `Public` is never remembered across uploads).
- **Mandatory confirmation gate:** Before any bytes leave your workstation, CutForge shows a confirmation screen listing the exact file, file size, channel, title, and visibility. The backend enforces a single-use `confirmation_token` and rejects unconfirmed upload calls.
- **Resumable upload, cancel, and plain errors:** Uses YouTube Data API v3 resumable uploads with live byte progress and a **Cancel** button that aborts the remote upload session. Quota limits, expired/revoked auth (with a **Reconnect** prompt), network drops, and cancellations surface plain-language error states and never report success or a watch URL.

> **Token-Locality Rule:** Your Google OAuth client credentials and access/refresh tokens are stored **only** in your local OS application-data folder (`%LOCALAPPDATA%\CutForge\credentials\` on Windows, `~/Library/Application Support/CutForge/credentials/` on macOS, `~/.local/share/cutforge/credentials/` on Linux; overridable via `CUTFORGE_APP_DATA_DIR` for tests). They are **never** written to project folders, the repository, build reports, or upload logs, and are structurally excluded from exported project archives.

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

## Prompt-to-Movie (v2.8.0)

Turn a single natural-language premise into a finished, verified film — story, cast, moving visuals, banked voices with moving mouths, scene music beds mixed to `−16 LUFS`, captions, and end credits — with human approval before expensive generation starts.

### Five-Stage Pipeline

1. **Story (`cutforge movie plan`)** — Natural-language premise + optional parameters (`--tier`, `--tone`, `--aspect`, `--provider gemini|claude|mock`) produces a validated **Movie Plan** (`movie-plan.json` + human-readable `movie-plan.md`) containing logline, acts/scenes, per-scene shared `environment_prompt` and `music_intent`, per-shot visual prompts, dialogue/narration, character list, and a verified **`generation_estimate`** (acts, scenes, shots, motion vs still counts, speaking shots, dialogue lines per character, render stages). No hand-typed `duration` field is ever accepted.
2. **Casting (`cutforge movie cast`)** — Matches plan characters against `bank/bank.db`. Exact active banked pairs with locked voices cast cleanly; unmatched characters remain **`UNCAST`** (never improvised, voices never guessed). Humans can assign a bank pair (`--pair <bank-pair-id>`), add a new character via the Voice & Avatar Bank (`cutforge bank add` or Studio UI), or approve as `--voice-only --pair <bank-pair-id>`. Plans with any `UNCAST` on-screen character refuse to compile.
3. **Visuals (`cutforge movie compile`)** — Locks ONE character reference plate per on-screen character (reused across every scene for continuity), paints scene-shared environments, and generates **genuine moving per-shot video clips by default** (non-repeating camera pan/parallax motion). Falls back to still-with-drift ONLY when motion generation fails/is unavailable — and **every still fallback is explicitly recorded by scene and shot in `project.json` and the build report**.
4. **Audio** — Dialogue uses each character's banked voice; on-camera dialogue shots compile as **v2.7.0 Speaking Shots** (`speaking: true`, animated mouths verified by `verify_speaking_motion`); per-scene music intent resolves to a low-mix stereo ambient bed (`−22 dB`) under speech; final episode mix loudnorms once to **`−16 LUFS`** (`loudnorm=I=-16:TP=-1.5:LRA=11`).
5. **Assembly & Verification (`cutforge build` / `cutforge check`)** — Compiles to an ordinary CutForge `project.json` (title card + story shots + end credits built from the cast list + captions SRT) rendered through the restart-safe per-segment cached pipeline. `cutforge check` enforces loop-guard, v2.7.0 speaking-shot motion, caption coverage on every dialogue/narration shot, **cycle-offset SSIM** (`>= 0.88` loop territory fails hard), scene-boundary SSIM change, and **still-fallback disclosure honesty** (any undisclosed fallback or count mismatch fails hard).

### Length Tiers & Approval Gate

| Tier | Max Runtime | Intended Scope |
| --- | --- | --- |
| `trailer` | `<= 1 min` | Teaser / high-impact hook (2–4 scenes) |
| `short` | `<= 5 min` | Complete short story (3–8 scenes) |
| `short_film` | `<= 15 min` | Multi-act short film (5–16 scenes) |
| `episode` | `<= 25 min` | Full episodic installment (8–24 scenes) |

- **Longer works:** One-shot feature-length requests (`--tier feature`) are explicitly rejected — assemble longer works act-by-act (one approved Movie Plan per act).
- **Unbypassable approval gate:** `movie plan` writes `status.json` with `{"state": "draft"}`. Both `cutforge movie compile` and `cutforge compile` refuse unapproved plans with zero bypass flags or environment shortcuts. Run `cutforge approve <draft>` (or `cutforge movie approve <draft>`) after inspecting `movie-plan.md` and its `generation_estimate`.
- **Still-fallback disclosure rule:** Still fallbacks are never hidden. If a shot falls back to a still-with-drift, it is listed in `movie.still_fallbacks` and `movie_report.still_fallbacks` by `scene_id`, `shot_id`, `segment_id`, and `reason`. Suppressing or mismatching that count fails `cutforge check` with an error.

### Worked Example — Cyborg Takeover Prompt

```bash
# 1. Plan (Mock LLM offline demo; omit --provider mock to use Gemini default)
cutforge movie plan "make a movie about AI-driven cyborgs taking over the world" \
  --tier trailer --aspect 16:9 --provider mock --out-dir drafts/cyborg_movie

# 2. Inspect generated Movie Plan, casting table & generation_estimate
#    -> drafts/cyborg_movie/movie-plan.md
#    -> Title: IRON CONSENSUS: The Cyborg Takeover
#    -> 1 Act, 2 Scenes (Subterranean AI Core — 03:14 UTC; Orbital Defense Deck — Dawn),
#       4 Shots (4 motion, 0 planned stills, 2 speaking shots: Cyborg Mark + Female Defender)
#    -> Cast: char_narrator -> btm-masked-host, char_cyborg_mark -> presenter-cyborg-mark,
#             char_defender -> btm-female-defender (confirm voice + mouth_box in bank)

# 3. Approve plan (mandatory human gate)
cutforge approve drafts/cyborg_movie

# 4. Compile -> Build -> Verify
cutforge movie compile drafts/cyborg_movie
cutforge build drafts/cyborg_movie/compiled/project.json
cutforge check drafts/cyborg_movie/compiled/project.json
```

## Project Delete, Provider API Keys, Bank-from-Clip & Bank Backup (v2.9.0)

### 1. Project Delete, Trash & Restore (UI + CLI Parity)

Manage projects safely via the **Manage / Delete** modal in the Studio UI or via `cutforge project`:

```bash
cutforge project list                                                   # active + trashed projects
cutforge project delete <name> --confirm --confirm-name <name>          # soft-delete -> _trash/<name>-<ts>/
cutforge project restore <trash-id>                                     # restore intact (byte-identical)
cutforge project purge <trash-id> --confirm --confirm-name <name>       # permanent delete (trashed only)
```

- **Two-step safeguard:** Deleting shows every target (project file, segment cache, renders, total size), warns and lists any other workspace projects referencing its assets, and requires typing the exact project name (`--confirm --confirm-name` on CLI). No single-call delete path exists.
- **Soft delete first:** Moves the project into `<workspace>/_trash/<project>-<timestamp>/`. **Restore** brings it back byte-identical. **Permanent delete** works only on already-trashed items with its own name-match confirmation.
- **Refusals & audit log:** Refuses deletion while a build is actively running on the project. Every trash, restore, and permanent delete is recorded with name, path, and timestamp in `<workspace>/_cutforge_ops.log` (redacted — never contains API keys).

### 2. Settings → API Keys & No-Silent-Fallback Provider Rule

Manage keys for **Gemini**, **Claude (Anthropic)**, **ChatGPT (OpenAI)**, and **Muse** (with optional custom **Base URL**) in the Studio UI **Settings → API Keys** tab or via CLI:

```bash
cutforge config check                                       # CONFIGURED / NOT CONFIGURED + source (never prints keys)
cutforge config set-key gemini --key-stdin                  # save key to local Settings secrets store
cutforge config set-key muse --key-stdin --base-url https://...
cutforge config test-key gemini                             # one minimal real API request (plain-language pass/fail)
cutforge config remove-key gemini                           # remove stored Settings key
```

- **Storage location & leak prevention:** Stored strictly outside project folders and outside the repo tree in the OS-local CutForge user data directory (`%LOCALAPPDATA%\CutForge\provider_keys.json` on Windows; `~/Library/Application Support/CutForge/provider_keys.json` on macOS; `~/.local/share/cutforge/provider_keys.json` on Linux, `0600` owner-only permissions; overridable via `CUTFORGE_APP_DATA_DIR`). Displayed masked to at most the last 4 characters (`••••••••1234`), and automatically redacted from all drafts, project files, build reports, logs, and exports.
- **Precedence:** Environment variables (`GEMINI_API_KEY` / `GOOGLE_API_KEY` / `GEMINI_ACCESS_TOKEN`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `MUSE_API_KEY` / `MUSE_BASE_URL`) override stored Settings keys. Settings and `config check` report each provider's effective source (`from environment` / `from Settings` / `not configured`).
- **No silent fallback:** Selecting a real provider without a valid configured key (or whose Test Connection fails) refuses immediately with a named error pointing at Settings and creates **no draft**. The `mock` provider runs **only when explicitly selected**, stamps **`MOCK DRAFT`** in its header, and records `is_mock: true`. Every real generation stamps its actual provider and model in the draft header and build report.

### 3. Bank from Video Clip & Bank Voice from Audio

Bank a character/voice pair from one local video clip (or voice-only reference from audio) in the **Bank** tab or via CLI:

```bash
cutforge bank add-from-clip clip.mp4 --name "Field Correspondent" --gender female
cutforge bank add-voice-from-audio sample.wav --name "Radio Host" --gender male
```

- **What it extracts (honest framing):** CutForge does **not** train or fine-tune any AI model. *Bank from clip* samples frames offline (stdlib + Pillow + ffmpeg), ranks frontal sharp face candidates for you to pick, lets you drag-confirm the **mouth box** (v2.7.0 speaking shots), trims leading/trailing silence from the speech track into a clean WAV voice reference with measured duration & loudness, and records provenance (`source: clip`, filename, SHA-256).
- **Refusal cases:** Faceless clips refuse and create **no pair**; silent or no-audio clips bank face-only as **`INCOMPLETE`** naming voice missing; audio-only files create a voice-only **`INCOMPLETE`** pair naming avatar/face missing.

### 4. Portable Bank Registry Backup (Export / Import)

Protect the Voice & Avatar Bank against accidental loss or regressions via **Export Bank** / **Import Bank** in the Bank tab or via CLI:

```bash
cutforge bank backup-export --out cutforge-bank-backup.zip
cutforge bank backup-import cutforge-bank-backup.zip
```

Export writes a self-contained ZIP containing `registry.json`, `manifest.json` (with per-asset SHA-256 hashes), and all referenced local assets. Import is strictly **adds-only** (never overwrites existing pair IDs) and reports added, skipped, and restored-asset counts.

### v2.9.1 Hotfix
- **Settings → API Keys render fix & UI smoke tests:** Extracted canonical shared UI helpers (`escapeHtml`, `fmtClock`, `fmtBytes`) into `/static/ui-utils.js` (`cutforge/ui_utils.py`, loaded before page scripts across CutForge Studio), fixed the missing `escapeHtml` (and latent `fmtClock`) reference errors, and added headless-DOM UI smoke + XSS escaping tests (Tests 91–92).

## Tailscale Access (v2.10.0)

Allow a trusted collaborator on your private **Tailscale** tailnet to reach your local CutForge Studio (projects, bank, generation, settings) without exposing the app to your LAN or the public internet.

- **Off by default:** Out of the box, CutForge Studio binds strictly to `127.0.0.1:8765`. Localhost behavior is unchanged in every respect.
- **Tailnet-address-only binding (never `0.0.0.0`):** When **"Allow access from my Tailscale network"** is enabled in **Settings → Tailscale Access** (or for a single session via `cutforge ui --tailscale`), Studio listens on **two exact interfaces only**: `127.0.0.1` and this host's detected Tailscale IPv4 address (`100.64.0.0/10`), on the same port (default `8765`). Binding `0.0.0.0` or any LAN address is forbidden by policy (`TailscaleConfigError`).
- **Detection honesty:** If Tailscale access is enabled while Tailscale is stopped or no `100.64.0.0/10` address is present on the host, Studio stays localhost-only and Settings states plainly: *"Tailscale access is on, but no Tailscale address was found on this machine — is Tailscale running?"*
- **Per-install remote-access token (tailnet alone is not the lock):**
  - Enabling Tailscale access for the first time generates a cryptographically random token (`>= 32` characters), shown **once** on the local Settings screen with a Copy button.
  - Only a salted PBKDF2-HMAC-SHA256 hash is stored on disk (`%LOCALAPPDATA%\CutForge\tailscale_access.json` on Windows, `0600` on POSIX) — never plaintext, never inside project folders, bank databases, build reports, logs, or exported ZIPs.
  - Requests arriving on the tailnet listener without a valid `HttpOnly; SameSite=Lax` session cookie receive a token-entry prompt at `/` and **HTTP 401** on every API endpoint. Requests via `127.0.0.1` never require a token.
  - **Regenerate** replaces the hashed token and immediately invalidates all active remote sessions. **Revoke** turns remote access off, clears the token hash, kills sessions, and closes the tailnet listener.
  - **Localhost-only control:** Remote sessions get the full Studio (API keys remain masked identically to local) but are refused (**HTTP 403**) from viewing, toggling, regenerating, or revoking Tailscale remote-access settings.
  - Every remote session start logs timestamp and source tailnet IP (`REMOTE_SESSION_START`) to `<workspace>/_cutforge_ops.log` — never any token material.
- **Transport security note (no in-app TLS):** CutForge serves plain HTTP over the Tailscale interface because Tailscale's **WireGuard** tunnel encrypts and authenticates all traffic end-to-end between tailnet peers (the same trust boundary as tailnet SSH/file access). No public internet exposure (Tailscale Funnel, port forwarding, or relay) is supported.

### How a Collaborator Connects

1. On the host machine, open CutForge Studio locally at `http://127.0.0.1:8765/`, switch to **Settings**, and enable **"Allow access from my Tailscale network"** (or run `cutforge ui --tailscale`).
2. Copy the shown URL (`http://<100.x.y.z>:8765`) and the **one-time remote-access token** and share them privately with your collaborator.
3. On the collaborator's machine (joined to the same Tailscale network), open `http://<100.x.y.z>:8765` in a browser, paste the token into the unlock form, and click **Unlock CutForge Studio**.

## Hybrid Local-First Generative AI (v2.11.0)

Run CutForge's full generative pipeline — **scripts, Prompt-to-Movie plans, image plates, and AI video clips** — locally with **zero API keys and zero per-token fees**, while keeping optional Cloud API providers (Gemini, Claude, ChatGPT, Muse) available whenever you configure a key.

- **Local Script & Movie Plan LLMs (zero API keys):**
  - **Ollama** (`--provider ollama`, default `http://127.0.0.1:11434`): auto-detects installed models via `/api/tags` and calls `/api/chat` with structured JSON output (`format: "json"`). Install from https://ollama.com and pull a model (e.g. `ollama pull qwen2.5:14b` or `ollama pull qwen2.5:7b`).
  - **LM Studio** (`--provider lmstudio`, default `http://127.0.0.1:1234`): auto-detects loaded models via `/v1/models` and calls `/v1/chat/completions`. Install from https://lmstudio.ai, load a chat model, and start the Local Server.
- **Local AI Images & Video via ComfyUI (zero API keys):**
  - **ComfyUI** (`--visual-gen comfyui` for scripts/long-form plates; `--motion-backend comfyui` for Prompt-to-Movie video clips; default `http://127.0.0.1:8188`).
  - **Image Plates:** works out of the box with any checkpoint in `ComfyUI/models/checkpoints` (built-in standard txt2img API graph) OR any custom ComfyUI API-format workflow JSON using `{{PROMPT}}`, `{{NEGATIVE_PROMPT}}`, `{{WIDTH}}`, `{{HEIGHT}}`, `{{SEED}}`, `{{CHECKPOINT}}` placeholders. Results are SHA-256 cached so rebuilds are instant.
  - **Video Clips:** supply any ComfyUI API-format video workflow JSON (Wan 2.1, LTX-Video, AnimateDiff, CogVideoX, SVD) with `{{PROMPT}}`, `{{REF_IMAGE}}`, `{{WIDTH}}`, `{{HEIGHT}}`, `{{FRAMES}}`, `{{SEED}}`. When an on-screen character is cast in Prompt-to-Movie, CutForge automatically uploads their locked bank reference plate via `POST /upload/image` for cross-scene continuity. If any shot fails video generation, it falls back honestly to a still plate disclosed in `movie_report`.
- **Hybrid Routing Modes (`Settings → Local AI` or `cutforge config set-routing`):**
  - `local_first` *(default)*: Studio automatically selects a running local LLM (`ollama` → `lmstudio`) and local `comfyui` visuals when available, or uses your configured Cloud API keys otherwise.
  - `local_only` / `cloud_only`: pin Studio defaults to local-only or cloud-only providers.
  - **No silent fallback preserved:** Selecting an offline local runtime or an unconfigured cloud provider always refuses loudly with actionable setup instructions and creates **no draft** (never falls back to `mock`).
- **Settings API Key fix for Gemini Visual Plates:** `cutforge/gen/visual_gen.py` now reads Gemini keys saved in **Settings → API Keys** (`resolve_provider_key("gemini")`) in addition to `GEMINI_API_KEY`.

```bash
cutforge config local-check                                                     # probe Ollama, LM Studio & ComfyUI
cutforge config set-local ollama --url http://127.0.0.1:11434 --model qwen2.5:7b
cutforge config set-local comfyui --url http://127.0.0.1:8188 --video-workflow ./wan_api.json
cutforge config set-routing local_first                                         # local_first | local_only | cloud_only
cutforge movie plan "AI-driven cyborgs take over the orbital relay" --provider ollama
cutforge movie compile drafts/movie_... --motion-backend comfyui
```

## Cloud Providers: AMD Cloud & Google Cloud (v2.12.0)

Local (Ollama / LM Studio) remains the default on every fresh install. **AMD Cloud** and **Google Cloud** are opt-in first-class providers used **only when explicitly selected** — with the exact same no-silent-substitution, secrets-store-only, and approval-gate rules.

- **AMD Cloud (`--provider amd-cloud`):**
  - Standard remote **OpenAI-compatible** chat-completions contract (`/v1/chat/completions` + `/v1/models`) — works with Ollama, vLLM, or any OpenAI-compatible server running on your AMD Developer Cloud instance without any proprietary SDK.
  - **Fields (Settings → API Keys / Cloud Providers or `cutforge config set-cloud amd-cloud`):** Base URL (`AMD_CLOUD_BASE_URL`), Model (`AMD_CLOUD_MODEL`), and optional API Key (`AMD_CLOUD_API_KEY`, stored in the local secrets store only when present, masked to the last 4 characters).
  - **Test Connection:** probes `GET {base_url}/v1/models` and reports reachable + discovered model names, or a plain unreachable message naming the base URL.
  - **Pre-generation header:** `Generating with: AMD Cloud · <model> — your AMD Developer Cloud instance`.
- **Google Cloud (`--provider google-cloud`, Vertex AI):**
  - Separate from the existing Gemini AI Studio provider (`--provider gemini`), targeting Vertex AI's regional/global `generateContent` endpoint (`/v1/projects/{project}/locations/{location}/publishers/google/models/{model}:generateContent`).
  - **Fields (Settings → API Keys / Cloud Providers or `cutforge config set-cloud google-cloud`):** Project ID (`GOOGLE_CLOUD_PROJECT`), Location (`GOOGLE_CLOUD_LOCATION`, e.g. `us-central1` or `global`), Model (`GOOGLE_CLOUD_MODEL`, e.g. `gemini-2.5-flash`), and API Key (`GOOGLE_CLOUD_API_KEY` / `VERTEX_API_KEY`, secrets store only, masked to the last 4 characters).
  - **Test Connection:** runs a minimal authenticated probe against the configured project/location/model and reports plain-language success or failure (bad key, unknown project, or model unavailable in that location — zero raw dumps).
  - **Pre-generation header:** `Generating with: Google Cloud · <model> — Vertex AI, project <id>`.
- **Refusal & no silent substitution:** Selecting `amd-cloud` or `google-cloud` when unconfigured or unreachable refuses immediately with a plain message naming what is missing, how to fix it, and alternative providers you can choose manually — it never swaps to another provider or `mock`.

```bash
cutforge config set-cloud amd-cloud --url http://<amd-host>:8000 --model qwen3-32b
cutforge config set-cloud google-cloud --project my-gcp-proj --location us-central1 --model gemini-2.5-flash --key-stdin
cutforge config test-key amd-cloud
cutforge config test-key google-cloud
cutforge generate request.json --provider amd-cloud
cutforge generate request.json --provider google-cloud
```

## Plate Screening, Bank Integrity, Measured-Geometry Speaking Shots & Model Lock (v2.13.0)

v2.13.0 codifies four production-verified quality gates directly into `cutforge check`, `cutforge bank check`, and the plate-driven speaking-shot renderer:

### 1. Plate Screening in `cutforge check`
- **What it catches:** Before accepting animation on any speaking plate, `cutforge check` scans the sub-lip region below the measured lip line for discrete dark, mouth-scale geometry — whether organic (e.g., a dark beard tuft below the lower lip on a flesh plate) or mechanical (e.g., a dark slotted jaw hinge at chin level on a cyborg plate). Material and texture are ignored; geometry and contrast below the lip line are what articulate as a second mouth.
- **Fixture-proven threshold:** Regions below `min(108, chin_ref - 36)` luminance with mouth-scale dimensions (`18%–140%` of mouth width, `>= 3%` of mouth area), at least `30` luminance units of surrounding contrast drop, and lighter chin surface below them (excluding continuous dark collars/necks) are flagged. Proven by calibration fixtures in `tests/plate_fixtures/`: `sub_lip_tuft.png` (FAIL), `slotted_jaw_hinge.png` (FAIL), and known-good plates (`banked_clean_flesh.png`, `banked_clean_cyborg.png`, `banked_open_mouth.png` — PASS).
- **Hard-FAIL & visual evidence crops:** Any flagged plate causes `cutforge check` to exit non-zero, naming the segment, pair ID, plate filename, and flagged region coordinates. Every check writes marked full-face evidence crops to `<project_dir>/<safe_title>.check_evidence/`:
  - `<seg_id>_plate_screen.png` — full-face crop with measured mouth box (green), lip line (cyan), jaw-hardware boundary (amber), and any flagged regions (red).
  - `<seg_id>_speaking_peak1_t*.png`, `<seg_id>_speaking_peak2_t*.png`, `<seg_id>_speaking_closed_t*.png` — full-face crops sampled from the rendered clip at the audio energy envelope's peak jaw-drop moments plus one closed-mouth pause frame.
- **Mask-frozen exemption preserved:** `mask_frozen: true` pairs (such as `btm-masked-host`) remain exempt from speaking animation and speaking-motion verification.

### 2. Bank Integrity Table in `cutforge bank check`
- `cutforge bank check` inspects every referenced asset path on every pair (all `avatar.assets` plus any `voice_ref_path`) and verifies the file exists on disk and is non-empty (`> 0` bytes).
- Outputs a structured **Bank Integrity Table** (`Pair | Asset | Path | Status | Verdict`) showing `PRESENT`, `MISSING`, `EMPTY`, or `UNREADABLE` for every referenced file.
- Any missing or empty referenced asset forces the pair verdict to **INCOMPLETE** (never `READY`) and exits non-zero, naming the pair and missing path. The check is strictly read-only — it never re-seeds, overwrites, or fabricates missing assets.

### 3. Measured-Geometry Speaking Shots (Standard Path)
- **Measured on the plate, never bbox-only:** Plate-driven speaking shots derive `measured_mouth_box`, `lip_line_y`, `lower_lip_y`, `jaw_pivot_y`, `jaw_hardware_zone_top_y`, and `mouth_is_open` directly from pixel contrast/edge analysis on the plate itself (using the bank's `mouth_box` only to focus the search window). The measured geometry record is written into `segments[].speaking_geometry` in `.report.json` and printed under `Speaking Geometry — Plate-Measured` in `.report.txt`.
- **Warp-only on already-open mouths:** If plate measurement detects an already-open mouth (visible teeth / oral interior), animation runs strictly **warp-only** (`animation_mode: "warp_only"`), stretching the plate's own mouth interior. Explicitly requesting a synthetic painted oral cavity (`"speaking_painted_cavity": true`) on an open-mouth plate is refused with a named error (`PaintedCavityError`).
- **Zero warp displacement in the jaw-hardware zone:** The vertical jaw-warp falloff reaches exactly `0.0` at or above `jaw_hardware_zone_top_y`, numerically verified before rendering (`hardware_zone_max_displacement_px == 0.0`) so chin hinges, slots, and vents never articulate with speech.

### 4. Designated-Model Lock
- A bank pair can be designated as **THE canonical model** for a named character. In `bank/bank.example.json`, **`presenter-cyborg-mark` is designated as the canonical model for `Cyborg Mark`** (recorded `2026-12-09`, locking out retired sleek variants).
- Any `cutforge check` or `cutforge build` selecting a different pair or variant for a locked character **refuses** (exit non-zero), naming the character, the designated pair (with date and reason), and the attempted pair. Undesignated characters are unaffected.
- A designation can be changed **only** by an explicit registry edit recorded with date and reason — never silently overridden by a project file, flag, or prompt:

```bash
cutforge bank designations
cutforge bank designate "Cyborg Mark" presenter-cyborg-mark --reason "Owner ruling after canonical clip review"
```

## Live Edit (v2.14.0)

Edit recorded camera takes and scenes right in the browser with instant live preview — **non-destructively**.

- **Same-screen Live Take Editor** (click **Edit** on any scene, or open `/editor`):
  - Native HTML5 video player with an interactive timeline scrubber directly underneath.
  - **Trim:** two drag handles (mouse + touch) set In and Out points with live readouts (`In 0:03.2 · Out 0:17.8 · Length 0:14.6`), plus **Set In at Playhead** and **Set Out at Playhead** buttons.
  - **Split:** **Split at Playhead** divides a scene into two consecutive scenes whose trimmed spans sum to the exact original span, with immediate **Undo** (*"You can undo this"*).
  - **Speed (`50%–200%`):** slider with `%` readout and quick-set buttons (`90%`, `100%`, `110%`). Live preview uses `playbackRate`; final video applies ffmpeg `setpts` (video) and `atempo` (audio).
  - **Volume (`0%–150%`):** slider with `%` readout. Live preview clamps to `100%`; final video applies the full `0%–150%` range via ffmpeg's `volume` filter.
  - **Keyboard shortcuts** (displayed right under the timeline): `Space` Play/Pause · `[` Set In · `]` Set Out · `S` Split.
- **Autosave & Non-Destructive Guarantee:**
  - **No Save button** — every change writes immediately to `project.json` (`trim_in`, `trim_out`, `speed`, `volume`) with a quiet **`Saved ✓`** indicator; **Done** closes the editor.
  - **Source media files are never modified.** **Reset** restores untouched defaults (`trim_in=None`, `trim_out=None`, `speed=1.0`, `volume=1.0`), and segments with default values render through the exact unchanged legacy pipeline with zero added filters.
- **Capture-to-Edit:** finishing a recording on the **Record** screen automatically appends the new take as a scene and opens it straight in the Live Take Editor.

## Simple Studio & The Family Standard (v2.14.0)

The Studio web UI is simplified so anyone — with zero IT background, no docs, and no help — can open a video, adjust a clip, and make a finished video in three screens at most. *(CLI commands, flags, data models, and bank rules are completely unchanged.)*

- **Simple 4-item left navigation:** **Videos** · **Record** · **Presenters & Voices** · **Settings**.
- **Home = Video Cards (v2.14.0 / v2.14.2):** opens directly on a card grid showing a first-frame thumbnail, plain title, human-readable duration (`"about 20 seconds"`, `"1 minute 15 seconds"`), plain status (`Draft` / `Ready` / `Done`), one primary **Continue** button, a **Play** button (when a finished video file exists), and a **Delete** button on every card, with **Start a New Video** and **Record a Take** at the top.
- **Same-Screen Play Overlay & Unified Finder (v2.14.2 / v2.14.3):** tapping **Play** on any finished video card opens an overlay player directly on the Videos screen with standard controls and a **Done** button (zero page navigation). **Play and Download share one single finished-video finder (`find_finished_video`)** — if Download can resolve a video file, Play appears for that video with zero exceptions. The finder checks, in order: (1) recorded output paths in project data/build reports, (2) known output filenames in the project folder across current and legacy `v2.13.x` & earlier versions, (3) `exports/` or `output/` subfolders inside the project folder, and (4) any playable `.mp4`/`.mov`/`.webm` in the project folder (preferring the largest finished render over previews) while strictly skipping source clips, camera takes, and cache segments. Playback streams via `GET /api/videos/play` with full HTTP byte-range (`206 Partial Content`) support so long videos start instantly and scrub cleanly. Drafts and clips-only folders show no **Play** button.
- **Library Diagnosis (`cutforge videos check`, v2.14.3):** run `cutforge videos check [--workspace DIR]` to print one plain line per video in the library showing its status word (`Done` / `Ready` / `Draft`), whether a playable finished file was found (`found` / `none`), and the exact path found (or `none`).
- **Safe Delete, Inline Undo & Recently Deleted (v2.14.2):**
  - Tapping **Delete** on any card (finished, draft with no finished file, or never opened in the editor) asks once in plain words: *"Delete this video? You can undo this."* with **Delete** and **Keep** buttons.
  - Confirming removes the card immediately and **moves** (never vaporizes) its files into the workspace's `_trash/` **Recently Deleted** storage — persisted across Studio restarts.
  - An **Undo** card appears right where the deleted card sat; tapping **Undo** restores the card, scenes, settings, and finished files intact.
  - A plain **Recently Deleted** button on the Videos screen opens the deleted list, where each video offers **Put Back** (full restore) and **Delete Forever** (asks once: *"Delete forever? This can't be undone."* before permanently removing files).
- **New Video in 3 numbered steps:** **1 Write it** → **2 Check it** → **3 Make it**. Step 2 is the mandatory approval gate in plain words (**Looks Good — Continue**) — unbypassable as always. Step 3 shows one **Make Video** button with live plain-language progress (`"Adding voices…"`, `"Building scene 3 of 8…"`, `"Finishing…"`), followed by **Play**, **Download**, and **Make another**.
- **Pick by Picture:** **Presenters & Voices** displays photo cards with friendly names (**"Pick who's on screen"** and **"Pick the voice"** with a **Play** button to hear a sample) — internal pair keys and voice IDs never appear on screen.
- **The Family Standard:**
  - Zero technical jargon anywhere visible to a user (`render`, `compile`, `encode`, `segment`, `project`, `JSON`, `provider`, `model`, `token`, `preset`, `export`, `bank`, `parameter`, `configure`).
  - Friendly plain-language error messages explaining what happened and what to tap (never raw stack traces or codes).
  - Advanced controls (AI service selectors, keys, Local AI, Tailscale) live inside a clearly marked **Advanced** expander, collapsed by default.
- **UI Relabel Map (UI layer only; data models & CLI unchanged):**
  - `Project` → **Video** · `Segments` → **Scenes** · `Compile / Render` → **Make Video** · `Script Plan draft` → **Draft** · `Approve` → **Looks Good — Continue** · `Export` → **Download** · `Bank` → **Presenters & Voices**.
- **Content Neutrality:** Script-plan validation is **structural only** (required sections, durations, casting, file integrity). CutForge never flags, warns on, softens, or inserts cautionary language into lawful instructional or documentary content — including survival training (knife/tool handling, shelter building, water purification, fire), self-defense, martial arts, hunting, or military topics. If an external cloud provider declines a prompt, CutForge surfaces that plainly as a provider limit without silently substituting a tamer script.

## Your Local Model (Ollama) (v2.14.1)

CutForge defaults to your **Local** Ollama model (`DEFAULT_PROVIDER = "local"`, `cutforge movie plan --provider local`) and routes both CLI and Studio through one unified Local/Ollama code path.

### Discovery & Automatic Qwen Selection
- **Discovery, never assumption:** CutForge queries Ollama directly at `http://localhost:11434/api/tags` (override with `CUTFORGE_OLLAMA_BASE_URL` or `OLLAMA_HOST`) and works strictly from the models actually installed. It never guesses or hardcodes an uninstalled model tag.
- **Model selection order:**
  1. **Configured tag (`local_model`):** Pin a specific installed tag via the environment variable `CUTFORGE_LOCAL_MODEL` (highest precedence) or under **Settings → Advanced → Local AI Helpers** in Studio.
  2. **Highest installed Qwen model:** When unconfigured, CutForge ranks installed Qwen tags by version and parameter size (e.g., `qwen3.5:9b` > `qwen3:32b` > `qwen2.5-coder:14b` > `qwen2.5:7b`) and selects the highest Qwen automatically.
  3. **First installed model:** If no Qwen model is installed, CutForge selects the first installed model and stamps the draft with that exact model tag.
  4. **Empty installation:** If no models are installed (`found: none`), CutForge stops with a plain error rather than guessing.
- **Structured JSON drafting:** Plan drafting posts to Ollama's `POST /api/chat` with `format: "json"`, validates the returned Script Plan through the standard validator, enforces the mandatory approval gate unchanged, and stamps every draft (`generation-report.json` and `script.md`) with the exact provider and model tag used.
- **Studio Step 1:** In the New Video flow, Step 1 displays the active local model in plain words (e.g., *"Using your computer's Qwen helper"*), keeping raw model tags tucked under **Advanced**. If Ollama is down or the configured tag is missing, Step 1 tells you plainly before drafting begins.

### Verifying Your Setup: `cutforge model check`

Run this command anytime to verify Ollama end-to-end:

```bash
cutforge model check
```

Optional overrides:

```bash
# Pin a specific installed Ollama tag for all CLI & Studio runs
CUTFORGE_LOCAL_MODEL=qwen3.5:9b cutforge model check

# Or test a custom Ollama host / tag once
cutforge model check --url http://localhost:11434 --model qwen2.5:14b
```

`cutforge model check` runs four explicit checks and prints `PASS` or `FAIL` for each:
1. **Ollama server reachable** — pings `GET /api/tags`.
2. **Installed models** — lists every model tag currently installed on the server.
3. **Selected model present** — confirms your pinned tag (or highest installed Qwen) exists on the server.
4. **Generation smoke test** — sends a minimal structured JSON prompt to `POST /api/chat` and confirms the reply parses as valid JSON.

### No Silent Fallback Rule
If Ollama is unreachable, has no models installed, the pinned `CUTFORGE_LOCAL_MODEL` tag is missing, or generation fails, CutForge **fails loudly** naming the exact cause and the list of models actually installed on Ollama. It **never** silently falls back to a cloud provider or to the `mock` provider on its own.

## Running Acceptance Tests

```bash
python3 tests/run_all.py
```

Runs all 158 acceptance tests completely offline (synthetic media + mock provider + local stub HTTP servers + throwaway SQLite DBs) under `python3` with no `python` shim required on `PATH`:
- **Tests 1–6 (`tests/test_acceptance.py`, unmodified):** v1 core suite (240.84s Zelle rebuild, 60s splice, mid-render kill/restart, no-hand-duration, multi-error check, audio treatment/TTS/probe/`--only`/`--crossfade`/frames/fonts).
- **Tests 7–12 (`tests/test_v1_1_acceptance.py`, unmodified):** v1.1 Anti-Loop suite (`caption_text`, visual treatments + cache, shipped Zelle example, cut-map phrase timings, loop-guard Detectors A & B, vertical DI reel).
- **Tests 13–19 (`tests/test_v2_0_acceptance.py`, unmodified):** v2.0 Generative Studio suite (training end-to-end + `chapters.txt`, BTM 5-chapter + severity + anti-loop + zero loop-guard warnings, approval gate enforcement, provider contract tests against local stub HTTP server + single repair retry, gender/voice guard, secrets hygiene).
- **Tests 20–22 (`tests/test_v2_1_bank.py`):** v2.1 Voice & Avatar Bank suite (seed registry validation + named failures for gender mismatch / missing asset / unapproved active fallback, fallback discipline hold vs approved fallback recording, `presenter_id` pair lock + compile).
- **Tests 23–29 (`tests/test_v2_2_registry.py`):** v2.2 SQLite Character Registry suite (add → persist → restart → selectable, invalid voice rejected with zero DB trace, gender mismatch & cross-record conflict rejected, duplicate ID / case-insensitive name rejected, retire lifecycle, data-driven canonical seed import + export/import round-trip, canon gate enforcement).
- **Tests 31–36 (`tests/test_v2_3_capture.py`):** v2.3 Capture suite (DirectShow/AVFoundation/V4L2 device-list parsing, cross-platform ffmpeg command construction, `--test-source` end-to-end probe, sequential `take-001`/`take-002` non-overwrite naming, mid-record interrupt safety, and presenter-take project build + capture provenance in build report).
- **Tests 37–41 (`tests/test_v2_3_1_capture_ui.py`):** v2.3.1 Capture UI suite (UI-backend device enumeration contract, Record action engine wiring, TakeRegistry keep/retake-supersede/delete + confirmation + non-reusable take numbers, no-project guard, and mid-take view-exit finalize via the shared engine).
- **Tests 42–49 (`tests/test_v2_4_composite.py`):** v2.4 Composite suite (pixel-verified chroma keying + despill, 3-layer stack order with alpha foreground plate, cache-key sensitivity across key/placement/layer inputs, strict validation errors without fallback, background loop & trim duration handling, Capture `TakeRegistry` take compositing + `visual_treatment` compatibility, shipped `examples/command_post.json` end-to-end build & frame check, and non-composite v2.3.1 report-shape parity).
- **Tests 50–56 (`tests/test_v2_5_longform_webcam.py`):** v2.5 Long-Form Prompt-to-Video & Webcam Studio suite (15-min webcam-incorporated generation & compile with zero loop-guard warnings, 30-min baseline + 2-hour / 120-min multi-hour prompt generation & auto-scaled size cap, end-to-end CLI webcam + prompt video build & capture provenance, opt-in Gemini visual-plate generator + SHA-256 caching + secret hygiene, 2-stage chunked multi-chapter LLM generation for 15-min videos, Studio web UI Prompt Studio tab + 2-hour acceptance + approval gate enforcement, and built-in Windows SAPI TTS helper).
- **Tests 57–63 (`tests/test_v2_5_preview_export.py`):** v2.5 Preview Player & Export suite (HTTP byte-range `206` seeking + project containment `403` + missing-file `404` + file immutability, single reused preview endpoint & player contract for master / web / rendered segments, Export dropdown disabled-before-build / enabled-after-build + exact attachment downloads, YouTube metadata mapping + `Unlisted` default reset + resumable upload + playlist + English SRT captions + master fallback notice against a local stub HTTP server, confirmation-gate enforcement + live cancel abort + quota/auth-expired/network error states, OAuth token-locality outside project folders / repo / reports / exported ZIP archives, and disconnected-first state making zero YouTube API calls).
- **Tests 64–70 (`tests/test_v2_6_bank_add_character.py`):** v2.6 Bank Fix + Add Avatar/Character suite (canonical 14-pair seed + single-source byte-identical packaging staging, non-overwriting seed protection across empty / populated / upgraded registries, Add Avatar/Character UI completeness lifecycle + `bank check` parity + restart persistence with no project open, webcam Record inside Add Character reusing the single Capture engine + non-destructive Retake + frame grab & video-take avatar attach, manual unverified voice guardrail + TTS synthesis / explicit UI confirmation, delete confirmation & project-reference refusal, and export/import round-trip preserving UI-added pairs).
- **Tests 71–76 (`tests/test_v2_7_speaking_shots.py`):** v2.7 Speaking Shots suite (calibration fixtures proving plate-driven speaking renders pass `cutforge check` while frozen-plate renders fail hard naming segment & pair, passthrough speaking clip pass vs static clip mislabeled as speaking fail, `mask_frozen: true` exemption on `btm-masked-host`, build/check refusal on speaking pairs missing `mouth_box`, `bank set-mouth-box` export/import round-trip, and speaking composite shot + Bank UI `mouth_box`/`mask_frozen` integration).
- **Tests 77–83 (`tests/test_v2_8_movie.py`):** v2.8 Prompt-to-Movie suite (Mock-LLM end-to-end 2-scene cyborg mini-movie with title/shots/speaking/music/credits/SRT/`movie_report`, unbypassable approval gate across API & CLI, uncast character refusal & `--voice-only` bank-pair casting, tier bounds rejecting one-shot `feature` + `generation_estimate` honesty + no hand-typed durations, disclosed still-fallback pass vs undisclosed-fallback hard failure, mid-scene kill & restart-safe cache-reuse resume, and cycle-offset SSIM loop-territory `>= 0.88` hard failure + across-scene-boundary verification).
- **Tests 84–90 (`tests/test_v2_9_ops_keys_clip.py`):** v2.9 Project Delete, Provider API Keys, No-Silent-Fallback, Bank-from-Clip & Bank Backup suite (two-step project delete/trash/restore/purge + cross-project reference warnings + active-build refusal + audit log, 4-provider local secrets store + `<=4`-char masking + env-var precedence + Muse Base URL + stubbed 200/401 Test Connection, canary-key leak scan across generation/logs/exports/ZIPs, no-silent-fallback refusal producing no draft + explicit `MOCK` & live Gemini provider/model stamping, Bank-from-Clip complete pair with plate/mouth-box/trimmed voice reference/provenance, silent-clip face-only `INCOMPLETE` + faceless refusal + audio-only voice-only `INCOMPLETE`, and portable Bank ZIP backup export → wipe → restore + adds-only re-import).
- **Tests 91–92 (`tests/test_v2_9_1_ui_smoke.py`):** v2.9.1 UI Smoke & XSS Escaping suite (automated `audit_ui_script_scope` verifying `/static/ui-utils.js` loads before inline scripts with zero duplicate helpers, zero unresolved calls, and zero missing DOM IDs; real headless-Chromium DOM execution proving zero `ReferenceError` across Settings → API Keys 4 provider rows, Bank + Bank from Clip, and Projects + Delete/Trash/Restore; and hostile `<script>` / `"quoted" & <angled>` escaping proof with zero live `<script>` node).
- **Tests 93–98 (`tests/test_v2_10_tailscale.py`):** v2.10.0 Tailscale Access suite (default OFF localhost-only binding + hard `0.0.0.0`/LAN refusal, stubbed `100.64.0.0/10` dual-listener exact binding + missing-IP honest status message, tailnet token-session gate `401` → `200` + `REMOTE_SESSION_START` IP-only ops log + localhost zero-token access, salted PBKDF2 token-at-rest + zero-hit canary scan across config/logs/projects/ZIP exports, Regenerate session invalidation + Revoke listener teardown, and remote `403` refusal on `/api/settings/tailscale*` + UI scope audit + CLI `--tailscale` parity).
- **Tests 99–105 (`tests/test_v2_11_local_ai.py`):** v2.11.0 Hybrid Local-First Generative AI suite (local AI config persistence + routing modes + live probes against stub Ollama/LM Studio/ComfyUI + honest offline state, `OllamaProvider` end-to-end draft generation + stamping + offline refusal, `LMStudioProvider` Prompt-to-Movie `plan_movie` + offline refusal, `generate_comfyui_image` canvas-fitted PNG + SHA-256 caching + custom workflow placeholder substitution, `generate_comfyui_video` character-ref `/upload/image` + `compile_movie(..., motion_backend="comfyui")` + honest still-fallback disclosure, Gemini visual-plate Settings key resolution, and Studio UI `/api/settings/local-ai*` + `/api/studio/config` hybrid local-first selection + UI scope audit + CLI `config local-check` parity).
- **v2.12.0 Cloud Providers suite (`tests/test_v2_12_cloud_providers.py`, 6 tests):** `test_amd_provider_config` (Base URL/Model/optional API Key save & load, masking, `/v1/models` probe, canary isolation), `test_gcp_provider_config` (Vertex AI Project ID/Location/Model/API Key separate from Gemini AI Studio, plain-language success/401/404 probe, canary isolation), `test_amd_generation` (stub OpenAI-compatible `/v1/chat/completions`, `amd-cloud` + model + truth header stamping, zero key leak), `test_gcp_generation` (stub Vertex AI endpoint URL targeting project/location/model, `google-cloud` + model + truth header stamping, zero key leak), `test_cloud_no_silent_substitution` (selected-but-unconfigured/unreachable refuses and invokes zero other providers), and `test_local_still_default` (fresh config defaults to Local even when cloud providers are configured).
- **v2.13.0 Quality Gates suite (`tests/test_v2_13_quality_gates.py`, 10 tests):** `test_plate_screening_tuft_fails` (sub-lip beard tuft calibration fixture fails `cutforge check` with coordinates & evidence crop), `test_plate_screening_hinge_fails` (slotted jaw hinge calibration fixture fails `cutforge check`), `test_plate_screening_banked_pass` (known-good flesh, cyborg, and open-mouth plates pass screening with marked full-face crops on disk), `test_speaking_evidence_peak_crops` (rendered speaking check emits plate screen + peak jaw-drop + closed-mouth full-face crops), `test_bank_integrity_missing_file` (missing & 0-byte referenced assets fail `bank check` loudly as `INCOMPLETE` in the per-pair integrity table), `test_bank_integrity_all_present` (all referenced assets present passes with complete integrity table), `test_speaking_geometry_measured` (plate-measured geometry refined off loose seed box and recorded in JSON/TXT build reports), `test_no_painted_cavity_on_open_mouth` (open-mouth plate builds warp-only and refuses painted cavity with named error), `test_warp_falloff_above_jaw` (numerical and pixel-exact `0.0` displacement in measured jaw-hardware zone at full jaw drop), and `test_model_lock_refuses_substitute` (`Cyborg Mark` locked to `presenter-cyborg-mark` in canonical seed, substitute refused naming character/designated/attempted, designated pair builds clean, explicit `bank designate` updates lock).
- **v2.14.0 Live Edit, Simple Studio & Content Neutrality suites (`tests/test_v2_14_live_edit.py`, `tests/test_v2_14_simple_studio.py`, `tests/test_v2_14_content_neutrality.py`, 17 tests):** `test_trim_fields_roundtrip`, `test_split_at_playhead`, `test_speed_render_uses_setpts_atempo`, `test_volume_render_uses_volume_filter`, `test_default_segment_render_unchanged`, `test_editor_route_serves_panel`, `test_reset_restores_defaults`, `test_home_serves_project_cards`, `test_nav_plain_labels`, `test_no_banned_words_in_ui`, `test_new_video_step_bar`, `test_approval_gate_still_required`, `test_advanced_collapsed_by_default`, `test_presenter_picker_uses_pictures`, `test_editor_autosaves`, `test_survival_script_plan_validates`, and `test_no_content_flags`.
- **v2.14.1 Reliable Local Ollama Qwen suite (`tests/test_v2_15_local_model.py`, 8 tests):** `test_tags_discovery_lists_installed_models`, `test_qwen_selection_prefers_configured_tag`, `test_qwen_selection_picks_highest_qwen_when_unconfigured`, `test_model_check_passes_with_stub_server`, `test_model_check_fails_plainly_when_server_down`, `test_no_silent_fallback_when_model_missing`, `test_draft_stamped_with_provider_and_model_tag`, and `test_default_provider_is_local`.
- **v2.14.2 Home Card Actions suite (`tests/test_v2_14_2_card_actions.py`, 9 tests):** `test_delete_removes_card_from_home`, `test_delete_moves_files_to_recently_deleted`, `test_undo_restores_video_intact`, `test_delete_forever_removes_files`, `test_delete_draft_without_finished_file`, `test_play_button_present_when_finished_file_exists`, `test_play_button_absent_for_draft`, `test_play_route_streams_video`, and `test_no_banned_words_on_card_actions`.
- **v2.14.3 Unified Play + Download Finder suite (`tests/test_v2_14_3_play_finder.py`, 6 tests):** `test_play_for_legacy_layout_video`, `test_play_for_exports_subfolder_video`, `test_play_download_finder_parity`, `test_no_play_when_only_source_clips`, `test_videos_check_reports_each_video`, and `test_play_streams_the_found_legacy_file`.
- **v2.14.4 Parameter-Keyed Segment Render Cache suite (`tests/test_v2_14_4_cache_keying.py`, 5 tests):** `test_key_changes_with_duration_same_everything_else`, `test_short_window_render_is_not_reused_for_longer_segment`, `test_key_changes_with_zoom_rate`, `test_key_changes_with_zoom_direction`, and `test_zoom_ramp_payload_shape_and_key_stability`.
- **v2.15.0 Video Style Selector suite (`tests/test_v2_15_0_video_style.py`, 10 tests):** `test_new_project_defaults_to_realistic`, `test_legacy_project_without_style_loads_realistic`, `test_style_persists_on_save_load_roundtrip`, `test_invalid_style_is_an_error_and_defaults_realistic`, `test_generation_request_style_default_and_parse`, `test_creation_ui_has_labeled_style_switch`, `test_workspace_ui_has_style_switch`, `test_realistic_prompt_unchanged_word_for_word`, `test_animation_prompt_carries_directive`, and `test_cache_keys_separate_styles`.
- **v2.16.0 Presenter Pipeline suites (`tests/test_v2_16_ws1_registration.py`, `tests/test_v2_16_ws3_gates.py`, `tests/test_v2_16_ws2_performance.py`, `tests/test_v2_16_golden_corpus.py`, `tests/test_v2_16_ws5_staged.py`, 41 tests):** registration enforcement (wrong lip line raises `RegistrationMismatch` with both values, measured line renders), blocking gates (darkening profile against the measured seam, face SSIM, drift, bounded repair, gate failure stops the build before assembly), performance profiles (bank round-trip, measured mask edge, byte-exact locked zones, fail-closed missing profile), the golden corpus (all five cases with negative controls), and staged builds (manifest stages, resume carries verification, fingerprint mismatch rebuilds, failure names stage + segment).
- **v2.16.1 Envelope Shaping suite (`tests/test_v2_16_1_envelope_shaping.py`, 8 tests):** silence gate (sub-floor series renders exactly 0.0; release settles to a true close within 2 frames), amplitude map proportionality (settled openness at driver 0.25/0.5/0.75/1.0 stays proportional and non-pegged, with the pre-fix `** 0.72` chain as the failing control), transient response on a synthetic syllable train (faster fall AND rise than the legacy chain), and end-to-end envelope checks on the golden sync fixture (mouth closed in noisy gaps and the tail, derivative correlation above the calibrated floor, silent track stays zero). The golden corpus gains the `sync_shape` case.
- **v2.16.2 Darkening-Profile Delta (in `tests/test_v2_16_ws3_gates.py`):** `test_darkening_profile_ignores_static_dark_hardware_below_mouth` composites a static black band below the mouth onto a correct speaking render (simulating the banked Cyborg plate's jaw hardware) and requires the gate to still pass with its argmax above the band — the absolute-darkness profile this replaces argmaxed on the band and failed.
- **v2.17.0 Center-Locked Zoom suite (`tests/test_v2_17_0_center_locked_zoom.py`, 6 tests):** all four zoom paths (untreated still, treated loop, treated stretch, treated still) run zoompan only at the ×4 supersampled size with the lanczos downscale and never at output size; the v2.14.4 parameter-keyed cache still discriminates zoom rate and duration under the new chain; and a still push-in renders end to end through it. The golden corpus gains the `zoom_stability` case, whose native-resolution zoompan control fails the same checks.

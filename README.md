# CutForge Video Studio (v2.3)

A local, CLI-first, deterministic **generative + assembly** video studio with a SQLite-backed **Voice & Avatar Bank / Character Registry**.

CutForge extends the deterministic v1/v1.1 assembly engine with a guarded script-generation pipeline (v2.0) and a validated SQLite Character Registry (`bank/bank.db`, v2.1/v2.2) so presenters and voices are locked, verified, and audited before production.

```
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

## Capture — Webcam Recording (v2.3)

Record a presenter take without leaving CutForge. The Capture module records from the computer's own webcam and microphone and lands the take inside the current project as ordinary media, ready to edit.

```bash
# List cameras and microphones (numbered, platform-native enumeration)
python3 -m cutforge capture --list-devices

# Record into a project (takes land in the project's clips folder)
python3 -m cutforge capture --project project.json [--camera N] [--mic N] [--duration 30] [--countdown 3]

# No webcam handy? Exercise the whole path with a synthetic camera + tone
python3 -m cutforge capture --project project.json --test-source --duration 5
```

- **Takes, not overwrites:** recordings are named `take-001.mp4`, `take-002.mp4`, … and an existing take is never overwritten. Output is MP4 (H.264 + AAC) at the camera's native aspect — Capture never crops or reframes; framing belongs to the editor's visual treatments.
- **Presenter-take workflow:** a take is a normal segment visual source, and the take's own recorded audio can serve as that segment's `narration_audio` — record yourself saying the line, and picture and voice arrive together. The build report records capture provenance (source file, devices, actual resolution/fps).
- **Honest fallbacks:** if the camera cannot do the requested resolution/fps, Capture records its best available and reports what was actually recorded. An interrupted take still finalizes to a playable file, or fails loudly — never a silent half-file.
- **Recording discipline:** Capture records only when the user runs it. There is no background, scheduled, or triggered recording mode.

### The Record Button — Capture Screen (v2.3.1)

The Capture screen brings the same engine into the local UI — one recording implementation, two front doors:

- **Live preview** of the selected camera before recording, with a microphone level meter, plus camera/mic pickers fed by the same device enumeration as `--list-devices`.
- **One Record button:** click, optional 3-2-1 countdown, recording indicator and elapsed timer for the whole take, click again to stop and finalize.
- **Take list in the project:** every take with duration, resolution, and thumbnail, with Keep / Retake (the old take is flagged superseded, never silently deleted) / Delete (confirmation required). Kept takes drop straight into segments.
- Leaving the Capture view mid-take stops and finalizes the take. Everything stays on the user's machine — no upload, no cloud.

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

### Project-Level Voice (v1.2, restored in v2.2)

One voice for the whole project, declared once at the top level of the project JSON:

```json
{
  "title": "My Reel",
  "voice": { "name": "avocado_v2:chip", "speed": 112 },
  "segments": [ { "id": "hook", "narration_text": "...", "visual": { "...": "..." }, "theme": "red" } ]
}
```

- **Inheritance:** a segment with no explicit `voice` uses the project voice for every `narration_text` take, so the voice — and its speed — cannot drift between segments. The project voice flows into the TTS cache key, so changing it re-synthesizes narration.
- **Override:** a segment may still set its own `voice`; the explicit voice wins for that segment only.
- **No project voice:** behaviour is unchanged — each segment uses its own `voice`, and a `narration_text` segment with none falls back to `"default"` at speed 100.
- **Check warnings:** `check` warns (never silently) when segments in one project mix narration voices, naming the segments and voices involved, and when segments mix narration sources (`narration_text` vs `narration_audio` vs `timings`). The build report records the project voice and each segment's effective voice (`name@speed`, or `pre-recorded`).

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

## Running Acceptance Tests

```bash
python3 tests/run_all.py
```

Runs the full acceptance suite (tests 1–30) completely offline (synthetic media + mock provider + local stub HTTP server + throwaway SQLite DBs):
- **Tests 1–6 (`tests/test_acceptance.py`, unmodified):** v1 core suite (240.84s Zelle rebuild, 60s splice, mid-render kill/restart, no-hand-duration, multi-error check, audio treatment/TTS/probe/`--only`/`--crossfade`/frames/fonts).
- **Tests 7–12 (`tests/test_v1_1_acceptance.py`, unmodified):** v1.1 Anti-Loop suite (`caption_text`, visual treatments + cache, shipped Zelle example, cut-map phrase timings, loop-guard Detectors A & B, vertical DI reel).
- **Tests 13–19 (`tests/test_v2_0_acceptance.py`, unmodified):** v2.0 Generative Studio suite (training end-to-end + `chapters.txt`, BTM 5-chapter + severity + anti-loop + zero loop-guard warnings, approval gate enforcement, provider contract tests against local stub HTTP server + single repair retry, gender/voice guard, secrets hygiene).
- **Tests 20–22 (`tests/test_v2_1_bank.py`):** v2.1 Voice & Avatar Bank suite (seed registry validation + named failures for gender mismatch / missing asset / unapproved active fallback, fallback discipline hold vs approved fallback recording, `presenter_id` pair lock + compile).
- **Tests 23–29 (`tests/test_v2_2_registry.py`):** v2.2 SQLite Character Registry suite (add → persist → restart → selectable, invalid voice rejected with zero DB trace, gender mismatch & cross-record conflict rejected, duplicate ID / case-insensitive name rejected, retire lifecycle, export/import round-trip + 9-pair seed import, canon gate enforcement).
- **Test 30 (`tests/test_project_voice.py`):** project-level voice regression suite (one project voice across TTS invocations, cache keys, and the build report with rebuild a full cache hit; segment-level override and mixed narration sources each trigger a `check` warning naming the offending segments; with no project voice, per-segment behaviour is unchanged).

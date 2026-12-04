# CutForge Video Studio (v1.2)

A local, CLI-first, deterministic video assembly studio built for terminal-driven end-to-end episode production.

An episode is described by a single JSON project file. CutForge probes every media source, synthesizes / loads / phrase-slices narration, applies per-segment visual treatments (crop, zoom, speed, mirror, source in-point), checks for visible-loop risks via loop-guard, renders themed Pillow label cards, caches every segment atomically, assembles a probe-verified master MP4, produces a size-capped two-pass web encode, generates auto-timed SRT captions, captures verification frames, and writes a JSON + human-readable build report.

## Safety Guarantees

- **No hand-typed durations:** CutForge never accepts or uses a `"duration"` field in project JSON (any stray `"duration"` key triggers a warning and is ignored). Every segment duration and timeline offset is probed directly via `ffprobe` (and phrase slices from machine-generated timings files are probe-verified against the slice span within `±0.5s`).
- **Restart-safe segment cache & atomic outputs:** Each segment is rendered sequentially and cached in `<project>.cache/` keyed by SHA-256 of `(visual bytes, prepared narration bytes, card spec, theme, visual mode, visual start, visual treatment, resolution/fps, tool version)`. All outputs (`*.mp4`, `*.m4a`, `*.wav`, `*.srt`, `*.json`) are written to `.tmp` files, probe-verified for stream integrity and expected duration (`±0.5s`), and atomically renamed only after passing verification.
- **Anti-loop discipline (loop-guard):** `check`, `probe`, and `build` mechanically warn whenever a segment reuses an overlapping source clip range with identical visual treatment inside the loop-guard window, or stretches a clip past its unique motion length.
- **Zero interactive stalls:** Every `ffmpeg` invocation runs with `-hide_banner -nostdin -y` and `stdin=DEVNULL`.
- **Small-VM friendly:** Sequential encodes only, Python 3 standard library + Pillow (`PIL`) + `ffmpeg`/`ffprobe` on `PATH`. No network calls, no cloud services.

## Requirements

- Python 3.10+
- [Pillow](https://python-pillow.org/) (`pip install pillow`)
- `ffmpeg` and `ffprobe` on `PATH`
- Liberation Sans fonts (`LiberationSans-Bold.ttf`, `LiberationSans-Regular.ttf`; Linux `fonts-liberation`), or set `CUTFORGE_FONT_DIR` / `CUTFORGE_FONT_BOLD` / `CUTFORGE_FONT_REGULAR`

## CLI Usage

Run as a Python module from the repository root (or install via `pip install -e .`):

```bash
# Validate schema, files, timings, themes, treatments, fonts, card windows, and loop-guard
python3 -m cutforge check examples/zelle_mini.json

# Probe narration and visual sources, print segment table + total runtime (no video render)
python3 -m cutforge probe examples/zelle_mini.json

# Full build: probe -> narration -> cached segments -> master -> web encode -> captions -> frames -> report
python3 -m cutforge build examples/zelle_mini.json

# Render only specific segment(s) into cache (skips final assembly)
python3 -m cutforge build examples/zelle_mini.json --only hook,facts

# Build without the web encode pass
python3 -m cutforge build examples/zelle_mini.json --skip-web

# Enable optional 0.25s crossfades at segment joins (default: off / hard cuts)
python3 -m cutforge build examples/zelle_mini.json --crossfade

# Extract verification frames (segment starts + card midpoints) after a build
python3 -m cutforge frames examples/zelle_mini.json

# Splice a new segment after an existing segment; rebuild reuses untouched cache entries
python3 -m cutforge insert examples/zelle_mini.json --after hook --segment newseg.json
```

### Pluggable TTS Template

Segments using `narration_text` synthesize audio via a command template configured by (in priority order):
1. CLI `--tts-cmd "..."`
2. Project JSON `"tts_cmd"`
3. Environment variable `CUTFORGE_TTS_CMD`
4. Default: `/opt/hatch/bin/tts speak --voice {voice} --speed {speed} --text-stdin --output {out}`

Placeholders: `{voice}`, `{speed}`, `{out}`, and optionally `{text}` (if `{text}` is omitted, the narration text is piped to the command's `stdin`).

## Project File Schema

```json
{
  "title": "Behind the Mask — DI Invitation Reel",
  "lane": "behind-the-mask-shorts",
  "width": 1080,
  "height": 1920,
  "size_cap_mb": 45,
  "gap_seconds": 0.4,
  "crossfade": false,
  "loop_guard": {
    "enabled": true,
    "window_seconds": 20,
    "max_unique_motion_seconds": 9
  },
  "segments": [
    {
      "id": "hook",
      "timings": "audio/di_reel.timings.json",
      "phrases": [0, 1],
      "visual": { "source": "clips/di_host_main.mp4", "mode": "loop", "start": 0.0 },
      "visual_treatment": {
        "crop": "tight_left",
        "zoom": { "mode": "push_in", "rate": 0.12 },
        "speed": 1.0,
        "mirror": false
      },
      "theme": "bluegreen",
      "cards": [
        {
          "start": 0.4,
          "end": 4.2,
          "lines": ["BEHIND THE MASK", "Daily incident briefing — receipts first"],
          "pos": [36, 36]
        }
      ]
    }
  ]
}
```

### Field Reference

| Scope | Field | Required | Description |
| --- | --- | --- | --- |
| Project | `title` | Yes | Episode title; determines output filenames (`<title>.master.mp4`, `<title>.web.mp4`, `<title>.srt`, `<title>.report.json`). |
| Project | `lane` | No | Editorial lane recorded in the build report. |
| Project | `size_cap_mb` | No | Maximum web encode size in MB (default `98`). |
| Project | `gap_seconds` | No | Silence gap between segments for hard cuts (default `0.6`). |
| Project | `crossfade` | No | Enable `0.25s` crossfade at segment joins (default `false`). |
| Project | `loop_guard` | No | `{"enabled": true, "window_seconds": 20, "max_unique_motion_seconds": 9}`. Mechanical loop-risk warnings (never hard errors). |
| Project | `tts_cmd` | No | Pluggable TTS command template. |
| Project | `voice` | No | Project-level narration voice `{"name": "...", "speed": 100}`. Segments without an explicit `voice` inherit it; an explicit segment `voice` overrides it. Absent entirely, per-segment behaviour is unchanged (a `narration_text` segment with no voice still falls back to the `"default"` voice). |
| Project | `width`, `height`, `fps` | No | Output geometry & frame rate (default `1280`, `720`, `30`). |
| Project | `segments` | Yes | Ordered non-empty array of segments. |
| Segment | `id` | Yes | Unique segment identifier. |
| Segment | `narration_text` / `narration_audio` / `timings`+`phrases` | Exactly one | TTS script text, path to pre-recorded audio, **or** cut-map `timings` JSON path + inclusive `[first, last]` phrase index pair. |
| Segment | `caption_text` | No | Explicit caption text for pre-recorded `narration_audio` (or override for `timings` phrase text). Pre-recorded segments without caption text trigger a `check` warning and emit 0 cues. |
| Segment | `voice` | No | `{"name": "...", "speed": 100}` used with `narration_text`. |
| Segment | `treatment` | No | Optional audio treatment `{"pitch": 0.95, "speed_pct": 93}` applied via ffmpeg `rubberband` + `atempo` chain. |
| Segment | `visual` | Yes | `{"source": "path", "mode": "loop" \| "stretch" \| "still", "start": 0.0}`. `start` (seconds ≥ 0, `< source duration`) sets the source in-point. |
| Segment | `visual_treatment` | No | Optional per-segment framing: `crop` (`"full"`, `"tight_center"`, `"tight_left"`, `"tight_right"`, or `{"x","y","w","h"}` in source pixels), `zoom` (`{"mode": "none" \| "push_in" \| "pull_out", "rate": 0.12}` with `0 < rate <= 0.5`), `speed` (`0.25..4.0`, default `1.0`), `mirror` (`bool`, default `false`). |
| Segment | `theme` | Yes | One of `red` (`#ff5a4e`), `bluegreen` (`#37e0c8`), `amber` (`#ffb020`), `blue` (`#7db4ff`), `green` (`#7dd87d`). |
| Segment | `cards` | No | List of `{start, end, lines, pos?}` timed relative to the segment's probed duration. Default position `(36, 36)` (override with `"pos": [x, y]` or `"x"`/`"y"`). |

### Project-Level Voice (v1.2)

One voice for the whole project, declared once:

```json
{
  "title": "My Reel",
  "voice": { "name": "avocado_v2:chip", "speed": 112 },
  "segments": [ { "id": "hook", "narration_text": "...", "visual": { ... }, "theme": "red" } ]
}
```

- **Inheritance:** a segment with no explicit `voice` uses the project voice for every `narration_text` take, so the voice — and its speed — cannot drift between segments. The project voice flows into the TTS cache key, so changing it re-synthesizes narration.
- **Override:** a segment may still set its own `voice`; the explicit voice wins for that segment only.
- **No project voice:** behaviour is unchanged — each segment uses its own `voice`, and a `narration_text` segment with none falls back to `"default"` at speed 100.
- **Check warnings:** `check` warns (never silently) when segments in one project mix narration voices, naming the segments and voices involved, and when segments mix narration sources (`narration_text` vs `narration_audio` vs `timings`). The build report records the project voice and each segment's effective voice (`name@speed`, or `pre-recorded`).
- **Smoothed joins:** segment joins keep the existing crossfade (`"crossfade": true`, 0.25s), and the whole episode narration is loudnormed once after joining, so there is no level or speed step between consecutive TTS segments sharing one voice.

### Phrase Timings File Schema (`timings`)

CutForge consumes machine-generated silence/phrase maps (`version: 1`) to slice one long narration into many short segments:

```json
{
  "version": 1,
  "audio": "di_reel_narration.wav",
  "phrases": [
    { "start": 0.00, "end": 2.30, "text": "Every headline moves fast," },
    { "start": 2.30, "end": 4.60, "text": "but most alerts skip the receipts." }
  ]
}
```

- `audio` is resolved relative to the timings file's directory.
- `phrases` must be sorted, non-overlapping, with `0 <= start < end <= probed_audio_duration`.
- A segment with `"phrases": [first, last]` slices `[phrases[first].start, phrases[last].end]`, probe-verifies the slice duration (±0.5s), and defaults its captions to the joined phrase texts unless overridden by `caption_text`.

### Loop-Guard Warnings

Enabled by default (`window_seconds: 20`, `max_unique_motion_seconds: 9`):
- **Detector A (reuse too soon):** Warns when two segments use the same source file (SHA-256) with overlapping consumed source ranges and identical canonical visual treatment within `window_seconds` of each other.
- **Detector B (stretched past unique motion):** Warns when a segment lasts longer than `max_unique_motion_seconds` and its unique source motion is shorter than the segment (or a `still` segment exceeds `max_unique_motion_seconds` without an explicit `push_in`/`pull_out` zoom treatment).

Set `"loop_guard": {"enabled": false}` to silence both detectors.

## Worked Examples

A fresh checkout builds both worked examples with two commands and zero external assets:

```bash
python3 examples/make_fixtures.py
```

### 1. Zelle Mini Episode (`examples/zelle_mini.json`)

Multi-segment 16:9 episode (`1280x720`, 109.20s total: three 36.0s pre-recorded WAVs + two 0.6s gaps) illustrating `narration_audio` + `caption_text`, `bluegreen`/`amber` themes, 6 label cards, and all three visual modes (`loop`, `still`, `stretch`):

```bash
python3 -m cutforge check examples/zelle_mini.json
python3 -m cutforge build examples/zelle_mini.json
```

Produces `Behind the Mask — Zelle Mini Episode.master.mp4`, `.web.mp4`, `.srt`, `.frames/`, and `.report.json`/`.report.txt` beside `examples/zelle_mini.json`.

### 2. DI Invitation Reel (`examples/di_reel.json`)

Reference anti-loop vertical assembly (`1080x1920`, 25.00s total) mapping one 25.0s pre-recorded narration via `audio/di_reel.timings.json` across 5 short segments (≤ 5.0s each) with distinct multi-angle treatments (`tight_left` + `push_in`, `tight_right` + `pull_out`, `tight_center` + `speed 1.15`, `mirror: true`, `speed 0.85`), populated SRT captions, and **zero loop-guard warnings**:

```bash
python3 -m cutforge check examples/di_reel.json
python3 -m cutforge build examples/di_reel.json
```

Produces `Behind the Mask — DI Invitation Reel.master.mp4` (~25.0s), `.web.mp4` (≤ 45 MB), `.srt`, `.frames/`, and `.report.json`/`.report.txt`.

## Outputs

Beside `project.json`:
- `<project>.cache/` — per-segment narration WAVs (including sliced & treated WAVs), loudnormed episode audio, card PNGs, gap clips, and cached H.264/AAC segment renders
- `<title>.master.mp4` — master H.264 (CRF 19) / AAC (160k, loudnorm `I=-16:TP=-1.5:LRA=11`)
- `<title>.web.mp4` — two-pass size-capped web encode (96k AAC, computed video bitrate with 5% headroom)
- `<title>.srt` — auto-timed episode captions (`<= 11` words per cue)
- `<title>.frames/` — verification PNGs at each segment start and card midpoint
- `<title>.report.json` & `<title>.report.txt` — machine-readable and human-readable build reports (including per-segment `caption_cues` and `visual_treatment`)

## Running Acceptance Tests

```bash
python3 tests/run_all.py
```

The test suite generates synthetic fixtures on the fly and verifies all 13 acceptance tests:
- **Tests 1–6 (v1 regression suite, unmodified):** Zelle 240.84s rebuild, 60s mid-episode splice, kill & restart mid-render, no-hand-duration, `check` multi-error reporting + `build` refusal, audio treatment + pluggable TTS + `probe`/`--only`/`--crossfade`/`frames`/missing-font failure.
- **Test 7 (`caption_text`):** Pre-recorded `narration_audio` segments with `caption_text` produce populated SRT & per-segment cue counts; missing `caption_text` triggers a `check` warning and 0 cues.
- **Test 8 (Visual treatments + cache):** Changing only one segment's `visual_treatment.crop` invalidates only that segment; custom crop, `push_in`, `pull_out`, speed 0.5x/2.0x, and `mirror` render accurately (mirror pixel-verified on asymmetric clip).
- **Test 9 (Shipped example + regression):** Fresh temp copy of `examples/` builds `zelle_mini.json` end-to-end (`make_fixtures.py` → `check` → `build`, 109.20s master, populated SRT).
- **Test 10 (Cut-map phrase timings):** 30s narration + 6-phrase timings file sliced into 3 segments with auto-populated SRT from phrase texts, out-of-range phrase index rejected by `check`, and single-segment phrase change invalidating only that segment's cache.
- **Test 11 (Loop-guard):** Deliberately looped project triggers both Detector A and Detector B warnings while exiting 0; DI reel produces zero loop-guard warnings; `loop_guard.enabled: false` suppresses both detectors.
- **Test 12 (DI invitation reel):** Full vertical `1080x1920` build of `examples/di_reel.json` — master `25.0s ±0.5s`, populated SRT, zero loop-guard warnings, web encode under cap.
- **Test 13 (Project-level voice):** A 3-segment project with one project-level voice produces one voice across TTS invocations, cache keys, and the build report (rebuild is a full cache hit); a segment-level override and mixed narration sources each trigger a `check` warning naming the offending segments; with no project voice, per-segment behaviour is unchanged.

## Repository

This repository is operated end to end by Shyne from a terminal, on Mark's direction.

- `BRIEF.md` — the build brief, written by Shyne. Source of truth for what to build.
- **The build happens in this repo.** Clone it, build against the brief, commit and push the `cutforge/` package, README updates, and `tests/` here.
- `AUDIT.md` — Shyne's audit of the returned build against the brief's acceptance tests, written back into this repo. Audit findings also land as GitHub issues. (`AUDIT-2.md` covers the v1.1 anti-loop upgrade audit.)
- Mark approves direction and merges; the repo carries everything else.

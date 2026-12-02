# BUILD BRIEF — "CutForge" Video Studio (working name; Mark renames at will)

## What this is

A local, CLI-first video assembly studio that Shyne (the AI agent) operates end to end from a terminal. It replaces hand-written, one-off ffmpeg scripts with one reusable tool: an episode is described by a single project file, and the tool renders it deterministically — narration, visuals, label cards, captions, master file, and a size-capped web encode — with restart-safe caching.

It exists because of real production failures it must make impossible:
- A hand-typed duration constant drifted from the actual narration length and silently truncated a finished episode (241s of audio cut at 159s). **The tool must never accept a hand-typed duration. Every duration is probed from the media itself.**
- A multi-hour render was killed by a VM restart, leaving a master file with no moov atom (unplayable). **Renders must be cached per segment so a killed build resumes where it stopped, and output files are written to a temp name and renamed only when complete and probed valid.**
- A rebuild once stalled forever on ffmpeg's interactive overwrite prompt. **Every ffmpeg call runs with `-y` and stdin closed.**

## Stack constraints (hard requirements)

- Python 3, standard library only, plus Pillow (PIL) for label-card rendering. ffmpeg/ffprobe on PATH. No other dependencies, no cloud services, no network calls.
- Runs on a small VM: ~1.5 shared CPUs, 6 GB RAM. Renders are sequential, never parallel encodes.
- CLI only in v1. No GUI, no web server, no YouTube upload, no AI clip generation (source clips are produced elsewhere and dropped into the project folder).

## The project file

One YAML-or-JSON file per episode (use JSON — stdlib `json`, no YAML dependency). Schema:

```json
{
  "title": "Behind the Mask — Zelle Mini Episode",
  "lane": "behind-the-mask",
  "size_cap_mb": 98,
  "segments": [
    {
      "id": "hook",
      "narration_text": "Zelle is down. Again...",
      "voice": {"name": "avocado_v2:qvd_02331", "speed": 100},
      "visual": {"source": "clips/intro.mp4", "mode": "loop"},
      "theme": "bluegreen",
      "cards": [
        {"start": 5, "end": 30, "lines": ["ZELLE / EARLY WARNING SERVICES", "Service disruption — cause UNCONFIRMED"]}
      ]
    }
  ]
}
```

Rules:
- `narration_text` OR `narration_audio` (pre-recorded file) per segment — exactly one.
- Optional per-segment audio treatment: `"treatment": {"pitch": 0.95, "speed_pct": 93}` for the red-section voice treatment (apply via ffmpeg `rubberband` + `atempo` chain, then loudnorm the joined narration to I=-16:TP=-1.5:LRA=11).
- `theme` is one of: `red`, `bluegreen`, `amber`, `blue`, `green`. The theme selects the card color palette AND is recorded in the build report so color-state rules are auditable.
- Card `start`/`end` are seconds **relative to the segment's own probed narration duration** — never to the episode. The tool validates that every card window fits inside its segment and warns on overlaps.
- `visual.mode`: `loop` (loop a short clip to fill the segment), `stretch` (use once, freeze last frame), or `still` (single image with slow zoom — Ken Burns via ffmpeg `zoompan`).

## Commands

```
cutforge build   project.json [--only segId,...] [--skip-web]
cutforge probe   project.json        # print probed segment durations + total runtime, no render
cutforge check   project.json        # validate schema, card windows, file existence, theme names
cutforge frames  project.json        # after a build: extract one verification frame per card midpoint + segment starts
cutforge insert  project.json --after segId --segment newseg.json   # splice a segment in; everything re-times
```

## Build pipeline (in order)

1. **Probe & plan.** ffprobe every visual source. Synthesize or load each segment's narration, probe its true duration. Segment durations come ONLY from probes. Print the plan (segment table + total runtime) before rendering.
2. **Narration.** Per segment: TTS via a pluggable command template (config string, e.g. `/opt/hatch/bin/tts speak --voice {voice} --speed {speed} --text-stdin --output {out}`), or copy `narration_audio`. Apply treatment if set. Join with configurable silence gaps (default 0.6s) using generated silence, then loudnorm the full narration track once.
3. **Segment renders (cached).** For each segment: loop/stretch/still the visual to the probed narration duration, overlay its cards (PIL-rendered PNGs, theme palette, rounded-rect panel, top-left default position), encode H.264/AAC at master quality (CRF 19, AAC 160k). Cache key = hash of (visual file hash, narration file hash, card spec, theme, tool version). A segment whose key matches an existing cached render is skipped. Cache lives in `<project>.cache/` beside the project file.
4. **Assemble.** Concat segment renders (stream copy when possible). Write to `<title>.master.mp4.tmp`, probe-verify duration against the plan (±0.5s), then rename to `<title>.master.mp4`. A failed probe leaves the .tmp and fails the build loudly.
5. **Web encode.** Compute video bitrate from the probed master duration to fit `size_cap_mb` (audio 96k AAC; video bitrate = (cap_bytes*8/duration) − audio − 5% headroom), two-pass or ABR encode, probe-verify the result is under the cap.
6. **Captions.** Generate one SRT for the episode from segment narration texts: split each segment's text into cues of ≤ ~11 words, distribute cue timings proportionally across the segment's probed duration at its timeline offset. Because offsets derive from probes, inserting a segment regenerates correct captions with zero manual shifting.
7. **Build report.** JSON + human-readable summary: per-segment durations, themes, cards rendered, cache hits/misses, master + web sizes, caption cue count, and the frame-check image paths.

## Label cards

- PIL, Liberation Sans (Bold for line 1, Regular for the rest) — resolve font paths from a small search list, fail loudly if none found.
- Panel: semi-transparent dark fill (alpha ~168), 3px accent left bar + 2px accent border, rounded corners, padding 18/14. Accent per theme: red #ff5a4e, bluegreen #37e0c8, amber #ffb020, blue #7db4ff, green #7dd87d. Line 1 white; remaining lines in a light tint of the accent.
- Card width fits the longest line; max width 1100px at 1280×720. Position default (36, 36); per-card override allowed.

## Acceptance tests (the build is done when these pass)

1. **Zelle rebuild.** Recreate the Zelle mini episode from a project file (6 cards, one segment or several, blue-green/amber themes, 240.84s narration): build completes, master probes at 240.8s ±0.5, web encode ≤ 98 MB, captions generated, frame-check images show the cards.
2. **Splice test.** Take the test-1 project, `insert` a 60s segment in the middle: rebuild reuses cached renders for untouched segments, total runtime grows by the inserted segment's probed duration + gap, captions after the insert shift correctly.
3. **Restart test.** Kill a build mid-render; rerun: completed segments come from cache, the build finishes, and no partial/corrupt master exists at any point (only a .tmp).
4. **No-hand-duration test.** Corrupt a copy of the project file with a bogus `"duration"` field: the tool ignores or rejects it — output runtime still matches the probed narration.
5. **Check test.** A project with a card window exceeding its segment, a missing visual file, and an unknown theme: `check` reports all three problems and `build` refuses to start.

## Out of scope for v1

GUI/timeline editor, direct platform uploads, AI video generation, music mixing, transitions beyond hard cuts and 0.25s crossfades at segment joins (crossfade optional flag, default off), multi-track audio.

## Deliverable shape

A single Python package `cutforge/` with `__main__` entry (`python3 -m cutforge ...`), a `README.md` with the project-file schema and one worked example (the Zelle mini episode), and a `tests/` folder containing the acceptance tests above as runnable scripts with small synthetic fixtures (short generated clips + short TTS-free narration WAVs, so tests run in minutes, not hours).

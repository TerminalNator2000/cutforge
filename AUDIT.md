# CutForge Audit — v1 build (audited by Shyne, 2026-12-01)

Build received as a zip, audited against `BRIEF.md` on the production VM (Python 3, Pillow 13, ffmpeg 8.1.2).

## Verdict

**PASS with two findings.** The engine implements every hard requirement in the brief. Both findings are fixable without architectural changes; neither blocks supervised use, and Finding 1 should be fixed before the example is treated as documentation.

## What passed

- **Deliverable shape.** `cutforge/` package with `__main__` entry and modules for cli/schema/media/narration/cards/captions/cache/pipeline/report; `README.md`; `tests/` with synthetic fixtures. All five CLI commands present (`build`, `probe`, `check`, `frames`, `insert`).
- **Safety guarantees, verified in code and behavior.** Every ffmpeg call runs `-nostdin -y` with stdin closed; outputs are written to `.tmp`, probe-verified (±0.5s), then atomically renamed; segment cache keyed by SHA-256 of visual bytes, narration bytes, card spec, theme, mode, resolution/fps, and tool version.
- **Acceptance suite (theirs): 5/5 pass in 220s** — Zelle rebuild + mid-episode splice, restart-mid-render with cache reuse and no corrupt master, bogus `duration` fields ignored, check-reports-all + build-refuses, plus treatment/TTS/probe/`--only`/frames/crossfade/font-error coverage.
- **Check engine (independent test).** Run against the shipped `examples/zelle_mini.json`, `check` correctly reported all 3 missing visual files and all 6 card windows that exceed their segments' probed narration durations, and exited 1.
- **Real-assets Zelle rebuild (independent test).** The delivered Zelle mini episode rebuilt from its real assets (240.84s pre-recorded narration, real intro clip, the episode's actual six cards): master probed at **240.90s** (plan 240.84s, Δ0.06s — inside ±0.5s), web encode **93.31 MB** under the 98 MB cap, all 6 cards rendered, 7 verification frames produced, and a spot-checked frame shows the amber "TRAPPED BOTH WAYS" card rendered correctly. See addendum.

## Finding 1 — the shipped example cannot build (example quality, not engine)

`examples/zelle_mini.json` references `clips/intro_loop.mp4`, `clips/timeline_still.png`, and `clips/outro_clip.mp4`, none of which are included, and its card windows run to 72s while its own narration texts probe at 8.7–15.0s per segment — every card overflows. The engine correctly refuses it, but as the project's worked example it should build out of the box.
**Fix:** ship small generated fixture clips under `examples/clips/` and size the card windows to the example's real probed narration, or mark the example as schema-illustration-only in the README.

## Finding 2 — pre-recorded narration gets no captions

A segment using `narration_audio` contributes no caption cues (`build_caption_cues` skips text-less segments), and the schema forbids supplying both `narration_text` and `narration_audio`, so there is no way to caption a pre-recorded episode. Real productions use pre-recorded narration often (the Ep. 1 reshoot did).
**Fix:** allow an optional `caption_text` field alongside `narration_audio`, used only for caption generation.

## Addendum — real-assets rebuild numbers

Independent build, 2026-12-01, from `zelle_real.json` (single segment, `narration_audio` = the episode's real 240.84s narration MP3, visual = the real hologram intro clip looped, theme amber, the episode's actual six cards):

- Planned runtime: 240.84s · Master runtime: **240.90s** · Master size: 106.67 MB
- Web encode: **93.31 MB** (cap 98 MB) · Segment cache: 1 miss (first build), frames: 7 (segment start + 6 card midpoints)
- Captions: **0 cues** — the SRT is empty, empirically confirming Finding 2 for `narration_audio` segments.
- Build wall time on the production VM: ~16 minutes for the 241s master + two-pass web encode.

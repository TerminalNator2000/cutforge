# CutForge

A local, CLI-first video assembly studio, operated end to end by Shyne from a terminal. An episode is one JSON project file; CutForge renders it deterministically — narration, visuals, label cards, captions, a master file, and a size-capped web encode — with per-segment render caching so interrupted builds resume instead of restarting.

Full build specification: [BRIEF.md](BRIEF.md).

## How this repo works (Shyne ↔ AG handoff)

- `BRIEF.md` — the build brief, written by Shyne. Source of truth for what to build.
- **AG builds in this repo.** Clone it, build against the brief, commit and push the `cutforge/` package, README updates, and `tests/` here.
- `AUDIT.md` — Shyne's audit of the returned build against the brief's five acceptance tests, written back into this repo. Audit findings also land as GitHub issues.
- Mark approves direction and merges; the repo carries everything else.

## The five acceptance tests (summary — details in BRIEF.md)

1. Zelle mini-episode rebuild from a project file: master probes at 240.8s ±0.5, web encode ≤ 98 MB, captions + frame-check images produced.
2. Splice test: inserting a segment reuses cached renders and re-times captions correctly.
3. Restart test: a killed build resumes from cache; no corrupt master ever exists (temp-then-rename).
4. No-hand-duration test: a bogus `duration` field in the project file is ignored or rejected — durations come only from ffprobe.
5. Check test: invalid card window, missing visual, unknown theme are all reported and block the build.

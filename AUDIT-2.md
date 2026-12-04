# CutForge Audit #2 — v1.1 Anti-Loop Upgrade build (audited by Shyne, 2026-12-03)

Build received as `cutforge-github-4eab6e5a.zip`, unzipped to `cutforge-build-v2/`, audited against `CutForge-AntiLoop-Upgrade-Brief.md` (v1.1) on the production VM (Python 3, Pillow, ffmpeg/ffprobe). Package reports `__version__ = "1.1.0"` in both `cutforge/__init__.py` and `pyproject.toml`. New module `cutmap.py` present; `examples/` ships `zelle_mini.json`, `di_reel.json`, and `make_fixtures.py`, as the brief requires.

## Verdict

**PASS — clean.** All three upgrade features (caption_text, visual treatments, cut-map) plus the loop-guard are verified working with independent evidence, the shipped example builds end-to-end, and the full acceptance suite is green. One minor observation (Observation 1) is polish, not a defect, and does not block production use.

## 1. Build's own test suite — PASS

`python3 tests/run_all.py` → **Ran 11 tests in 365.274s — OK, exit 0.** (Brief tests 1 & 2 are one combined test method, so 11 methods cover all 12 numbered acceptance items: v1 tests 1–6 unmodified, new tests 7–12.) Every test reported `ok`, including test 8 (treatment + cache), test 9 (fresh-copy example build + v1 Zelle 240.84s regression), test 10 (cut-map), test 11 (loop-guard fires + `enabled:false` suppression), and test 12 (DI reel worked example, zero loop-guard warnings).

## 2. Shipped example builds end-to-end (issue #1) — PASS

Independent of their test 9: fresh copy of `examples/` to a temp dir, then the README's two commands.

- `python3 examples/make_fixtures.py` generated all fixtures (`clips/intro_loop.mp4`, `timeline_still.png`, `outro_clip.mp4`, DI clips; three 36.00s narration WAVs).
- `cutforge check examples/zelle_mini.json` → **CHECK OK, zero errors, zero card-window problems** (cards at 3–15s and 18–33s sit inside the 36s segments). It does emit 3 loop-guard Detector B warnings — see Observation 1.
- `cutforge build` → exit 0. **Master probed 109.22s vs 109.20s plan (Δ0.02s)**; web encode 2.09 MB (cap 98 MB); **SRT 9 cues**, last cue ending exactly at 109.20s; plan table shows per-segment caption cue counts (2 / 3 / 4) — the example also demonstrates the issue-#2 fix, as the brief intended.

## 3. Caption fix proof (issue #2, `caption_text`) — PASS

Independent project (audit scratch, `/tmp/cf2audit/cap/`): two `narration_audio` segments (8.00s + 6.00s WAVs, 0.5s gap) each carrying `caption_text`, no TTS anywhere.

- Build exit 0; **SRT contains 6 cues — 3 per segment** — split on sentence boundaries and distributed proportionally across each segment's probed duration.
- Timeline exactness: segment A cues span 0.000–8.000s; segment B cues start at **8.500s** (after the gap) and the last cue ends at **14.500s = the plan total**.
- `report.json` carries the brief's new per-segment field: `"caption_cues": 3` for both segments, total `caption_cue_count: 6`. A zero-cue segment can no longer hide in the total.
- Note on form: captions ship as the SRT sidecar track (the v1 design, and what the brief's acceptance test specifies — "the SRT contains cues"). They are not burned into the video or embedded as a subtitle stream in the master; a frame extracted at a cue time shows no caption text. Consistent with v1 behavior and the brief; recorded here so nobody has to re-derive it.

## 4. Treatments proof (crop / zoom / speed / mirror + cache) — PASS

Independent project (`/tmp/cf2audit/treat/`): 7 segments over a deliberately asymmetric source clip (left half pure red, right half pure blue, 1280×720), 4.00s narration each, 640×360 canvas. Treatments exercised: none (baseline), `mirror:true`, custom crop `{0,0,640x720}`, `tight_left` + push_in 0.12, `tight_right` + pull_out 0.12, speed 2.0, speed 0.5.

- Build exit 0; **master 28.02s vs 28.0s plan; every segment probed exactly 4.0s** — treatments change source consumption, never output length, per §3.2.
- `report.json` prints the treatment summary per segment (e.g. `crop=tight_left zoom=push_in@0.12 speed=1.00 mirror=false`), per §3.4.
- Pixel verification (average RGB of left/right halves of a frame extracted from each cached segment render):
  - plain: L (253,0,0) / R (0,0,254) — source as-is.
  - mirrored: L (0,0,254) / R (253,0,0) — exact horizontal flip.
  - custom crop (left half): (253,0,0) on both halves — the crop took only the red half.
  - tight_left + push_in: red-dominant (253,0,0) / (161,0,92) — anchored left, encroaching on blue only at the frame edge.
  - tight_right + pull_out: (83,0,170) / (0,0,254) — anchored right, as specified.
- **Cache invalidation:** after the first build, exactly one change was made — segment `push`'s crop `tight_left` → `tight_right` — and the project rebuilt. Report: **6 cache hits, 1 miss (push only)**. On disk, exactly one new segment file appeared in the cache (`push_f0c31f50….mp4`); every other cached segment file kept its original mtime. §3.3's consequence holds precisely.

## 5. Cut-map proof (phrase timings) — PASS

Independent project (`/tmp/cf2audit/cutmap/`): one 24s narration WAV, timings file with 6 phrases (3.6s each, 0.4s gaps), 3 segments declaring phrase ranges [0,1], [2,3], [4,5], no `caption_text` anywhere (captions must default to phrase text), 0.5s project gap.

- Build exit 0. **Each segment's cached render probes at exactly 7.600s** — precisely its phrase span (0.0→7.6, 8.0→15.6, 16.0→23.6) — so assembled boundaries land on the phrase timings, not near them.
- Timeline offsets in the report: 0.0 / 8.1 / 16.2 (span + gap), **master 23.821s vs 23.8s planned**.
- SRT contains all six phrase texts verbatim (2 cues per segment, `caption_cues: 2` each) — the §4.2 caption defaulting works.
- (Their test 10 additionally covers the out-of-range phrase index error and phrase-range cache isolation; both passed in §1.)

## 6. Hygiene — PASS

- `grep -ri "antigravity"` over the entire build: **zero matches**. A word-boundary search for stray "AG" references across code, README, tests, and example JSONs (filtering ordinary English words like "image"/"usage") also came back clean. The public repo stays AG-free.
- No `pdb`/`breakpoint()`/debug scaffolding; all `print()` calls are the CLI's normal user-facing output. No TODO/FIXME markers found.
- ffmpeg discipline: the only `subprocess` use outside `media.py` is `narration.py`'s invocation of the user-supplied TTS command (the v1 pluggable-TTS design), not an ffmpeg bypass — every ffmpeg/ffprobe call still goes through `media.run_ffmpeg`.
- README documents the new surface (21 mentions across `caption_text`, `visual_treatment`, `loop_guard`, `di_reel`, `make_fixtures`).
- Housekeeping note: `__pycache__/` directories inside the unzipped tree are artifacts of this audit's own test runs, not shipped content.

## 7. Independent real-asset spot-check — PASS

Project (`/tmp/cf2audit/real/`) built from real production assets: the actual Crucible micro-spot video (`micro-spot-2026-12-03-hook-01.mp4`, 1080×1920) as the visual source and its real per-phrase narration WAVs, two segments with treatments (tight_center + push_in; then `visual.start: 6.0` + tight_left + pull_out + mirror) and `caption_text`.

- Build exit 0. **Master 6.30s vs 6.229s planned (Δ0.07s)**; 3 caption cues; **web encode 5.72 MB, under the 98 MB cap**.
- Output decodes cleanly; a frame extracted inside the mirrored segment shows the source's card text visibly flipped and the tight crop applied — treatments behave on real 1080×1920 media exactly as on synthetic fixtures. (Mirroring a source that itself contains burned-in text flips that text too — inherent to `hflip`, not a defect.)

## Observation 1 (minor, optional) — the Zelle example trips the loop-guard

`check` on the shipped `examples/zelle_mini.json` reports zero errors (all the brief's §2 requires of it) but also prints 3 Detector B warnings, because the example's 36s segments sit on 4s fixture clips by construction. The DI reel example — the one the brief requires to be warning-free (test 11b/12) — is clean. This is the guard working as designed on a synthetic example, not a malfunction; the only cost is a first-time user seeing warnings from the project's own worked example. If filed at all, it is a low-priority polish item (e.g., longer fixture clips from `make_fixtures.py`, or a `loop_guard` note in the example). No other findings.

## Summary table

| Item | Verdict |
|---|---|
| 1. Own test suite | PASS — 11/11 methods OK (covers brief tests 1–12), 365s, exit 0 |
| 2. Shipped example builds (issue #1) | PASS — master 109.22s vs 109.20s plan; SRT 9 cues |
| 3. `caption_text` (issue #2) | PASS — 6 cues, 3+3 per segment in report, exact timeline placement |
| 4. Visual treatments + cache | PASS — pixel-verified; single-treatment change → 6 hits / 1 miss |
| 5. Cut-map | PASS — slices probe exactly at phrase spans; phrase text flows to SRT |
| 6. Hygiene / AG-free | PASS — zero references; no debug leftovers; ffmpeg chokepoint intact |
| 7. Real-asset spot-check | PASS — master 6.30s vs 6.229s; web 5.72 MB < 98 MB cap |

*Audit scratch projects and logs are under `/tmp/cf2audit/` (cap/, treat/, cutmap/, real/, example/). Nothing was pushed to GitHub and the repo was not modified.*

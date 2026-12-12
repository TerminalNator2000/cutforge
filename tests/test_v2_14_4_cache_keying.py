"""CutForge v2.14.4 — Parameter-keyed segment render cache.

Regression suite for the stale-cache fast-zoom failure measured in the
2026-12-12 noon QC (QC-Zoom-Drift-2026-12-12): graphic-still segments in
Ep. 11 and Special #2 zoomed at ~3x the design rate because a render made
for a ~2.5s window was reused inside a 7.5s segment. The zoom math was
proven correct by control test; the defect was cache reuse across render
parameters that were not part of the cache key.

The segment cache key now covers, in addition to the source visual hash,
narration hash, cards, theme, canvas and tool version:
  - the segment's effective duration, and
  - the full zoom ramp: mode, rate, start zoom, end zoom, span in seconds
    and frames, and the push-in anchor (fixed center, 0.5/0.5).

A cached render may therefore be reused ONLY when every render parameter
matches the request; any mismatch produces a different key, a different
cache path, and a forced re-render.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cutforge.cache import compute_segment_cache_key, zoom_ramp_cache_dict
from cutforge.schema import VisualTreatmentSpec, ZoomSpec


def _key(*, duration: float, visual_treatment=None, visual_mode: str = "still") -> str:
    """Compute a segment cache key the way plan_episode does for a still."""
    return compute_segment_cache_key(
        visual_hash="a" * 64,
        narration_hash="b" * 64,
        cards=[],
        theme="news",
        visual_mode=visual_mode,
        width=1280,
        height=720,
        fps=30,
        visual_start=0.0,
        visual_treatment=visual_treatment,
        duration=duration,
        zoom_ramp=zoom_ramp_cache_dict(
            visual_treatment,
            visual_mode=visual_mode,
            duration=duration,
            fps=30,
        ),
        tool_version="2.14.4",
    )


class CacheKeyingTests(unittest.TestCase):
    def test_key_changes_with_duration_same_everything_else(self) -> None:
        # Identical source, narration, treatment and canvas — only the
        # segment duration (and therefore the ramp span) differs.
        short_key = _key(duration=2.5)
        long_key = _key(duration=7.5)
        self.assertNotEqual(short_key, long_key)

    def test_short_window_render_is_not_reused_for_longer_segment(self) -> None:
        # The Ep. 11 failure shape at the reuse gate: render_segment looks
        # up `{seg_id}_{cache_key}.mp4`. A file rendered for the 2.5s
        # window exists in the cache; the 7.5s segment must resolve to a
        # DIFFERENT path that does not exist, forcing a re-render.
        seg_id = "shot053"
        short_key = _key(duration=2.5)
        long_key = _key(duration=7.5)
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            short_path = cache_dir / f"{seg_id}_{short_key}.mp4"
            short_path.write_bytes(b"stale short-window render")
            long_path = cache_dir / f"{seg_id}_{long_key}.mp4"
            self.assertTrue(short_path.is_file())
            self.assertNotEqual(short_path, long_path)
            self.assertFalse(long_path.exists())

    def test_key_changes_with_zoom_rate(self) -> None:
        slow = VisualTreatmentSpec(
            crop="full",
            zoom=ZoomSpec(mode="push_in", rate=0.07),
            zoom_specified=True,
        )
        fast = VisualTreatmentSpec(
            crop="full",
            zoom=ZoomSpec(mode="push_in", rate=0.12),
            zoom_specified=True,
        )
        self.assertNotEqual(
            _key(duration=7.5, visual_treatment=slow, visual_mode="loop"),
            _key(duration=7.5, visual_treatment=fast, visual_mode="loop"),
        )

    def test_key_changes_with_zoom_direction(self) -> None:
        # push_in (1.00 -> 1.12) and pull_out (1.12 -> 1.00) share mode
        # rate and span; the ramp start/end swap must still split the key.
        push = VisualTreatmentSpec(
            crop="full",
            zoom=ZoomSpec(mode="push_in", rate=0.12),
            zoom_specified=True,
        )
        pull = VisualTreatmentSpec(
            crop="full",
            zoom=ZoomSpec(mode="pull_out", rate=0.12),
            zoom_specified=True,
        )
        self.assertNotEqual(
            _key(duration=7.5, visual_treatment=push, visual_mode="loop"),
            _key(duration=7.5, visual_treatment=pull, visual_mode="loop"),
        )

    def test_zoom_ramp_payload_shape_and_key_stability(self) -> None:
        ramp_long = zoom_ramp_cache_dict(None, visual_mode="still", duration=7.5, fps=30)
        self.assertEqual(ramp_long["mode"], "push_in")
        self.assertEqual(ramp_long["start"], 1.0)
        self.assertEqual(ramp_long["end"], 1.12)
        self.assertEqual(ramp_long["span_seconds"], 7.5)
        self.assertEqual(ramp_long["span_frames"], 225)
        self.assertEqual(ramp_long["anchor"], [0.5, 0.5])
        ramp_short = zoom_ramp_cache_dict(None, visual_mode="still", duration=2.5, fps=30)
        self.assertEqual(ramp_short["span_frames"], 75)
        # Deterministic: identical parameters reproduce the identical key,
        # so legitimate reuse (true parameter match) still hits the cache.
        self.assertEqual(_key(duration=7.5), _key(duration=7.5))


if __name__ == "__main__":
    unittest.main()

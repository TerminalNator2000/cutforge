"""CutForge v2.17.0 — Center-Locked Zoom (zoom drift fix).

Regression suite for the residual "zoom drift" Mark caught in Behind the
Mask Ep. 14 (2026-12-16). The Dec 12, 2026 noon QC (patch-track affine
fits) had already proven the zoompan center formulas and anchors right;
what remained was zoompan itself: it quantizes its crop window to integer
pixels at the resolution it runs at, and Ep. 14's episode build script ran
it at native 1280x720 (CutForge core ran stills at only 1.25x), so the
push-in stepped unevenly frame to frame and read as wandering on screen.

v2.17.0 replaces every zoompan push-in/pull-out in
`_build_visual_filter_chain` with a CENTER-LOCKED SUPERSAMPLED CROP zoom:
upscale x4, animate a crop whose x/y are computed from the crop size
(centered by construction), lanczos downscale. These tests pin:

  - none of the four zoom paths (untreated still, treated loop, treated
    stretch, treated still) emits zoompan at output resolution anymore -
    zoompan runs only at the x4 supersampled size;
  - every path emits the supersampled center-locked chain;
  - the v2.14.4 parameter-keyed cache still discriminates zoom ramps and
    durations (a fix that re-keyed renders wrongly would resurrect the
    Ep. 11 stale-cache failure);
  - a still push-in still renders end to end through the new chain.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

import cutforge
from cutforge.cache import compute_segment_cache_key, zoom_ramp_cache_dict
from cutforge.media import probe_duration, run_ffmpeg
from cutforge.pipeline import _build_visual_filter_chain, build_project, plan_project
from cutforge.schema import VisualTreatmentSpec, ZoomSpec
from tests.fixtures import generate_color_clip, generate_wav


def _write_av_clip(path: Path, *, duration: float = 4.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_v = path.with_suffix(".v.mp4")
    tmp_a = path.with_suffix(".a.wav")
    generate_color_clip(tmp_v, duration_seconds=duration, width=320, height=180, fps=24, color="0x204060")
    generate_wav(tmp_a, duration_seconds=duration, freq_hz=330.0)
    run_ffmpeg(
        ["-i", str(tmp_v), "-i", str(tmp_a), "-c:v", "copy", "-c:a", "aac",
         "-ar", "48000", "-ac", "2", "-shortest", "-f", "mp4", str(path)],
        description="mux test av clip",
    )
    tmp_v.unlink(missing_ok=True)
    tmp_a.unlink(missing_ok=True)
    return path


def _make_project(root: Path, segment: dict) -> Path:
    _write_av_clip(root / "clips" / "take_01.mp4", duration=4.0)
    Image.new("RGB", (320, 180), (32, 64, 96)).save(root / "clips" / "card.png")
    segment.setdefault("narration_audio", "clips/take_01.mp4")
    segment.setdefault("caption_text", "Center-locked zoom test segment.")
    segment.setdefault("theme", "blue")
    proj = {
        "title": "Center-Locked Zoom",
        "width": 320,
        "height": 180,
        "fps": 24,
        "web_size_cap_mb": 20.0,
        "loop_guard": {"enabled": False},
        "segments": [segment],
    }
    proj_path = root / "project.json"
    proj_path.write_text(json.dumps(proj, indent=2) + "\n", encoding="utf-8")
    return proj_path


def _chain_for(segment: dict) -> str:
    with tempfile.TemporaryDirectory(prefix="cf_v217_chain_") as td:
        proj_path = _make_project(Path(td), segment)
        plan = plan_project(proj_path)
        _, vf = _build_visual_filter_chain(plan, plan.segments[0])
        return vf


class CenterLockedZoomChainTests(unittest.TestCase):
    """All four zoom paths emit the center-locked supersampled crop chain."""

    def assert_center_locked(self, vf: str) -> None:
        # zoompan may only run at the x4 supersampled size (1280x720 for
        # the 320x180 test canvas), never at output size, and the chain
        # must end in the lanczos downscale.
        self.assertIn("scale=1280:720:force_original_aspect_ratio=increase", vf)
        self.assertIn("zoompan", vf)
        self.assertIn("s=1280x720", vf)
        self.assertNotIn("s=320x180", vf)
        self.assertIn("scale=320:180:flags=lanczos", vf)

    def test_untreated_still_fast_path(self) -> None:
        vf = _chain_for({"id": "seg_01", "visual": {"source": "clips/card.png", "mode": "still"}})
        self.assert_center_locked(vf)
        self.assertIn("1+0.120000*min(1,on/", vf)  # still default rate 0.12

    def test_treated_loop_push_in(self) -> None:
        vf = _chain_for({
            "id": "seg_01",
            "visual": {"source": "clips/take_01.mp4", "mode": "loop"},
            "visual_treatment": {"zoom": {"mode": "push_in", "rate": 0.07}},
        })
        self.assert_center_locked(vf)
        self.assertIn("1+0.070000*min(1,on/", vf)

    def test_treated_stretch_pull_out(self) -> None:
        vf = _chain_for({
            "id": "seg_01",
            "visual": {"source": "clips/take_01.mp4", "mode": "stretch"},
            "visual_treatment": {"zoom": {"mode": "pull_out", "rate": 0.07}},
        })
        self.assert_center_locked(vf)
        self.assertIn("1.070000-0.070000*min(1,on/", vf)

    def test_treated_still_push_in(self) -> None:
        vf = _chain_for({
            "id": "seg_01",
            "visual": {"source": "clips/card.png", "mode": "still"},
            "visual_treatment": {"zoom": {"mode": "push_in", "rate": 0.07}},
        })
        self.assert_center_locked(vf)
        self.assertIn("1+0.070000*min(1,on/", vf)


class CenterLockedZoomCacheTests(unittest.TestCase):
    """v2.14.4 parameter keying still discriminates ramps after the fix."""

    def _key(self, *, duration: float, visual_treatment=None) -> str:
        return compute_segment_cache_key(
            visual_hash="a" * 64,
            narration_hash="b" * 64,
            cards=[],
            theme="news",
            visual_mode="still",
            width=1280,
            height=720,
            fps=24,
            visual_start=0.0,
            visual_treatment=visual_treatment,
            duration=duration,
            zoom_ramp=zoom_ramp_cache_dict(
                visual_treatment, visual_mode="still", duration=duration, fps=24
            ),
            tool_version=cutforge.__version__,
        )

    def test_key_changes_with_zoom_rate_and_duration(self) -> None:
        t_slow = VisualTreatmentSpec(zoom=ZoomSpec(mode="push_in", rate=0.07), zoom_specified=True)
        t_fast = VisualTreatmentSpec(zoom=ZoomSpec(mode="push_in", rate=0.12), zoom_specified=True)
        self.assertNotEqual(self._key(duration=4.0, visual_treatment=t_slow),
                            self._key(duration=4.0, visual_treatment=t_fast))
        self.assertNotEqual(self._key(duration=4.0, visual_treatment=t_slow),
                            self._key(duration=8.0, visual_treatment=t_slow))
        self.assertEqual(self._key(duration=4.0, visual_treatment=t_slow),
                         self._key(duration=4.0, visual_treatment=t_slow))


class CenterLockedZoomRenderTests(unittest.TestCase):
    def test_still_push_in_renders_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cf_v217_render_") as td:
            root = Path(td)
            proj_path = _make_project(root, {
                "id": "seg_01",
                "visual": {"source": "clips/card.png", "mode": "still"},
            })
            rep = build_project(proj_path, skip_web=True)
            self.assertIsNotNone(rep.master_path)
            assert rep.master_path is not None
            self.assertAlmostEqual(probe_duration(Path(rep.master_path)), 4.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()

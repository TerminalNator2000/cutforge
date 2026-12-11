"""CutForge v2.14.0 Part A — Live Edit acceptance tests."""

from __future__ import annotations

import json
import math
import re
import struct
import tempfile
import threading
import unittest
import urllib.request
import wave
from pathlib import Path
from typing import Any

from cutforge.cache import sha256_file
from cutforge.capture_ui import CaptureUIController, create_capture_ui_server
from cutforge.live_edit import (
    reset_segment_edit,
    split_segment_at_playhead,
    undo_last_edit,
    update_segment_edit,
)
from cutforge.media import probe_duration, run_ffmpeg
from cutforge.pipeline import (
    _build_visual_filter_chain,
    build_project,
    build_segment_audio_filter,
    plan_project,
)
from cutforge.schema import load_project
from tests.fixtures import generate_color_clip, generate_wav


def _write_av_clip(path: Path, *, duration: float = 4.0, freq_hz: float = 330.0) -> Path:
    """Create a deterministic MP4 with both video and sine-tone audio."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_v = path.with_suffix(".v.mp4")
    tmp_a = path.with_suffix(".a.wav")
    generate_color_clip(tmp_v, duration_seconds=duration, width=320, height=180, fps=24, color="0x204060")
    generate_wav(tmp_a, duration_seconds=duration, freq_hz=freq_hz)
    run_ffmpeg(
        [
            "-i", str(tmp_v),
            "-i", str(tmp_a),
            "-c:v", "copy",
            "-c:a", "aac",
            "-ar", "48000",
            "-ac", "2",
            "-shortest",
            "-f", "mp4",
            str(path),
        ],
        description="mux test av clip",
    )
    tmp_v.unlink(missing_ok=True)
    tmp_a.unlink(missing_ok=True)
    return path


def _make_simple_project(root: Path, *, title: str = "Live Edit Demo", duration: float = 4.0) -> tuple[Path, Path]:
    clip = _write_av_clip(root / "clips" / "take_01.mp4", duration=duration)
    proj = {
        "title": title,
        "width": 320,
        "height": 180,
        "fps": 24,
        "web_size_cap_mb": 20.0,
        "loop_guard": {"enabled": False},
        "segments": [
            {
                "id": "seg_01",
                "theme": "blue",
                "visual": {"source": "clips/take_01.mp4", "mode": "stretch"},
                "narration_audio": "clips/take_01.mp4",
                "caption_text": "Live edit camera take.",
            }
        ],
    }
    proj_path = root / "project.json"
    proj_path.write_text(json.dumps(proj, indent=2) + "\n", encoding="utf-8")
    return proj_path, clip


def _measure_wav_rms(media_path: Path, scratch_dir: Path) -> float:
    out_wav = scratch_dir / f"{media_path.stem}_rms.wav"
    run_ffmpeg(
        ["-i", str(media_path), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(out_wav)],
        description="extract wav for RMS measurement",
    )
    with wave.open(str(out_wav), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / float(len(samples))) / 32768.0


def _http_req(url: str, *, method: str = "GET", body: dict[str, Any] | None = None) -> tuple[int, str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, resp.read().decode("utf-8")


class TestV214LiveEdit(unittest.TestCase):
    """Part A — Live Edit non-destructive trim, split, speed, volume, and editor panel tests."""

    def test_trim_fields_roundtrip(self) -> None:
        """trim_in, trim_out, speed, and volume round-trip in project.json without modifying source media."""
        with tempfile.TemporaryDirectory(prefix="cf_v214_trim_") as td:
            root = Path(td)
            proj_path, clip = _make_simple_project(root, duration=4.0)
            src_hash_before = sha256_file(clip)

            res = update_segment_edit(
                proj_path,
                "seg_01",
                trim_in=0.5,
                trim_out=2.5,
                speed=1.25,
                volume=0.8,
            )
            self.assertTrue(res["saved"])
            self.assertEqual(sha256_file(clip), src_hash_before, "Source media must NEVER be modified")

            spec, issues = load_project(proj_path)
            self.assertIsNotNone(spec)
            assert spec is not None
            errors = [i for i in issues if i.level == "error"]
            self.assertEqual(errors, [], f"Unexpected validation errors: {errors}")
            seg = spec.segments[0]
            self.assertAlmostEqual(seg.trim_in or 0.0, 0.5, places=3)
            self.assertAlmostEqual(seg.trim_out or 0.0, 2.5, places=3)
            self.assertAlmostEqual(seg.speed, 1.25, places=3)
            self.assertAlmostEqual(seg.volume, 0.8, places=3)
            self.assertTrue(seg.has_live_edit_overrides)

            # Build and confirm output length matches trimmed/sped span (~2.0 / 1.25 = 1.6s)
            rep = build_project(proj_path, skip_web=True)
            self.assertIsNotNone(rep.master_path)
            assert rep.master_path is not None
            actual_dur = probe_duration(Path(rep.master_path))
            self.assertAlmostEqual(actual_dur, 1.6, delta=0.35)
            self.assertEqual(sha256_file(clip), src_hash_before)

    def test_split_at_playhead(self) -> None:
        """Split at playhead divides one segment into two whose trimmed spans sum to the exact original span."""
        with tempfile.TemporaryDirectory(prefix="cf_v214_split_") as td:
            root = Path(td)
            proj_path, clip = _make_simple_project(root, duration=4.0)
            src_hash_before = sha256_file(clip)

            # Set an initial trimmed window [0.4, 3.6] (span = 3.2s) then split at 1.9s
            update_segment_edit(proj_path, "seg_01", trim_in=0.4, trim_out=3.6)
            res = split_segment_at_playhead(proj_path, "seg_01", 1.9)
            self.assertTrue(res["split"])
            self.assertTrue(res["can_undo"])
            self.assertEqual(sha256_file(clip), src_hash_before)

            spec, issues = load_project(proj_path)
            self.assertIsNotNone(spec)
            assert spec is not None
            self.assertEqual([i for i in issues if i.level == "error"], [])
            self.assertEqual(len(spec.segments), 2)

            s1, s2 = spec.segments
            self.assertAlmostEqual(s1.trim_in or 0.0, 0.4, places=3)
            self.assertAlmostEqual(s1.trim_out or 0.0, 1.9, places=3)
            self.assertAlmostEqual(s2.trim_in or 0.0, 1.9, places=3)
            self.assertAlmostEqual(s2.trim_out or 0.0, 3.6, places=3)
            span1 = (s1.trim_out or 0.0) - (s1.trim_in or 0.0)
            span2 = (s2.trim_out or 0.0) - (s2.trim_in or 0.0)
            self.assertAlmostEqual(span1 + span2, 3.2, places=3)

            # Undo restores original single segment cleanly
            undone = undo_last_edit(proj_path)
            self.assertTrue(undone["undone"])
            spec_after, _ = load_project(proj_path)
            assert spec_after is not None
            self.assertEqual(len(spec_after.segments), 1)
            self.assertAlmostEqual(spec_after.segments[0].trim_out or 0.0, 3.6, places=3)

    def test_speed_render_uses_setpts_atempo(self) -> None:
        """Non-default segment speed applies ffmpeg setpts (video) and atempo (audio) and scales duration."""
        with tempfile.TemporaryDirectory(prefix="cf_v214_speed_") as td:
            root = Path(td)
            proj_path, _ = _make_simple_project(root, duration=4.0)
            update_segment_edit(proj_path, "seg_01", speed=1.5)

            plan = plan_project(proj_path)
            seg = plan.segments[0]
            _, vf = _build_visual_filter_chain(plan, seg)
            af, amap = build_segment_audio_filter(seg, audio_idx=1)

            self.assertIn("setpts=PTS/1.500000", vf)
            self.assertIsNotNone(af)
            assert af is not None
            self.assertIn("atempo=1.500000", af)
            self.assertEqual(amap, "[abase]")

            rep = build_project(proj_path, skip_web=True)
            assert rep.master_path is not None
            dur = probe_duration(Path(rep.master_path))
            self.assertAlmostEqual(dur, 4.0 / 1.5, delta=0.35)

    def test_volume_render_uses_volume_filter(self) -> None:
        """Non-default segment volume applies ffmpeg volume filter and changes output audio amplitude."""
        with tempfile.TemporaryDirectory(prefix="cf_v214_vol_") as td:
            root = Path(td)
            proj_low, _ = _make_simple_project(root / "low", title="Low Vol", duration=2.4)
            proj_high, _ = _make_simple_project(root / "high", title="High Vol", duration=2.4)

            update_segment_edit(proj_low, "seg_01", volume=0.25)
            update_segment_edit(proj_high, "seg_01", volume=1.5)

            plan_low = plan_project(proj_low)
            af_low, amap_low = build_segment_audio_filter(plan_low.segments[0], audio_idx=1)
            self.assertIsNotNone(af_low)
            assert af_low is not None
            self.assertIn("volume=0.250000", af_low)
            self.assertEqual(amap_low, "[abase]")

            plan_high = plan_project(proj_high)
            af_high, _ = build_segment_audio_filter(plan_high.segments[0], audio_idx=1)
            assert af_high is not None
            self.assertIn("volume=1.500000", af_high)

            rep_low = build_project(proj_low, skip_web=True)
            rep_high = build_project(proj_high, skip_web=True)
            assert rep_low.master_path and rep_high.master_path

            rms_low = _measure_wav_rms(Path(rep_low.master_path), root)
            rms_high = _measure_wav_rms(Path(rep_high.master_path), root)
            self.assertGreater(rms_high, rms_low * 3.0, f"Expected boosted RMS > 3x quiet RMS ({rms_high:.4f} vs {rms_low:.4f})")

    def test_default_segment_render_unchanged(self) -> None:
        """A segment with all-default Live Edit fields renders through the exact legacy path (zero new filters)."""
        with tempfile.TemporaryDirectory(prefix="cf_v214_default_") as td:
            root = Path(td)
            proj_path, _ = _make_simple_project(root, duration=2.4)

            plan = plan_project(proj_path)
            seg = plan.segments[0]
            self.assertFalse(seg.spec.has_live_edit_overrides)
            self.assertIsNone(seg.spec.live_edit_cache_dict())
            self.assertIsNone(seg.effective_duration)

            in_args, vf = _build_visual_filter_chain(plan, seg)
            af, amap = build_segment_audio_filter(seg, audio_idx=1)

            self.assertEqual(in_args, ["-i", str(seg.visual_path)])
            self.assertNotIn("setpts=PTS/", vf)
            self.assertIsNone(af, "Default segment must add ZERO audio filters")
            self.assertEqual(amap, "1:a:0")

    def test_editor_route_serves_panel(self) -> None:
        """GET /editor serves the Live Edit panel with player, trim handles, split, speed, volume, and shortcuts."""
        with tempfile.TemporaryDirectory(prefix="cf_v214_edroute_") as td:
            root = Path(td)
            proj_path, _ = _make_simple_project(root, duration=3.0)
            ctrl = CaptureUIController(project_path=proj_path, workspace_dir=root, bank_auto_seed=False)
            srv = create_capture_ui_server(ctrl, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                status, html = _http_req(f"http://127.0.0.1:{port}/editor")
                self.assertEqual(status, 200)
                for marker in (
                    'id="liveEditPanel"',
                    'id="liveEditVideo"',
                    'id="trimInHandle"',
                    'id="trimOutHandle"',
                    "Set In at Playhead",
                    "Set Out at Playhead",
                    "Split at Playhead",
                    'id="liveSpeedSlider"',
                    'id="liveVolumeSlider"',
                    "90%",
                    "100%",
                    "110%",
                    "Reset",
                    "Done",
                    "Saved &#10003;",
                    "<kbd>Space</kbd>",
                    "<kbd>[</kbd>",
                    "<kbd>]</kbd>",
                    "<kbd>S</kbd>",
                ):
                    self.assertIn(marker, html, f"Missing Live Edit control/marker: {marker}")
                # No Save button in Live Edit
                self.assertIsNone(re.search(r"<button[^>]*>\s*Save\s*</button>", html, flags=re.IGNORECASE))
            finally:
                srv.shutdown()
                srv.server_close()

    def test_reset_restores_defaults(self) -> None:
        """Reset restores trim_in/trim_out/speed/volume back to defaults without touching source media."""
        with tempfile.TemporaryDirectory(prefix="cf_v214_reset_") as td:
            root = Path(td)
            proj_path, clip = _make_simple_project(root, duration=4.0)
            src_hash = sha256_file(clip)

            update_segment_edit(proj_path, "seg_01", trim_in=0.6, trim_out=3.0, speed=1.4, volume=0.5)
            res = reset_segment_edit(proj_path, "seg_01")
            self.assertTrue(res["reset"])
            self.assertTrue(res["can_undo"])

            spec, _ = load_project(proj_path)
            assert spec is not None
            seg = spec.segments[0]
            self.assertIsNone(seg.trim_in)
            self.assertIsNone(seg.trim_out)
            self.assertEqual(seg.speed, 1.0)
            self.assertEqual(seg.volume, 1.0)
            self.assertFalse(seg.has_live_edit_overrides)
            self.assertEqual(sha256_file(clip), src_hash)


if __name__ == "__main__":
    unittest.main()

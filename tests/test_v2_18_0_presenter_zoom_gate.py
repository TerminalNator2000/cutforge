"""CutForge v2.18.0 — Presenter Zoom Integrity Gate.

Regression suite for the fake-interview mini failure (2026-12-18): the
assembly pass put a push-in on every short segment over gate-verified
performance renders, the desk-surface drift instrument decomposed the
motion and passed it, and the delivered file's host face grew 5-12% inside
every segment, snapped back at every cut, and migrated/warped on the
tight-crop segment. Mark caught it at his gate; the piece was burned down
under the standing rule (patch the code, burn the video, reshoot).

The patch is a measured gate INSIDE the build: whenever a segment carrying
a banked presenter receives a zoom, the presenter's face (bank mouth
geometry expanded to the face box) is tracked through the treated render
and delivery BLOCKS unless the zoom is a clean, centred, isotropic ramp at
a presenter-safe rate. These tests pin:

  - a genuine center-locked push-in over a presenter passes;
  - a zoom that drags the face off its centre-locked path fails (centre);
  - a zoom that stretches the face unevenly fails (anisotropy);
  - a ramp that changes face scale faster than the presenter cap fails
    (velocity — the burned mini ran 0.12 over 1.52s, ~7.9%/s);
  - a render whose face cannot be tracked fails closed;
  - no zoom -> gate skipped; no presenter -> gate not applicable;
  - wiring: build_project raises SegmentGateFailure for a violating
    presenter segment and builds the identical treatment fine without a
    presenter attached.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from cutforge.bank import import_registry
from cutforge.gates import check_presenter_cut_continuity, check_presenter_zoom_integrity
from cutforge.media import run_ffmpeg
from cutforge.pipeline import BuildError, SegmentGateFailure, _center_locked_zoom_filters, build_project
from tests.fixtures import generate_color_clip, generate_wav

W, H, FPS = 640, 360, 24
# Printed mouth of the synthetic presenter (px (300,204)-(340,218) at 640x360).
MOUTH_BOX = (300 / W, 204 / H, 40 / W, 14 / H)


def _draw_presenter(path: Path) -> Path:
    img = Image.new("RGB", (W, H), (23, 25, 33))
    d = ImageDraw.Draw(img)
    for gx in range(20, W, 40):
        for gy in range(16, 300, 40):
            d.ellipse((gx, gy, gx + 3, gy + 3), fill=(44, 64, 84))
    d.rectangle((0, 300, W, H), fill=(15, 16, 20))
    d.rectangle((0, 298, W, 302), fill=(90, 100, 110))
    d.ellipse((232, 58, 408, 300), fill=(232, 232, 232))  # hood
    d.ellipse((262, 80, 378, 256), fill=(216, 172, 138))  # face
    d.rectangle((258, 76, 382, 124), fill=(18, 18, 18))  # beanie band
    d.ellipse((288, 138, 308, 150), fill=(25, 25, 30))  # eyes
    d.ellipse((332, 138, 352, 150), fill=(25, 25, 30))
    d.rectangle((266, 182, 374, 252), fill=(240, 240, 240))  # printed mask
    d.ellipse((282, 196, 318, 214), fill=(15, 15, 15))  # mustache L
    d.ellipse((322, 196, 358, 214), fill=(15, 15, 15))  # mustache R
    d.polygon((308, 224, 332, 224, 320, 246), fill=(15, 15, 15))  # goatee
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def _static_clip(png: Path, out: Path, duration: float) -> Path:
    run_ffmpeg(
        ["-loop", "1", "-framerate", str(FPS), "-i", str(png), "-t", f"{duration:.3f}",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS), "-f", "mp4", str(out)],
        description="static presenter clip",
    )
    return out


def _pil_transform_clip(png: Path, out: Path, duration: float, transform) -> Path:
    """Render a clip by applying `transform(img, frac) -> img` per frame."""
    base = Image.open(png).convert("RGB")
    n = int(round(duration * FPS))
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-framerate", str(FPS),
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(FPS),
         "-f", "mp4", str(out)],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for i in range(n):
        frac = i / max(1, n - 1)
        frame = transform(base, frac)
        import io

        buf = io.BytesIO()
        frame.save(buf, format="PNG")
        proc.stdin.write(buf.getvalue())
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise AssertionError("ffmpeg failed rendering transform clip")
    return out


def _zoomed(base: Image.Image, frac: float, *, drift_px: float = 0.0, aniso: float = 0.0) -> Image.Image:
    z = 1.0 + 0.07 * frac
    zw = int(round(W * z * (1.0 + aniso * frac)))
    zh = int(round(H * z))
    img2 = base.resize((zw, zh), Image.LANCZOS)
    cx = int(round((zw - W) / 2.0 + drift_px * frac))
    cy = int(round((zh - H) / 2.0))
    return img2.crop((cx, cy, cx + W, cy + H))


class PresenterZoomGateUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="cf_zoomgate_")
        root = Path(cls._tmp.name)
        cls.png = _draw_presenter(root / "presenter.png")
        cls.source = _static_clip(cls.png, root / "source.mp4", 8.0)
        # Clean render through CutForge core's own center-locked zoom chain.
        filters = ",".join(
            ["fps=24"] + _center_locked_zoom_filters(W, H, FPS, "push_in", 0.07, 192)
        )
        cls.clean = root / "clean.mp4"
        run_ffmpeg(
            ["-i", str(cls.source), "-vf", filters, "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-f", "mp4", str(cls.clean)],
            description="clean center-locked push-in",
        )
        cls.drift = _pil_transform_clip(
            cls.png, root / "drift.mp4", 8.0, lambda im, f: _zoomed(im, f, drift_px=26.0)
        )
        cls.aniso = _pil_transform_clip(
            cls.png, root / "aniso.mp4", 8.0, lambda im, f: _zoomed(im, f, aniso=0.07)
        )
        cls.noface = root / "noface.mp4"
        generate_color_clip(cls.noface, duration_seconds=8.0, width=W, height=H, fps=FPS, color="0x7a1f1f")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _gate(self, render: Path, **kw) -> dict:
        args = dict(zoom_mode="push_in", zoom_rate=0.07, duration=8.0)
        args.update(kw)
        return check_presenter_zoom_integrity(render, self.source, MOUTH_BOX, **args)

    def test_clean_center_locked_push_in_passes(self) -> None:
        r = self._gate(self.clean)
        self.assertEqual(r["status"], "pass", r["reason"])
        self.assertLessEqual(r["max_scale_error"], 0.03)
        self.assertLessEqual(r["max_anisotropy"], 0.025)

    def test_face_dragged_off_centre_path_fails(self) -> None:
        r = self._gate(self.drift)
        self.assertEqual(r["status"], "fail")
        self.assertIn("centre", r["reason"])

    def test_anisotropic_zoom_fails(self) -> None:
        r = self._gate(self.aniso)
        self.assertEqual(r["status"], "fail")
        self.assertIn("anisotropy", r["reason"])

    def test_velocity_cap_fails_fast_ramp(self) -> None:
        r = self._gate(self.clean, zoom_rate=0.12, duration=1.52)
        self.assertEqual(r["status"], "fail")
        self.assertIn("%/s", r["reason"])

    def test_untrackable_face_fails_closed(self) -> None:
        r = self._gate(self.noface)
        self.assertEqual(r["status"], "fail")
        self.assertIn("could not track", r["reason"])

    def test_no_zoom_is_skipped(self) -> None:
        r = self._gate(self.clean, zoom_mode="none", zoom_rate=0.0)
        self.assertEqual(r["status"], "skipped")


def _register_pair(db_path: Path, plate_path: Path, *, with_mouth_box: bool = True) -> None:
    avatar: dict = {
        "kind": "presenter",
        "assets": {"front": str(plate_path.resolve())},
        "mask_frozen": True,
    }
    if with_mouth_box:
        avatar["mouth_box"] = list(MOUTH_BOX)
    pair_obj = {
        "id": "test-presenter",
        "name": "test-presenter",
        "gender": "male",
        "lanes": ["short"],
        "voice": {"primary": "en-US-GuyNeural", "primary_name": "Test Voice", "gender": "male"},
        "avatar": avatar,
    }
    tmp_reg = db_path.parent / ".reg_test_presenter.json"
    tmp_reg.write_text(json.dumps({"version": 1, "pairs": [pair_obj]}, indent=2), encoding="utf-8")
    try:
        rep = import_registry(tmp_reg, db_path=db_path, update=True, probe_tts=False)
        if rep.skipped_errors:
            raise AssertionError(f"Failed to register test pair: {rep.skipped_errors}")
    finally:
        tmp_reg.unlink(missing_ok=True)


def _write_project(root: Path, *, presenter: bool, rate: float, audio_dur: float, clip: Path) -> Path:
    wav = root / f"narr_{audio_dur}.wav"
    if not wav.exists():
        generate_wav(wav, duration_seconds=audio_dur, freq_hz=220.0)
    seg: dict = {
        "id": "seg000",
        "theme": "red",
        "visual": {"source": str(clip.resolve()), "mode": "loop"},
        "narration_audio": str(wav.resolve()),
        "caption_text": "A short presenter line for the zoom gate wiring test.",
        "visual_treatment": {"crop": "full", "zoom": {"mode": "push_in", "rate": rate}},
    }
    if presenter:
        seg["presenter_id"] = "test-presenter"
    project = {
        "title": "Zoom Gate Wiring Test",
        "width": W,
        "height": H,
        "fps": FPS,
        "segments": [seg],
    }
    proj = root / "project.json"
    proj.write_text(json.dumps(project, indent=1), encoding="utf-8")
    return proj


class PresenterZoomGateWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="cf_zoomgate_wire_")
        cls.root = Path(cls._tmp.name)
        cls.png = _draw_presenter(cls.root / "presenter.png")
        cls.clip = _static_clip(cls.png, cls.root / "take.mp4", 10.0)
        cls.db = cls.root / "bank.db"
        _register_pair(cls.db, cls.png)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _proj_dir(self, name: str) -> Path:
        d = self.root / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def test_presenter_clean_push_in_builds(self) -> None:
        proj = _write_project(self._proj_dir("ok"), presenter=True, rate=0.07, audio_dur=8.0, clip=self.clip)
        report = build_project(proj, db_path=self.db)
        self.assertTrue(report.master_path and Path(report.master_path).exists())

    def test_presenter_velocity_violation_blocks_build(self) -> None:
        proj = _write_project(self._proj_dir("fast"), presenter=True, rate=0.12, audio_dur=1.52, clip=self.clip)
        with self.assertRaises(SegmentGateFailure) as ctx:
            build_project(proj, db_path=self.db)
        self.assertIn("presenter_zoom_integrity", str(ctx.exception) + json.dumps(ctx.exception.attempts))

    def test_same_treatment_without_presenter_builds(self) -> None:
        proj = _write_project(self._proj_dir("nopres"), presenter=False, rate=0.12, audio_dur=1.52, clip=self.clip)
        report = build_project(proj, db_path=self.db)
        self.assertTrue(report.master_path and Path(report.master_path).exists())




def _const_zoom(base: Image.Image, z: float) -> Image.Image:
    zw, zh = int(round(W * z)), int(round(H * z))
    img2 = base.resize((zw, zh), Image.LANCZOS)
    cx, cy = (zw - W) // 2, (zh - H) // 2
    return img2.crop((cx, cy, cx + W, cy + H))


class PresenterCutContinuityUnitTests(unittest.TestCase):
    """Assembly-level companion gate: the face may not pump at a cut."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="cf_cutgate_")
        root = Path(cls._tmp.name)
        cls.png = _draw_presenter(root / "presenter.png")
        cls.source = _static_clip(cls.png, root / "source.mp4", 8.0)
        filters = ",".join(
            ["fps=24"] + _center_locked_zoom_filters(W, H, FPS, "push_in", 0.07, 192)
        )
        cls.pushin = root / "pushin.mp4"
        run_ffmpeg(
            ["-i", str(cls.source), "-vf", filters, "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-f", "mp4", str(cls.pushin)],
            description="cut-gate push-in render",
        )
        cls.tight = _pil_transform_clip(
            cls.png, root / "tight.mp4", 8.0, lambda im, f: _const_zoom(im, 1.55)
        )
        cls.noface = root / "noface.mp4"
        generate_color_clip(cls.noface, duration_seconds=8.0, width=W, height=H, fps=FPS, color="0x7a1f1f")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_cut_to_tight_scale_fails(self) -> None:
        r = check_presenter_cut_continuity(self.pushin, self.source, self.tight, MOUTH_BOX)
        self.assertEqual(r["status"], "fail", r["reason"])
        self.assertGreater(r["jump"], 0.10)

    def test_cut_between_gentle_push_ins_passes(self) -> None:
        r = check_presenter_cut_continuity(self.pushin, self.source, self.pushin, MOUTH_BOX)
        self.assertEqual(r["status"], "pass", r["reason"])
        self.assertLessEqual(r["jump"], 0.10)

    def test_cut_to_different_plate_is_skipped_not_failed(self) -> None:
        r = check_presenter_cut_continuity(self.pushin, self.source, self.noface, MOUTH_BOX)
        self.assertEqual(r["status"], "skipped", r["reason"])


def _write_project_multi(root: Path, segments: list[dict], clip: Path) -> Path:
    out_segs = []
    for i, spec in enumerate(segments):
        wav = root / f"narr_m{i}.wav"
        if not wav.exists():
            generate_wav(wav, duration_seconds=spec["dur"], freq_hz=220.0)
        seg: dict = {
            "id": f"seg{i:03d}",
            "theme": "red",
            "presenter_id": "test-presenter",
            "visual": {"source": str(clip.resolve()), "mode": "loop"},
            "narration_audio": str(wav.resolve()),
            "caption_text": f"Zoom gate multi-segment line {i}.",
        }
        if spec.get("treatment") is not None:
            seg["visual_treatment"] = spec["treatment"]
        out_segs.append(seg)
    project = {"title": "Zoom Gate Multi Test", "width": W, "height": H, "fps": FPS, "segments": out_segs}
    proj = root / "project.json"
    proj.write_text(json.dumps(project, indent=1), encoding="utf-8")
    return proj


class PresenterCutContinuityWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="cf_cutgate_wire_")
        cls.root = Path(cls._tmp.name)
        cls.png = _draw_presenter(cls.root / "presenter.png")
        cls.clip = _static_clip(cls.png, cls.root / "take.mp4", 10.0)
        cls.db = cls.root / "bank.db"
        _register_pair(cls.db, cls.png)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _proj_dir(self, name: str) -> Path:
        d = self.root / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def test_tight_crop_cut_blocks_build(self) -> None:
        proj = _write_project_multi(
            self._proj_dir("tightcut"),
            [
                {"dur": 4.0, "treatment": {"crop": "full", "zoom": {"mode": "push_in", "rate": 0.05}}},
                {"dur": 4.0, "treatment": {"crop": "tight_center"}},
            ],
            self.clip,
        )
        with self.assertRaises(BuildError) as ctx:
            build_project(proj, db_path=self.db)
        self.assertIn("cut-continuity", str(ctx.exception))

    def test_gentle_ramps_across_cut_build(self) -> None:
        proj = _write_project_multi(
            self._proj_dir("gentle"),
            [
                {"dur": 4.0, "treatment": {"crop": "full", "zoom": {"mode": "push_in", "rate": 0.05}}},
                {"dur": 4.0, "treatment": {"crop": "full", "zoom": {"mode": "push_in", "rate": 0.05}}},
            ],
            self.clip,
        )
        report = build_project(proj, db_path=self.db)
        self.assertTrue(report.master_path and Path(report.master_path).exists())

    def test_no_mouth_box_pair_skips_cut_gate_and_builds(self) -> None:
        # Regression (pre-push adjudication, 2026-12-18): the first cut-gate
        # wiring raised BuildError for ANY multi-segment presenter build whose
        # pair had no banked mouth_box — breaking the v2.16 covered-mouth
        # performance flow, whose pairs legitimately ship without one
        # (test_v2_16_ws2_performance errored on the patched tree, passed on
        # the pre-patch tree). A mouth-box-less pair is UNMEASURABLE for the
        # cut gate: skipped, never failed.
        db2 = self.root / "bank_nomouth.db"
        _register_pair(db2, self.png, with_mouth_box=False)
        proj = _write_project_multi(
            self._proj_dir("nomouth"),
            [
                {"dur": 4.0, "treatment": None},
                {"dur": 4.0, "treatment": None},
            ],
            self.clip,
        )
        report = build_project(proj, db_path=db2)
        self.assertTrue(report.master_path and Path(report.master_path).exists())


if __name__ == "__main__":
    unittest.main()

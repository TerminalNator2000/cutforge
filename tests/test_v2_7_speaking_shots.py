"""CutForge v2.7.0 Speaking Shots acceptance tests & calibration fixtures (Tests 71-76)."""

from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from PIL import Image, ImageDraw

from cutforge.bank import get_character, list_characters
from cutforge.bank_ui import BankUIController
from cutforge.media import probe_media, run_ffmpeg
from cutforge.speaking import (
    SPEAKING_EXCESS_THRESHOLD_MAD,
    SPEAKING_MOTION_THRESHOLD_MAD,
    render_speaking_plate_video,
    verify_speaking_motion,
)
from tests.test_acceptance import REPO_ROOT
from tests.test_v2_0_acceptance import run_cli_env


# Canonical relative mouth box for the deterministic portrait calibration plate
CALIBRATION_MOUTH_BOX = (0.38, 0.62, 0.24, 0.12)


def write_portrait_plate(
    path: Path,
    *,
    width: int = 640,
    height: int = 360,
    bg_color: tuple[int, int, int] = (24, 34, 48),
) -> Path:
    """Create a deterministic studio presenter portrait plate PNG for speaking-shot calibration."""
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(im)

    # Shoulders / suit
    draw.ellipse((int(width * 0.22), int(height * 0.72), int(width * 0.78), int(height * 1.15)), fill=(52, 62, 78))
    # Head oval
    draw.ellipse((int(width * 0.34), int(height * 0.16), int(width * 0.66), int(height * 0.80)), fill=(214, 174, 146))
    # Eyes
    draw.ellipse((int(width * 0.41), int(height * 0.36), int(width * 0.46), int(height * 0.42)), fill=(35, 38, 44))
    draw.ellipse((int(width * 0.54), int(height * 0.36), int(width * 0.59), int(height * 0.42)), fill=(35, 38, 44))
    # Nose bridge
    draw.line((int(width * 0.50), int(height * 0.43), int(width * 0.50), int(height * 0.55)), fill=(168, 128, 102), width=3)
    # Closed lips inside CALIBRATION_MOUTH_BOX (0.38..0.62, 0.62..0.74)
    mx0, my0 = int(width * 0.42), int(height * 0.66)
    mx1, my1 = int(width * 0.58), int(height * 0.69)
    draw.rounded_rectangle((mx0, my0, mx1, my1), radius=4, fill=(162, 92, 88), outline=(120, 62, 60), width=2)
    draw.line((mx0 + 2, (my0 + my1) // 2, mx1 - 2, (my0 + my1) // 2), fill=(95, 48, 48), width=2)

    im.save(path, format="PNG")
    return path


def write_speech_like_wav(path: Path, *, duration: float = 3.6, sample_rate: int = 16000) -> Path:
    """Create a deterministic speech-rhythm WAV with alternating spoken syllables and pauses."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(round(duration * sample_rate))
    # Alternating active speech bursts (0.30-0.85s, 1.25-1.95s, 2.35-3.15s) and silence pauses
    active_windows = ((0.25, 0.90), (1.25, 2.00), (2.35, 3.20))
    frames = bytearray()
    for i in range(n_samples):
        t = i / float(sample_rate)
        amp = 0.0
        for a, b in active_windows:
            if a <= t <= b:
                # Smooth syllable modulation inside each spoken phrase
                env = 0.55 + 0.45 * abs(math.sin(2.0 * math.pi * 4.5 * (t - a)))
                amp = 15000.0 * env
                break
        if amp > 0.0:
            val = int(
                amp
                * (
                    0.65 * math.sin(2.0 * math.pi * 210.0 * t)
                    + 0.35 * math.sin(2.0 * math.pi * 430.0 * t)
                )
            )
            val = max(-32767, min(32767, val))
        else:
            val = 0
        frames.extend(struct.pack("<h", val))

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return path


def write_static_video_from_plate(plate_png: Path, out_mp4: Path, *, duration: float = 3.6, fps: int = 24) -> Path:
    """Encode a completely static (frozen-mouth) H.264 MP4 from a still plate PNG."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        [
            "-loop",
            "1",
            "-framerate",
            str(fps),
            "-i",
            str(plate_png),
            "-t",
            f"{duration:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "mp4",
            str(out_mp4),
        ],
        description="encode static video fixture",
    )
    return out_mp4


class TestV27SpeakingShots(unittest.TestCase):
    """Acceptance tests 71-76 for CutForge v2.7.0 Speaking Shots."""

    def test_71_calibration_plate_driven_passes_and_frozen_plate_fails_check(self) -> None:
        """Acceptance Test 71: Plate-driven speaking shot builds & passes check; frozen plate (Ep. 7 pattern) FAILS check naming segment & pair."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t71_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            seed_json = REPO_ROOT / "bank" / "bank.example.json"
            self.assertEqual(run_cli_env(["bank", "import", str(seed_json), "--db", str(db_path)]).returncode, 0)

            mb_str = ",".join(str(v) for v in CALIBRATION_MOUTH_BOX)
            r_mb = run_cli_env(["bank", "set-mouth-box", "presenter-cyborg-mark", mb_str, "--db", str(db_path)])
            self.assertEqual(r_mb.returncode, 0, r_mb.stderr)

            plate = write_portrait_plate(root / "clips" / "cyborg_plate.png")
            wav = write_speech_like_wav(root / "audio" / "line.wav", duration=3.6)

            # Calibration A: plate-driven speaking project (animated) -> builds & passes `cutforge check`
            proj_anim = root / "ep_speaking.json"
            proj_anim.write_text(
                json.dumps(
                    {
                        "title": "Speaking Calibration Pass",
                        "width": 640,
                        "height": 360,
                        "fps": 24,
                        "segments": [
                            {
                                "id": "cyborg_take_1",
                                "speaking": True,
                                "presenter_id": "presenter-cyborg-mark",
                                "narration_audio": "audio/line.wav",
                                "caption_text": "Welcome back to the briefing.",
                                "visual": {"source": "clips/cyborg_plate.png", "mode": "still"},
                                "theme": "blue",
                            }
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            r_build = run_cli_env(["build", str(proj_anim), "--skip-web", "--db", str(db_path)])
            self.assertEqual(r_build.returncode, 0, f"Animated speaking build failed:\n{r_build.stdout}\n{r_build.stderr}")
            master_mp4 = root / "Speaking Calibration Pass.master.mp4"
            self.assertTrue(master_mp4.is_file())

            # Prove calibration margin directly via verify_speaking_motion
            cal_pass = verify_speaking_motion(master_mp4, wav, CALIBRATION_MOUTH_BOX)
            self.assertTrue(cal_pass.passed, f"Expected speaking calibration PASS: {cal_pass}")
            self.assertGreaterEqual(cal_pass.mouth_mad, SPEAKING_MOTION_THRESHOLD_MAD)
            self.assertGreaterEqual(cal_pass.excess_mad, SPEAKING_EXCESS_THRESHOLD_MAD)

            # CLI `cutforge check` MUST PASS on the built speaking project
            r_chk_pass = run_cli_env(["check", str(proj_anim), "--db", str(db_path)])
            self.assertEqual(r_chk_pass.returncode, 0, f"Expected check PASS:\n{r_chk_pass.stdout}\n{r_chk_pass.stderr}")
            self.assertIn("CHECK OK", r_chk_pass.stdout)

            # Calibration B: same project with animation DISABLED (frozen plate, Ep. 7 pattern)
            proj_frozen = root / "ep_frozen.json"
            proj_frozen.write_text(
                json.dumps(
                    {
                        "title": "Speaking Calibration Frozen",
                        "width": 640,
                        "height": 360,
                        "fps": 24,
                        "segments": [
                            {
                                "id": "cyborg_frozen_seg",
                                "speaking": True,
                                "speaking_animate": False,
                                "presenter_id": "presenter-cyborg-mark",
                                "narration_audio": "audio/line.wav",
                                "caption_text": "Welcome back to the briefing.",
                                "visual": {"source": "clips/cyborg_plate.png", "mode": "still"},
                                "visual_treatment": {"zoom": {"mode": "none", "rate": 0.0}},
                                "theme": "blue",
                            }
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            # Build frozen fixture (simulating Ep. 7 static plate + speech audio)
            r_bld_frz = run_cli_env(["build", str(proj_frozen), "--skip-web", "--db", str(db_path)])
            self.assertEqual(r_bld_frz.returncode, 0, r_bld_frz.stderr)
            frozen_master = root / "Speaking Calibration Frozen.master.mp4"
            self.assertTrue(frozen_master.is_file())

            cal_fail = verify_speaking_motion(frozen_master, wav, CALIBRATION_MOUTH_BOX)
            self.assertFalse(cal_fail.passed, f"Expected frozen calibration FAIL: {cal_fail}")
            self.assertLess(cal_fail.mouth_mad, SPEAKING_MOTION_THRESHOLD_MAD)

            # CLI `cutforge check` MUST HARD-FAIL (non-zero) naming segment AND pair!
            r_chk_fail = run_cli_env(["check", str(proj_frozen), "--db", str(db_path)])
            self.assertNotEqual(r_chk_fail.returncode, 0, "Frozen plate speaking shot MUST fail check!")
            combined = r_chk_fail.stdout + r_chk_fail.stderr
            self.assertIn("cyborg_frozen_seg", combined)
            self.assertIn("presenter-cyborg-mark", combined)
            self.assertIn("CHECK FAILED", combined)

    def test_72_passthrough_speaking_clip_passes_and_static_clip_fails(self) -> None:
        """Acceptance Test 72: Passthrough speaking video passes check; static video mislabeled as speaking fails check."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t72_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            seed_json = REPO_ROOT / "bank" / "bank.example.json"
            self.assertEqual(run_cli_env(["bank", "import", str(seed_json), "--db", str(db_path)]).returncode, 0)
            mb_str = ",".join(str(v) for v in CALIBRATION_MOUTH_BOX)
            self.assertEqual(
                run_cli_env(["bank", "set-mouth-box", "presenter-cyborg-mark", mb_str, "--db", str(db_path)]).returncode,
                0,
            )

            plate = write_portrait_plate(root / "clips" / "plate.png")
            wav = write_speech_like_wav(root / "audio" / "line.wav", duration=3.2)

            # 1. Real/passthrough speaking video clip (mouth moving)
            speaking_clip = root / "clips" / "real_speaking.mp4"
            render_speaking_plate_video(plate, wav, CALIBRATION_MOUTH_BOX, speaking_clip, width=640, height=360, fps=24)

            proj_pass = root / "passthrough_ok.json"
            proj_pass.write_text(
                json.dumps(
                    {
                        "title": "Passthrough Speaking OK",
                        "width": 640,
                        "height": 360,
                        "fps": 24,
                        "segments": [
                            {
                                "id": "live_speaking",
                                "speaking": True,
                                "speaking_mode": "passthrough",
                                "presenter_id": "presenter-cyborg-mark",
                                "narration_audio": "audio/line.wav",
                                "caption_text": "Passthrough speaking take.",
                                "visual": {"source": "clips/real_speaking.mp4", "mode": "stretch"},
                                "theme": "bluegreen",
                            }
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            r_chk_ok = run_cli_env(["check", str(proj_pass), "--db", str(db_path)])
            self.assertEqual(r_chk_ok.returncode, 0, r_chk_ok.stdout + r_chk_ok.stderr)
            r_bld_ok = run_cli_env(["build", str(proj_pass), "--skip-web", "--db", str(db_path)])
            self.assertEqual(r_bld_ok.returncode, 0, r_bld_ok.stderr)
            r_chk_post = run_cli_env(["check", str(proj_pass), "--db", str(db_path)])
            self.assertEqual(r_chk_post.returncode, 0, r_chk_post.stdout + r_chk_post.stderr)

            # 2. Static video clip mislabeled as speaking -> MUST FAIL `cutforge check`
            static_clip = write_static_video_from_plate(plate, root / "clips" / "static_fake.mp4", duration=3.2, fps=24)
            proj_static = root / "passthrough_static.json"
            proj_static.write_text(
                json.dumps(
                    {
                        "title": "Static Clip Mislabeled Speaking",
                        "width": 640,
                        "height": 360,
                        "fps": 24,
                        "segments": [
                            {
                                "id": "mislabeled_static",
                                "speaking": True,
                                "speaking_mode": "passthrough",
                                "presenter_id": "presenter-cyborg-mark",
                                "narration_audio": "audio/line.wav",
                                "caption_text": "Static clip mislabeled.",
                                "visual": {"source": str(static_clip), "mode": "stretch"},
                                "theme": "red",
                            }
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            r_chk_bad = run_cli_env(["check", str(proj_static), "--db", str(db_path)])
            self.assertNotEqual(r_chk_bad.returncode, 0, "Static clip mislabeled as speaking MUST fail check!")
            combined = r_chk_bad.stdout + r_chk_bad.stderr
            self.assertIn("mislabeled_static", combined)
            self.assertIn("presenter-cyborg-mark", combined)

    def test_73_mask_frozen_host_exempt_builds_and_checks_clean(self) -> None:
        """Acceptance Test 73: btm-masked-host carries mask_frozen=true in seed; exempt from check, builds & checks clean."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t73_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            seed_json = REPO_ROOT / "bank" / "bank.example.json"
            self.assertEqual(run_cli_env(["bank", "import", str(seed_json), "--db", str(db_path)]).returncode, 0)

            host = get_character("btm-masked-host", db_path=db_path)
            self.assertTrue(host.mask_frozen, "btm-masked-host must have mask_frozen=True in canonical seed")
            self.assertIsNone(host.mouth_box)

            plate = write_portrait_plate(root / "clips" / "masked_host.png")
            write_speech_like_wav(root / "audio" / "host_narration.wav", duration=2.8)

            # Both narration-over-plate AND a segment tagged speaking=True on a mask-frozen host are exempt
            proj = root / "masked_host_ep.json"
            proj.write_text(
                json.dumps(
                    {
                        "title": "Masked Host Exempt",
                        "width": 640,
                        "height": 360,
                        "fps": 24,
                        "presenter_id": "btm-masked-host",
                        "segments": [
                            {
                                "id": "host_narration",
                                "presenter_id": "btm-masked-host",
                                "narration_audio": "audio/host_narration.wav",
                                "caption_text": "Masked host narrates over plate.",
                                "visual": {"source": "clips/masked_host.png", "mode": "still"},
                                "theme": "amber",
                            },
                            {
                                "id": "host_tagged_speaking_exempt",
                                "speaking": True,
                                "presenter_id": "btm-masked-host",
                                "narration_audio": "audio/host_narration.wav",
                                "caption_text": "Printed mask never moves.",
                                "visual": {"source": "clips/masked_host.png", "mode": "still"},
                                "theme": "amber",
                            },
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            r_chk = run_cli_env(["check", str(proj), "--db", str(db_path)])
            self.assertEqual(r_chk.returncode, 0, r_chk.stdout + r_chk.stderr)
            r_bld = run_cli_env(["build", str(proj), "--skip-web", "--db", str(db_path)])
            self.assertEqual(r_bld.returncode, 0, r_bld.stderr)
            r_chk2 = run_cli_env(["check", str(proj), "--db", str(db_path)])
            self.assertEqual(r_chk2.returncode, 0, r_chk2.stdout + r_chk2.stderr)

    def test_74_speaking_segment_without_mouth_box_refuses_build(self) -> None:
        """Acceptance Test 74: Speaking segment referencing a pair with no mouth_box refuses check & build with named error."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t74_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            seed_json = REPO_ROOT / "bank" / "bank.example.json"
            self.assertEqual(run_cli_env(["bank", "import", str(seed_json), "--db", str(db_path)]).returncode, 0)

            # presenter-cyborg-mark has NO mouth_box set yet and mask_frozen=False
            cyb = get_character("presenter-cyborg-mark", db_path=db_path)
            self.assertIsNone(cyb.mouth_box)
            self.assertFalse(cyb.mask_frozen)

            write_portrait_plate(root / "clips" / "plate.png")
            write_speech_like_wav(root / "audio" / "line.wav", duration=2.4)
            proj = root / "no_mouth_box.json"
            proj.write_text(
                json.dumps(
                    {
                        "title": "Refused Missing Mouth Box",
                        "width": 640,
                        "height": 360,
                        "fps": 24,
                        "segments": [
                            {
                                "id": "cyborg_missing_box",
                                "speaking": True,
                                "presenter_id": "presenter-cyborg-mark",
                                "narration_audio": "audio/line.wav",
                                "caption_text": "Should refuse without mouth_box.",
                                "visual": {"source": "clips/plate.png", "mode": "still"},
                                "theme": "blue",
                            }
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            r_chk = run_cli_env(["check", str(proj), "--db", str(db_path)])
            self.assertNotEqual(r_chk.returncode, 0)
            self.assertIn("presenter-cyborg-mark", r_chk.stderr)
            self.assertIn("mouth_box", r_chk.stderr)

            r_bld = run_cli_env(["build", str(proj), "--skip-web", "--db", str(db_path)])
            self.assertNotEqual(r_bld.returncode, 0)
            self.assertIn("presenter-cyborg-mark", r_bld.stderr)
            self.assertIn("cyborg_missing_box", r_bld.stderr)
            self.assertFalse((root / "Refused Missing Mouth Box.master.mp4").exists())

    def test_75_set_mouth_box_cli_round_trips_export_import(self) -> None:
        """Acceptance Test 75: bank set-mouth-box -> show -> export -> fresh DB import preserves mouth_box & mask_frozen."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t75_") as td:
            root = Path(td)
            db1 = root / "b1" / "bank.db"
            db2 = root / "b2" / "bank.db"
            seed_json = REPO_ROOT / "bank" / "bank.example.json"
            self.assertEqual(run_cli_env(["bank", "import", str(seed_json), "--db", str(db1)]).returncode, 0)

            # Out-of-bounds mouth box rejected cleanly
            r_bad = run_cli_env(["bank", "set-mouth-box", "presenter-cyborg-mark", "0.9,0.9,0.5,0.5", "--db", str(db1)])
            self.assertNotEqual(r_bad.returncode, 0)

            # Valid mouth box persists
            r_set = run_cli_env(["bank", "set-mouth-box", "presenter-cyborg-mark", "0.38,0.62,0.24,0.12", "--db", str(db1)])
            self.assertEqual(r_set.returncode, 0, r_set.stderr)

            r_show = run_cli_env(["bank", "show", "presenter-cyborg-mark", "--db", str(db1)])
            self.assertEqual(r_show.returncode, 0)
            self.assertIn("0.38,0.62,0.24,0.12", r_show.stdout)

            # Export includes avatar.mouth_box and btm-masked-host avatar.mask_frozen
            exp_path = root / "exported.json"
            self.assertEqual(run_cli_env(["bank", "export", "--out", str(exp_path), "--db", str(db1)]).returncode, 0)
            exp_data = json.loads(exp_path.read_text(encoding="utf-8"))
            by_id = {p["id"]: p for p in exp_data["pairs"]}
            self.assertEqual(
                by_id["presenter-cyborg-mark"]["avatar"]["mouth_box"],
                {"x": 0.38, "y": 0.62, "w": 0.24, "h": 0.12},
            )
            self.assertTrue(by_id["btm-masked-host"]["avatar"].get("mask_frozen"))

            # Import into brand-new DB preserves both identically
            self.assertEqual(run_cli_env(["bank", "import", str(exp_path), "--db", str(db2)]).returncode, 0)
            cyb2 = get_character("presenter-cyborg-mark", db_path=db2)
            host2 = get_character("btm-masked-host", db_path=db2)
            self.assertEqual(cyb2.mouth_box, (0.38, 0.62, 0.24, 0.12))
            self.assertFalse(cyb2.mask_frozen)
            self.assertTrue(host2.mask_frozen)

    def test_76_composite_speaking_shot_and_bank_ui_mouth_box_integration(self) -> None:
        """Acceptance Test 76: Speaking composite segment animates keyed presenter & passes check; v2.6 Bank UI captures mouth_box & mask_frozen."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t76_") as td:
            root = Path(td)
            db_path = root / "bank" / "bank.db"
            bank_ui = BankUIController(db_path=db_path, workspace_dir=root)

            # Verify v2.6 Add Avatar/Character captures mouth_box & mask_frozen cleanly
            res_add = bank_ui.save_character(
                {
                    "name": "UI Speaking Presenter",
                    "gender": "male",
                    "lanes": ["training"],
                    "voice_mode": "to_confirm",
                    "avatar_mode": "to_cast",
                    "mouth_box": "0.38,0.62,0.24,0.12",
                    "mask_frozen": False,
                }
            )
            cid = res_add["pair"]["id"]
            self.assertEqual(res_add["pair"]["mouth_box"], {"x": 0.38, "y": 0.62, "w": 0.24, "h": 0.12})
            self.assertFalse(res_add["pair"]["mask_frozen"])

            # Composite speaking shot: portrait on green backdrop + dark blue background plate
            bg_img = root / "clips" / "bg.png"
            bg_img.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (640, 360), (16, 26, 56)).save(bg_img, format="PNG")
            write_portrait_plate(root / "clips" / "pres_green.png", bg_color=(0, 255, 0))
            write_speech_like_wav(root / "audio" / "comp_line.wav", duration=3.0)

            proj = root / "comp_speaking.json"
            proj.write_text(
                json.dumps(
                    {
                        "title": "Composite Speaking Shot",
                        "width": 640,
                        "height": 360,
                        "fps": 24,
                        "segments": [
                            {
                                "id": "comp_spk",
                                "speaking": True,
                                "presenter_id": cid,
                                "narration_audio": "audio/comp_line.wav",
                                "caption_text": "Composite presenter speaking on camera.",
                                "visual": {
                                    "kind": "composite",
                                    "composite": {
                                        "background": "clips/bg.png",
                                        "background_mode": "still",
                                        "presenter": "clips/pres_green.png",
                                        "key": {"color": "green", "similarity": 0.25, "blend": 0.08},
                                        "placement": {"anchor": "center", "scale": 1.0},
                                    },
                                },
                                "theme": "blue",
                            }
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            r_bld = run_cli_env(["build", str(proj), "--skip-web", "--db", str(db_path)])
            self.assertEqual(r_bld.returncode, 0, r_bld.stdout + r_bld.stderr)
            r_chk = run_cli_env(["check", str(proj), "--db", str(db_path)])
            self.assertEqual(r_chk.returncode, 0, r_chk.stdout + r_chk.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)

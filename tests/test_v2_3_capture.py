"""CutForge v2.3 Capture (webcam recording module) acceptance tests (tests 31-36)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from cutforge.capture import (
    CaptureDevice,
    CaptureError,
    build_capture_command,
    capture_provenance_path,
    format_device_inventory,
    parse_avfoundation_devices,
    parse_dshow_devices,
    parse_v4l2_devices,
    select_device,
)
from cutforge.media import probe_media
from cutforge.schema import get_project_paths

from tests.test_acceptance import REPO_ROOT
from tests.test_v2_0_acceptance import run_cli_env


# --- Recorded cross-platform device-list sample outputs (fixtures for Test 31) ---

SAMPLE_DSHOW_MODERN = """\
[dshow @ 000001e4a0c0] "Logitech Brio 101" (video)
[dshow @ 000001e4a0c0]   Alternative name "@device_pnp_\\\\?\\usb#vid_046d&pid_094d#global"
[dshow @ 000001e4a0c0] "Integrated Webcam" (video)
[dshow @ 000001e4a0c0] "Microphone (Blue Yeti)" (audio)
[dshow @ 000001e4a0c0]   Alternative name "@device_cm_{33d9a762}\\wave_yeti"
[dshow @ 000001e4a0c0] "Cam Link 4K" (audio, video)
[in#0 @ 000001e4a0c0] "Blocked Virtual Camera" (none)
"""

SAMPLE_DSHOW_CLASSIC = """\
[dshow @ 000002a1] DirectShow video devices (some may be both video and audio devices)
[dshow @ 000002a1]  "HD Pro Webcam C920"
[dshow @ 000002a1]     Alternative name "@device_pnp_c920"
[dshow @ 000002a1] DirectShow audio devices
[dshow @ 000002a1]  "Microphone Array (Realtek Audio)"
[dshow @ 000002a1]     Alternative name "@device_cm_realtek"
"""

SAMPLE_AVFOUNDATION = """\
[AVFoundation indev @ 0x7f8a1c004080] AVFoundation video devices:
[AVFoundation indev @ 0x7f8a1c004080] [0] FaceTime HD Camera
[AVFoundation indev @ 0x7f8a1c004080] [1] Logitech Brio
[AVFoundation indev @ 0x7f8a1c004080] [2] Capture screen 0
[AVFoundation indev @ 0x7f8a1c004080] AVFoundation audio devices:
[AVFoundation indev @ 0x7f8a1c004080] [0] MacBook Pro Microphone
[AVFoundation indev @ 0x7f8a1c004080] [1] Shure MV7
"""

SAMPLE_V4L2_VIDEO = """\
HD Pro Webcam C920 (usb-0000:00:14.0-2):
\t/dev/video0
\t/dev/video1

Integrated Camera: Integrated C (usb-0000:00:14.0-8):
\t/dev/video2
\t/dev/video3
"""

SAMPLE_ALSA_AUDIO = """\
**** List of CAPTURE Hardware Devices ****
card 1: Yeti [Blue Yeti], device 0: USB Audio [USB Audio]
  Subdevices: 1/1
card 2: PCH [HDA Intel PCH], device 0: ALC285 Analog [ALC285 Analog]
  Subdevices: 1/1
"""

SAMPLE_PULSE_AUDIO = """\
1\talsa_output.pci-0000_00_1f.3.analog-stereo.monitor\tPipeWire\ts32le 2ch 48000Hz\tIDLE
2\talsa_input.usb-Blue_Microphones_Yeti-00.analog-stereo\tPipeWire\ts16le 2ch 48000Hz\tRUNNING
3\talsa_input.pci-0000_00_1f.3.analog-stereo\tPipeWire\ts32le 2ch 48000Hz\tSUSPENDED
"""


class CutForgeV23CaptureAcceptanceTests(unittest.TestCase):
    """Acceptance tests 31-36 for the v2.3 Capture module."""

    def test_31_device_list_parsing(self) -> None:
        """Acceptance Test 31: DirectShow, AVFoundation, and V4L2/ALSA/Pulse sample outputs parse cleanly."""
        # 1. Windows DirectShow (modern inline tags + multi-role + skip (none))
        dshow = parse_dshow_devices(SAMPLE_DSHOW_MODERN)
        self.assertEqual(dshow.backend, "dshow")
        self.assertEqual([c.name for c in dshow.cameras], ["Logitech Brio 101", "Integrated Webcam", "Cam Link 4K"])
        self.assertEqual([c.index for c in dshow.cameras], [1, 2, 3])
        self.assertEqual(dshow.cameras[0].alt_name, "@device_pnp_\\\\?\\usb#vid_046d&pid_094d#global")
        self.assertEqual([m.name for m in dshow.microphones], ["Microphone (Blue Yeti)", "Cam Link 4K"])
        self.assertEqual([m.index for m in dshow.microphones], [1, 2])

        # Windows DirectShow (classic section headers)
        dshow_old = parse_dshow_devices(SAMPLE_DSHOW_CLASSIC)
        self.assertEqual([c.name for c in dshow_old.cameras], ["HD Pro Webcam C920"])
        self.assertEqual([m.name for m in dshow_old.microphones], ["Microphone Array (Realtek Audio)"])

        # 2. macOS AVFoundation (screen capture excluded, native indices preserved)
        avf = parse_avfoundation_devices(SAMPLE_AVFOUNDATION)
        self.assertEqual(avf.backend, "avfoundation")
        self.assertEqual([c.name for c in avf.cameras], ["FaceTime HD Camera", "Logitech Brio"])
        self.assertEqual([c.backend_id for c in avf.cameras], ["0", "1"])
        self.assertEqual([m.name for m in avf.microphones], ["MacBook Pro Microphone", "Shure MV7"])
        self.assertEqual([m.backend_id for m in avf.microphones], ["0", "1"])

        # 3. Linux V4L2 + ALSA
        v4l_alsa = parse_v4l2_devices(SAMPLE_V4L2_VIDEO, SAMPLE_ALSA_AUDIO)
        self.assertEqual(v4l_alsa.backend, "v4l2")
        self.assertEqual([c.name for c in v4l_alsa.cameras], ["HD Pro Webcam C920", "Integrated Camera: Integrated C"])
        self.assertEqual([c.backend_id for c in v4l_alsa.cameras], ["/dev/video0", "/dev/video2"])
        self.assertEqual([m.backend_id for m in v4l_alsa.microphones], ["plughw:1,0", "plughw:2,0"])

        # Linux V4L2 + PulseAudio/PipeWire (.monitor skipped)
        v4l_pulse = parse_v4l2_devices(SAMPLE_V4L2_VIDEO, SAMPLE_PULSE_AUDIO)
        self.assertEqual(len(v4l_pulse.microphones), 2)
        self.assertTrue(all(not m.name.endswith(".monitor") for m in v4l_pulse.microphones))

        # Selection by 1-based index, name substring, default, and empty error
        self.assertEqual(select_device(dshow.cameras, None, kind_label="camera").name, "Logitech Brio 101")
        self.assertEqual(select_device(dshow.cameras, "2", kind_label="camera").name, "Integrated Webcam")
        self.assertEqual(select_device(avf.microphones, "shure", kind_label="microphone").backend_id, "1")
        with self.assertRaises(CaptureError):
            select_device((), None, kind_label="camera")

        # Formatted output and live CLI `--list-devices` never crash even when no webcam is exposed
        formatted = format_device_inventory(dshow)
        self.assertIn("Cameras:", formatted)
        self.assertIn("Microphones:", formatted)
        r_list = run_cli_env(["capture", "--list-devices"])
        self.assertEqual(r_list.returncode, 0, f"--list-devices crashed:\n{r_list.stderr}")
        self.assertIn("Cameras:", r_list.stdout)

    def test_32_command_construction(self) -> None:
        """Acceptance Test 32: Cross-platform ffmpeg capture command construction (no hardware touched)."""
        out = Path("/tmp/take-001.mp4.tmp")

        # 1. Windows DirectShow with fixed duration
        win_cam = CaptureDevice(1, "video", "Logitech Brio", "Logitech Brio")
        win_mic = CaptureDevice(1, "audio", "Blue Yeti", "Blue Yeti")
        cmd_win = build_capture_command(
            output_path=out,
            platform_key="windows",
            camera=win_cam,
            microphone=win_mic,
            width=1920,
            height=1080,
            fps=30,
            duration=5.0,
        )
        self.assertIn("-nostdin", cmd_win)
        self.assertIn("-y", cmd_win)
        self.assertIn("dshow", cmd_win)
        self.assertIn("video=Logitech Brio:audio=Blue Yeti", cmd_win)
        self.assertIn("1920x1080", cmd_win)
        self.assertIn("-t", cmd_win)
        self.assertIn("5.000", cmd_win)
        self.assertNotIn("-vf", cmd_win)  # never crops/stretches during capture

        # 2. macOS AVFoundation interactive stop (no -t, no -nostdin)
        mac_cam = CaptureDevice(1, "video", "FaceTime HD Camera", "0")
        mac_mic = CaptureDevice(2, "audio", "Shure MV7", "1")
        cmd_mac = build_capture_command(
            output_path=out,
            platform_key="darwin",
            camera=mac_cam,
            microphone=mac_mic,
            width=1280,
            height=720,
            fps=30,
            duration=None,
            interactive_stop=True,
        )
        self.assertNotIn("-nostdin", cmd_mac)
        self.assertNotIn("-t", cmd_mac)
        self.assertIn("avfoundation", cmd_mac)
        self.assertIn("0:1", cmd_mac)
        self.assertIn("1280x720", cmd_mac)
        self.assertNotIn("-vf", cmd_mac)

        # 3. Linux V4L2 + ALSA and native resolution fallback
        lin_cam = CaptureDevice(1, "video", "C920", "/dev/video0")
        lin_mic_alsa = CaptureDevice(1, "audio", "Blue Yeti", "plughw:1,0")
        cmd_lin_alsa = build_capture_command(
            output_path=out,
            platform_key="linux",
            camera=lin_cam,
            microphone=lin_mic_alsa,
            use_native_resolution=True,
            duration=10.0,
        )
        self.assertIn("v4l2", cmd_lin_alsa)
        self.assertIn("/dev/video0", cmd_lin_alsa)
        self.assertIn("alsa", cmd_lin_alsa)
        self.assertIn("plughw:1,0", cmd_lin_alsa)
        self.assertNotIn("-video_size", cmd_lin_alsa)
        self.assertNotIn("-framerate", cmd_lin_alsa)

        # Linux V4L2 + PulseAudio
        lin_mic_pulse = CaptureDevice(1, "audio", "alsa_input.yeti", "alsa_input.yeti")
        cmd_lin_pulse = build_capture_command(
            output_path=out,
            platform_key="linux",
            camera=lin_cam,
            microphone=lin_mic_pulse,
            duration=3.0,
        )
        self.assertIn("pulse", cmd_lin_pulse)
        self.assertIn("alsa_input.yeti", cmd_lin_pulse)

    def test_33_test_source_end_to_end(self) -> None:
        """Acceptance Test 33: `capture --test-source --duration 2` produces probe-valid MP4 (1 video + 1 audio)."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t33_") as td:
            out_mp4 = Path(td) / "synthetic_take.mp4"
            res = run_cli_env(
                [
                    "capture",
                    "--test-source",
                    "--duration",
                    "2",
                    "--resolution",
                    "640x360",
                    "--fps",
                    "30",
                    "--out",
                    str(out_mp4),
                ]
            )
            self.assertEqual(res.returncode, 0, f"capture --test-source failed:\n{res.stderr}")
            self.assertIn("[REC LIVE]", res.stdout)
            self.assertIn("[REC DONE]", res.stdout)
            self.assertTrue(out_mp4.is_file())
            self.assertTrue(capture_provenance_path(out_mp4).is_file())

            info = probe_media(out_mp4)
            self.assertTrue(info.has_video)
            self.assertTrue(info.has_audio)
            self.assertEqual((info.width, info.height), (640, 360))
            assert info.duration is not None
            self.assertAlmostEqual(info.duration, 2.0, delta=0.5)

    def test_34_take_naming_sequential_and_never_overwrites(self) -> None:
        """Acceptance Test 34: Sequential take-001/take-002 naming; pre-existing take-001 is never overwritten."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t34_") as td:
            root = Path(td)
            proj_a = root / "proj_a" / "ep.json"
            proj_a.parent.mkdir(parents=True, exist_ok=True)
            proj_a.write_text('{"title": "Take Test A", "segments": []}\n', encoding="utf-8")

            # Clean project: first take -> take-001.mp4, second -> take-002.mp4
            r1 = run_cli_env(
                ["capture", "--project", str(proj_a), "--test-source", "--duration", "1", "--resolution", "320x180"]
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertIn("clips/take-001.mp4", r1.stdout)
            self.assertTrue((proj_a.parent / "clips" / "take-001.mp4").is_file())

            r2 = run_cli_env(
                ["capture", "--project", str(proj_a), "--test-source", "--duration", "1", "--resolution", "320x180"]
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertIn("clips/take-002.mp4", r2.stdout)
            self.assertTrue((proj_a.parent / "clips" / "take-002.mp4").is_file())

            # Pre-existing take-001 must NEVER be overwritten
            proj_b = root / "proj_b" / "ep.json"
            (proj_b.parent / "clips").mkdir(parents=True, exist_ok=True)
            proj_b.write_text('{"title": "Take Test B", "segments": []}\n', encoding="utf-8")
            sentinel = b"SENTINEL_EXISTING_TAKE_001_BYTES"
            existing_take1 = proj_b.parent / "clips" / "take-001.mp4"
            existing_take1.write_bytes(sentinel)

            r3 = run_cli_env(
                ["capture", "--project", str(proj_b), "--test-source", "--duration", "1", "--resolution", "320x180"]
            )
            self.assertEqual(r3.returncode, 0, r3.stderr)
            self.assertIn("clips/take-002.mp4", r3.stdout)
            self.assertEqual(existing_take1.read_bytes(), sentinel, "Pre-existing take-001.mp4 was overwritten!")
            self.assertTrue((proj_b.parent / "clips" / "take-002.mp4").is_file())

    def test_35_interrupt_safety(self) -> None:
        """Acceptance Test 35: Mid-record stop finalizes to a playable MP4 (probe passes) or fails loudly."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t35_") as td:
            out_mp4 = Path(td) / "interactive_take.mp4"
            tmp_mp4 = Path(f"{out_mp4}.tmp")

            env = os.environ.copy()
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)

            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "cutforge",
                    "capture",
                    "--test-source",
                    "--resolution",
                    "320x180",
                    "--fps",
                    "30",
                    "--out",
                    str(out_mp4),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            # Wait for recording to start writing .tmp, let it capture ~1.5s, then send Enter to stop cleanly
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if tmp_mp4.is_file() and tmp_mp4.stat().st_size > 0:
                    break
                if proc.poll() is not None:
                    break
                time.sleep(0.05)

            time.sleep(1.5)
            assert proc.stdin is not None
            try:
                proc.stdin.write(b"\n")
                proc.stdin.flush()
            except OSError:
                pass
            stdout_b, stderr_b = proc.communicate(timeout=20)
            rc = proc.returncode

            if rc == 0:
                # Must be a fully finalized, probe-valid playable MP4
                self.assertTrue(out_mp4.is_file(), "Return code 0 but final MP4 missing")
                self.assertFalse(tmp_mp4.exists(), ".tmp should be renamed on clean finalize")
                info = probe_media(out_mp4)
                self.assertTrue(info.has_video and info.has_audio)
                assert info.duration is not None
                self.assertGreater(info.duration, 0.2)
            else:
                # If stop happened before frames flushed, must fail loudly and never leave a corrupt final MP4
                self.assertFalse(out_mp4.exists(), "Failed capture must never commit a corrupt final MP4")
                self.assertIn("ERROR:", stderr_b.decode("utf-8", errors="replace"))

    def test_36_project_integration_and_provenance(self) -> None:
        """Acceptance Test 36: Captured take as both visual.source and narration_audio builds + records provenance."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t36_") as td:
            root = Path(td)
            proj_path = root / "presenter_take_ep.json"
            proj_path.write_text('{"title": "Presenter Take Episode", "segments": []}\n', encoding="utf-8")

            # 1. Capture a 3-second take directly into the project
            r_cap = run_cli_env(
                [
                    "capture",
                    "--project",
                    str(proj_path),
                    "--test-source",
                    "--duration",
                    "3",
                    "--resolution",
                    "1280x720",
                    "--fps",
                    "30",
                ]
            )
            self.assertEqual(r_cap.returncode, 0, f"capture failed:\n{r_cap.stderr}")
            self.assertIn("clips/take-001.mp4", r_cap.stdout)

            # 2. Wire the take as BOTH visual.source (with visual_treatment) AND narration_audio
            project_data = {
                "title": "Presenter Take Episode",
                "lane": "training",
                "width": 1280,
                "height": 720,
                "fps": 30,
                "size_cap_mb": 50,
                "gap_seconds": 0.6,
                "segments": [
                    {
                        "id": "take_intro",
                        "narration_audio": "clips/take-001.mp4",
                        "caption_text": "Welcome to this live recorded presenter take inside CutForge.",
                        "visual": {"source": "clips/take-001.mp4", "mode": "stretch"},
                        "visual_treatment": {
                            "crop": "tight_center",
                            "zoom": {"mode": "push_in", "rate": 0.08},
                            "speed": 1.0,
                            "mirror": False,
                        },
                        "theme": "bluegreen",
                        "cards": [
                            {"start": 0.3, "end": 2.4, "lines": ["PRESENTER TAKE", "Picture and voice from take-001.mp4"]}
                        ],
                    }
                ],
            }
            proj_path.write_text(json.dumps(project_data, indent=2) + "\n", encoding="utf-8")

            # 3. Check & build end-to-end
            r_chk = run_cli_env(["check", str(proj_path)])
            self.assertEqual(r_chk.returncode, 0, f"check failed:\n{r_chk.stdout}\n{r_chk.stderr}")

            r_bld = run_cli_env(["build", str(proj_path), "--skip-web"])
            self.assertEqual(r_bld.returncode, 0, f"build failed:\n{r_bld.stderr}")

            paths = get_project_paths(proj_path, project_data["title"])
            master_info = probe_media(paths.master_path)
            self.assertTrue(master_info.has_video and master_info.has_audio)
            assert master_info.duration is not None
            self.assertAlmostEqual(master_info.duration, 3.0, delta=0.5)

            # 4. Build report carries capture provenance in JSON and human summary
            rep_json = json.loads(paths.report_json_path.read_text(encoding="utf-8"))
            seg_rep = rep_json["segments"][0]
            prov = seg_rep["capture_provenance"]
            self.assertIsNotNone(prov, "Missing capture_provenance in segment build report")
            self.assertEqual(prov["source"], "clips/take-001.mp4")
            self.assertEqual(prov["backend"], "test-source")
            self.assertEqual(prov["actual_width"], 1280)
            self.assertEqual(prov["actual_height"], 720)
            self.assertAlmostEqual(prov["actual_fps"], 30.0, delta=0.5)
            self.assertIn("testsrc2", prov["camera"])
            self.assertIn("sine", prov["microphone"])

            rep_txt = paths.report_txt_path.read_text(encoding="utf-8")
            self.assertIn("Capture Provenance", rep_txt)
            self.assertIn("clips/take-001.mp4", rep_txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""CutForge acceptance tests (1-5 from Build Brief) and feature verification tests."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from PIL import Image

from cutforge.cards import FontNotFoundError, hex_to_rgb, resolve_fonts
from cutforge.media import VerificationError, probe_duration, probe_media, verify_and_commit
from cutforge.schema import THEMES, get_project_paths

from tests.fixtures import (
    generate_color_clip,
    generate_still_image,
    generate_wav,
    write_mock_tts_script,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _attach_windows_job(proc: subprocess.Popen) -> int | None:
    """Attach a Windows child process to a Job Object so the entire tree can be killed atomically."""
    if os.name != "nt":
        return None
    import ctypes
    kernel32 = ctypes.windll.kernel32
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    if not kernel32.AssignProcessToJobObject(job, int(proc._handle)):
        kernel32.CloseHandle(job)
        return None
    return job


def kill_process_tree(proc: subprocess.Popen, job_handle: int | None = None) -> None:
    """Terminate a process and all its child processes (simulating a VM restart)."""
    if os.name == "nt":
        if job_handle is not None:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            kernel32.TerminateJobObject(job_handle, 1)
            kernel32.CloseHandle(job_handle)
        if proc.poll() is None:
            proc.kill()
    else:
        if proc.poll() is None:
            import signal
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def run_cli(args: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    return subprocess.run(
        [sys.executable, "-m", "cutforge", *args],
        cwd=str(cwd or REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def parse_srt(srt_text: str) -> list[tuple[int, float, float, str]]:
    """Parse SRT content into (index, start_s, end_s, text) tuples."""
    ts_re = re.compile(r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})")
    cues: list[tuple[int, float, float, str]] = []
    for block in re.split(r"\r?\n\r?\n+", srt_text.strip()):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 3:
            continue
        idx = int(lines[0])
        m = ts_re.match(lines[1])
        assert m, f"Invalid SRT timestamp line: {lines[1]}"
        h1, m1, s1, ms1, h2, m2, s2, ms2 = (int(g) for g in m.groups())
        start_s = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0
        end_s = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0
        text = " ".join(lines[2:])
        cues.append((idx, start_s, end_s, text))
    return cues


def frame_has_theme_accent(png_path: Path, theme: str, card_x: int = 36, card_y: int = 36) -> bool:
    """Verify the rendered card's accent border/bar color is present near (card_x, card_y)."""
    target_r, target_g, target_b = hex_to_rgb(THEMES[theme])
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        # Inspect a window around the card's left edge/border
        x0 = max(0, card_x - 4)
        y0 = max(0, card_y - 4)
        x1 = min(rgb.width, card_x + 40)
        y1 = min(rgb.height, card_y + 80)
        matches = 0
        for y in range(y0, y1):
            for x in range(x0, x1):
                r, g, b = rgb.getpixel((x, y))
                # Allow modest YUV420P H.264 chroma compression tolerance
                if abs(r - target_r) <= 45 and abs(g - target_g) <= 45 and abs(b - target_b) <= 45:
                    matches += 1
        return matches >= 20


class CutForgeAcceptanceTests(unittest.TestCase):
    """End-to-end acceptance tests matching the CutForge Build Brief."""

    def test_1_and_2_zelle_rebuild_and_splice(self) -> None:
        """Acceptance Tests 1 & 2: Zelle 240.84s rebuild (6 cards) + 60s mid-episode splice."""
        with tempfile.TemporaryDirectory(prefix="cutforge_zelle_") as td:
            root = Path(td)
            clips = root / "clips"
            audio = root / "audio"

            # Synthetic short clips (looped/stretched/still) + synthetic WAV narrations
            # Total planned runtime = 80.00 + 0.60 + 80.00 + 0.60 + 79.64 = 240.84s
            generate_color_clip(clips / "intro.mp4", duration_seconds=2.0, color="0x0e1a24")
            generate_still_image(clips / "facts.png", bg_rgb=(18, 22, 34))
            generate_color_clip(clips / "outro.mp4", duration_seconds=2.0, color="0x12221c")

            generate_wav(audio / "hook.wav", 80.00, freq_hz=220.0)
            generate_wav(audio / "facts.wav", 80.00, freq_hz=260.0)
            generate_wav(audio / "takeaway.wav", 79.64, freq_hz=240.0)

            project_data = {
                "title": "Behind the Mask - Zelle Mini Episode",
                "lane": "behind-the-mask",
                "size_cap_mb": 98,
                "gap_seconds": 0.6,
                "segments": [
                    {
                        "id": "hook",
                        "narration_audio": "audio/hook.wav",
                        "caption_text": (
                            "Zelle is down again across several major banks. Customers opened their apps "
                            "expecting instant transfers and saw pending delays instead."
                        ),
                        "visual": {"source": "clips/intro.mp4", "mode": "loop"},
                        "theme": "bluegreen",
                        "cards": [
                            {
                                "start": 5,
                                "end": 30,
                                "lines": [
                                    "ZELLE / EARLY WARNING SERVICES",
                                    "Service disruption - cause UNCONFIRMED",
                                ],
                            },
                            {
                                "start": 40,
                                "end": 70,
                                "lines": [
                                    "INSTANT TRANSFER RAIL",
                                    "Shared infrastructure across participating banks",
                                ],
                            },
                        ],
                    },
                    {
                        "id": "facts",
                        "narration_audio": "audio/facts.wav",
                        "caption_text": (
                            "Early Warning Services confirmed intermittent transfer delays this morning. "
                            "Independent outage trackers spiked while banks advised customers to wait."
                        ),
                        "visual": {"source": "clips/facts.png", "mode": "still"},
                        "theme": "amber",
                        "cards": [
                            {
                                "start": 8,
                                "end": 35,
                                "lines": [
                                    "STATUS UPDATE - DEVELOPING",
                                    "Intermittent delays reported across regions",
                                ],
                            },
                            {
                                "start": 45,
                                "end": 72,
                                "lines": [
                                    "ROOT CAUSE UNCONFIRMED",
                                    "No official incident postmortem released yet",
                                ],
                            },
                        ],
                    },
                    {
                        "id": "takeaway",
                        "narration_audio": "audio/takeaway.wav",
                        "caption_text": (
                            "Do not resend pending transfers until your ledger settles. Duplicate sends can "
                            "clear twice once backlogged queues finish processing."
                        ),
                        "visual": {"source": "clips/outro.mp4", "mode": "stretch"},
                        "theme": "bluegreen",
                        "cards": [
                            {
                                "start": 6,
                                "end": 34,
                                "lines": [
                                    "DO NOT DOUBLE-SEND",
                                    "Wait for pending status to finalize",
                                ],
                            },
                            {
                                "start": 42,
                                "end": 72,
                                "lines": [
                                    "SAVE CONFIRMATION NUMBERS",
                                    "Verify final balance in your bank portal",
                                ],
                            },
                        ],
                    },
                ],
            }

            proj_path = root / "zelle.json"
            proj_path.write_text(json.dumps(project_data, indent=2), encoding="utf-8")

            # --- ACCEPTANCE TEST 1: ZELLE REBUILD ---
            res1 = run_cli(["build", str(proj_path)])
            self.assertEqual(res1.returncode, 0, f"Build 1 failed:\nSTDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}")

            paths = get_project_paths(proj_path, project_data["title"])
            self.assertTrue(paths.master_path.exists(), "Master MP4 missing")
            self.assertTrue(paths.web_path.exists(), "Web MP4 missing")
            self.assertTrue(paths.srt_path.exists(), "SRT captions missing")
            self.assertTrue(paths.report_json_path.exists(), "Build report JSON missing")

            # Master probes at 240.8s ±0.5s
            master_info = probe_media(paths.master_path)
            assert master_info.duration is not None
            self.assertAlmostEqual(master_info.duration, 240.84, delta=0.5)
            self.assertTrue(master_info.has_video and master_info.has_audio)

            # Web encode <= 98 MB and valid
            web_info = probe_media(paths.web_path)
            assert web_info.duration is not None
            self.assertAlmostEqual(web_info.duration, 240.84, delta=0.5)
            self.assertLessEqual(web_info.size_bytes, 98 * 1_000_000)

            # Captions generated with <= 11 words per cue
            srt_before = parse_srt(paths.srt_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(srt_before), 6)
            for _, _, _, cue_text in srt_before:
                self.assertLessEqual(len(cue_text.split()), 11, f"Cue exceeded 11 words: {cue_text}")

            facts_cue_before = next(c for c in srt_before if "Early Warning Services" in c[3])
            self.assertAlmostEqual(facts_cue_before[1], 80.60, delta=0.5)

            # Frame-check images exist and show the themed cards!
            report1 = json.loads(paths.report_json_path.read_text(encoding="utf-8"))
            self.assertEqual(report1["cache_hits"], 0)
            self.assertEqual(report1["cache_misses"], 3)
            self.assertEqual(len(report1["frame_check_paths"]), 9)  # 3 starts + 6 card midpoints

            card_frames = [Path(p) for p in report1["frame_check_paths"] if "_card_" in Path(p).name]
            self.assertEqual(len(card_frames), 6)
            expected_themes = ["bluegreen", "bluegreen", "amber", "amber", "bluegreen", "bluegreen"]
            for frame_path, theme in zip(card_frames, expected_themes):
                self.assertTrue(frame_path.exists(), f"Missing frame {frame_path}")
                self.assertTrue(
                    frame_has_theme_accent(frame_path, theme),
                    f"Card accent for theme '{theme}' not detected in verification frame {frame_path.name}",
                )

            # --- ACCEPTANCE TEST 2: SPLICE 60s SEGMENT IN THE MIDDLE ---
            generate_color_clip(clips / "splice.mp4", duration_seconds=2.0, color="0x1a1426")
            generate_wav(audio / "splice_mid.wav", 60.00, freq_hz=290.0)
            new_seg = {
                "id": "deep_dive",
                "narration_audio": "audio/splice_mid.wav",
                "caption_text": (
                    "Here is the technical breakdown of how batch settlement queues interact with "
                    "real-time messaging layers during peak banking hours."
                ),
                "visual": {"source": "clips/splice.mp4", "mode": "loop"},
                "theme": "amber",
                "cards": [
                    {
                        "start": 10,
                        "end": 45,
                        "lines": ["DEEP DIVE - SETTLEMENT QUEUES", "Inserted segment verification card"],
                    }
                ],
            }
            new_seg_path = root / "newseg.json"
            new_seg_path.write_text(json.dumps(new_seg, indent=2), encoding="utf-8")

            res_ins = run_cli(["insert", str(proj_path), "--after", "hook", "--segment", str(new_seg_path)])
            self.assertEqual(res_ins.returncode, 0, f"Insert failed:\n{res_ins.stderr}")

            res2 = run_cli(["build", str(proj_path), "--skip-web"])
            self.assertEqual(res2.returncode, 0, f"Splice rebuild failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}")

            report2 = json.loads(paths.report_json_path.read_text(encoding="utf-8"))
            self.assertEqual([s["id"] for s in report2["segments"]], ["hook", "deep_dive", "facts", "takeaway"])
            # All 3 untouched segments reused from cache; only the inserted segment rendered!
            self.assertEqual(report2["cache_hits"], 3)
            self.assertEqual(report2["cache_misses"], 1)

            # Master runtime grew by 60.00s + 0.60s gap = 60.60s
            master_after = probe_duration(paths.master_path)
            self.assertAlmostEqual(master_after - master_info.duration, 60.60, delta=0.5)

            # Captions after the insert shifted forward by 60.60s
            srt_after = parse_srt(paths.srt_path.read_text(encoding="utf-8"))
            facts_cue_after = next(c for c in srt_after if "Early Warning Services" in c[3])
            self.assertAlmostEqual(facts_cue_after[1] - facts_cue_before[1], 60.60, delta=0.5)

    def test_3_restart_mid_render(self) -> None:
        """Acceptance Test 3: Kill mid-render, verify no corrupt master, rerun reuses cache."""
        with tempfile.TemporaryDirectory(prefix="cutforge_restart_") as td:
            root = Path(td)
            clips = root / "clips"
            audio = root / "audio"

            generate_color_clip(clips / "c1.mp4", duration_seconds=2.0, color="0x112233")
            generate_still_image(clips / "c2.png", bg_rgb=(25, 18, 30))
            generate_color_clip(clips / "c3.mp4", duration_seconds=2.0, color="0x223311")

            # Segment 1 short (4s) so it commits fast; segment 2 still/zoompan (20s) gives a clean kill window
            generate_wav(audio / "s1.wav", 4.0)
            generate_wav(audio / "s2.wav", 20.0)
            generate_wav(audio / "s3.wav", 4.0)

            proj = {
                "title": "Restart Safety Episode",
                "lane": "test",
                "size_cap_mb": 50,
                "gap_seconds": 0.6,
                "segments": [
                    {
                        "id": "seg1",
                        "narration_audio": "audio/s1.wav",
                        "visual": {"source": "clips/c1.mp4", "mode": "loop"},
                        "theme": "blue",
                        "cards": [{"start": 0.5, "end": 3.0, "lines": ["SEG 1", "Completed before kill"]}],
                    },
                    {
                        "id": "seg2",
                        "narration_audio": "audio/s2.wav",
                        "visual": {"source": "clips/c2.png", "mode": "still"},
                        "theme": "amber",
                        "cards": [{"start": 1.0, "end": 10.0, "lines": ["SEG 2", "Interrupted mid-render"]}],
                    },
                    {
                        "id": "seg3",
                        "narration_audio": "audio/s3.wav",
                        "visual": {"source": "clips/c3.mp4", "mode": "stretch"},
                        "theme": "green",
                        "cards": [{"start": 0.5, "end": 3.0, "lines": ["SEG 3", "Rendered on resume"]}],
                    },
                ],
            }
            proj_path = root / "restart.json"
            proj_path.write_text(json.dumps(proj, indent=2), encoding="utf-8")
            paths = get_project_paths(proj_path, proj["title"])
            seg_cache = paths.cache_dir / "segments"

            # Launch build and kill its process tree after seg1 finishes & seg2 starts (.tmp appears)
            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO_ROOT)
            popen_kwargs: dict = {}
            if os.name != "nt":
                popen_kwargs["start_new_session"] = True
            proc = subprocess.Popen(
                [sys.executable, "-m", "cutforge", "build", str(proj_path), "--skip-web"],
                cwd=str(REPO_ROOT),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **popen_kwargs,
            )
            job_handle = _attach_windows_job(proc)

            killed_mid_render = False
            deadline = time.monotonic() + 45.0
            try:
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        break
                    committed = list(seg_cache.glob("seg1_*.mp4")) if seg_cache.exists() else []
                    in_flight = list(seg_cache.glob("seg2_*.mp4.tmp")) if seg_cache.exists() else []
                    if committed and in_flight:
                        kill_process_tree(proc, job_handle)
                        job_handle = None
                        killed_mid_render = True
                        break
                    time.sleep(0.05)
            finally:
                kill_process_tree(proc, job_handle)
                job_handle = None
                # Ensure pipes are closed cleanly
                if proc.stdout:
                    proc.stdout.close()
                if proc.stderr:
                    proc.stderr.close()

            self.assertTrue(killed_mid_render, "Failed to intercept mid-render state between seg1 and seg2")
            # No partial/corrupt master file exists
            self.assertFalse(paths.master_path.exists(), "Master MP4 must not exist after mid-render kill")
            # Completed segment 1 is valid in cache
            seg1_files = list(seg_cache.glob("seg1_*.mp4"))
            self.assertEqual(len(seg1_files), 1)
            self.assertAlmostEqual(probe_duration(seg1_files[0]), 4.0, delta=0.5)

            # Also verify atomic master verification rejects a corrupt .tmp without creating master
            corrupt_tmp = Path(f"{paths.master_path}.tmp")
            corrupt_tmp.write_bytes(b"not a valid mp4 missing moov atom")
            with self.assertRaises(VerificationError):
                verify_and_commit(corrupt_tmp, paths.master_path, expected_duration=29.2)
            self.assertTrue(corrupt_tmp.exists(), "Corrupt .tmp should be left on disk for inspection")
            self.assertFalse(paths.master_path.exists(), "Master must not be created from corrupt .tmp")

            # Rerun build: completed seg1 comes from cache, build finishes cleanly
            res_resume = run_cli(["build", str(proj_path), "--skip-web"])
            self.assertEqual(res_resume.returncode, 0, f"Resume build failed:\n{res_resume.stderr}")

            report = json.loads(paths.report_json_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(report["cache_hits"], 1, "Completed segment should have been reused from cache")
            self.assertEqual(report["segments"][0]["cache_status"], "hit")
            self.assertTrue(paths.master_path.exists())
            expected_total = 4.0 + 0.6 + 20.0 + 0.6 + 4.0
            self.assertAlmostEqual(probe_duration(paths.master_path), expected_total, delta=0.5)

    def test_4_no_hand_duration(self) -> None:
        """Acceptance Test 4: Bogus hand-typed 'duration' fields are ignored; output matches probed narration."""
        with tempfile.TemporaryDirectory(prefix="cutforge_nodur_") as td:
            root = Path(td)
            generate_color_clip(root / "clip.mp4", duration_seconds=2.0, color="0x182430")
            generate_wav(root / "a1.wav", 5.0)
            generate_wav(root / "a2.wav", 6.0)

            proj = {
                "title": "No Hand Duration Test",
                "duration": 999.0,  # bogus top-level duration
                "gap_seconds": 0.6,
                "segments": [
                    {
                        "id": "s1",
                        "duration": 1.5,  # bogus segment duration
                        "narration_audio": "a1.wav",
                        "visual": {"source": "clip.mp4", "mode": "loop", "duration": 0.5},
                        "theme": "bluegreen",
                        "cards": [{"start": 1.0, "end": 4.0, "lines": ["PROBED ONLY", "Ignores hand durations"]}],
                    },
                    {
                        "id": "s2",
                        "duration": 250.0,  # bogus segment duration
                        "narration_audio": "a2.wav",
                        "visual": {"source": "clip.mp4", "mode": "stretch"},
                        "theme": "green",
                        "cards": [],
                    },
                ],
            }
            proj_path = root / "corrupt_dur.json"
            proj_path.write_text(json.dumps(proj, indent=2), encoding="utf-8")

            res = run_cli(["build", str(proj_path), "--skip-web"])
            self.assertEqual(res.returncode, 0, f"Build failed:\n{res.stderr}")
            self.assertIn("Ignoring forbidden hand-typed 'duration' field", res.stderr)

            paths = get_project_paths(proj_path, proj["title"])
            master_dur = probe_duration(paths.master_path)
            # Actual probed total: 5.0 + 0.6 + 6.0 = 11.6s (NOT 999, 1.5, or 250)
            self.assertAlmostEqual(master_dur, 11.6, delta=0.5)

    def test_5_check_reports_all_errors_and_build_refuses(self) -> None:
        """Acceptance Test 5: Card overflow + missing visual + unknown theme all reported; build refuses."""
        with tempfile.TemporaryDirectory(prefix="cutforge_check_") as td:
            root = Path(td)
            generate_color_clip(root / "ok.mp4", duration_seconds=2.0, color="0x102030")
            generate_wav(root / "short.wav", 5.0)

            bad_proj = {
                "title": "Broken Project",
                "segments": [
                    {
                        "id": "overflow_seg",
                        "narration_audio": "short.wav",
                        "visual": {"source": "ok.mp4", "mode": "loop"},
                        "theme": "bluegreen",
                        "cards": [
                            {"start": 1.0, "end": 25.0, "lines": ["TOO LONG", "Exceeds 5s segment"]},
                        ],
                    },
                    {
                        "id": "missing_vis",
                        "narration_audio": "short.wav",
                        "visual": {"source": "clips/nonexistent.mp4", "mode": "loop"},
                        "theme": "amber",
                        "cards": [],
                    },
                    {
                        "id": "bad_theme",
                        "narration_audio": "short.wav",
                        "visual": {"source": "ok.mp4", "mode": "loop"},
                        "theme": "ultraviolet_zebra",
                        "cards": [],
                    },
                ],
            }
            proj_path = root / "bad.json"
            proj_path.write_text(json.dumps(bad_proj, indent=2), encoding="utf-8")
            paths = get_project_paths(proj_path, bad_proj["title"])

            res_chk = run_cli(["check", str(proj_path)])
            self.assertNotEqual(res_chk.returncode, 0)
            combined_chk = res_chk.stdout + "\n" + res_chk.stderr
            self.assertIn("exceeds segment", combined_chk.lower())
            self.assertIn("nonexistent.mp4", combined_chk)
            self.assertIn("ultraviolet_zebra", combined_chk)

            res_bld = run_cli(["build", str(proj_path)])
            self.assertNotEqual(res_bld.returncode, 0)
            self.assertFalse(paths.master_path.exists())
            seg_dir = paths.cache_dir / "segments"
            rendered = list(seg_dir.glob("*.mp4")) if seg_dir.exists() else []
            self.assertEqual(rendered, [], "Build must refuse to render any segment when check fails")

    def test_6_treatment_tts_probe_only_frames_crossfade_and_fonts(self) -> None:
        """Verify audio treatment, pluggable TTS, probe, --only, frames, crossfade, and missing font error."""
        # Loud failure when font search list has no matches
        with self.assertRaises(FontNotFoundError):
            resolve_fonts(
                bold_candidates=["/does/not/exist/LiberationSans-Bold.ttf"],
                regular_candidates=["/does/not/exist/LiberationSans-Regular.ttf"],
            )

        with tempfile.TemporaryDirectory(prefix="cutforge_feat_") as td:
            root = Path(td)
            mock_tts = write_mock_tts_script(root / "mock_tts.py")
            tts_cmd = f'"{sys.executable}" "{mock_tts}" --voice {{voice}} --speed {{speed}} --text-stdin --output {{out}}'

            generate_color_clip(root / "v1.mp4", duration_seconds=2.0, color="0x221010")
            generate_color_clip(root / "v2.mp4", duration_seconds=2.0, color="0x101828")

            proj = {
                "title": "Feature Matrix Episode",
                "tts_cmd": tts_cmd,
                "gap_seconds": 0.6,
                "segments": [
                    {
                        "id": "red_treated",
                        "narration_text": "This red section uses pitch and speed audio treatment applied deterministically.",
                        "voice": {"name": "avocado_v2:qvd_02331", "speed": 100},
                        "treatment": {"pitch": 0.95, "speed_pct": 93},
                        "visual": {"source": "v1.mp4", "mode": "loop"},
                        "theme": "red",
                        "cards": [
                            {"start": 0.5, "end": 3.5, "lines": ["RED TREATMENT", "Pitch 0.95 / Speed 93%"], "pos": [48, 48]}
                        ],
                    },
                    {
                        "id": "blue_plain",
                        "narration_text": "Second segment verifies pluggable TTS synthesis and crossfade assembly.",
                        "voice": {"name": "avocado_v2:qvd_02331", "speed": 100},
                        "visual": {"source": "v2.mp4", "mode": "stretch"},
                        "theme": "blue",
                        "cards": [],
                    },
                ],
            }
            proj_path = root / "features.json"
            proj_path.write_text(json.dumps(proj, indent=2), encoding="utf-8")
            paths = get_project_paths(proj_path, proj["title"])

            # 1. `probe` prints runtime without rendering master
            res_probe = run_cli(["probe", str(proj_path)])
            self.assertEqual(res_probe.returncode, 0, f"Probe failed:\n{res_probe.stderr}")
            self.assertIn("Total planned runtime (from probes):", res_probe.stdout)
            self.assertFalse(paths.master_path.exists())

            # 2. `--only` renders just red_treated into cache and skips assembly
            res_only = run_cli(["build", str(proj_path), "--only", "red_treated"])
            self.assertEqual(res_only.returncode, 0, f"--only build failed:\n{res_only.stderr}")
            self.assertFalse(paths.master_path.exists())

            # 3. Full build with `--crossfade` reuses red_treated from cache and builds crossfaded master
            res_cf = run_cli(["build", str(proj_path), "--crossfade", "--skip-web"])
            self.assertEqual(res_cf.returncode, 0, f"Crossfade build failed:\n{res_cf.stderr}")
            report = json.loads(paths.report_json_path.read_text(encoding="utf-8"))
            self.assertEqual(report["cache_hits"], 1)
            self.assertEqual(report["cache_misses"], 1)
            self.assertTrue(paths.master_path.exists())
            self.assertAlmostEqual(
                probe_duration(paths.master_path),
                report["planned_duration_seconds"],
                delta=0.5,
            )

            # 4. Standalone `frames` command
            custom_frames = root / "extra_frames"
            res_frames = run_cli(["frames", str(proj_path), "--out-dir", str(custom_frames)])
            self.assertEqual(res_frames.returncode, 0, f"Frames failed:\n{res_frames.stderr}")
            extracted = list(custom_frames.glob("*.png"))
            self.assertEqual(len(extracted), 3)  # 2 segment starts + 1 card midpoint


if __name__ == "__main__":
    unittest.main(verbosity=2)

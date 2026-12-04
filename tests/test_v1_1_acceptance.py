"""CutForge v1.1 Anti-Loop Upgrade acceptance tests (tests 7-12 from Build Brief)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from cutforge.media import probe_duration, probe_media, run_ffmpeg
from cutforge.schema import get_project_paths

from tests.fixtures import generate_color_clip, generate_still_image, generate_wav
from tests.test_acceptance import REPO_ROOT, parse_srt, run_cli


def generate_asymmetric_clip(
    path: Path,
    *,
    duration_seconds: float = 4.0,
    width: int = 640,
    height: int = 360,
    fps: int = 30,
) -> Path:
    """Generate a clip with bright red on the left quarter and dark navy on the rest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    band_w = width // 4
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x101830:s={width}x{height}:r={fps}:d={duration_seconds:.3f}",
            "-vf",
            f"drawbox=x=0:y=0:w={band_w}:h={height}:color=0xff3030@1.0:t=fill",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "mp4",
            str(path),
        ],
        description=f"generate asymmetric test clip {path.name}",
    )
    return path


def _mean_red_channel(png_path: Path, x0: int, y0: int, x1: int, y1: int) -> float:
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        total = 0
        count = 0
        for y in range(y0, y1):
            for x in range(x0, x1):
                r, _, _ = rgb.getpixel((x, y))
                total += r
                count += 1
        return total / max(1, count)


def _copy_examples_source(dest_examples: Path) -> None:
    """Copy only tracked source files from examples/ (simulating a fresh checkout)."""
    src_examples = REPO_ROOT / "examples"
    dest_examples.mkdir(parents=True, exist_ok=True)
    for name in ("make_fixtures.py", "zelle_mini.json", "di_reel.json"):
        shutil.copy2(src_examples / name, dest_examples / name)


def _run_make_fixtures(examples_dir: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    return subprocess.run(
        [sys.executable, str(examples_dir / "make_fixtures.py")],
        cwd=str(examples_dir),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


class CutForgeV11AcceptanceTests(unittest.TestCase):
    """Acceptance tests 7-12 verifying all CutForge v1.1 Anti-Loop features."""

    def test_7_caption_text_for_prerecorded_narration(self) -> None:
        """Acceptance Test 7: caption_text populates SRT for narration_audio; missing caption_text warns."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t7_") as td:
            root = Path(td)
            generate_color_clip(root / "v1.mp4", duration_seconds=12.0, color="0x122030")
            generate_color_clip(root / "v2.mp4", duration_seconds=10.0, color="0x201830")
            generate_wav(root / "a1.wav", 12.0, freq_hz=220.0)
            generate_wav(root / "a2.wav", 10.0, freq_hz=260.0)

            proj_two = {
                "title": "Caption Text Pre-Recorded Test",
                "gap_seconds": 0.6,
                "loop_guard": {"enabled": False},
                "segments": [
                    {
                        "id": "part_one",
                        "narration_audio": "a1.wav",
                        "caption_text": (
                            "Pre-recorded daily episodes need dependable captions across every spoken sentence. "
                            "This first segment verifies automatic cue splitting and proportional timing."
                        ),
                        "visual": {"source": "v1.mp4", "mode": "loop"},
                        "theme": "bluegreen",
                        "cards": [],
                    },
                    {
                        "id": "part_two",
                        "narration_audio": "a2.wav",
                        "caption_text": (
                            "The second pre-recorded segment continues right after the silence gap "
                            "and finishes neatly at the end of the planned timeline."
                        ),
                        "visual": {"source": "v2.mp4", "mode": "loop"},
                        "theme": "amber",
                        "cards": [],
                    },
                ],
            }
            p_two = root / "two_seg.json"
            p_two.write_text(json.dumps(proj_two, indent=2), encoding="utf-8")

            res = run_cli(["build", str(p_two), "--skip-web"])
            self.assertEqual(res.returncode, 0, f"Build failed:\n{res.stderr}")

            paths = get_project_paths(p_two, proj_two["title"])
            cues = parse_srt(paths.srt_path.read_text(encoding="utf-8"))
            self.assertGreater(len(cues), 2)

            report = json.loads(paths.report_json_path.read_text(encoding="utf-8"))
            self.assertEqual(report["caption_cue_count"], len(cues))
            self.assertGreater(report["segments"][0]["caption_cues"], 0)
            self.assertGreater(report["segments"][1]["caption_cues"], 0)
            # Last cue ends within ±0.5s of plan total (12.0 + 0.6 + 10.0 = 22.6s)
            self.assertAlmostEqual(cues[-1][2], report["planned_duration_seconds"], delta=0.5)

            # Add a third narration_audio segment with NO caption_text -> check warns, 0 cues for it
            generate_wav(root / "a3.wav", 4.0, freq_hz=300.0)
            proj_three = json.loads(json.dumps(proj_two))
            proj_three["title"] = "Caption Text With Uncaptioned Segment"
            proj_three["segments"].append(
                {
                    "id": "silent_caps",
                    "narration_audio": "a3.wav",
                    "visual": {"source": "v1.mp4", "mode": "loop"},
                    "theme": "blue",
                    "cards": [],
                }
            )
            p_three = root / "three_seg.json"
            p_three.write_text(json.dumps(proj_three, indent=2), encoding="utf-8")

            res_chk = run_cli(["check", str(p_three)])
            self.assertEqual(res_chk.returncode, 0, f"Check should warn, not error:\n{res_chk.stderr}")
            combined = res_chk.stdout + "\n" + res_chk.stderr
            self.assertIn("silent_caps", combined)
            self.assertIn("pre-recorded narration without caption_text", combined.lower())

            res_bld3 = run_cli(["build", str(p_three), "--skip-web"])
            self.assertEqual(res_bld3.returncode, 0, f"3-seg build failed:\n{res_bld3.stderr}")
            paths3 = get_project_paths(p_three, proj_three["title"])
            rep3 = json.loads(paths3.report_json_path.read_text(encoding="utf-8"))
            self.assertGreater(rep3["segments"][0]["caption_cues"], 0)
            self.assertGreater(rep3["segments"][1]["caption_cues"], 0)
            self.assertEqual(rep3["segments"][2]["caption_cues"], 0)

    def test_8_visual_treatments_and_cache(self) -> None:
        """Acceptance Test 8: Treatment cache key isolation, all treatment modes, and mirror pixel check."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t8_") as td:
            root = Path(td)
            asym_clip = generate_asymmetric_clip(root / "asym.mp4", duration_seconds=6.0, width=640, height=360)
            generate_still_image(root / "still.png", width=640, height=360, bg_rgb=(20, 30, 45))
            generate_wav(root / "w3.wav", 3.0)

            # Part A: Two-segment cache invalidation when ONLY seg B's crop changes
            proj_cache = {
                "title": "Treatment Cache Test",
                "width": 640,
                "height": 360,
                "gap_seconds": 0.4,
                "loop_guard": {"enabled": False},
                "segments": [
                    {
                        "id": "seg_a",
                        "narration_audio": "w3.wav",
                        "caption_text": "Segment A stays untouched across rebuilds.",
                        "visual": {"source": "asym.mp4", "mode": "loop", "start": 0.0},
                        "visual_treatment": {"crop": "tight_center", "speed": 1.0, "mirror": False},
                        "theme": "bluegreen",
                        "cards": [],
                    },
                    {
                        "id": "seg_b",
                        "narration_audio": "w3.wav",
                        "caption_text": "Segment B changes crop from tight left to tight right.",
                        "visual": {"source": "asym.mp4", "mode": "loop", "start": 1.0},
                        "visual_treatment": {"crop": "tight_left", "speed": 1.0, "mirror": False},
                        "theme": "amber",
                        "cards": [],
                    },
                ],
            }
            p_cache = root / "cache_test.json"
            p_cache.write_text(json.dumps(proj_cache, indent=2), encoding="utf-8")

            res1 = run_cli(["build", str(p_cache), "--skip-web"])
            self.assertEqual(res1.returncode, 0, f"Initial build failed:\n{res1.stderr}")

            # Mutate ONLY seg_b's crop
            proj_cache["segments"][1]["visual_treatment"]["crop"] = "tight_right"
            p_cache.write_text(json.dumps(proj_cache, indent=2), encoding="utf-8")

            res2 = run_cli(["build", str(p_cache), "--skip-web"])
            self.assertEqual(res2.returncode, 0, f"Rebuild after crop edit failed:\n{res2.stderr}")

            paths_c = get_project_paths(p_cache, proj_cache["title"])
            rep2 = json.loads(paths_c.report_json_path.read_text(encoding="utf-8"))
            self.assertEqual(rep2["cache_hits"], 1)
            self.assertEqual(rep2["cache_misses"], 1)
            self.assertEqual(rep2["segments"][0]["cache_status"], "hit")
            self.assertEqual(rep2["segments"][1]["cache_status"], "miss")
            self.assertIn("crop=tight_right", rep2["segments"][1]["visual_treatment"])

            # Part B: Render every treatment feature + pixel-verify mirror flips asymmetric clip
            proj_all = {
                "title": "All Treatments Matrix",
                "width": 640,
                "height": 360,
                "gap_seconds": 0.4,
                "loop_guard": {"enabled": False},
                "segments": [
                    {
                        "id": "plain",
                        "narration_audio": "w3.wav",
                        "caption_text": "Plain reference segment.",
                        "visual": {"source": "asym.mp4", "mode": "loop"},
                        "visual_treatment": {"crop": "full", "mirror": False},
                        "theme": "bluegreen",
                        "cards": [],
                    },
                    {
                        "id": "mirrored",
                        "narration_audio": "w3.wav",
                        "caption_text": "Mirrored twin segment.",
                        "visual": {"source": "asym.mp4", "mode": "loop"},
                        "visual_treatment": {"crop": "full", "mirror": True},
                        "theme": "blue",
                        "cards": [],
                    },
                    {
                        "id": "custom_crop",
                        "narration_audio": "w3.wav",
                        "caption_text": "Custom pixel crop with source start.",
                        "visual": {"source": "asym.mp4", "mode": "stretch", "start": 1.0},
                        "visual_treatment": {"crop": {"x": 40, "y": 40, "w": 320, "h": 180}},
                        "theme": "amber",
                        "cards": [],
                    },
                    {
                        "id": "push_in",
                        "narration_audio": "w3.wav",
                        "caption_text": "Video push-in zoom.",
                        "visual": {"source": "asym.mp4", "mode": "loop"},
                        "visual_treatment": {"zoom": {"mode": "push_in", "rate": 0.15}},
                        "theme": "green",
                        "cards": [],
                    },
                    {
                        "id": "pull_out",
                        "narration_audio": "w3.wav",
                        "caption_text": "Video pull-out zoom.",
                        "visual": {"source": "asym.mp4", "mode": "loop"},
                        "visual_treatment": {"zoom": {"mode": "pull_out", "rate": 0.15}},
                        "theme": "red",
                        "cards": [],
                    },
                    {
                        "id": "speed_slow",
                        "narration_audio": "w3.wav",
                        "caption_text": "Half-speed playback.",
                        "visual": {"source": "asym.mp4", "mode": "loop"},
                        "visual_treatment": {"speed": 0.5},
                        "theme": "blue",
                        "cards": [],
                    },
                    {
                        "id": "speed_fast",
                        "narration_audio": "w3.wav",
                        "caption_text": "Double-speed playback.",
                        "visual": {"source": "asym.mp4", "mode": "loop"},
                        "visual_treatment": {"speed": 2.0},
                        "theme": "amber",
                        "cards": [],
                    },
                    {
                        "id": "still_pull",
                        "narration_audio": "w3.wav",
                        "caption_text": "Still image with explicit pull-out zoom.",
                        "visual": {"source": "still.png", "mode": "still"},
                        "visual_treatment": {"zoom": {"mode": "pull_out", "rate": 0.14}},
                        "theme": "green",
                        "cards": [],
                    },
                ],
            }
            p_all = root / "all_treatments.json"
            p_all.write_text(json.dumps(proj_all, indent=2), encoding="utf-8")

            res_all = run_cli(["build", str(p_all), "--skip-web"])
            self.assertEqual(res_all.returncode, 0, f"All-treatments build failed:\n{res_all.stderr}")

            paths_all = get_project_paths(p_all, proj_all["title"])
            rep_all = json.loads(paths_all.report_json_path.read_text(encoding="utf-8"))
            master_dur = probe_duration(paths_all.master_path)
            self.assertAlmostEqual(master_dur, rep_all["planned_duration_seconds"], delta=0.5)

            # Pixel comparison: plain has bright red band on LEFT (x=20..120), mirrored has it on RIGHT (x=520..620)
            plain_png = Path(rep_all["frame_check_paths"][0])
            mirrored_png = Path(rep_all["frame_check_paths"][1])
            plain_left_r = _mean_red_channel(plain_png, 20, 100, 120, 260)
            plain_right_r = _mean_red_channel(plain_png, 520, 100, 620, 260)
            mir_left_r = _mean_red_channel(mirrored_png, 20, 100, 120, 260)
            mir_right_r = _mean_red_channel(mirrored_png, 520, 100, 620, 260)

            self.assertGreater(plain_left_r, 180, f"Expected red band on left of plain frame, got {plain_left_r:.1f}")
            self.assertLess(plain_right_r, 60, f"Expected dark right on plain frame, got {plain_right_r:.1f}")
            self.assertLess(mir_left_r, 60, f"Expected dark left on mirrored frame, got {mir_left_r:.1f}")
            self.assertGreater(mir_right_r, 180, f"Expected red band on right of mirrored frame, got {mir_right_r:.1f}")

            # Validation: out-of-bounds custom crop & visual.start >= source duration must error in check
            bad_proj = {
                "title": "Bad Treatments",
                "segments": [
                    {
                        "id": "bad_bounds",
                        "narration_audio": "w3.wav",
                        "caption_text": "Invalid crop and start.",
                        "visual": {"source": str(asym_clip), "mode": "loop", "start": 9.0},
                        "visual_treatment": {"crop": {"x": 500, "y": 0, "w": 300, "h": 200}},
                        "theme": "red",
                        "cards": [],
                    }
                ],
            }
            p_bad = root / "bad_treat.json"
            p_bad.write_text(json.dumps(bad_proj, indent=2), encoding="utf-8")
            res_bad = run_cli(["check", str(p_bad)])
            self.assertNotEqual(res_bad.returncode, 0)
            bad_out = res_bad.stdout + "\n" + res_bad.stderr
            self.assertIn("visual.start", bad_out)
            self.assertIn("exceeds source dimensions", bad_out)

    def test_9_shipped_zelle_example_builds_from_fresh_copy(self) -> None:
        """Acceptance Test 9(a): Fresh temp copy of examples/ runs make_fixtures.py, check, and build."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t9_") as td:
            ex_dir = Path(td) / "examples"
            _copy_examples_source(ex_dir)

            res_fix = _run_make_fixtures(ex_dir)
            self.assertEqual(res_fix.returncode, 0, f"make_fixtures.py failed:\n{res_fix.stderr}")

            zelle_json = ex_dir / "zelle_mini.json"
            res_chk = run_cli(["check", str(zelle_json)])
            self.assertEqual(res_chk.returncode, 0, f"check failed:\n{res_chk.stdout}\n{res_chk.stderr}")

            res_bld = run_cli(["build", str(zelle_json), "--skip-web"])
            self.assertEqual(res_bld.returncode, 0, f"build failed:\n{res_bld.stderr}")

            raw = json.loads(zelle_json.read_text(encoding="utf-8"))
            paths = get_project_paths(zelle_json, raw["title"])
            self.assertTrue(paths.master_path.exists())
            self.assertAlmostEqual(probe_duration(paths.master_path), 109.20, delta=0.5)

            cues = parse_srt(paths.srt_path.read_text(encoding="utf-8"))
            self.assertGreater(len(cues), 0)
            rep = json.loads(paths.report_json_path.read_text(encoding="utf-8"))
            self.assertGreater(rep["caption_cue_count"], 0)
            for seg_entry in rep["segments"]:
                self.assertGreater(seg_entry["caption_cues"], 0)

    def test_10_cutmap_phrase_timings(self) -> None:
        """Acceptance Test 10: 30s narration + 6-phrase timings sliced into 3 segments, SRT, validation, cache."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t10_") as td:
            root = Path(td)
            audio_dir = root / "audio"
            generate_color_clip(root / "clip_a.mp4", duration_seconds=10.0, color="0x102030")
            generate_wav(audio_dir / "ep_full.wav", 30.0, freq_hz=230.0)

            timings = {
                "version": 1,
                "audio": "ep_full.wav",
                "phrases": [
                    {"start": 0.00, "end": 4.20, "text": "Foxconn confirms the breach."},
                    {"start": 4.50, "end": 8.80, "text": "Fifty five gigabytes claimed."},
                    {"start": 10.00, "end": 14.20, "text": "Production lines stayed online."},
                    {"start": 14.50, "end": 18.80, "text": "Internal file servers were hit."},
                    {"start": 20.00, "end": 24.40, "text": "Customers await official notice."},
                    {"start": 24.80, "end": 29.20, "text": "Full timeline links sit below."},
                ],
            }
            (audio_dir / "ep.timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")

            proj = {
                "title": "CutMap Phrase Test",
                "width": 640,
                "height": 360,
                "gap_seconds": 0.6,
                "segments": [
                    {
                        "id": "s1",
                        "timings": "audio/ep.timings.json",
                        "phrases": [0, 1],
                        "visual": {"source": "clip_a.mp4", "mode": "loop", "start": 0.0},
                        "visual_treatment": {"crop": "tight_left", "zoom": {"mode": "push_in", "rate": 0.10}},
                        "theme": "red",
                        "cards": [{"start": 0.5, "end": 5.0, "lines": ["FOXCONN", "Breach confirmed"]}],
                    },
                    {
                        "id": "s2",
                        "timings": "audio/ep.timings.json",
                        "phrases": [2, 3],
                        "visual": {"source": "clip_a.mp4", "mode": "loop", "start": 1.0},
                        "visual_treatment": {"crop": "tight_right", "zoom": {"mode": "pull_out", "rate": 0.10}},
                        "theme": "amber",
                        "cards": [],
                    },
                    {
                        "id": "s3",
                        "timings": "audio/ep.timings.json",
                        "phrases": [4, 5],
                        "visual": {"source": "clip_a.mp4", "mode": "loop", "start": 0.5},
                        "visual_treatment": {"crop": "tight_center", "mirror": True},
                        "theme": "bluegreen",
                        "cards": [],
                    },
                ],
            }
            proj_path = root / "cutmap.json"
            proj_path.write_text(json.dumps(proj, indent=2), encoding="utf-8")

            res1 = run_cli(["build", str(proj_path), "--skip-web"])
            self.assertEqual(res1.returncode, 0, f"Cut-map build failed:\n{res1.stderr}")

            paths = get_project_paths(proj_path, proj["title"])
            # Expected total: 8.80 + 0.60 + 8.80 + 0.60 + 9.20 = 28.00s
            expected_total = 8.80 + 0.60 + 8.80 + 0.60 + 9.20
            self.assertAlmostEqual(probe_duration(paths.master_path), expected_total, delta=0.5)

            srt_text = paths.srt_path.read_text(encoding="utf-8")
            self.assertIn("Foxconn confirms the breach.", srt_text)
            self.assertIn("Internal file servers were hit.", srt_text)
            self.assertIn("Full timeline links sit below.", srt_text)

            # Out-of-range phrase index check must fail
            bad_proj = json.loads(json.dumps(proj))
            bad_proj["segments"][2]["phrases"] = [4, 9]
            bad_path = root / "cutmap_bad.json"
            bad_path.write_text(json.dumps(bad_proj, indent=2), encoding="utf-8")
            res_bad = run_cli(["check", str(bad_path)])
            self.assertNotEqual(res_bad.returncode, 0)
            self.assertIn("out of range", (res_bad.stdout + res_bad.stderr).lower())

            # Rebuild with ONLY segment 2's phrase range changed -> only s2 re-renders
            proj["segments"][1]["phrases"] = [2, 2]  # 4.20s instead of 8.80s
            proj_path.write_text(json.dumps(proj, indent=2), encoding="utf-8")
            res2 = run_cli(["build", str(proj_path), "--skip-web"])
            self.assertEqual(res2.returncode, 0, f"Cut-map rebuild failed:\n{res2.stderr}")

            rep2 = json.loads(paths.report_json_path.read_text(encoding="utf-8"))
            self.assertEqual(rep2["cache_hits"], 2)
            self.assertEqual(rep2["cache_misses"], 1)
            self.assertEqual(rep2["segments"][0]["cache_status"], "hit")
            self.assertEqual(rep2["segments"][1]["cache_status"], "miss")
            self.assertEqual(rep2["segments"][2]["cache_status"], "hit")

    def test_11_loop_guard(self) -> None:
        """Acceptance Test 11: Loop-guard fires Detectors A & B (warn only), respects enabled=false."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t11_") as td:
            root = Path(td)
            generate_color_clip(root / "short4s.mp4", duration_seconds=4.0, color="0x182030")
            generate_wav(root / "w12.wav", 12.0)

            looped = {
                "title": "Deliberately Looped Project",
                "gap_seconds": 0.6,
                "segments": [
                    {
                        "id": "loop_a",
                        "narration_audio": "w12.wav",
                        "caption_text": "First twelve second looped segment.",
                        "visual": {"source": "short4s.mp4", "mode": "loop"},
                        "theme": "bluegreen",
                        "cards": [],
                    },
                    {
                        "id": "loop_b",
                        "narration_audio": "w12.wav",
                        "caption_text": "Second twelve second looped segment reusing the exact same clip.",
                        "visual": {"source": "short4s.mp4", "mode": "loop"},
                        "theme": "bluegreen",
                        "cards": [],
                    },
                ],
            }
            p_loop = root / "looped.json"
            p_loop.write_text(json.dumps(looped, indent=2), encoding="utf-8")

            # (a) Fires BOTH Detector A (reuse too soon) and Detector B (stretched past unique motion), exits 0
            res_chk = run_cli(["check", str(p_loop)])
            self.assertEqual(res_chk.returncode, 0, f"Loop-guard must warn, not error:\n{res_chk.stderr}")
            out = res_chk.stdout + "\n" + res_chk.stderr
            self.assertIn("loop-guard window", out)
            self.assertIn("reuses 'short4s.mp4'", out)
            self.assertIn("max_unique_motion_seconds", out)
            self.assertIn("motion will visibly repeat", out)

            # (c) loop_guard.enabled = false silences both detectors
            disabled = json.loads(json.dumps(looped))
            disabled["loop_guard"] = {"enabled": False}
            p_dis = root / "looped_disabled.json"
            p_dis.write_text(json.dumps(disabled, indent=2), encoding="utf-8")

            res_dis = run_cli(["check", str(p_dis)])
            self.assertEqual(res_dis.returncode, 0)
            out_dis = res_dis.stdout + "\n" + res_dis.stderr
            self.assertNotIn("loop-guard window", out_dis)
            self.assertNotIn("max_unique_motion_seconds", out_dis)

    def test_12_di_invitation_reel_worked_example(self) -> None:
        """Acceptance Test 12 (& 11b): Vertical 1080x1920 DI reel builds cleanly with zero loop-guard warnings."""
        with tempfile.TemporaryDirectory(prefix="cutforge_t12_") as td:
            ex_dir = Path(td) / "examples"
            _copy_examples_source(ex_dir)

            res_fix = _run_make_fixtures(ex_dir)
            self.assertEqual(res_fix.returncode, 0, f"make_fixtures.py failed:\n{res_fix.stderr}")

            di_json = ex_dir / "di_reel.json"
            # Check: exit 0 and zero loop-guard warnings (Test 11b)
            res_chk = run_cli(["check", str(di_json)])
            self.assertEqual(res_chk.returncode, 0, f"DI reel check failed:\n{res_chk.stderr}")
            chk_out = res_chk.stdout + "\n" + res_chk.stderr
            self.assertNotIn("loop-guard", chk_out.lower())
            self.assertNotIn("max_unique_motion_seconds", chk_out)
            self.assertNotIn("[WARN]", chk_out)

            # Full build including web encode
            res_bld = run_cli(["build", str(di_json)])
            self.assertEqual(res_bld.returncode, 0, f"DI reel build failed:\n{res_bld.stderr}")

            raw = json.loads(di_json.read_text(encoding="utf-8"))
            paths = get_project_paths(di_json, raw["title"])
            self.assertTrue(paths.master_path.exists())
            self.assertTrue(paths.web_path.exists())
            self.assertTrue(paths.srt_path.exists())

            master_info = probe_media(paths.master_path)
            assert master_info.duration is not None
            self.assertEqual((master_info.width, master_info.height), (1080, 1920))
            self.assertAlmostEqual(master_info.duration, 25.0, delta=0.5)

            web_info = probe_media(paths.web_path)
            assert web_info.duration is not None
            self.assertAlmostEqual(web_info.duration, 25.0, delta=0.5)
            self.assertLessEqual(web_info.size_bytes, int(raw["size_cap_mb"] * 1_000_000))

            cues = parse_srt(paths.srt_path.read_text(encoding="utf-8"))
            self.assertGreater(len(cues), 0)

            rep = json.loads(paths.report_json_path.read_text(encoding="utf-8"))
            self.assertEqual(len(rep["segments"]), 5)
            self.assertGreater(rep["caption_cue_count"], 0)
            for seg_entry in rep["segments"]:
                self.assertGreater(seg_entry["caption_cues"], 0)
                self.assertLessEqual(seg_entry["probed_duration"], 9.0)
            self.assertEqual(rep["warnings"], [], f"Expected zero warnings on DI reel, got: {rep['warnings']}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

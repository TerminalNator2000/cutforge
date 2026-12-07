"""CutForge v2.4.0 Composite acceptance test suite (Tests 42-49).

Covers:
  Test 42: Pixel-verified chroma keying + despill (green backdrop removed, background visible)
  Test 43: 3-layer stack order (background -> keyed presenter -> RGBA foreground frame)
  Test 44: Cache-key sensitivity across key, placement, and layer source changes
  Test 45: Strict validation errors (missing presenter, RGB foreground without alpha, off-frame
           placement, malformed key color, corrupt presenter) with no silent fallback
  Test 46: Background duration handling (shorter loops, longer trims, still holds)
  Test 47: Capture take from TakeRegistry used as composite presenter + visual_treatment pipeline
  Test 48: Shipped examples/command_post.json end-to-end fixture generation, build, & frame check
  Test 49: Non-composite projects preserve exact v2.3.1 plan & build report shape (composite inert)
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cutforge.capture import TakeRegistry, record_capture
from cutforge.media import probe_media, run_ffmpeg
from cutforge.pipeline import (
    BuildError,
    build_project,
    check_project,
    extract_frames,
    plan_project,
)
from examples.make_fixtures import build_all_fixtures, generate_wav


def _make_solid_clip(
    path: Path,
    *,
    color: str,
    duration: float = 2.0,
    width: int = 640,
    height: int = 360,
    fps: int = 30,
    center_box_color: str | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    vf_parts: list[str] = []
    if center_box_color is not None:
        bw = width // 3
        bh = height // 2
        bx = (width - bw) // 2
        by = (height - bh) // 2
        vf_parts.append(f"drawbox=x={bx}:y={by}:w={bw}:h={bh}:color={center_box_color}:t=fill")
    vf_parts.append("format=yuv420p")
    run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s={width}x{height}:r={fps}:d={duration:.3f}",
            "-vf",
            ",".join(vf_parts),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "mp4",
            str(path),
        ],
        description=f"generate synthetic test clip {path.name}",
    )
    return path


def _make_rgba_frame(
    path: Path,
    *,
    width: int = 640,
    height: int = 360,
    border: int = 64,
    frame_rgba: tuple[int, int, int, int] = (230, 170, 30, 255),
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    px = img.load()
    for y in range(height):
        for x in range(width):
            if x < border or x >= width - border or y < border or y >= height - border:
                px[x, y] = frame_rgba
    img.save(path, format="PNG")
    return path


def _avg_rgb(img: Image.Image, cx: int, cy: int, radius: int = 4) -> tuple[float, float, float]:
    rgb = img.convert("RGB")
    w, h = rgb.size
    rs: list[int] = []
    gs: list[int] = []
    bs: list[int] = []
    for y in range(max(0, cy - radius), min(h, cy + radius + 1)):
        for x in range(max(0, cx - radius), min(w, cx + radius + 1)):
            r, g, b = rgb.getpixel((x, y))
            rs.append(r)
            gs.append(g)
            bs.append(b)
    n = max(1, len(rs))
    return sum(rs) / n, sum(gs) / n, sum(bs) / n


class TestV24Composite(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="cutforge_v24_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_project(self, name: str, payload: dict) -> Path:
        p = self.root / name
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return p

    # ------------------------------------------------------------------
    # Test 42 — Pixel-verified chroma keying & despill
    # ------------------------------------------------------------------
    def test_42_keying_removes_green_and_reveals_background(self) -> None:
        bg = _make_solid_clip(self.root / "clips" / "bg_blue.mp4", color="0x1A44DC", duration=2.0)
        pres = _make_solid_clip(
            self.root / "clips" / "pres_red_on_green.mp4",
            color="0x00FF00",
            center_box_color="0xDC2424",
            duration=2.0,
        )
        wav = generate_wav(self.root / "audio" / "narr.wav", 2.0)

        proj_path = self._write_project(
            "keying_test.json",
            {
                "title": "Keying Test",
                "width": 640,
                "height": 360,
                "fps": 30,
                "segments": [
                    {
                        "id": "key_seg",
                        "narration_audio": str(wav),
                        "caption_text": "Keying verification.",
                        "visual": {
                            "kind": "composite",
                            "composite": {
                                "background": str(bg),
                                "presenter": str(pres),
                                "key": {
                                    "color": "green",
                                    "similarity": 0.25,
                                    "blend": 0.08,
                                    "despill": True,
                                },
                                "placement": {"anchor": "center", "scale": 1.0},
                            },
                        },
                        "theme": "blue",
                    }
                ],
            },
        )

        report = build_project(proj_path, skip_web=True)
        self.assertIsNotNone(report.master_path)
        self.assertTrue(len(report.frame_check_paths) >= 1)

        # Verify pixel colors on extracted frame
        frame_img = Image.open(report.frame_check_paths[0])
        # Center of frame: red figure must remain red-dominant
        cr, cg, cb = _avg_rgb(frame_img, 320, 180)
        self.assertGreater(cr, 165, f"Expected red presenter center, got RGB=({cr:.1f},{cg:.1f},{cb:.1f})")
        self.assertGreater(cr, cg + 90)
        self.assertGreater(cr, cb + 90)

        # Corner of frame: green backdrop must be keyed out, revealing blue background
        kr, kg, kb = _avg_rgb(frame_img, 40, 40)
        self.assertGreater(kb, 155, f"Expected blue background corner, got RGB=({kr:.1f},{kg:.1f},{kb:.1f})")
        self.assertGreater(kb, kg + 70)
        self.assertGreater(kb, kr + 70)

        # Verify composite summary is written to build report JSON and text
        report_json = json.loads((self.root / "Keying Test.report.json").read_text(encoding="utf-8"))
        seg_entry = report_json["segments"][0]
        self.assertIn("composite", seg_entry)
        self.assertEqual(seg_entry["composite"]["key"]["color"], "0x00FF00")
        self.assertTrue(seg_entry["composite"]["key"]["despill"])
        self.assertEqual(seg_entry["composite"]["placement"]["anchor"], "center")

        report_txt = (self.root / "Keying Test.report.txt").read_text(encoding="utf-8")
        self.assertIn("Composite Scenes", report_txt)

    # ------------------------------------------------------------------
    # Test 43 — Layer order (background -> presenter -> foreground RGBA)
    # ------------------------------------------------------------------
    def test_43_layer_order_foreground_alpha_frame_over_presenter_and_background(self) -> None:
        bg = _make_solid_clip(self.root / "clips" / "bg.mp4", color="0x1848CC", duration=2.0)
        pres = _make_solid_clip(
            self.root / "clips" / "pres.mp4",
            color="0x00FF00",
            center_box_color="0xDC2828",
            duration=2.0,
        )
        fg = _make_rgba_frame(
            self.root / "clips" / "frame.png",
            width=640,
            height=360,
            border=64,
            frame_rgba=(230, 170, 30, 255),
        )
        wav = generate_wav(self.root / "audio" / "narr.wav", 2.0)

        proj_path = self._write_project(
            "layer_order.json",
            {
                "title": "Layer Order Test",
                "width": 640,
                "height": 360,
                "fps": 30,
                "segments": [
                    {
                        "id": "layers",
                        "narration_audio": str(wav),
                        "caption_text": "Layer order check.",
                        "visual": {
                            "kind": "composite",
                            "composite": {
                                "background": str(bg),
                                "presenter": str(pres),
                                "foreground": str(fg),
                                "key": {"color": "0x00FF00", "similarity": 0.25, "blend": 0.08, "despill": True},
                                "placement": {"anchor": "center", "scale": 1.0},
                            },
                        },
                        "theme": "amber",
                    }
                ],
            },
        )

        report = build_project(proj_path, skip_web=True)
        frame_img = Image.open(report.frame_check_paths[0])

        # 1. Opaque foreground border pixel (20, 20) -> amber gold
        fr, fg_c, fb = _avg_rgb(frame_img, 20, 20)
        self.assertGreater(fr, 180, f"Expected amber foreground border, got ({fr:.1f},{fg_c:.1f},{fb:.1f})")
        self.assertGreater(fg_c, 130)
        self.assertLess(fb, 85)

        # 2. Transparent window opening outside presenter torso (110, 110) -> blue background
        br, bg_c, bb = _avg_rgb(frame_img, 110, 110)
        self.assertGreater(bb, 150, f"Expected blue background in opening, got ({br:.1f},{bg_c:.1f},{bb:.1f})")
        self.assertGreater(bb, br + 70)

        # 3. Transparent window opening center (320, 180) -> red presenter
        pr, pg_c, pb = _avg_rgb(frame_img, 320, 180)
        self.assertGreater(pr, 165, f"Expected red presenter center, got ({pr:.1f},{pg_c:.1f},{pb:.1f})")
        self.assertGreater(pr, pg_c + 90)
        self.assertGreater(pr, pb + 90)

    # ------------------------------------------------------------------
    # Test 44 — Cache-key sensitivity across all composite parameters
    # ------------------------------------------------------------------
    def test_44_cache_key_sensitivity_for_composite_parameters(self) -> None:
        bg1 = _make_solid_clip(self.root / "clips" / "bg1.mp4", color="0x112244", duration=1.5)
        bg2 = _make_solid_clip(self.root / "clips" / "bg2.mp4", color="0x332211", duration=1.5)
        pres1 = _make_solid_clip(self.root / "clips" / "p1.mp4", color="0x00FF00", center_box_color="0xCC2222", duration=1.5)
        pres2 = _make_solid_clip(self.root / "clips" / "p2.mp4", color="0x00FF00", center_box_color="0x2222CC", duration=1.5)
        fg1 = _make_rgba_frame(self.root / "clips" / "fg1.png", frame_rgba=(200, 140, 30, 255))
        fg2 = _make_rgba_frame(self.root / "clips" / "fg2.png", frame_rgba=(50, 90, 140, 255))
        wav = generate_wav(self.root / "audio" / "narr.wav", 1.5)

        def _plan_key(comp_overrides: dict) -> str:
            comp = {
                "background": str(bg1),
                "presenter": str(pres1),
                "foreground": str(fg1),
                "key": {"color": "0x00FF00", "similarity": 0.25, "blend": 0.08, "despill": True},
                "placement": {"anchor": "center", "scale": 1.0},
            }
            comp.update(comp_overrides)
            proj = self._write_project(
                "cache_probe.json",
                {
                    "title": "Cache Sensitivity",
                    "width": 640,
                    "height": 360,
                    "fps": 30,
                    "segments": [
                        {
                            "id": "s1",
                            "narration_audio": str(wav),
                            "visual": {"kind": "composite", "composite": comp},
                            "theme": "blue",
                        }
                    ],
                },
            )
            return plan_project(proj).segments[0].cache_key

        base_key = _plan_key({})
        self.assertEqual(base_key, _plan_key({}))

        variants = {
            "key.color": {"key": {"color": "0x00EE11", "similarity": 0.25, "blend": 0.08, "despill": True}},
            "key.similarity": {"key": {"color": "0x00FF00", "similarity": 0.35, "blend": 0.08, "despill": True}},
            "key.despill": {"key": {"color": "0x00FF00", "similarity": 0.25, "blend": 0.08, "despill": False}},
            "placement.anchor": {"placement": {"anchor": "left_third", "scale": 1.0}},
            "placement.scale": {"placement": {"anchor": "center", "scale": 0.8}},
            "background": {"background": str(bg2)},
            "presenter": {"presenter": str(pres2)},
            "foreground": {"foreground": str(fg2)},
            "no_foreground": {"foreground": None},
        }
        seen = {base_key}
        for label, overrides in variants.items():
            k = _plan_key(overrides)
            self.assertNotEqual(k, base_key, f"Cache key did not change when varying {label}")
            seen.add(k)
        self.assertEqual(len(seen), 1 + len(variants))

    # ------------------------------------------------------------------
    # Test 45 — Validation errors fail loudly without silent fallback
    # ------------------------------------------------------------------
    def test_45_validation_errors_fail_loudly_without_fallback(self) -> None:
        bg = _make_solid_clip(self.root / "clips" / "bg.mp4", color="0x112244", duration=1.5)
        pres = _make_solid_clip(self.root / "clips" / "pres.mp4", color="0x00FF00", center_box_color="0xCC2222", duration=1.5)
        wav = generate_wav(self.root / "audio" / "narr.wav", 1.5)

        # RGB-only foreground PNG (no alpha channel)
        rgb_fg = self.root / "clips" / "no_alpha_plate.png"
        Image.new("RGB", (640, 360), (40, 40, 40)).save(rgb_fg, format="PNG")

        # Corrupt presenter file
        corrupt_pres = self.root / "clips" / "corrupt_take.mp4"
        corrupt_pres.write_bytes(b"NOT A VALID MP4 FILE AT ALL")

        cases = [
            (
                "missing_presenter",
                {"background": str(bg), "presenter": str(self.root / "clips" / "does_not_exist.mp4")},
                "does_not_exist.mp4",
            ),
            (
                "rgb_foreground_no_alpha",
                {"background": str(bg), "presenter": str(pres), "foreground": str(rgb_fg)},
                "alpha",
            ),
            (
                "off_frame_placement",
                {
                    "background": str(bg),
                    "presenter": str(pres),
                    "placement": {"anchor": "custom", "x": 5000, "y": 0, "scale": 1.0},
                },
                "off-frame",
            ),
            (
                "malformed_key_color",
                {
                    "background": str(bg),
                    "presenter": str(pres),
                    "key": {"color": "chartreuse-ish"},
                },
                "Malformed key color",
            ),
            (
                "corrupt_presenter",
                {"background": str(bg), "presenter": str(corrupt_pres)},
                "corrupt_take.mp4",
            ),
        ]

        for name, comp, expected_substr in cases:
            with self.subTest(case=name):
                proj = self._write_project(
                    f"invalid_{name}.json",
                    {
                        "title": f"Invalid {name}",
                        "width": 640,
                        "height": 360,
                        "fps": 30,
                        "segments": [
                            {
                                "id": "bad",
                                "narration_audio": str(wav),
                                "visual": {"kind": "composite", "composite": comp},
                                "theme": "red",
                            }
                        ],
                    },
                )
                chk = check_project(proj)
                self.assertFalse(chk.ok, f"Expected check failure for {name}")
                all_err_text = "\n".join(e.format() for e in chk.errors)
                self.assertIn(expected_substr.lower(), all_err_text.lower(), all_err_text)
                with self.assertRaises(BuildError):
                    build_project(proj, skip_web=True)

    # ------------------------------------------------------------------
    # Test 46 — Background duration handling (loop, trim, still)
    # ------------------------------------------------------------------
    def test_46_background_duration_looping_and_trimming(self) -> None:
        short_bg = _make_solid_clip(self.root / "clips" / "bg_short.mp4", color="0x123068", duration=1.5)
        long_bg = _make_solid_clip(self.root / "clips" / "bg_long.mp4", color="0x123068", duration=7.0)
        still_bg = self.root / "clips" / "bg_still.png"
        Image.new("RGB", (640, 360), (20, 48, 96)).save(still_bg, format="PNG")

        pres_4s = _make_solid_clip(self.root / "clips" / "pres_4s.mp4", color="0x00FF00", center_box_color="0xCC3333", duration=4.0)
        wav_4s = generate_wav(self.root / "audio" / "narr_4s.wav", 4.0)
        wav_25s = generate_wav(self.root / "audio" / "narr_25s.wav", 2.5)

        # Case A: shorter background (1.5s) loops behind 4.0s narration with no false loop-guard warning
        proj_loop = self._write_project(
            "bg_loop.json",
            {
                "title": "BG Loop Test",
                "width": 640,
                "height": 360,
                "fps": 30,
                "segments": [
                    {
                        "id": "loop_case",
                        "narration_audio": str(wav_4s),
                        "caption_text": "Short background loops behind longer narration.",
                        "visual": {
                            "kind": "composite",
                            "composite": {
                                "background": str(short_bg),
                                "background_mode": "loop",
                                "presenter": str(pres_4s),
                            },
                        },
                        "theme": "blue",
                    }
                ],
            },
        )
        rep_loop = build_project(proj_loop, skip_web=True)
        self.assertIsNotNone(rep_loop.master_duration_seconds)
        self.assertAlmostEqual(rep_loop.master_duration_seconds, 4.0, delta=0.5)
        self.assertEqual(rep_loop.warnings, [], f"Unexpected loop-guard warnings: {rep_loop.warnings}")

        # Case B: longer background (7.0s) trims cleanly to 2.5s narration
        proj_trim = self._write_project(
            "bg_trim.json",
            {
                "title": "BG Trim Test",
                "width": 640,
                "height": 360,
                "fps": 30,
                "segments": [
                    {
                        "id": "trim_case",
                        "narration_audio": str(wav_25s),
                        "caption_text": "Long background trims to narration.",
                        "visual": {
                            "kind": "composite",
                            "composite": {
                                "background": str(long_bg),
                                "background_mode": "loop",
                                "presenter": str(pres_4s),
                            },
                        },
                        "theme": "blue",
                    }
                ],
            },
        )
        rep_trim = build_project(proj_trim, skip_web=True)
        self.assertAlmostEqual(rep_trim.master_duration_seconds, 2.5, delta=0.5)

        # Case C: still PNG background holds cleanly for 2.5s narration
        proj_still = self._write_project(
            "bg_still.json",
            {
                "title": "BG Still Test",
                "width": 640,
                "height": 360,
                "fps": 30,
                "segments": [
                    {
                        "id": "still_case",
                        "narration_audio": str(wav_25s),
                        "caption_text": "Still image background holds cleanly.",
                        "visual": {
                            "kind": "composite",
                            "composite": {
                                "background": str(still_bg),
                                "background_mode": "still",
                                "presenter": str(pres_4s),
                            },
                        },
                        "theme": "blue",
                    }
                ],
            },
        )
        rep_still = build_project(proj_still, skip_web=True)
        self.assertAlmostEqual(rep_still.master_duration_seconds, 2.5, delta=0.5)

    # ------------------------------------------------------------------
    # Test 47 — Capture take from TakeRegistry + visual_treatment
    # ------------------------------------------------------------------
    def test_47_captured_take_from_registry_composites_and_supports_visual_treatment(self) -> None:
        proj_dir = self.root / "cap_proj"
        proj_dir.mkdir(parents=True, exist_ok=True)
        bg = _make_solid_clip(proj_dir / "clips" / "bg.mp4", color="0x16284A", duration=3.0)
        fg = _make_rgba_frame(proj_dir / "clips" / "hud.png", width=640, height=360, border=40)

        # Seed project JSON first so --project capture & TakeRegistry can target it
        proj_path = proj_dir / "episode.json"
        proj_path.write_text(json.dumps({"title": "Captured Composite", "segments": []}), encoding="utf-8")

        # Record a real synthetic take via CutForge Capture engine (zero conversion step)
        cap_result = record_capture(
            project_path=proj_path,
            test_source=True,
            duration=2.5,
            width=640,
            height=360,
            fps=30,
        )
        reg = TakeRegistry(proj_path)
        kept = reg.register_take(cap_result)
        self.assertEqual(kept["state"], "kept")
        take_rel = kept["relative_path"]

        # Use the kept take directly as composite presenter + narration_audio WITH visual_treatment
        proj_payload = {
            "title": "Captured Composite",
            "width": 640,
            "height": 360,
            "fps": 30,
            "segments": [
                {
                    "id": "captured_scene",
                    "narration_audio": take_rel,
                    "caption_text": "Kept capture take composited with treatment.",
                    "visual": {
                        "kind": "composite",
                        "composite": {
                            "background": "clips/bg.mp4",
                            "presenter": take_rel,
                            "foreground": "clips/hud.png",
                            "key": {"color": "0x00FF00", "similarity": 0.25, "blend": 0.08, "despill": True},
                            "placement": {"anchor": "center", "scale": 1.0},
                        },
                    },
                    "visual_treatment": {
                        "crop": "tight_center",
                        "zoom": {"mode": "push_in", "rate": 0.08},
                        "mirror": True,
                    },
                    "theme": "bluegreen",
                    "cards": [
                        {
                            "start": 0.3,
                            "end": 1.8,
                            "lines": ["LIVE CAPTURE COMPOSITE", "Kept take + treatment"],
                        }
                    ],
                }
            ],
        }
        proj_path.write_text(json.dumps(proj_payload, indent=2) + "\n", encoding="utf-8")

        report = build_project(proj_path, skip_web=True)
        self.assertIsNotNone(report.master_path)
        master_info = probe_media(Path(report.master_path))
        self.assertTrue(master_info.has_video and master_info.has_audio)
        self.assertAlmostEqual(master_info.duration or 0.0, cap_result.provenance.actual_duration, delta=0.5)

        # Intermediate composite base must have been rendered so existing visual_treatment ran on it
        composites_cache = proj_dir / "episode.cache" / "composites"
        self.assertTrue(composites_cache.is_dir() and any(composites_cache.glob("*.mp4")))

        # Report must include BOTH capture_provenance AND composite metadata
        seg_rep = json.loads((proj_dir / "Captured Composite.report.json").read_text(encoding="utf-8"))["segments"][0]
        self.assertIsNotNone(seg_rep["capture_provenance"])
        self.assertIn("composite", seg_rep)
        self.assertEqual(seg_rep["composite"]["layers"]["presenter"], take_rel)

    # ------------------------------------------------------------------
    # Test 48 — Shipped examples/command_post.json builds & verifies layers
    # ------------------------------------------------------------------
    def test_48_command_post_worked_example_builds_and_verifies_layers(self) -> None:
        work_ex = self.root / "examples"
        work_ex.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / "examples" / "command_post.json", work_ex / "command_post.json")

        # Generate deterministic fixtures inside the temp copy
        build_all_fixtures(work_ex)

        proj_path = work_ex / "command_post.json"
        chk = check_project(proj_path)
        self.assertTrue(chk.ok, "\n".join(i.format() for i in chk.issues))

        report = build_project(proj_path)
        self.assertIsNotNone(report.master_path)
        self.assertIsNotNone(report.web_path)
        self.assertAlmostEqual(report.master_duration_seconds or 0.0, 6.0, delta=0.5)

        plan = plan_project(proj_path)
        frames = extract_frames(plan)
        self.assertGreaterEqual(len(frames), 2)

        start_png = next(p for p in frames if p.name.endswith("_start.png"))
        card_png = next(p for p in frames if "_card_01_mid.png" in p.name)

        start_img = Image.open(start_png)
        card_img = Image.open(card_png)

        # 1. Vehicle interior left armored pillar (30, 360) -> dark metallic slate ~(32, 40, 50)
        vr, vg, vb = _avg_rgb(start_img, 30, 360)
        self.assertLess(abs(vr - 32), 25, f"Vehicle pillar R mismatch: ({vr:.1f},{vg:.1f},{vb:.1f})")
        self.assertLess(abs(vg - 40), 25)
        self.assertLess(abs(vb - 50), 25)

        # 2. Battlefield sky visible inside transparent window left of presenter (260, 220) -> blue-dominant, no green screen
        br, bg_c, bb = _avg_rgb(start_img, 260, 220)
        self.assertGreater(bb, br + 40, f"Expected blue battlefield sky, got ({br:.1f},{bg_c:.1f},{bb:.1f})")
        self.assertGreater(bb, bg_c + 20)

        # 3. Presenter crimson torso inside center window (640, 500) -> red-dominant
        pr, pg_c, pb = _avg_rgb(start_img, 640, 500)
        self.assertGreater(pr, 150, f"Expected crimson presenter torso, got ({pr:.1f},{pg_c:.1f},{pb:.1f})")
        self.assertGreater(pr, pg_c + 80)
        self.assertGreater(pr, pb + 80)

        # 4. Headline card rendered cleanly on top at card midpoint (inside card box x=150..500, y=82..160)
        s_card = _avg_rgb(start_img, 240, 120, radius=12)
        c_card = _avg_rgb(card_img, 240, 120, radius=12)
        diff = sum(abs(a - b) for a, b in zip(s_card, c_card))
        self.assertGreater(diff, 20.0, f"Expected visible headline card overlay difference, got {diff:.2f}")

    # ------------------------------------------------------------------
    # Test 49 — Non-composite project preserves exact v2.3.1 report shape
    # ------------------------------------------------------------------
    def test_49_non_composite_project_preserves_v2_3_1_report_and_plan_shape(self) -> None:
        clip = _make_solid_clip(self.root / "clips" / "std.mp4", color="0x182838", duration=2.0)
        wav = generate_wav(self.root / "audio" / "std.wav", 2.0)

        proj_path = self._write_project(
            "standard_v231.json",
            {
                "title": "Standard Parity",
                "width": 640,
                "height": 360,
                "fps": 30,
                "segments": [
                    {
                        "id": "std_seg",
                        "narration_audio": str(wav),
                        "caption_text": "Standard segment without composite.",
                        "visual": {"source": str(clip), "mode": "loop"},
                        "theme": "bluegreen",
                        "cards": [{"start": 0.2, "end": 1.6, "lines": ["STANDARD SEGMENT"]}],
                    }
                ],
            },
        )

        plan = plan_project(proj_path)
        self.assertEqual(plan.segments[0].spec.visual.kind, "standard")
        self.assertIsNone(plan.segments[0].composite_layers)

        build_project(proj_path, skip_web=True)

        report_json = json.loads((self.root / "Standard Parity.report.json").read_text(encoding="utf-8"))
        seg_keys = set(report_json["segments"][0].keys())
        expected_v231_keys = {
            "id",
            "theme",
            "visual_source",
            "visual_mode",
            "offset_seconds",
            "probed_duration",
            "cards_rendered",
            "cache_key",
            "cache_status",
            "caption_cues",
            "visual_treatment",
            "capture_provenance",
        }
        self.assertEqual(seg_keys, expected_v231_keys)
        self.assertNotIn("composite", seg_keys)

        report_txt = (self.root / "Standard Parity.report.txt").read_text(encoding="utf-8")
        self.assertNotIn("Composite Scenes", report_txt)
        self.assertFalse((self.root / "standard_v231.cache" / "composites").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)

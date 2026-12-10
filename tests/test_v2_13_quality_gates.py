"""CutForge v2.13.0 acceptance tests & plate-screening calibration fixtures.

Covers:
  - Plate screening in `cutforge check` (sub-lip tuft FAIL, slotted jaw hinge FAIL,
    known-good banked plates PASS, full-face marked evidence crops on disk)
  - Speaking verification peak jaw-drop + closed-mouth full-face evidence crops
  - Bank integrity table in `bank check` (missing/empty referenced file fails loudly;
    all present passes with complete table; strictly read-only)
  - Measured-geometry speaking shots (plate-measured geometry recorded in build report,
    warp-only on already-open mouths + painted-cavity refusal, exact 0.0 warp falloff in
    measured jaw-hardware zone)
  - Designated-model lock (Cyborg Mark locked to `presenter-cyborg-mark` in canonical seed,
    substitute refused naming character/designated/attempted, explicit `bank designate` update)
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from cutforge.bank import (
    BankError,
    ModelLockError,
    add_character,
    check_bank,
    designate_character_model,
    format_bank_integrity_table,
    get_designation,
    import_registry,
    list_designations,
    set_character_mouth_box,
)
from cutforge.pipeline import BuildError, build_project, check_project
from cutforge.schema import get_project_paths
from cutforge.speaking import (
    PaintedCavityError,
    _render_measured_jaw_warp_frame,
    jaw_warp_displacement_px,
    measure_plate_geometry,
    render_speaking_plate_video,
    sample_warp_displacement_in_hardware_zone,
    screen_speaking_plate,
)
from tests.test_acceptance import REPO_ROOT
from tests.test_v2_0_acceptance import run_cli_env
from tests.test_v2_7_speaking_shots import CALIBRATION_MOUTH_BOX, write_speech_like_wav


PLATE_FIXTURES_DIR = REPO_ROOT / "tests" / "plate_fixtures"
CANONICAL_SEED_PATH = REPO_ROOT / "bank" / "bank.example.json"


def _draw_base_portrait(
    *,
    width: int = 640,
    height: int = 360,
    bg_color: tuple[int, int, int] = (24, 34, 48),
    skin_color: tuple[int, int, int] = (214, 174, 146),
    suit_color: tuple[int, int, int] = (52, 62, 78),
    lip_fill: tuple[int, int, int] = (162, 92, 88),
    lip_outline: tuple[int, int, int] = (120, 62, 60),
    lip_seam: tuple[int, int, int] = (95, 48, 48),
    open_mouth: bool = False,
    cyborg_details: bool = False,
) -> Image.Image:
    im = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(im)

    # Shoulders / suit (below chin)
    draw.ellipse((int(width * 0.22), int(height * 0.80), int(width * 0.78), int(height * 1.18)), fill=suit_color)
    # Head oval (chin extends cleanly down to y=0.86*H so sub-lip region sits on face/chin)
    draw.ellipse((int(width * 0.34), int(height * 0.14), int(width * 0.66), int(height * 0.86)), fill=skin_color)

    if cyborg_details:
        # Subtle metallic brow plate & left-temple optical sensor (above mouth, clean lower chin)
        draw.rectangle(
            (int(width * 0.38), int(height * 0.22), int(width * 0.62), int(height * 0.31)),
            fill=(165, 176, 188),
            outline=(110, 122, 134),
            width=2,
        )
        draw.ellipse((int(width * 0.41), int(height * 0.35), int(width * 0.46), int(height * 0.41)), fill=(35, 38, 44))
        draw.ellipse((int(width * 0.54), int(height * 0.35), int(width * 0.59), int(height * 0.41)), fill=(40, 178, 224))
    else:
        # Flesh presenter eyes
        draw.ellipse((int(width * 0.41), int(height * 0.35), int(width * 0.46), int(height * 0.41)), fill=(35, 38, 44))
        draw.ellipse((int(width * 0.54), int(height * 0.35), int(width * 0.59), int(height * 0.41)), fill=(35, 38, 44))

    # Nose bridge
    nose_col = (132, 142, 152) if cyborg_details else (168, 128, 102)
    draw.line((int(width * 0.50), int(height * 0.42), int(width * 0.50), int(height * 0.55)), fill=nose_col, width=3)

    # Mouth inside CALIBRATION_MOUTH_BOX (0.38..0.62, 0.62..0.74)
    mx0, my0 = int(width * 0.42), int(height * 0.64)
    mx1, my1 = int(width * 0.58), int(height * 0.69)
    if open_mouth:
        # Open mouth: outer lips, dark oral interior, visible bright upper teeth strip
        draw.rounded_rectangle((mx0, my0 - 4, mx1, my1 + 6), radius=7, fill=lip_fill, outline=lip_outline, width=2)
        draw.rounded_rectangle((mx0 + 6, my0 + 1, mx1 - 6, my1 + 3), radius=4, fill=(32, 16, 18))
        draw.rectangle((mx0 + 10, my0 + 1, mx1 - 10, my0 + 6), fill=(242, 238, 230))
    else:
        draw.rounded_rectangle((mx0, my0, mx1, my1), radius=4, fill=lip_fill, outline=lip_outline, width=2)
        draw.line((mx0 + 2, (my0 + my1) // 2, mx1 - 2, (my0 + my1) // 2), fill=lip_seam, width=2)

    return im


def ensure_calibration_plate_fixtures(dest_dir: Path = PLATE_FIXTURES_DIR) -> dict[str, Path]:
    """Ensure deterministic v2.13 plate-screening calibration fixtures exist on disk."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "tuft": dest_dir / "sub_lip_tuft.png",
        "hinge": dest_dir / "slotted_jaw_hinge.png",
        "clean_flesh": dest_dir / "banked_clean_flesh.png",
        "clean_cyborg": dest_dir / "banked_clean_cyborg.png",
        "open_mouth": dest_dir / "banked_open_mouth.png",
    }

    # 1. Sub-lip beard tuft fixture (flesh plate with dark tuft below lower lip)
    tuft_im = _draw_base_portrait()
    tdraw = ImageDraw.Draw(tuft_im)
    W, H = tuft_im.size
    # Dark beard tuft sitting below lower lip (y ~ 0.72..0.77*H) with lighter chin below it
    tdraw.ellipse(
        (int(W * 0.455), int(H * 0.725), int(W * 0.545), int(H * 0.775)),
        fill=(34, 24, 20),
        outline=(52, 38, 32),
        width=1,
    )
    tuft_im.save(paths["tuft"], format="PNG")

    # 2. Slotted jaw hinge fixture (cyborg metallic plate with dark slotted hinge at chin level)
    hinge_im = _draw_base_portrait(
        skin_color=(186, 194, 202),
        lip_fill=(124, 132, 142),
        lip_outline=(90, 98, 108),
        lip_seam=(68, 74, 82),
        cyborg_details=True,
    )
    hdraw = ImageDraw.Draw(hinge_im)
    # Dark horizontal slotted jaw hinge below lower lip (y ~ 0.74..0.775*H) with metal chin below
    hdraw.rounded_rectangle(
        (int(W * 0.43), int(H * 0.742), int(W * 0.57), int(H * 0.776)),
        radius=2,
        fill=(24, 28, 34),
        outline=(54, 62, 70),
        width=1,
    )
    hinge_im.save(paths["hinge"], format="PNG")

    # 3. Known-good clean flesh banked plate
    clean_flesh = _draw_base_portrait()
    clean_flesh.save(paths["clean_flesh"], format="PNG")

    # 4. Known-good clean cyborg banked plate (no sub-lip slotted hinge)
    clean_cyborg = _draw_base_portrait(
        skin_color=(186, 194, 202),
        lip_fill=(124, 132, 142),
        lip_outline=(90, 98, 108),
        lip_seam=(68, 74, 82),
        cyborg_details=True,
    )
    clean_cyborg.save(paths["clean_cyborg"], format="PNG")

    # 5. Known-good open-mouth presenter plate (teeth + dark interior visible; clean chin)
    open_im = _draw_base_portrait(open_mouth=True)
    open_im.save(paths["open_mouth"], format="PNG")

    return paths


def _register_speaking_pair(
    db_path: Path,
    *,
    pair_id: str,
    name: str,
    plate_path: Path,
    mouth_box: tuple[float, float, float, float] | None = CALIBRATION_MOUTH_BOX,
    voice_id: str = "en-US-AndrewNeural",
    gender: str = "male",
    lanes: list[str] | None = None,
) -> None:
    pair_obj: dict[str, object] = {
        "id": pair_id,
        "name": name,
        "gender": gender,
        "lanes": lanes or ["short", "training"],
        "voice": {"primary": voice_id, "primary_name": f"{name} Voice", "gender": gender},
        "avatar": {
            "kind": "presenter",
            "assets": {"front": str(plate_path.resolve())},
            "mouth_box": list(mouth_box) if mouth_box is not None else None,
        },
    }
    tmp_reg = db_path.parent / f".reg_{pair_id}.json"
    tmp_reg.parent.mkdir(parents=True, exist_ok=True)
    tmp_reg.write_text(json.dumps({"version": 1, "pairs": [pair_obj]}, indent=2), encoding="utf-8")
    try:
        rep = import_registry(tmp_reg, db_path=db_path, update=True, probe_tts=False)
        if rep.skipped_errors:
            raise AssertionError(f"Failed to register test pair {pair_id}: {rep.skipped_errors}")
    finally:
        tmp_reg.unlink(missing_ok=True)


def _write_speaking_project(
    proj_dir: Path,
    *,
    title: str,
    plate_path: Path,
    wav_path: Path,
    pair_id: str,
    character: str | None = None,
    speaking: bool = True,
    speaking_painted_cavity: bool | None = None,
) -> Path:
    proj_dir.mkdir(parents=True, exist_ok=True)
    seg_obj: dict[str, object] = {
        "id": "seg_01",
        "theme": "blue",
        "presenter_id": pair_id,
        "speaking": speaking,
        "visual": {"source": str(plate_path.resolve()), "mode": "still"},
        "narration_audio": str(wav_path.resolve()),
        "caption_text": "Broadcast verification test line for measured speaking shots.",
    }
    if character is not None:
        seg_obj["character"] = character
    if speaking_painted_cavity is not None:
        seg_obj["speaking_painted_cavity"] = speaking_painted_cavity

    payload: dict[str, object] = {
        "title": title,
        "lane": "short",
        "presenter_id": pair_id,
        "width": 640,
        "height": 360,
        "fps": 24,
        "web_size_cap_mb": 20.0,
        "segments": [seg_obj],
    }
    if character is not None:
        payload["character"] = character
    proj_path = proj_dir / "project.json"
    proj_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return proj_path


class TestV213QualityGates(unittest.TestCase):
    """CutForge v2.13.0 quality gates: plate screening, bank integrity, measured geometry, model lock."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fixtures = ensure_calibration_plate_fixtures(PLATE_FIXTURES_DIR)

    # ------------------------------------------------------------------
    # 1. Plate screening — sub-lip tuft FAILS
    # ------------------------------------------------------------------
    def test_plate_screening_tuft_fails(self) -> None:
        """Sub-lip beard tuft fixture plate FAILS cutforge check screening, naming plate & flagged region."""
        with tempfile.TemporaryDirectory(prefix="cf_v213_tuft_") as td:
            root = Path(td)
            db_path = root / "bank.db"
            wav_path = write_speech_like_wav(root / "line.wav", duration=2.4)
            plate_path = self.fixtures["tuft"]

            _register_speaking_pair(
                db_path,
                pair_id="presenter-tuft-fixture",
                name="Tuft Calibration Presenter",
                plate_path=plate_path,
            )
            proj_path = _write_speaking_project(
                root / "proj",
                title="Tuft Screening Test",
                plate_path=plate_path,
                wav_path=wav_path,
                pair_id="presenter-tuft-fixture",
            )

            # Direct check_project API check
            res = check_project(proj_path, db_path=db_path)
            self.assertFalse(res.ok, "Sub-lip tuft plate must FAIL cutforge check")
            self.assertTrue(res.screening_results, "Expected plate screening result record")
            self.assertFalse(res.screening_results[0]["passed"])
            self.assertGreaterEqual(len(res.screening_results[0]["flagged_regions"]), 1)

            err_blob = "\n".join(i.format() for i in res.errors)
            self.assertIn("sub_lip_tuft.png", err_blob)
            self.assertIn("presenter-tuft-fixture", err_blob)
            self.assertIn("rel=(", err_blob)

            # Marked full-face evidence crop exists on disk
            ev_path = Path(res.screening_results[0]["evidence_path"])
            self.assertTrue(ev_path.is_file(), f"Missing screening evidence crop: {ev_path}")
            self.assertGreater(ev_path.stat().st_size, 0)

            # CLI exit code is non-zero (hard FAIL, never a warning)
            proc = run_cli_env(
                ["check", str(proj_path), "--db", str(db_path)],
                cwd=root,
            )
            self.assertNotEqual(proc.returncode, 0, f"CLI check must fail non-zero:\n{proc.stdout}\n{proc.stderr}")
            combined = proc.stdout + "\n" + proc.stderr
            self.assertIn("sub_lip_tuft.png", combined)
            self.assertIn("presenter-tuft-fixture", combined)

    # ------------------------------------------------------------------
    # 2. Plate screening — slotted jaw hinge FAILS
    # ------------------------------------------------------------------
    def test_plate_screening_hinge_fails(self) -> None:
        """Slotted jaw hinge fixture plate FAILS cutforge check screening, naming plate & flagged region."""
        with tempfile.TemporaryDirectory(prefix="cf_v213_hinge_") as td:
            root = Path(td)
            db_path = root / "bank.db"
            wav_path = write_speech_like_wav(root / "line.wav", duration=2.4)
            plate_path = self.fixtures["hinge"]

            _register_speaking_pair(
                db_path,
                pair_id="presenter-hinge-fixture",
                name="Slotted Hinge Cyborg",
                plate_path=plate_path,
            )
            proj_path = _write_speaking_project(
                root / "proj",
                title="Hinge Screening Test",
                plate_path=plate_path,
                wav_path=wav_path,
                pair_id="presenter-hinge-fixture",
            )

            res = check_project(proj_path, db_path=db_path)
            self.assertFalse(res.ok, "Slotted jaw hinge plate must FAIL cutforge check")
            self.assertTrue(res.screening_results)
            self.assertFalse(res.screening_results[0]["passed"])
            self.assertGreaterEqual(len(res.screening_results[0]["flagged_regions"]), 1)

            err_blob = "\n".join(i.format() for i in res.errors)
            self.assertIn("slotted_jaw_hinge.png", err_blob)
            self.assertIn("presenter-hinge-fixture", err_blob)
            self.assertIn("rel=(", err_blob)

            ev_path = Path(res.screening_results[0]["evidence_path"])
            self.assertTrue(ev_path.is_file())

            proc = run_cli_env(
                ["check", str(proj_path), "--db", str(db_path)],
                cwd=root,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("slotted_jaw_hinge.png", proc.stdout + "\n" + proc.stderr)

    # ------------------------------------------------------------------
    # 3. Plate screening — known-good banked plates PASS with marked crops
    # ------------------------------------------------------------------
    def test_plate_screening_banked_pass(self) -> None:
        """Known-good banked plates PASS screening and emit marked full-face crops in check evidence."""
        with tempfile.TemporaryDirectory(prefix="cf_v213_good_") as td:
            root = Path(td)
            db_path = root / "bank.db"
            wav_path = write_speech_like_wav(root / "line.wav", duration=2.4)

            for key, pair_id, name in (
                ("clean_flesh", "presenter-clean-flesh", "Clean Flesh Presenter"),
                ("clean_cyborg", "presenter-clean-cyborg", "Clean Cyborg Presenter"),
                ("open_mouth", "presenter-clean-open", "Clean Open Mouth Presenter"),
            ):
                plate_path = self.fixtures[key]
                _register_speaking_pair(db_path, pair_id=pair_id, name=name, plate_path=plate_path)
                proj_path = _write_speaking_project(
                    root / f"proj_{key}",
                    title=f"Clean Plate {key}",
                    plate_path=plate_path,
                    wav_path=wav_path,
                    pair_id=pair_id,
                )
                res = check_project(proj_path, db_path=db_path)
                self.assertTrue(
                    res.ok,
                    f"Known-good plate '{key}' should PASS check, got errors: {[i.format() for i in res.errors]}",
                )
                self.assertEqual(len(res.screening_results), 1)
                self.assertTrue(res.screening_results[0]["passed"])
                self.assertEqual(len(res.screening_results[0]["flagged_regions"]), 0)
                ev_str = res.screening_results[0]["evidence_path"]
                self.assertIsNotNone(ev_str)
                self.assertIn(ev_str, res.evidence_paths)
                ev_file = Path(ev_str)
                self.assertTrue(ev_file.is_file(), f"Evidence crop missing for {key}: {ev_file}")
                with Image.open(ev_file) as im:
                    self.assertGreater(im.width, 64)
                    self.assertGreater(im.height, 64)

    # ------------------------------------------------------------------
    # 4. Speaking verification evidence — peak jaw-drop crops + closed frame
    # ------------------------------------------------------------------
    def test_speaking_evidence_peak_crops(self) -> None:
        """Speaking verification evidence includes full-face crops at peak jaw-drop moments plus closed-mouth frame."""
        with tempfile.TemporaryDirectory(prefix="cf_v213_ev_") as td:
            root = Path(td)
            db_path = root / "bank.db"
            wav_path = write_speech_like_wav(root / "line.wav", duration=3.2)
            plate_path = self.fixtures["clean_flesh"]

            _register_speaking_pair(
                db_path,
                pair_id="presenter-evidence-test",
                name="Evidence Presenter",
                plate_path=plate_path,
            )
            proj_path = _write_speaking_project(
                root / "proj",
                title="Speaking Evidence Test",
                plate_path=plate_path,
                wav_path=wav_path,
                pair_id="presenter-evidence-test",
            )

            build_project(proj_path, skip_web=True, db_path=db_path)
            res = check_project(proj_path, db_path=db_path)
            self.assertTrue(res.ok, f"Check should pass after build: {[i.format() for i in res.errors]}")

            names = [Path(p).name for p in res.evidence_paths]
            plate_screens = [p for p in res.evidence_paths if "_plate_screen.png" in Path(p).name]
            peak_crops = [p for p in res.evidence_paths if "_speaking_peak" in Path(p).name]
            closed_crops = [p for p in res.evidence_paths if "_speaking_closed_" in Path(p).name]

            self.assertEqual(len(plate_screens), 1, f"Expected plate screen crop in {names}")
            self.assertGreaterEqual(len(peak_crops), 2, f"Expected >=2 peak jaw-drop crops in {names}")
            self.assertEqual(len(closed_crops), 1, f"Expected 1 closed-mouth crop in {names}")

            for ep in res.evidence_paths:
                p = Path(ep)
                self.assertTrue(p.is_file() and p.stat().st_size > 0, f"Invalid evidence crop {p}")
                with Image.open(p) as im:
                    self.assertGreater(im.width, 64)
                    self.assertGreater(im.height, 64)

    # ------------------------------------------------------------------
    # 5. Bank integrity — missing referenced file fails loudly
    # ------------------------------------------------------------------
    def test_bank_integrity_missing_file(self) -> None:
        """Missing or empty referenced asset makes `bank check` fail loudly and marks pair INCOMPLETE."""
        with tempfile.TemporaryDirectory(prefix="cf_v213_bank_miss_") as td:
            root = Path(td)
            db_path = root / "bank.db"
            missing_video = root / "assets" / "cyborg-mark" / "front.mp4"
            empty_plate = root / "assets" / "empty" / "front.png"
            empty_plate.parent.mkdir(parents=True, exist_ok=True)
            empty_plate.write_bytes(b"")

            reg_json = root / "reg.json"
            reg_json.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "pairs": [
                            {
                                "id": "presenter-cyborg-mark",
                                "name": "Cyborg Mark",
                                "gender": "male",
                                "lanes": ["short"],
                                "voice": {"primary": "en-US-AndrewNeural", "gender": "male"},
                                "avatar": {
                                    "kind": "presenter",
                                    "assets": {"front": str(missing_video)},
                                },
                            },
                            {
                                "id": "presenter-zero-byte",
                                "name": "Zero Byte Presenter",
                                "gender": "female",
                                "lanes": ["short"],
                                "voice": {"primary": "en-US-AvaNeural", "gender": "female"},
                                "avatar": {
                                    "kind": "presenter",
                                    "assets": {"front": str(empty_plate)},
                                },
                            },
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            rep = import_registry(reg_json, db_path=db_path, probe_tts=False)
            self.assertEqual(len(rep.skipped_errors), 0, f"Unexpected import errors: {rep.skipped_errors}")

            # API verification
            outcomes = check_bank(db_path=db_path)
            by_id = {oc.character_id: oc for oc in outcomes}
            cy = by_id["presenter-cyborg-mark"]
            self.assertEqual(cy.completeness, "INCOMPLETE")
            self.assertEqual(cy.readiness, "incomplete")
            self.assertTrue(any("front.mp4" in e for e in cy.errors), cy.errors)
            self.assertEqual(cy.asset_integrity[0].status, "MISSING")

            zb = by_id["presenter-zero-byte"]
            self.assertEqual(zb.completeness, "INCOMPLETE")
            self.assertEqual(zb.readiness, "incomplete")
            self.assertEqual(zb.asset_integrity[0].status, "EMPTY")

            # Integrity table formatting
            table = format_bank_integrity_table(outcomes)
            self.assertIn("Bank Integrity Table", table)
            self.assertIn("presenter-cyborg-mark", table)
            self.assertIn("MISSING", table)
            self.assertIn("INCOMPLETE", table)
            self.assertNotIn("COMPLETE (READY)", table)

            # CLI verification: must exit non-zero and name pair + missing path
            proc = run_cli_env(["bank", "check", "--db", str(db_path)], cwd=root)
            self.assertNotEqual(proc.returncode, 0, f"bank check must fail loudly:\n{proc.stdout}\n{proc.stderr}")
            self.assertIn("Bank Integrity Table", proc.stdout)
            self.assertIn("presenter-cyborg-mark", proc.stdout)
            self.assertIn("INCOMPLETE", proc.stdout)
            self.assertIn("front.mp4", proc.stderr)
            # Read-only guarantee: missing file was NOT fabricated/repaired
            self.assertFalse(missing_video.exists())

    # ------------------------------------------------------------------
    # 6. Bank integrity — all referenced files present passes
    # ------------------------------------------------------------------
    def test_bank_integrity_all_present(self) -> None:
        """With all referenced files present and non-empty, `bank check` passes with a complete per-pair table."""
        with tempfile.TemporaryDirectory(prefix="cf_v213_bank_ok_") as td:
            root = Path(td)
            db_path = root / "bank.db"
            _register_speaking_pair(
                db_path,
                pair_id="presenter-alpha",
                name="Alpha Anchor",
                plate_path=self.fixtures["clean_flesh"],
                voice_id="en-US-AndrewNeural",
                gender="male",
            )
            _register_speaking_pair(
                db_path,
                pair_id="presenter-beta",
                name="Beta Anchor",
                plate_path=self.fixtures["clean_cyborg"],
                voice_id="en-US-AvaNeural",
                gender="female",
            )

            # Local deterministic offline TTS stub (no external network in tests)
            stub_wav = write_speech_like_wav(root / "stub_voice.wav", duration=0.6)
            stub_tts_cmd = f'"{sys.executable}" -c "import shutil, sys; shutil.copyfile(sys.argv[1], sys.argv[2])" "{stub_wav}" "{{out}}"'

            outcomes = check_bank(db_path=db_path, tts_cmd=stub_tts_cmd)
            self.assertEqual(len(outcomes), 2)
            for oc in outcomes:
                self.assertEqual(oc.completeness, "COMPLETE", f"{oc.character_id}: errors={oc.errors}, missing={oc.missing_pieces}")
                self.assertEqual(oc.readiness, "ready")
                self.assertEqual(len(oc.errors), 0)
                self.assertTrue(all(a.status == "PRESENT" for a in oc.asset_integrity))

            proc = run_cli_env(
                ["bank", "check", "--db", str(db_path), "--tts-cmd", stub_tts_cmd],
                cwd=root,
            )
            self.assertEqual(proc.returncode, 0, f"bank check failed unexpectedly:\n{proc.stdout}\n{proc.stderr}")
            self.assertIn("Bank Integrity Table", proc.stdout)
            self.assertIn("presenter-alpha", proc.stdout)
            self.assertIn("presenter-beta", proc.stdout)
            self.assertIn("PRESENT", proc.stdout)
            self.assertIn("COMPLETE (READY)", proc.stdout)

    # ------------------------------------------------------------------
    # 7. Measured-geometry speaking shots recorded in build report
    # ------------------------------------------------------------------
    def test_speaking_geometry_measured(self) -> None:
        """Speaking build records geometry measured on the plate (not bare seed bbox) and uses measured values."""
        with tempfile.TemporaryDirectory(prefix="cf_v213_geom_") as td:
            root = Path(td)
            db_path = root / "bank.db"
            wav_path = write_speech_like_wav(root / "line.wav", duration=2.4)
            plate_path = self.fixtures["clean_flesh"]

            # Deliberately supply a slightly loose/offset seed box (wider & shifted down slightly)
            loose_seed = (0.35, 0.60, 0.30, 0.15)
            _register_speaking_pair(
                db_path,
                pair_id="presenter-measured",
                name="Measured Presenter",
                plate_path=plate_path,
                mouth_box=loose_seed,
            )
            proj_path = _write_speaking_project(
                root / "proj",
                title="Measured Geometry Test",
                plate_path=plate_path,
                wav_path=wav_path,
                pair_id="presenter-measured",
            )

            report = build_project(proj_path, skip_web=True, db_path=db_path)
            self.assertEqual(len(report.segments), 1)
            sg = report.segments[0].speaking_geometry
            self.assertIsNotNone(sg, "Segment build record must carry speaking_geometry")
            assert sg is not None
            self.assertEqual(sg["measurement_method"], "plate_contrast_edge_v1")
            self.assertEqual(tuple(sg["seed_mouth_box"]), loose_seed)
            # Measured box must have refined off the loose seed bbox onto actual lip contrast
            self.assertNotEqual(tuple(sg["measured_mouth_box"]), loose_seed)
            self.assertLess(sg["lip_line_y"], sg["jaw_hardware_zone_top_y"])
            self.assertEqual(sg["hardware_zone_max_displacement_px"], 0.0)

            # Verify JSON & human reports both persist the measured geometry
            proj_paths = get_project_paths(proj_path, "Measured Geometry Test")
            jdata = json.loads(proj_paths.report_json_path.read_text(encoding="utf-8"))
            self.assertEqual(jdata["segments"][0]["speaking_geometry"]["measurement_method"], "plate_contrast_edge_v1")
            self.assertIn("Speaking Geometry — Plate-Measured", proj_paths.report_txt_path.read_text(encoding="utf-8"))

            chk = check_project(proj_path, db_path=db_path)
            self.assertTrue(chk.ok, f"Check failed: {[i.format() for i in chk.errors]}")

    # ------------------------------------------------------------------
    # 8. Open-mouth plate builds warp-only; painted cavity is refused
    # ------------------------------------------------------------------
    def test_no_painted_cavity_on_open_mouth(self) -> None:
        """Open-mouth plate builds warp-only; enabling painted cavity on it is refused with named error."""
        with tempfile.TemporaryDirectory(prefix="cf_v213_open_") as td:
            root = Path(td)
            db_path = root / "bank.db"
            wav_path = write_speech_like_wav(root / "line.wav", duration=2.4)
            plate_path = self.fixtures["open_mouth"]

            with Image.open(plate_path) as im:
                geom = measure_plate_geometry(im.convert("RGB"), CALIBRATION_MOUTH_BOX)
            self.assertTrue(geom.mouth_is_open, f"Expected open_mouth fixture to measure open (score={geom.open_interior_score})")
            self.assertEqual(geom.animation_mode, "warp_only")

            # Direct render API refuses painted_cavity=True with PaintedCavityError
            with self.assertRaises(PaintedCavityError) as ctx:
                render_speaking_plate_video(
                    plate_path,
                    wav_path,
                    CALIBRATION_MOUTH_BOX,
                    root / "refused.mp4",
                    width=640,
                    height=360,
                    fps=24,
                    duration=2.4,
                    painted_cavity=True,
                )
            self.assertIn("open", str(ctx.exception).lower())

            _register_speaking_pair(
                db_path,
                pair_id="presenter-open-mouth",
                name="Open Mouth Presenter",
                plate_path=plate_path,
            )

            # Default build succeeds warp-only and passes check
            ok_proj = _write_speaking_project(
                root / "proj_ok",
                title="Open Mouth Warp Only",
                plate_path=plate_path,
                wav_path=wav_path,
                pair_id="presenter-open-mouth",
            )
            rep = build_project(ok_proj, skip_web=True, db_path=db_path)
            sg = rep.segments[0].speaking_geometry
            self.assertIsNotNone(sg)
            assert sg is not None
            self.assertTrue(sg["mouth_is_open"])
            self.assertEqual(sg["animation_mode"], "warp_only")

            chk_ok = check_project(ok_proj, db_path=db_path)
            self.assertTrue(chk_ok.ok, f"Open-mouth warp-only check failed: {[i.format() for i in chk_ok.errors]}")

            # Project explicitly requesting painted cavity on open-mouth plate is REFUSED
            bad_proj = _write_speaking_project(
                root / "proj_bad",
                title="Open Mouth Cavity Refused",
                plate_path=plate_path,
                wav_path=wav_path,
                pair_id="presenter-open-mouth",
                speaking_painted_cavity=True,
            )
            chk_bad = check_project(bad_proj, db_path=db_path)
            self.assertFalse(chk_bad.ok)
            self.assertTrue(any("painted oral cavity refused" in i.message.lower() for i in chk_bad.errors))

            with self.assertRaises(BuildError) as bctx:
                build_project(bad_proj, skip_web=True, db_path=db_path)
            self.assertIn("painted oral cavity refused", str(bctx.exception).lower())

    # ------------------------------------------------------------------
    # 9. Warp falloff reaches exact zero above measured jaw-hardware zone
    # ------------------------------------------------------------------
    def test_warp_falloff_above_jaw(self) -> None:
        """At full jaw drop, sampled warp displacement and pixel delta in jaw-hardware zone are strictly 0."""
        plate_path = self.fixtures["clean_cyborg"]
        with Image.open(plate_path) as im:
            base_rgb = im.convert("RGB")
        W, H = base_rgb.size
        geom = measure_plate_geometry(base_rgb, CALIBRATION_MOUTH_BOX)

        # Numerical falloff check across the entire hardware zone at openness=1.0
        hw_disp = sample_warp_displacement_in_hardware_zone(geom, openness=1.0)
        self.assertEqual(hw_disp, 0.0)

        lip_y_px = geom.lip_line_y * H
        hw_top_px = int(math.ceil(geom.jaw_hardware_zone_top_y * H))
        mouth_h_px = max(4.0, geom.measured_mouth_box[3] * H)
        for y in range(hw_top_px, H):
            self.assertEqual(
                jaw_warp_displacement_px(
                    float(y),
                    1.0,
                    lip_y_px=lip_y_px,
                    hw_top_y_px=float(hw_top_px),
                    mouth_h_px=mouth_h_px,
                ),
                0.0,
            )

        # Render full-openness frame and prove pixel-exact zero delta in the hardware zone
        # while verifying genuine motion occurred above it (in the mouth/lip region)
        warped = _render_measured_jaw_warp_frame(
            base_rgb,
            geom,
            1.0,
            allow_painted_cavity=False,
        )
        base_px = base_rgb.load()
        warp_px = warped.load()
        assert base_px is not None and warp_px is not None

        hw_changed = 0
        for y in range(hw_top_px, H):
            for x in range(W):
                if base_px[x, y] != warp_px[x, y]:
                    hw_changed += 1
        self.assertEqual(hw_changed, 0, f"Found {hw_changed} altered pixel(s) in jaw-hardware zone!")

        mouth_changed = 0
        for y in range(int(round(lip_y_px)), hw_top_px):
            for x in range(W):
                if base_px[x, y] != warp_px[x, y]:
                    mouth_changed += 1
        self.assertGreater(mouth_changed, 40, "Expected real jaw/lip warp motion above hardware zone")

    # ------------------------------------------------------------------
    # 10. Designated-model lock refuses substitute; designated proceeds; bank designate updates
    # ------------------------------------------------------------------
    def test_model_lock_refuses_substitute(self) -> None:
        """Cyborg Mark locked to presenter-cyborg-mark in seed; substitute refused; bank designate updates lock."""
        with tempfile.TemporaryDirectory(prefix="cf_v213_lock_") as td:
            root = Path(td)
            db_path = root / "bank.db"
            wav_path = write_speech_like_wav(root / "line.wav", duration=2.0)
            plate_canonical = self.fixtures["clean_cyborg"]
            plate_sleek = self.fixtures["clean_flesh"]

            # Import canonical seed (ships Cyborg Mark -> presenter-cyborg-mark designation)
            import_registry(CANONICAL_SEED_PATH, db_path=db_path)

            # Verify canonical seed designation is present with date and reason
            des = get_designation("Cyborg Mark", db_path=db_path)
            self.assertIsNotNone(des, "Canonical seed must designate presenter-cyborg-mark for Cyborg Mark")
            assert des is not None
            self.assertEqual(des.pair_id, "presenter-cyborg-mark")
            self.assertEqual(des.designated_on, "2026-12-09")
            self.assertTrue(len(des.reason) > 10)

            # CLI `bank designations` lists it
            proc_list = run_cli_env(["bank", "designations", "--db", str(db_path)], cwd=root)
            self.assertEqual(proc_list.returncode, 0, proc_list.stderr)
            self.assertIn("Cyborg Mark", proc_list.stdout)
            self.assertIn("presenter-cyborg-mark", proc_list.stdout)
            self.assertIn("2026-12-09", proc_list.stdout)

            # Configure mouth_box on canonical Cyborg Mark and add a sleek variant + an undesignated pair
            set_character_mouth_box("presenter-cyborg-mark", CALIBRATION_MOUTH_BOX, db_path=db_path)
            _register_speaking_pair(
                db_path,
                pair_id="presenter-cyborg-mark-sleek",
                name="Cyborg Mark Sleek Variant",
                plate_path=plate_sleek,
                voice_id="en-US-ChristopherNeural",
            )
            _register_speaking_pair(
                db_path,
                pair_id="presenter-undesignated",
                name="Undesignated Reporter",
                plate_path=plate_sleek,
                voice_id="en-US-EricNeural",
            )

            # A. Build selecting the sleek substitute for Cyborg Mark (explicit character) MUST REFUSE
            sub_proj = _write_speaking_project(
                root / "proj_sub",
                title="Cyborg Substitute Refused",
                plate_path=plate_sleek,
                wav_path=wav_path,
                pair_id="presenter-cyborg-mark-sleek",
                character="Cyborg Mark",
            )
            chk_sub = check_project(sub_proj, db_path=db_path)
            self.assertFalse(chk_sub.ok)
            err_text = "\n".join(i.format() for i in chk_sub.errors)
            self.assertIn("Cyborg Mark", err_text)
            self.assertIn("presenter-cyborg-mark", err_text)
            self.assertIn("presenter-cyborg-mark-sleek", err_text)

            proc_sub = run_cli_env(["build", str(sub_proj), "--skip-web", "--db", str(db_path)], cwd=root)
            self.assertNotEqual(proc_sub.returncode, 0, "Build selecting non-designated substitute must refuse")
            sub_out = proc_sub.stdout + "\n" + proc_sub.stderr
            self.assertIn("Cyborg Mark", sub_out)
            self.assertIn("presenter-cyborg-mark", sub_out)
            self.assertIn("presenter-cyborg-mark-sleek", sub_out)

            # B. Even WITHOUT explicit `character` field, selecting a variant named "Cyborg Mark ..." REFUSES
            sub_implicit_proj = _write_speaking_project(
                root / "proj_sub_implicit",
                title="Cyborg Implicit Refused",
                plate_path=plate_sleek,
                wav_path=wav_path,
                pair_id="presenter-cyborg-mark-sleek",
                character=None,
            )
            chk_imp = check_project(sub_implicit_proj, db_path=db_path)
            self.assertFalse(chk_imp.ok)
            self.assertIn("presenter-cyborg-mark", "\n".join(i.format() for i in chk_imp.errors))

            # C. Build selecting the DESIGNATED pair `presenter-cyborg-mark` PROCEEDS cleanly
            canon_proj = _write_speaking_project(
                root / "proj_canon",
                title="Cyborg Designated OK",
                plate_path=plate_canonical,
                wav_path=wav_path,
                pair_id="presenter-cyborg-mark",
                character="Cyborg Mark",
            )
            proc_canon = run_cli_env(["build", str(canon_proj), "--skip-web", "--db", str(db_path)], cwd=root)
            self.assertEqual(proc_canon.returncode, 0, f"Designated pair must build:\n{proc_canon.stdout}\n{proc_canon.stderr}")

            # D. Undesignated character builds completely unaffected
            undes_proj = _write_speaking_project(
                root / "proj_undes",
                title="Undesignated OK",
                plate_path=plate_sleek,
                wav_path=wav_path,
                pair_id="presenter-undesignated",
            )
            proc_undes = run_cli_env(["build", str(undes_proj), "--skip-web", "--db", str(db_path)], cwd=root)
            self.assertEqual(proc_undes.returncode, 0, proc_undes.stderr)

            # E. Explicit `bank designate` updates the registry with date & reason and then governs
            proc_des = run_cli_env(
                [
                    "bank",
                    "designate",
                    "Cyborg Mark",
                    "presenter-cyborg-mark-sleek",
                    "--reason",
                    "Owner-approved Season 2 redesign",
                    "--date",
                    "2026-12-10",
                    "--db",
                    str(db_path),
                ],
                cwd=root,
            )
            self.assertEqual(proc_des.returncode, 0, proc_des.stderr)
            updated_des = get_designation("Cyborg Mark", db_path=db_path)
            self.assertIsNotNone(updated_des)
            assert updated_des is not None
            self.assertEqual(updated_des.pair_id, "presenter-cyborg-mark-sleek")
            self.assertEqual(updated_des.designated_on, "2026-12-10")
            self.assertEqual(updated_des.reason, "Owner-approved Season 2 redesign")

            # Now sleek proceeds and old canonical is refused
            self.assertTrue(check_project(sub_proj, db_path=db_path).ok)
            chk_old = check_project(canon_proj, db_path=db_path)
            self.assertFalse(chk_old.ok)
            self.assertIn("presenter-cyborg-mark-sleek", "\n".join(i.format() for i in chk_old.errors))


if __name__ == "__main__":
    unittest.main()

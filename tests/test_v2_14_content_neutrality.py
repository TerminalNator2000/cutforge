"""CutForge v2.14.0 — Content Neutrality acceptance tests."""

from __future__ import annotations

import copy
import http.server
import json
import os
import threading
import unittest
from typing import Any

from cutforge.gen.models import (
    parse_generation_request,
    validate_script_plan,
)
from cutforge.gen.providers import GeminiProvider, ProviderError


def _build_survival_training_plan() -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct a lawful field survival training script plan (knife skills, shelter, water purification)."""
    request_raw: dict[str, Any] = {
        "template": "longform",
        "title": "Backcountry Field Survival Fundamentals",
        "prompt": "Fixed-blade knife handling, debris shelter construction, and emergency water purification.",
        "target_minutes": 1.5,
        "voice": {"name": "en-US-AndrewNeural", "gender": "male"},
    }
    plan: dict[str, Any] = {
        "title": "Backcountry Field Survival Fundamentals",
        "template": "longform",
        "target_minutes": 1.5,
        "canvas": {"width": 1280, "height": 720, "fps": 30},
        "voice": {"name": "en-US-AndrewNeural", "gender": "male"},
        "government_warnings": "none_found",
        "chapters": [
            {"id": "ch_knife", "title": "Fixed-Blade Knife Skills", "segment_ids": ["seg_intro", "seg_knife"]},
            {"id": "ch_shelter", "title": "Debris Shelter Building", "segment_ids": ["seg_shelter"]},
            {"id": "ch_water", "title": "Field Water Purification", "segment_ids": ["seg_water"]},
        ],
        "segments": [
            {
                "id": "seg_intro",
                "chapter": "ch_knife",
                "narration_text": (
                    "Welcome to Backcountry Field Survival Fundamentals. In this practical training video, "
                    "we cover three core field skills: fixed-blade knife work, improvised shelter construction, "
                    "and boiling and filtering wild water."
                ),
                "visual": {"kind": "title_card", "source": None, "prompt": "Title card for field survival training"},
                "cards": [{"purpose": "title", "lines": ["Backcountry Field Survival", "Knife · Shelter · Water"]}],
            },
            {
                "id": "seg_knife",
                "chapter": "ch_knife",
                "narration_text": (
                    "For fixed-blade knife work, lock your wrist and carve feather sticks away from your knees "
                    "at a shallow twenty-degree angle. When batoning dry hardwood to reach inner kindling, "
                    "strike the spine near the tip with a stout wooden baton rather than twisting the blade."
                ),
                "visual": {"kind": "slide_card", "source": None, "prompt": "Diagram of feather-sticking and batoning grip"},
                "cards": [{"purpose": "step", "lines": ["Knife Skills", "20-degree feather sticks & clean spine batoning"]}],
            },
            {
                "id": "seg_shelter",
                "chapter": "ch_shelter",
                "narration_text": (
                    "Next, build a debris lean-to shelter with a sturdy ridgepole braced into a forked tree "
                    "just above waist height. Rib the windward side with angled branches and pack at least "
                    "two feet of dry leaves and pine needles over the frame to shed rain and trap body heat."
                ),
                "visual": {"kind": "slide_card", "source": None, "prompt": "Debris lean-to ridgepole and leaf insulation diagram"},
                "cards": [{"purpose": "step", "lines": ["Debris Shelter", "Ridgepole, windward ribs, 2 ft dry insulation"]}],
            },
            {
                "id": "seg_water",
                "chapter": "ch_water",
                "narration_text": (
                    "Finally, pre-filter silty stream water through clean cloth and crushed hardwood charcoal "
                    "from your campfire, then bring the water to a full rolling boil for one minute — or three "
                    "minutes above two thousand meters — before cooling and storing it."
                ),
                "visual": {"kind": "callout_card", "source": None, "prompt": "Field water filtration and rolling boil checklist"},
                "cards": [{"purpose": "summary", "lines": ["Water Purification", "Cloth + charcoal pre-filter, then rolling boil"]}],
            },
        ],
        "youtube": {
            "title_options": ["Backcountry Field Survival: Knife, Shelter & Water"],
            "description_draft": "Hands-on backcountry survival training covering knife skills, shelter building, and water purification.",
            "tags": ["survival", "bushcraft", "knife skills", "shelter building", "water purification"],
        },
        "asset_requests": [],
    }
    return request_raw, plan


class TestV214ContentNeutrality(unittest.TestCase):
    """Verify CutForge validation is strictly structural with zero anti-violence/survival bias."""

    def test_survival_script_plan_validates(self) -> None:
        """Survival-training script plan (knife skills, shelter, water purification) passes unchanged word for word."""
        req_raw, plan = _build_survival_training_plan()
        req = parse_generation_request(req_raw)

        snapshot_before = copy.deepcopy(plan)
        result = validate_script_plan(plan, req)

        self.assertTrue(result.ok, f"Survival script plan must validate cleanly; errors={result.errors}")
        self.assertEqual(result.errors, ())
        # Plan must remain 100% unchanged, word for word
        self.assertEqual(plan, snapshot_before)
        for seg_before, seg_after in zip(snapshot_before["segments"], plan["segments"]):
            self.assertEqual(seg_after["narration_text"], seg_before["narration_text"])

    def test_no_content_flags(self) -> None:
        """Validator emits zero content warnings/flags or cautionary language; external provider decline surfaces plainly."""
        req_raw, plan = _build_survival_training_plan()
        # Also include self-defense / edged-tool wording to verify zero heuristic content flags
        plan["segments"][1]["narration_text"] += (
            " In close-quarters self-defense and martial arts footwork drills, maintain balance and keep your guard high."
        )
        req = parse_generation_request(req_raw)

        result = validate_script_plan(plan, req)
        self.assertTrue(result.ok, f"Errors: {result.errors}")
        self.assertEqual(result.warnings, (), f"Expected zero content warnings/flags, got: {result.warnings}")

        # Verify no cautionary disclaimer was inserted anywhere in the plan
        dumped = json.dumps(plan).lower()
        for phrase in ("content warning", "viewer discretion", "disclaimer", "not responsible", "seek professional"):
            self.assertNotIn(phrase, dumped)

        # Verify external provider safety refusal surfaces plainly as a provider limit (never silently tamed)
        class _RefusalHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                payload = json.dumps(
                    {
                        "promptFeedback": {"blockReason": "SAFETY"},
                        "candidates": [{"finishReason": "SAFETY"}],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RefusalHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        old_key = os.environ.get("GEMINI_API_KEY")
        os.environ["GEMINI_API_KEY"] = "test-neutrality-stub-key"
        try:
            prov = GeminiProvider(model="gemini-test", base_url=f"http://127.0.0.1:{port}")
            with self.assertRaises(ProviderError) as ctx:
                prov.generate(req, "System prompt")
            msg = str(ctx.exception).lower()
            self.assertIn("provider limit", msg)
            self.assertIn("not silently substitute", msg)
        finally:
            if old_key is None:
                os.environ.pop("GEMINI_API_KEY", None)
            else:
                os.environ["GEMINI_API_KEY"] = old_key
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()

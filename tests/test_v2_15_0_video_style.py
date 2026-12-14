"""CutForge v2.15.0 — Video Style selector (Realistic | Animation).

The per-project `style` field:
  - defaults to "realistic" on new projects and on legacy project files
    that predate the field (zero behavior change for existing projects),
  - persists through save/load and can be re-stamped in the workspace,
  - is chosen through a clearly labeled "Video style" switch in Simple
    Studio (new-video flow AND the video workspace),
  - directs generative plate prompts: "realistic" keeps today's prompt
    word-for-word, "animation" appends the cel-shaded animation directive,
  - and separates the segment render cache: renders/plates from one style
    can never be reused for the other.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from cutforge.cache import compute_segment_cache_key
from cutforge.gen.models import RequestValidationError, parse_generation_request
from cutforge.gen.visual_gen import ANIMATION_PLATE_DIRECTIVE, styled_plate_prompt
from cutforge.live_edit import list_video_scenes, update_video_style
from cutforge.schema import load_project
from cutforge.simple_studio_ui import SIMPLE_STUDIO_HTML
from tests.fixtures import generate_color_clip


def _write_project(root: Path, *, style: str | None = "__absent__") -> Path:
    clip = root / "clips" / "take_01.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    generate_color_clip(clip, duration_seconds=2.0, width=320, height=180, fps=24, color="0x204060")
    proj: dict = {
        "title": "Style Demo",
        "width": 320,
        "height": 180,
        "fps": 24,
        "loop_guard": {"enabled": False},
        "segments": [
            {
                "id": "seg_01",
                "theme": "blue",
                "visual": {"source": "clips/take_01.mp4", "mode": "stretch"},
                "narration_audio": "clips/take_01.mp4",
                "caption_text": "A short demo scene.",
            }
        ],
    }
    if style != "__absent__":
        proj["style"] = style
    proj_path = root / "project.json"
    proj_path.write_text(json.dumps(proj, indent=2) + "\n", encoding="utf-8")
    return proj_path


def _base_request(**overrides) -> dict:
    req = {
        "template": "training",
        "title": "Style Request",
        "prompt": "Teach the thing.",
        "provider": "mock",
        "voice": {"name": "default"},
        "presenter": {"kind": "none"},
        "sources": [{"kind": "doc", "path": "notes.md"}],
    }
    req.update(overrides)
    return req


class VideoStyleProjectTests(unittest.TestCase):
    def test_new_project_defaults_to_realistic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_project(Path(tmp), style=None)
            # style=None writes no usable value beyond JSON null -> default
            spec, issues = load_project(path)
            self.assertIsNotNone(spec)
            self.assertEqual(spec.style, "realistic")

    def test_legacy_project_without_style_loads_realistic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_project(Path(tmp))  # no "style" key at all
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("style", raw)
            spec, issues = load_project(path)
            self.assertIsNotNone(spec)
            self.assertFalse([i for i in issues if i.level == "error"])
            self.assertEqual(spec.style, "realistic")

    def test_style_persists_on_save_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_project(Path(tmp), style="animation")
            spec, _ = load_project(path)
            self.assertIsNotNone(spec)
            self.assertEqual(spec.style, "animation")

            # Re-stamp through the workspace path and reload from disk.
            res = update_video_style(path, "realistic")
            self.assertEqual(res["style"], "realistic")
            raw = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(raw["style"], "realistic")
            spec2, _ = load_project(path)
            self.assertIsNotNone(spec2)
            self.assertEqual(spec2.style, "realistic")

            res = update_video_style(path, "animation")
            self.assertEqual(res["style"], "animation")
            scenes = list_video_scenes(path)
            self.assertEqual(scenes["style"], "animation")

    def test_invalid_style_is_an_error_and_defaults_realistic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_project(Path(tmp), style="watercolor")
            spec, issues = load_project(path)
            self.assertIsNotNone(spec)
            self.assertEqual(spec.style, "realistic")
            self.assertTrue(
                any(i.level == "error" and "style" in i.location for i in issues),
                f"expected a style validation error, got: {issues}",
            )


class VideoStyleRequestTests(unittest.TestCase):
    def test_generation_request_style_default_and_parse(self) -> None:
        req = parse_generation_request(_base_request())
        self.assertEqual(req.style, "realistic")
        self.assertNotIn("style", req.to_sanitized_dict())

        req_anim = parse_generation_request(_base_request(style="animation"))
        self.assertEqual(req_anim.style, "animation")
        self.assertEqual(req_anim.to_sanitized_dict()["style"], "animation")

        with self.assertRaises(RequestValidationError):
            parse_generation_request(_base_request(style="watercolor"))


class VideoStyleUITests(unittest.TestCase):
    def test_creation_ui_has_labeled_style_switch(self) -> None:
        html = SIMPLE_STUDIO_HTML
        self.assertIn("Video style", html)
        self.assertIn('id="styleChoices"', html)
        self.assertIn('data-style="realistic"', html)
        self.assertIn('data-style="animation"', html)
        self.assertIn(">Realistic</button>", html)
        self.assertIn(">Animation</button>", html)
        # Realistic is the pre-selected option in the creation flow markup.
        self.assertIn('class="choice-chip selected" data-style="realistic"', html)
        # The chosen style is sent with the generate request.
        self.assertIn("style: state.selectedStyle", html)

    def test_workspace_ui_has_style_switch(self) -> None:
        html = SIMPLE_STUDIO_HTML
        self.assertIn('id="workspaceStyleChoices"', html)
        self.assertIn('id="workspaceStyleLabel">Video style</label>', html)
        # Changing it in the workspace re-stamps the project via the API.
        self.assertIn('"/api/videos/style"', html)
        self.assertIn("state.activeStyle = data.style", html)


class VideoStylePromptTests(unittest.TestCase):
    def test_realistic_prompt_unchanged_word_for_word(self) -> None:
        prompt = "A lighthouse at dawn, waves crashing, dramatic sky."
        self.assertEqual(styled_plate_prompt(prompt, "realistic"), prompt)
        self.assertEqual(styled_plate_prompt(prompt, None), prompt)
        self.assertEqual(styled_plate_prompt(prompt, "Realistic"), prompt)

    def test_animation_prompt_carries_directive(self) -> None:
        prompt = "A lighthouse at dawn, waves crashing, dramatic sky."
        styled = styled_plate_prompt(prompt, "animation")
        self.assertTrue(styled.startswith(prompt))
        self.assertIn(ANIMATION_PLATE_DIRECTIVE, styled)
        self.assertIn("cel-shaded", styled)
        self.assertNotEqual(styled, prompt)


class VideoStyleCacheTests(unittest.TestCase):
    def _key(self, style: str | None) -> str:
        return compute_segment_cache_key(
            visual_hash="a" * 64,
            narration_hash="b" * 64,
            cards=[],
            theme="blue",
            visual_mode="still",
            width=1280,
            height=720,
            fps=30,
            duration=5.0,
            style=style,
            tool_version="2.15.0",
        )

    def test_cache_keys_separate_styles(self) -> None:
        realistic_key = self._key("realistic")
        animation_key = self._key("animation")
        self.assertNotEqual(realistic_key, animation_key)
        # Stability: same style + same inputs -> same key (cache still works).
        self.assertEqual(realistic_key, self._key("realistic"))
        self.assertEqual(animation_key, self._key("animation"))
        # The styled plate prompt also differs, so the plate generators'
        # own prompt-keyed caches separate the styles as well.
        self.assertNotEqual(
            styled_plate_prompt("Harbor at dawn.", "realistic"),
            styled_plate_prompt("Harbor at dawn.", "animation"),
        )


if __name__ == "__main__":
    unittest.main()

"""CutForge v2.16.1 — envelope shaping (Cyborg mouth-sync shape fix).

Measured 2026-12-15: the speaking driver's timing is exact (lag 0 on 44/44
segments) but its envelope SHAPE was wrong — the mouth never fully closed in
pauses, the `norm ** 0.72` amplitude map pegged the top end, and over-smoothing
blurred syllabic transients (derivative r ~0.52 on real renders). These tests
pin the fixed shaping in `cutforge.speaking.shape_openness_envelope` and in
`extract_audio_envelope` end-to-end, using the golden sync fixture.
"""

from __future__ import annotations

import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from cutforge.golden import (
    SYNC_DERIVATIVE_CORR_MIN,
    SYNC_FPS,
    SYNC_GAP_FALSE_OPEN_MAX,
    SYNC_MEAN_SILENCE_MAX,
    _legacy_shape_from_norm,
    _sync_metrics,
    write_sync_fixture_wav,
)
from cutforge.speaking import extract_audio_envelope, shape_openness_envelope


def _settled(series_fn, level: float, frames: int = 60) -> float:
    return series_fn([level] * frames)[-1]


class TestSilenceGate(unittest.TestCase):
    def test_subfloor_series_is_exactly_zero(self) -> None:
        # Low-level residue (TTS noise floor class) must render a closed mouth.
        out = shape_openness_envelope([0.05] * 48)
        self.assertTrue(all(v == 0.0 for v in out), out)

    def test_release_settles_to_exact_zero_fast(self) -> None:
        out = shape_openness_envelope([0.9] * 12 + [0.0] * 24)
        tail = out[12:]
        first_zero = next(i for i, v in enumerate(tail) if v == 0.0)
        self.assertLessEqual(first_zero, 2, out)  # <=2 frames after offset
        self.assertTrue(all(v == 0.0 for v in tail[first_zero:]))


class TestAmplitudeMap(unittest.TestCase):
    def test_settled_map_is_proportional_not_pegged(self) -> None:
        s25 = _settled(shape_openness_envelope, 0.25)
        s50 = _settled(shape_openness_envelope, 0.5)
        s75 = _settled(shape_openness_envelope, 0.75)
        s100 = _settled(shape_openness_envelope, 1.0)
        self.assertTrue(0.19 <= s25 <= 0.31, s25)
        self.assertTrue(0.44 <= s50 <= 0.56, s50)
        self.assertTrue(0.69 <= s75 <= 0.81, s75)
        self.assertGreaterEqual(s100, 0.97)
        self.assertTrue(s25 < s50 < s75 < s100)

    def test_legacy_map_pegged_by_comparison(self) -> None:
        # The pre-v2.16.1 chain lifted a mid driver value toward the top —
        # the discrimination control proving the proportionality bounds bite.
        legacy50 = _settled(_legacy_shape_from_norm, 0.5)
        self.assertGreater(legacy50, 0.56, legacy50)


class TestTransientResponse(unittest.TestCase):
    def test_syllable_train_edges_are_fast(self) -> None:
        # 24 fps syllable train: 4 frames on @0.9, 3 frames off, repeated.
        raw: list[float] = []
        for _ in range(6):
            raw += [0.9] * 4 + [0.0] * 3
        out = shape_openness_envelope(raw)
        legacy = _legacy_shape_from_norm(raw)

        def fall_frames(series: list[float], start: int) -> int:
            for j in range(start, len(series)):
                if series[j] < 0.1:
                    return j - start
            return len(series)

        def rise_frames(series: list[float], start: int) -> int:
            for j in range(start, len(series)):
                if series[j] >= 0.7:
                    return j - start
            return len(series)

        # Second syllable (index 7) is fully warmed up in both chains.
        new_fall = fall_frames(out, 11)   # offset at frame 11 (after 4 on-frames)
        old_fall = fall_frames(legacy, 11)
        new_rise = rise_frames(out, 7)
        old_rise = rise_frames(legacy, 7)
        self.assertLessEqual(new_fall, 2, (new_fall, out[7:14]))
        self.assertLessEqual(new_rise, 1, (new_rise, out[7:11]))
        self.assertLess(new_fall, old_fall, (new_fall, old_fall))
        self.assertLessEqual(new_rise, old_rise, (new_rise, old_rise))


class TestEnvelopeEndToEnd(unittest.TestCase):
    def _fixture_env(self, td: str):
        wav = write_sync_fixture_wav(Path(td) / "sync.wav")
        return extract_audio_envelope(wav, fps=SYNC_FPS)

    def test_mouth_closes_in_noisy_gaps_and_tail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._fixture_env(td)
        m = _sync_metrics(list(env.openness_per_frame), list(env.rms_per_frame))
        self.assertLessEqual(m["gap_false_open_frac"], SYNC_GAP_FALSE_OPEN_MAX, m)
        self.assertLessEqual(m["mean_silence_openness"], SYNC_MEAN_SILENCE_MAX, m)
        self.assertEqual(m["tail_max_openness"], 0.0, m)

    def test_derivative_correlation_above_floor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._fixture_env(td)
        m = _sync_metrics(list(env.openness_per_frame), list(env.rms_per_frame))
        self.assertGreaterEqual(m["derivative_corr"], SYNC_DERIVATIVE_CORR_MIN, m)

    def test_silent_track_stays_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "silence.wav"
            sr = 16000
            frames = b"".join(struct.pack("<h", 0) for _ in range(sr * 2))
            with wave.open(str(wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(frames)
            env = extract_audio_envelope(wav, fps=SYNC_FPS)
        self.assertTrue(all(v == 0.0 for v in env.openness_per_frame))
        self.assertEqual(list(env.speech_active_frames), [])


if __name__ == "__main__":
    unittest.main()

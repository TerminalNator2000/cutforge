"""Zero-dependency local Windows SAPI TTS helper for offline CutForge narration synthesis."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path


class LocalTTSError(RuntimeError):
    """Raised when local OS TTS synthesis fails."""


def default_local_tts_cmd() -> str:
    """Return a pluggable CutForge --tts-cmd template backed by `cutforge tts-speak`."""
    if getattr(sys, "frozen", False):
        return f'"{sys.executable}" tts-speak --voice {{voice}} --speed {{speed}} --output {{out}}'
    return f'"{sys.executable}" -m cutforge tts-speak --voice {{voice}} --speed {{speed}} --output {{out}}'


def speed_pct_to_sapi_rate(speed_pct: int) -> int:
    """Convert CutForge speed percentage (e.g. 100, 110, 90) to Windows SAPI Rate (-10..10)."""
    delta = int(round((float(speed_pct) - 100.0) / 10.0))
    return max(-10, min(10, delta))


def list_local_voices() -> list[str]:
    """List installed Windows SAPI voice names (returns empty list on non-Windows)."""
    if sys.platform != "win32":
        return []
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.GetInstalledVoices() | Where-Object { $_.Enabled } | "
        "ForEach-Object { $_.VoiceInfo.Name }; "
        "$s.Dispose()"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        if proc.returncode != 0:
            return []
        return [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    except Exception:
        return []


def synthesize_wav(
    text: str,
    out_path: Path,
    *,
    voice: str | None = None,
    speed: int = 100,
) -> Path:
    """Synthesize speech text to a mono/PCM WAV file using built-in Windows SAPI."""
    cleaned = text.strip()
    if not cleaned:
        raise LocalTTSError("Cannot synthesize empty narration text.")
    if sys.platform != "win32":
        raise LocalTTSError(
            "Built-in `cutforge tts-speak` uses Windows System.Speech and is only available on Windows. "
            "Pass --tts-cmd with a local TTS command on macOS/Linux."
        )

    resolved_out = out_path.resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = Path(f"{resolved_out}.tmp.wav")
    rate = speed_pct_to_sapi_rate(speed)
    voice_hint = (voice or "").strip()

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".txt",
        prefix="cutforge_tts_",
        delete=False,
    ) as tf:
        tf.write(cleaned)
        text_file = Path(tf.name)

    ps_script = (
        "param([string]$TextPath, [string]$OutPath, [int]$Rate, [string]$VoiceHint)\n"
        "Add-Type -AssemblyName System.Speech\n"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
        "try {\n"
        "  $s.Rate = $Rate\n"
        "  if ($VoiceHint -and $VoiceHint -ne 'default') {\n"
        "    $installed = $s.GetInstalledVoices() | Where-Object { $_.Enabled }\n"
        "    $match = $installed | Where-Object { $_.VoiceInfo.Name -like \"*$VoiceHint*\" } | Select-Object -First 1\n"
        "    if ($match) { $s.SelectVoice($match.VoiceInfo.Name) }\n"
        "  }\n"
        "  $body = [System.IO.File]::ReadAllText($TextPath, [System.Text.Encoding]::UTF8)\n"
        "  $s.SetOutputToWaveFile($OutPath)\n"
        "  $s.Speak($body)\n"
        "} finally {\n"
        "  $s.Dispose()\n"
        "}\n"
    )

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".ps1",
        prefix="cutforge_tts_",
        delete=False,
    ) as pf:
        pf.write(ps_script)
        ps_file = Path(pf.name)

    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(ps_file),
                str(text_file),
                str(tmp_wav),
                str(rate),
                voice_hint,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
        if proc.returncode != 0:
            raise LocalTTSError(f"Windows SAPI TTS failed (exit {proc.returncode}): {proc.stderr.strip()[:500]}")
        if not tmp_wav.is_file() or tmp_wav.stat().st_size < 44:
            raise LocalTTSError(f"Windows SAPI TTS produced empty audio at {tmp_wav}")
        os.replace(tmp_wav, resolved_out)
        return resolved_out
    finally:
        text_file.unlink(missing_ok=True)
        ps_file.unlink(missing_ok=True)
        tmp_wav.unlink(missing_ok=True)

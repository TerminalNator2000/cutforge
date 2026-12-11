# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir build specification for CutForge Video Studio 2.14.2."""

from pathlib import Path

SPEC_DIR = Path(SPECPATH).resolve()
REPO_ROOT = SPEC_DIR.parent.parent

block_cipher = None

a = Analysis(
    [str(SPEC_DIR / "cutforge_entry.py")],
    pathex=[str(REPO_ROOT)],
    binaries=[],
    datas=[
        (str(REPO_ROOT / "cutforge" / "gen" / "prompts" / "*.md"), "cutforge/gen/prompts"),
    ],
    hiddenimports=[
        "cutforge",
        "cutforge.cli",
        "cutforge.schema",
        "cutforge.media",
        "cutforge.cache",
        "cutforge.cards",
        "cutforge.captions",
        "cutforge.cutmap",
        "cutforge.narration",
        "cutforge.pipeline",
        "cutforge.speaking",
        "cutforge.movie_verify",
        "cutforge.report",
        "cutforge.bank",
        "cutforge.bank_ui",
        "cutforge.bank_clip",
        "cutforge.project_ops",
        "cutforge.provider_config",
        "cutforge.local_ai",
        "cutforge.ui_utils",
        "cutforge.tailscale_access",
        "cutforge.capture",
        "cutforge.capture_ui",
        "cutforge.live_edit",
        "cutforge.simple_studio_ui",
        "cutforge.preview_export",
        "cutforge.youtube_upload",
        "cutforge.studio_gen_api",
        "cutforge.tts_local",
        "cutforge.gen",
        "cutforge.gen.models",
        "cutforge.gen.providers",
        "cutforge.gen.rules_training",
        "cutforge.gen.rules_btm",
        "cutforge.gen.rules_longform",
        "cutforge.gen.visual_gen",
        "cutforge.gen.comfyui_gen",
        "cutforge.gen.workflow",
        "cutforge.gen.compile",
        "cutforge.gen.movie",
        "sqlite3",
        "http.server",
        "webbrowser",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "pytest", "unittest"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="CutForge",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    version=str(SPEC_DIR / "version_info.txt"),
    icon=str(SPEC_DIR / "cutforge.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="CutForge",
)

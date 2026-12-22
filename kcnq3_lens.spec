# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the KCNQ3-Lens desktop app.

Build locally:
    pyinstaller kcnq3_lens.spec --clean --noconfirm

Build on CI:
    See .github/workflows/build-releases.yml (cross-platform builds).

Output (per platform):
- macOS:   dist/KCNQ3-Lens.app
- Windows: dist/KCNQ3-Lens/KCNQ3-Lens.exe (+ supporting files)
- Linux:   dist/KCNQ3-Lens/KCNQ3-Lens executable

The output is `onedir` mode (not `onefile`): it starts faster and leaves nothing
behind in the temp folder.
"""

import sys
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

project_root = os.path.abspath(SPECPATH)
launcher = os.path.join(project_root, "scripts", "launch_app.py")
sys.path.insert(0, project_root)
from src import __version__

# app.py is run by Streamlit, not imported, so PyInstaller cannot see what it uses.
datas = [
    (os.path.join(project_root, "app.py"), "."),
    (os.path.join(project_root, "DISCLAIMER.md"), "."),
    (os.path.join(project_root, "LICENSE"), "."),
    (os.path.join(project_root, "src"), "src"),
    (os.path.join(project_root, "scripts"), "scripts"),
]
binaries = []
hiddenimports = collect_submodules("src") + ["scripts.self_test", "scripts.download_sample_data"]
# These load models, montages, web assets or submodules by name at run time.
for package in ("streamlit", "mne", "yasa", "lightgbm", "lspopt", "antropy", "sleepecg", "edfio",
                "reportlab", "anthropic", "openai", "google.generativeai"):
    d, b, h = collect_all(package, filter_submodules=lambda n: ".tests" not in n)
    datas += d
    binaries += b
    hiddenimports += h
datas += copy_metadata("streamlit", recursive=True)

# ─── Analysis ───────────────────────────────────────────────────────────────
a = Analysis(
    [launcher],
    pathex=[project_root],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        # Reduce bundle size — exclude large unused libs
        "tkinter",
        "pytest",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=None)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="KCNQ3-Lens",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,         # disable UPX (causes false-positive AV on Windows)
    console=sys.platform != "darwin",  # Windows/Linux: closing the window stops the app
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="KCNQ3-Lens",
)

# macOS .app bundle wrapper
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="KCNQ3-Lens.app",
        icon=None,  # add a .icns file path here later
        bundle_identifier="org.kcnq3-lens.desktop",
        info_plist={
            "CFBundleShortVersionString": __version__,
            "CFBundleVersion": __version__,
            "NSHighResolutionCapable": True,
            "LSBackgroundOnly": False,
            "NSPrincipalClass": "NSApplication",
            "CFBundleName": "KCNQ3-Lens",
            "CFBundleDisplayName": "KCNQ3-Lens",
            "NSHumanReadableCopyright": (
                "MIT License. Not a medical device. See DISCLAIMER.md."
            ),
        },
    )

"""Packaging script and PyInstaller spec generator for VidArrestNet."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PYINSTALLER_SPEC_CONTENT = """# -*- mode: python ; coding: utf-8 -*-

block_cipher = None

a = Analysis(
    ['vidarrestnet/app.py'],
    pathex=['.'],
    binaries=[],
    datas=[
        ('data', 'data'),
    ],
    hiddenimports=[
        'PySide6.QtCore',
        'PySide6.QtGui',
        'PySide6.QtWidgets',
        'cv2',
        'numpy',
        'torch',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tkinter', 'matplotlib', 'scipy.spatial.cKDTree'],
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
    name='VidArrestNet',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='VidArrestNet',
)
"""


def generate_spec() -> None:
    spec_path = Path("VidArrestNet.spec")
    spec_path.write_text(PYINSTALLER_SPEC_CONTENT, encoding="utf-8")
    print(f"Generated PyInstaller spec file at: {spec_path.resolve()}")
    print("To package on Windows, run:")
    print("  pip install pyinstaller")
    print("  pyinstaller VidArrestNet.spec")


if __name__ == "__main__":
    generate_spec()

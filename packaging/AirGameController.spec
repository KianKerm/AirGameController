from pathlib import Path


ROOT = Path(SPECPATH).parent

analysis = Analysis(
    [str(ROOT / "airgamecontroller" / "app.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[],
    hiddenimports=[],
)
archive = PYZ(analysis.pure)
executable = EXE(
    archive,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="AirGameController",
    console=True,
    upx=False,
)
bundle = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    name="AirGameController",
    upx=False,
)

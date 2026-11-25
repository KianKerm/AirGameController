from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs


ROOT = Path(SPECPATH).parent
ICON = ROOT / "airgamecontroller" / "assets" / "app.ico"

analysis = Analysis(
    [str(ROOT / "airgamecontroller" / "app.py")],
    pathex=[str(ROOT)],
    binaries=collect_dynamic_libs("mediapipe"),
    datas=[
        (str(ROOT / "gesture_recognizer.task"), "."),
        (str(ROOT / "models" / "hand_landmarker.task"), "models"),
        (str(ICON), "airgamecontroller/assets"),
    ],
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
    icon=str(ICON),
    upx=False,
)
bundle = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    name="AirGameController",
    upx=False,
)

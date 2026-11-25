# Windows desktop smoke build

Use Windows x64 with the exact CPython version in python-version.txt (3.14.7).
From the repository root:

```powershell
py -3.14 -m venv .venv-desktop
.\.venv-desktop\Scripts\python.exe -m pip install -r packaging/requirements-desktop.txt
.\.venv-desktop\Scripts\python.exe -m pip check
.\.venv-desktop\Scripts\python.exe -m PyInstaller --noconfirm packaging/AirGameController.spec
.\dist\AirGameController\AirGameController.exe --smoke-test
```

Keep the full dist/AirGameController folder, including _internal. To
test on a clean Windows x64 PC without Python, copy the entire folder,
launch AirGameController.exe, and click Play, Gestures, Bindings, and
Settings. Each selection should change the page, the status bar should
show keyboard output disarmed, and closing the window should exit.
Run the same executable with --smoke-test from another directory to
verify its exit code and console output.

This build verifies the Qt shell and packaging toolchain. Camera
capture, MediaPipe model assets, and gesture input will be integrated
in the next phase. The diagnostic bundle emits smoke-test results to
the console.

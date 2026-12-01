# AirGameController

Control Windows games and desktop apps with hand gestures from a webcam. Start with built-in gestures or train your own, then map them to keyboard and mouse actions.

## Highlights

- **Live two-hand recognition** with a mirrored preview, gesture labels, and per-hand scores.
- **Custom gestures trained on your PC** with guided capture, adjustable data augmentation, and evaluation on separate holdout samples.
- **Per-model bindings** for keyboard and mouse, with Hold, Tap, Repeat, and optional minimum confidence per binding.
- **Focus-aware output** that pauses when the selected program loses focus and releases held inputs. Press **Ctrl+Shift+F11** to turn output off.

## Quick start

You’ll need a **Windows x64 PC** and a webcam. Build the current desktop app using the instructions below. If you already have a built copy, open `AirGameController.exe` from its application folder.

1. Open **Bindings**, select **Built-in gestures**, and add a gesture, input, and action. For example, bind **Closed Fist** to **W** in **Hold** mode.
2. Open **Play**, select **Built-in gestures**, and click **Start camera**. Check that the preview recognizes your gesture.
3. Open the game or app you want to control. In **Play**, use **Refresh windows** if needed, choose **Select program window**, and turn output on. Switch focus to the selected window and try your gesture.

### Train a custom model

1. Stop the Play camera. In **Gestures**, choose **New model** or select an existing profile.
2. Name a gesture, select **Left**, **Right**, or **Either**, and choose **Capture samples**. Press **Space** or click **Capture** for each example. Click **Next** and remake the gesture for the holdout samples. Repeat for at least two different gestures.
3. Choose an augmentation mode and the number of generated samples per gesture. Click **Train model** to fit and evaluate the model. The report shows holdout results and CPU timings.
4. Select the custom model in **Play** to test it live. Select the same model in **Bindings** to configure its inputs. Use **Models/Profiles** to restore a previous model or manage saved profiles.

## How it works

The PySide6 desktop app captures webcam frames with OpenCV. MediaPipe Gesture Recognizer handles built-in gestures. Custom recognition uses MediaPipe Hand Landmarker and a CPU-based NumPy classifier that compares normalized hand landmarks. Windows `SendInput` delivers the configured keyboard and mouse actions.

Webcam processing and custom training run locally. Explicitly captured samples, custom models, and bindings are saved under `%LOCALAPPDATA%\AirGameController\`. **Settings → Delete all user data** permanently clears that data and restores the app’s defaults.

## Run or build from source

Use Windows x64 and the version of CPython pinned in [packaging/python-version.txt](packaging/python-version.txt). From the repository root in PowerShell:

```powershell
py -3.14 -m venv .venv-desktop
.\.venv-desktop\Scripts\python.exe -m pip install -r packaging/requirements-desktop.txt
.\.venv-desktop\Scripts\python.exe -m airgamecontroller.app
```

To build and smoke-test the Windows executable:

```powershell
.\.venv-desktop\Scripts\python.exe -m PyInstaller --noconfirm packaging/AirGameController.spec
.\dist\AirGameController\AirGameController.exe --smoke-test
```

The executable and its runtime files are in `dist\AirGameController\`. Keep the whole folder together when copying the build.

## Feedback

Open a [GitHub issue](https://github.com/KianKerm/AirGameController/issues) to report a bug or suggest an improvement. For a recognition issue, include the gesture, model type, and steps to reproduce it.

# Native custom gesture preview

This development workflow uses Python 3.14, Google MediaPipe Hand Landmarker,
OpenCV, and NumPy. Run these commands from the repository root:

```powershell
.\.venv\Scripts\python.exe -m airgamecontroller.custom_gestures --profile test record pinch
.\.venv\Scripts\python.exe -m airgamecontroller.custom_gestures --profile test record none
.\.venv\Scripts\python.exe -m airgamecontroller.custom_gestures --profile test train
.\.venv\Scripts\python.exe -m airgamecontroller.custom_gestures --profile test preview
```

Press Space for each capture and Q or Esc to close each preview. Record ten
varied examples per label. For none, show a visible hand in resting and
look-alike poses. Try the trained gesture, resting poses, and poses you did
not record in a fresh preview session. Test both distance and angle changes.
Place the optional --camera 1 argument before record or preview if needed.

The development requirements are in requirements-classifier.txt. Captures
and matching landmark records go to %LOCALAPPDATA%\AirGameController\samples\test.
Training saves an app-specific JSON model under models\test in that same
app data directory. The test profile retains its samples when the preview
closes. Use a new profile name for an independent capture set.

The classifier uses CPU-based nearest-example matching with mild rotations,
wrist centering, scale normalization, and provisional rejection thresholds.
The live preview shows labels only. PySide6 integration and custom gesture
keyboard output will follow validation of the classifier.

## Compare both-hand captures with landmark mirroring

Start a new profile for this test. Older models still open in preview, but
older captures lack handedness and cannot be used for hand-aware training.

```powershell
.\.venv\Scripts\python.exe -m airgamecontroller.custom_gestures --profile hands record pinch --hand either
.\.venv\Scripts\python.exe -m airgamecontroller.custom_gestures --profile hands record none
.\.venv\Scripts\python.exe -m airgamecontroller.custom_gestures --profile hands train
.\.venv\Scripts\python.exe -m airgamecontroller.custom_gestures --profile hands preview
.\.venv\Scripts\python.exe -m airgamecontroller.custom_gestures --profile hands --mirror-from left train
.\.venv\Scripts\python.exe -m airgamecontroller.custom_gestures --profile hands --mirror-from left preview
```

Either is the default and prompts for five left-hand and then five
right-hand captures, one hand at a time. Choose --hand left or --hand right
for a gesture that should activate only with that hand. Record neutral
examples for both hands. Use fresh right-hand gesture, neutral, and
look-alike attempts in both previews and compare correct predictions and
false activations. The mirror experiment uses only the chosen source
hand's captures for Either labels and saves its own model.

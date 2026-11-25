# Windows training dependency probe

Run from the repository root with the Windows x64 Python 3.10 launcher:

```powershell
py -3.10 -m venv .venv-training
.\.venv-training\Scripts\python.exe -m pip install --dry-run --only-binary=:all: mediapipe-model-maker==0.2.1.4
```

The Windows resolver returned ResolutionImpossible. Model Maker requires
tf-models-official >=2.13.2,<2.16. The available candidates in that range
require tensorflow-text 2.13 through 2.15, but pip found a compatible
Windows wheel only for tensorflow-text 2.10.0. The worker environment
remains isolated from the Python 3.14 desktop build.

The next experiment is to resolve the trainer in an isolated Linux
environment, then train from labeled gesture and neutral examples and
load the exported .task in the Windows runtime. Validate CPU export
before testing a candidate GPU backend. WSL was unavailable on the
development PC during this probe. End-user local training and Windows
worker distribution are still open.

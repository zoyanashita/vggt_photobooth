#!/bin/bash
# One-time setup for the VGGT photobooth on a Mac.
# Run from inside the repo folder:   bash setup_mac.sh
set -e
cd "$(dirname "$0")"

echo "== Checking the Mac =="
if [ "$(uname -m)" != "arm64" ]; then
  echo "WARNING: this is an Intel Mac. VGGT will run on the CPU and be very slow (minutes per photo)."
fi

# MediaPipe needs Python 3.9-3.12, so look for one of those first.
PY=""
for v in python3.12 python3.11 python3.10; do
  if command -v "$v" >/dev/null 2>&1; then PY="$v"; break; fi
done
if [ -z "$PY" ]; then
  echo "Could not find Python 3.10-3.12."
  echo "Install Python 3.12 from https://www.python.org/downloads/macos/ , then run this again."
  exit 1
fi
echo "Using $($PY --version)"

echo "== Creating the environment (.venv) =="
"$PY" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-booth.txt

echo "== Checking PyTorch can use the Mac's GPU =="
python -c "import torch; print('torch', torch.__version__, '| GPU (MPS) available:', torch.backends.mps.is_available())"

echo "== Downloading the VGGT model now (about 5 GB), so the exhibit doesn't wait for it =="
python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/VGGT-1B'); print('VGGT model ready')"

echo "== Downloading the MediaPipe hand model =="
if [ ! -f hand_landmarker.task ]; then
  curl -L -o hand_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
fi

echo "== Downloading the booth fonts (Young Serif + Inter, SIL Open Font License) =="
mkdir -p assets/fonts
F=https://cdn.jsdelivr.net/fontsource/fonts
[ -f assets/fonts/Display.ttf ] || curl -fL -o assets/fonts/Display.ttf "$F/young-serif@latest/latin-400-normal.ttf"
for w in 400 500 600; do
  [ -f assets/fonts/Inter-$w.ttf ] || curl -fL -o assets/fonts/Inter-$w.ttf "$F/inter@latest/latin-$w-normal.ttf"
done
ls assets/fonts

echo "== Cameras this Mac can see =="
python watchers.py --list-cams || true

echo
echo "Setup done. Start the booth with:   bash run_booth.sh"
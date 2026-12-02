# VGGT photobooth

A gesture-controlled 3D photobooth built on [VGGT](https://github.com/facebookresearch/vggt).
Visitors pose, pinch to take a photo, watch VGGT turn it into 3D, then grab and turn the result.

## Files

| File | What it does |
|---|---|
| `watchers.py` | The booth: camera capture, VGGT reconstruction, hand gestures, 3D viewer |
| `capture_rig.py` | Blackfly camera support (only needed with `--blackfly`) |
| `test_vggt.py`, `preview_ply.py` | Run VGGT on a folder of photos and preview the result |
| `requirements-booth.txt` | Python packages (use this, not the repo's `requirements.txt`) |
| `setup_mac.sh` | One-time setup on a Mac |
| `run_booth.sh` | Start the booth full screen for an exhibit |

## Set up a Mac

1. Install Apple's command line tools (gives you `git`): `xcode-select --install`
2. If `python3 --version` isn't 3.10, 3.11 or 3.12, install Python 3.12 from python.org.
3. Clone this branch and run setup:
   ```bash
   git clone -b booth https://github.com/<your-username>/vggt.git
   cd vggt
   bash setup_mac.sh
   ```
   Setup downloads about 5 GB, so do it on good internet before the exhibit.
4. Plug in a USB webcam (a Mac mini has no built-in camera) and check its number:
   `source .venv/bin/activate && python watchers.py --list-cams`
5. The first time, macOS asks whether Terminal may use the camera: allow it.
   (If you miss it: System Settings > Privacy & Security > Camera > Terminal.)

## Run it

```bash
bash run_booth.sh
```

- Vertical screen, camera 0, side panel hidden, Chrome in full screen (kiosk) if installed.
- Add options to change things, e.g. `bash run_booth.sh --cams 1 --rotate-camera 90`.
- Stop: Ctrl+C in the Terminal window. Quit the full-screen browser with Cmd+Q.
- Saved photos and angles are in `captures/` (kept out of git; they contain visitors' faces).

## Gestures

| Gesture | Does |
|---|---|
| Pinch and hold | Take the photo / skip the explanation / save this angle |
| Fist, then move | Turn (left/right) and tilt (up/down); open your hand to let go |
| Two fists, pull apart | Zoom |
| Wave goodbye | Start over |
| Point, then flick right / left | Hide / show the side panel |

Keyboard backups in the Terminal: Enter = the booth button, `n` = start over, `h` = panel, `q` = quit.
# VGGT Photobooth

A gesture-controlled 3D photobooth. Visitors pose and pinch to take a photo; [VGGT](https://github.com/facebookresearch/vggt)
turns the photo into a 3D point cloud while the booth shows, step by step, how it does it; then visitors grab
the result with their hands to turn, tilt, and zoom it, and pinch to save the angle they like.

[Website Documentation](https://zoyanashita.github.io/vggt_photobooth/)

Made by **Zoya Rahman** for ARTT 479A (Advanced Digital Media Studio: Code + Form), University of Maryland, Fall 2026.

> **This is not my 3D reconstruction model.** The reconstruction is done by VGGT, by Jianyuan Wang, Minghao Chen,
> Nikita Karaev, Andrea Vedaldi, Christian Rupprecht and David Novotny (Meta AI and the University of Oxford).
> This repository started as a copy of [facebookresearch/vggt](https://github.com/facebookresearch/vggt) so the booth
> can run VGGT directly. Their code is kept unchanged in [`third_party/vggt`](third_party/vggt), with its full commit history.
> See [Credits](#credits) and [What's mine and what's VGGT's](#whats-mine-and-whats-vggts).

## How it works

1. **Welcome:** the screen explains the booth, shows a live camera mirror and the four gestures. Visitors pinch
   and hold to start a 3-2-1 countdown (wave to cancel).
2. **Reconstruction:** VGGT predicts, for every pixel, how far away it is and where the camera was.
3. **Explanation:** the booth shows the photo, then the predicted depth (bright = near), then every pixel
   travelling along its camera's line of sight to that depth, which is exactly how the point cloud is built.
4. **Explore:** the point cloud sweeps back and forth across the front. Visitors take over with gestures,
   and pinch to save the current angle as an image.

## Gestures

| Gesture | Does |
|---|---|
| Pinch and hold | Take the photo / skip the explanation / save this angle |
| Fist, then move | Turn (left/right) and tilt (up/down); open your hand to let go |
| Two fists, pull apart | Zoom |
| Wave goodbye | Start over (or cancel the countdown) |
| Point, then flick right / left | Hide / show the side panel |

Keyboard backups in the Terminal: Enter = the booth button, `n` = start over, `h` = panel, `q` = quit.

## Set up a Mac

1. Install Apple's command line tools (gives you `git`): `xcode-select --install`
2. Install Python 3.12 from python.org if `python3.12 --version` doesn't work (MediaPipe needs 3.10 to 3.12).
3. Clone and run setup (downloads about 5 GB, including the VGGT model, the hand-tracking model and the fonts,
   so do it on good internet before an exhibit):
   ```bash
   git clone https://github.com/zoyanashita/vggt_photobooth.git
   cd vggt_photobooth
   bash setup_mac.sh
   ```
4. Plug in a USB webcam and allow Terminal to use the camera when macOS asks
   (or later: System Settings > Privacy & Security > Camera > Terminal).

## Run it

```bash
bash run_booth.sh
```

Vertical screen, camera 0, side panel hidden, Chrome full screen (kiosk) if installed. Options are passed through:

- `--cams 1`: a different camera (list them with `source .venv/bin/activate && python watchers.py --list-cams`)
- `--rotate-camera 90` or `270`: webcam mounted on its side (or showing you sideways)
- `--layout landscape`: horizontal screen
- `--palette lilac`: other colour schemes: `blush` (default), `lilac`, `sage`, `sky`, `sunny`

Stop with Cmd+Q on the browser, then Ctrl+C in Terminal. Saved photos and angles go to `captures/`, which is
kept out of git because it contains visitors' faces.

## What's mine and what's VGGT's

```
README.md               this file
watchers.py             the booth                                  (mine)
setup_mac.sh            one-time setup                             (mine)
run_booth.sh            start the booth full screen                (mine)
requirements-booth.txt  Python packages for the booth              (mine)
tools/                  helper scripts                             (mine)
assets/                 drawings (flower, camera) and fonts        (drawings mine; fonts SIL OFL)
third_party/vggt/       VGGT, by Meta AI and Oxford, unchanged     (not mine)
LICENSE.txt             VGGT's license, unchanged                  (not mine)
```

**Written for this project** (by me):

| File | What it does |
|---|---|
| `watchers.py` | The booth: camera capture, VGGT calls, the step-by-step explanation, hand gestures (MediaPipe), the 3D viewer (viser), the photobooth screens and on-screen prompts |
| `tools/capture_rig.py` | Support for FLIR/Teledyne Blackfly cameras (`--blackfly`) |
| `tools/test_vggt.py`, `tools/preview_ply.py` | Run VGGT on a folder of photos (`python tools/test_vggt.py photos/`) and preview the result |
| `assets/flower.png`, `assets/camera.png` | My drawings for the booth screens |
| `requirements-booth.txt`, `setup_mac.sh`, `run_booth.sh` | Installing and launching the booth |
| `README.md` | This file |

**From VGGT, unchanged:** everything in [`third_party/vggt`](third_party/vggt): the `vggt/` model code,
`training/`, `examples/`, `docs/`, the demo scripts, and VGGT's own [README](third_party/vggt/README.md);
plus `LICENSE.txt`, kept at the top so the license is easy to find.

## Credits

- **VGGT: Visual Geometry Grounded Transformer** (CVPR 2025): Jianyuan Wang, Minghao Chen, Nikita Karaev,
  Andrea Vedaldi, Christian Rupprecht, David Novotny. Code: https://github.com/facebookresearch/vggt ·
  Paper: https://arxiv.org/abs/2503.11651
- **MediaPipe Hand Landmarker** (Google) for hand tracking.
- **viser** (Nerfstudio project) for the browser-based 3D viewer.
- **Young Serif** (Bastien Sozeau) and **Inter** (Rasmus Andersson), both under the SIL Open Font License,
  downloaded by `setup_mac.sh`.
- Course instructor and advisor: Cy Keener.

If you use VGGT, please cite the authors:

```bibtex
@inproceedings{wang2025vggt,
  title={VGGT: Visual Geometry Grounded Transformer},
  author={Wang, Jianyuan and Chen, Minghao and Karaev, Nikita and Vedaldi, Andrea and Rupprecht, Christian and Novotny, David},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2025}
}
```

## License

- VGGT's code is under the license in [`LICENSE.txt`](LICENSE.txt), unchanged from the original repository.
- The booth downloads the original **VGGT-1B** checkpoint, which the VGGT authors release for
  **non-commercial use only** (they publish a separate VGGT-1B-Commercial checkpoint for commercial use).
  This booth is a non-commercial student art project.

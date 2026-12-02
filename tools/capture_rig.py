"""
Capture rig for The Watchers: 2 FLIR/Teledyne Blackfly cameras (PySpin) + 1 USB webcam (OpenCV).

Shows a live side-by-side preview so you can aim the cameras.
  SPACE  -> save one frame from every camera into captures/shot_XXX/
  Q/ESC  -> quit

Usage:
    python capture_rig.py
    python capture_rig.py --webcam-index 1      # if the webcam isn't device 0
    python capture_rig.py --no-webcam           # Blackflys only

Requires: Spinnaker SDK + matching PySpin wheel, opencv-python, numpy.
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

try:
    import PySpin
except ImportError:
    PySpin = None


# ---------------------------------------------------------------- Blackfly side

class BlackflyRig:
    def __init__(self):
        if PySpin is None:
            raise SystemExit("PySpin not found. Install the Spinnaker SDK and the matching PySpin wheel.")
        self.system = PySpin.System.GetInstance()
        self.cam_list = self.system.GetCameras()
        self.cams = []
        self.processor = PySpin.ImageProcessor()
        self.processor.SetColorProcessing(
            PySpin.SPINNAKER_COLOR_PROCESSING_ALGORITHM_HQ_LINEAR)

        n = self.cam_list.GetSize()
        print(f"Found {n} Blackfly camera(s)")
        for i in range(n):
            cam = self.cam_list.GetByIndex(i)
            cam.Init()
            serial = cam.TLDevice.DeviceSerialNumber.GetValue()
            model = cam.TLDevice.DeviceModelName.GetValue()
            print(f"  [{i}] {model}  serial {serial}")
            try:
                cam.AcquisitionMode.SetValue(PySpin.AcquisitionMode_Continuous)
            except PySpin.SpinnakerException as e:
                print(f"    (could not set continuous mode: {e})")
            try:
                # Always hand us the newest frame instead of a stale queued one
                cam.TLStream.StreamBufferHandlingMode.SetValue(
                    PySpin.StreamBufferHandlingMode_NewestOnly)
            except PySpin.SpinnakerException as e:
                print(f"    (could not set NewestOnly buffering: {e})")
            cam.BeginAcquisition()
            self.cams.append((serial, cam))
        # Sort by serial so camera order is stable between runs
        self.cams.sort(key=lambda sc: sc[0])

    def grab(self):
        frames = []
        for serial, cam in self.cams:
            img = cam.GetNextImage(1000)
            try:
                if img.IsIncomplete():
                    frames.append(None)
                    continue
                fmt = img.GetPixelFormatName()
                if fmt.startswith("Mono"):
                    arr = img.GetNDArray()
                    arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
                else:
                    arr = self.processor.Convert(img, PySpin.PixelFormat_BGR8).GetNDArray()
                frames.append(arr.copy())
            finally:
                img.Release()
        return frames

    def close(self):
        for _, cam in self.cams:
            try:
                cam.EndAcquisition()
            except PySpin.SpinnakerException:
                pass
            cam.DeInit()
        self.cams = []
        self.cam_list.Clear()
        self.system.ReleaseInstance()


# ---------------------------------------------------------------- webcam side

def open_webcam(index):
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    if not cap.isOpened():
        raise SystemExit(f"Could not open webcam at index {index}")
    for _ in range(5):  # let auto-exposure settle
        cap.read()
    return cap


# ---------------------------------------------------------------- preview + save

def tile(frames, height=360):
    tiles = []
    for f in frames:
        if f is None:
            f = np.zeros((height, int(height * 4 / 3), 3), np.uint8)
        w = int(f.shape[1] * height / f.shape[0])
        tiles.append(cv2.resize(f, (w, height)))
    return np.hstack(tiles)


def next_shot_dir(root):
    os.makedirs(root, exist_ok=True)
    i = 1
    while os.path.exists(os.path.join(root, f"shot_{i:03d}")):
        i += 1
    d = os.path.join(root, f"shot_{i:03d}")
    os.makedirs(d)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--webcam-index", type=int, default=0)
    ap.add_argument("--no-webcam", action="store_true")
    ap.add_argument("--out", default="captures")
    args = ap.parse_args()

    rig = BlackflyRig()
    cap = None if args.no_webcam else open_webcam(args.webcam_index)

    print("Preview running. SPACE = capture, Q = quit")
    try:
        while True:
            t0 = time.perf_counter()
            frames = rig.grab()
            if cap is not None:
                ok, wf = cap.read()
                frames.append(wf if ok else None)
            skew_ms = (time.perf_counter() - t0) * 1000

            view = tile(frames)
            cv2.putText(view, f"grab spread ~{skew_ms:.0f} ms", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow("The Watchers rig", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                if any(f is None for f in frames):
                    print("Skipped: a camera returned no frame")
                    continue
                d = next_shot_dir(args.out)
                for i, f in enumerate(frames):
                    cv2.imwrite(os.path.join(d, f"cam{i}.png"), f)
                print(f"Saved {len(frames)} views to {d}  (spread ~{skew_ms:.0f} ms)")
    finally:
        rig.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
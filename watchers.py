"""
The Watchers: a 3D photobooth built on VGGT, controlled by hand gestures (MediaPipe).

  One camera (Mac FaceTime camera):   python watchers.py --cams 0
  Two cameras:                        python watchers.py --cams 0 2
  NUC (Blackflys):                    python watchers.py --blackfly

Open the viewer in any browser (laptop: http://localhost:8080, other screens:
http://<laptop-ip>:8080, printed at startup). Full-screen the browser on the big screen.

Gestures (seen by the first camera):
  PINCH and hold (thumb + index)        = the booth button
  WAVE goodbye (open hand, side to side) = start over (back to the mirror / cancel countdown)
  POINT and flick right / left          = push the side panel away / bring it back
  FIST to grab, move left/right to spin, up/down to tilt, OPEN hand to let go (it glides)
  TWO FISTS, pull apart / push together = zoom in / out
The booth button also exists in the side panel, and ENTER in this terminal does the same.

  1. Mirror:    live camera view.               PINCH -> 3-2-1 countdown -> photo
  2. Sequence:  photos -> depth -> unfold.      PINCH -> skip to the end
  3. Orbit:     the reconstruction turns.       GRAB to spin it, PINCH -> save this angle as a PNG
Terminal commands: ENTER = button,  n + ENTER = new photo,  q + ENTER = quit.

Every photo is archived in captures/shot_XXX/ (camera images, .ply, and saved angles).
Layout: VGGT's code (Meta's, unchanged) is in third_party/vggt; helper scripts are in tools/.
Both are found relative to this file, so the booth can be started from any folder.
First run downloads MediaPipe's small hand model (hand_landmarker.task) next to this script.
"""
import argparse
import math
import os
import re
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from collections import deque

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import cv2
import numpy as np
import viser
import viser.transforms as vtf

# VGGT (Meta's code) lives in third_party/vggt and the helper scripts in tools/.
# Found relative to this file, so it doesn't matter which folder the booth is started from.
HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (os.path.join(HERE, "third_party", "vggt"), os.path.join(HERE, "tools")):
    if _path not in sys.path:
        sys.path.insert(0, _path)


# =============================================================== camera sources
# Each rig exposes .names, .latest() -> list of BGR frames (or None), and .close().

class OpenCVCam:
    """One USB / built-in / Continuity camera, read in a background thread so
    .latest() always returns the newest frame instead of a stale buffered one."""

    def __init__(self, index, width=1920, height=1080):
        if sys.platform == "darwin":
            backend = cv2.CAP_AVFOUNDATION
        elif sys.platform.startswith("win"):
            backend = cv2.CAP_DSHOW
        else:
            backend = cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open camera {index}. Try --list-cams.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.name = f"cam{index}"
        self._frame = None
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, f = self.cap.read()
            if ok:
                with self._lock:
                    self._frame = f
            else:
                time.sleep(0.01)

    def latest(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def close(self):
        self._running = False
        self._thread.join(timeout=1)
        self.cap.release()


class OpenCVRig:
    def __init__(self, indices):
        self.cams = [OpenCVCam(i) for i in indices]
        self.names = [c.name for c in self.cams]

    def latest(self):
        return [c.latest() for c in self.cams]

    def close(self):
        for c in self.cams:
            c.close()


class BlackflyThreadedRig:
    """Wraps capture_rig.BlackflyRig (PySpin) with the same background-reading pattern."""

    def __init__(self):
        from capture_rig import BlackflyRig
        self.rig = BlackflyRig()
        self.names = [f"bfly_{s}" for s, _ in self.rig.cams]
        self._frames = [None] * len(self.names)
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            frames = self.rig.grab()
            with self._lock:
                self._frames = frames

    def latest(self):
        with self._lock:
            return [None if f is None else f.copy() for f in self._frames]

    def close(self):
        self._running = False
        self._thread.join(timeout=2)
        self.rig.close()


def list_cams(max_index=8):
    print("Probing cameras. For names, run: system_profiler SPCameraDataType (macOS)")
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    for i in range(max_index):
        cap = cv2.VideoCapture(i, backend)
        if cap.isOpened():
            ok, f = cap.read()
            if ok:
                print(f"  index {i}: {f.shape[1]}x{f.shape[0]}")
        cap.release()


# =============================================================== hand tracking (MediaPipe)

class HandTracker:
    """Finds one hand per frame with MediaPipe's Hand Landmarker (Tasks API).
    Returns a list (0-2 hands) of 21 (x, y) landmarks normalized to the camera image."""

    MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                 "hand_landmarker/float16/latest/hand_landmarker.task")

    def __init__(self, model_path=None):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        model_path = model_path or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                "hand_landmarker.task")
        if not os.path.exists(model_path):
            print("Downloading MediaPipe hand model (one time, ~8 MB)...")
            urllib.request.urlretrieve(self.MODEL_URL, model_path)
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.mp = mp
        self.t0 = time.time()
        self.last_ts = -1

    def process(self, frame_bgr, width=640):
        h = int(frame_bgr.shape[0] * width / frame_bgr.shape[1])
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (width, h)), cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts = max(int((time.time() - self.t0) * 1000), self.last_ts + 1)   # must strictly increase
        self.last_ts = ts
        result = self.landmarker.detect_for_video(image, ts)
        return [np.array([[p.x, p.y] for p in hand], np.float32) for hand in result.hand_landmarks]


class Gestures:
    """Turns hand landmarks into booth events.

    Grab:   a fist (3+ of 4 fingers curled: fingertip closer to the wrist than its middle
            knuckle) grabs the model; moving the palm spins (left/right) and tilts (up/down);
            an open hand lets go, and the motion glides to a stop (handled by the Booth).
    Zoom:   two fists; pulling them apart zooms in, pushing them together zooms out.
    Pinch:  thumb tip (4) near index tip (8), relative to hand size, held for PINCH_HOLD
            seconds, with the other fingers not curled (so a fist never counts as a pinch).
    Wave:   open hand moving side to side, WAVE_TURNS direction changes within WAVE_WINDOW
            seconds -> 'wave' (start over).
    Swipe:  pointing (index out, other fingers curled) and flicking the fingertip quickly
            right or left -> 'swipe' = +1 / -1 (push the side panel away / bring it back).
    Coordinates are mirrored, so directions match what the visitor sees.
    """
    PINCH_ON, PINCH_OFF, PINCH_HOLD, COOLDOWN = 0.28, 0.45, 0.35, 1.0
    WAVE_AMP, WAVE_TURNS, WAVE_WINDOW = 0.06, 4, 2.2       # square units, count, seconds
    SWIPE_DIST, SWIPE_TIME = 0.35, 0.35                    # square units, seconds
    TIPS, PIPS = (8, 12, 16, 20), (6, 10, 14, 18)

    def __init__(self, aspect=16 / 9):
        self.aspect = aspect
        self.pinched = False
        self.pinch_start = 0.0
        self.fired = False
        self.last_fire = 0.0
        self.wave_dir = 0
        self.wave_ext = None
        self.wave_turns = deque()
        self.last_wave = 0.0
        self.swipe_hist = deque()
        self.last_swipe = 0.0
        self.grabbing = False
        self.fist_frames = 0
        self.open_frames = 0
        self.last_release = 0.0
        self.palm = None
        self.last_t = None
        self.vel = np.zeros(2)
        self.primary_palm = None
        self.zooming = False
        self.zoom_frames = 0
        self.zoom_dist = None
        self.zoom_ended = 0.0

    # ---- helpers
    def _to_pts(self, lm):
        return np.stack([(1.0 - lm[:, 0]) * self.aspect, lm[:, 1]], 1)   # mirrored, square units

    def _curled(self, pts):
        wrist = pts[0]
        return [np.linalg.norm(pts[t] - wrist) < np.linalg.norm(pts[p] - wrist)
                for t, p in zip(self.TIPS, self.PIPS)]

    @staticmethod
    def _palm(pts):
        return pts[[0, 5, 9, 13, 17]].mean(0)               # stays put while fingers move

    def _release(self, now, ev, fling=True):
        if self.grabbing:
            if fling:
                ev["release_vel"] = (float(self.vel[0]), float(self.vel[1]))
            self.last_release = now
        self.grabbing = False
        self.palm = None
        self.vel = np.zeros(2)

    def _reset_wave(self):
        self.wave_dir, self.wave_ext = 0, None
        self.wave_turns.clear()

    def _track_wave(self, x, now, ev):
        """Count direction changes of an open hand's side-to-side motion."""
        if self.wave_ext is None:
            self.wave_ext = x
            return
        if self.wave_dir == 0:
            if abs(x - self.wave_ext) > self.WAVE_AMP:
                self.wave_dir, self.wave_ext = (1 if x > self.wave_ext else -1), x
            return
        if (x - self.wave_ext) * self.wave_dir > 0:        # still going the same way
            self.wave_ext = x
        elif abs(x - self.wave_ext) > self.WAVE_AMP:        # turned around
            self.wave_dir, self.wave_ext = -self.wave_dir, x
            self.wave_turns.append(now)
        while self.wave_turns and now - self.wave_turns[0] > self.WAVE_WINDOW:
            self.wave_turns.popleft()
        ev["wave_progress"] = len(self.wave_turns) / self.WAVE_TURNS
        if len(self.wave_turns) >= self.WAVE_TURNS and now - self.last_wave > 2.0:
            ev["wave"], self.last_wave = True, now
            self._reset_wave()

    def _new_event(self):
        return {"hand": False, "pinch": False, "wave": False, "wave_progress": 0.0, "swipe": 0,
                "pointing": False, "pinching": False, "progress": 0.0,
                "rotate": (0.0, 0.0), "grabbing": False, "release_vel": None, "zoom": 1.0,
                "zooming": False, "pts": None, "others": []}

    # ---- main entry
    def update(self, hands, now, sensitivity=1.0, reverse=False, reverse_tilt=False):
        """hands: list of landmark arrays (0-2). Returns one event dict per frame.
        ev['rotate'] and ev['release_vel'] are (spin, tilt) pairs (radians, radians/second);
        ev['zoom'] is a multiplier for the viewing distance (<1 = closer)."""
        ev = self._new_event()
        hands = [self._to_pts(lm) for lm in (hands or [])]
        dt = (now - self.last_t) if self.last_t is not None else 1 / 30
        self.last_t = now
        if not hands:
            self.pinched = self.fired = False
            self.fist_frames = self.open_frames = self.zoom_frames = 0
            self.zooming, self.zoom_dist, self.primary_palm = False, None, None
            self._reset_wave()
            self.swipe_hist.clear()
            self._release(now, ev)
            return ev
        ev["hand"] = True

        # ---- two fists = zoom (takes over from everything else)
        both_fists = len(hands) == 2 and all((c[0] and sum(c[1:]) >= 2)
                                             for c in (self._curled(p) for p in hands))
        self.zoom_frames = self.zoom_frames + 1 if both_fists else 0
        if self.zoom_frames >= 2:
            if not self.zooming:
                self.zooming, self.zoom_dist = True, None
                self._release(now, ev, fling=False)        # stop any one-hand spin, no glide
                self.pinched = self.fired = False
            d = float(np.linalg.norm(self._palm(hands[0]) - self._palm(hands[1])))
            if self.zoom_dist is None:
                self.zoom_dist = d
            else:
                smoothed = 0.5 * d + 0.5 * self.zoom_dist   # smooth the spread, then compare,
                if smoothed > 1e-3:                         # so zoom exactly follows your hands
                    ev["zoom"] = float(np.clip(self.zoom_dist / smoothed, 0.85, 1.18))  # apart = closer
                self.zoom_dist = smoothed
            ev["zooming"] = True
            ev["pts"], ev["others"] = hands[0], hands[1:]
            return ev
        if self.zooming:                                   # just stopped zooming
            self.zooming, self.zoom_dist = False, None
            self.zoom_ended = self.last_release = now
            self.fist_frames = 0

        # ---- one hand drives everything else.
        # Mid-gesture (grabbing or pinching): stay with the same hand.
        # Otherwise: prefer a hand that is making a fist or a pinch, then the largest (nearest).
        if len(hands) > 1 and self.primary_palm is not None and (self.grabbing or self.pinched):
            k = int(np.argmin([np.linalg.norm(self._palm(p) - self.primary_palm) for p in hands]))
        elif len(hands) > 1:
            def score(p):
                size = float(np.linalg.norm(p[0] - p[9])) + 1e-6
                c = self._curled(p)
                active = (c[0] and sum(c[1:]) >= 2) or np.linalg.norm(p[4] - p[8]) / size < self.PINCH_OFF
                return (active, size)
            k = max(range(len(hands)), key=lambda i: score(hands[i]))
        else:
            k = 0
        pts = hands[k]
        self.primary_palm = self._palm(pts)
        ev["pts"], ev["others"] = pts, [p for i, p in enumerate(hands) if i != k]
        curled = self._curled(pts)
        n_curled = sum(curled)
        is_fist = curled[0] and sum(curled[1:]) >= 2         # index curled too
        pointing = (not curled[0]) and sum(curled[1:]) >= 2  # index out, others curled
        ev["pointing"] = pointing

        # ---- grab state, with two frames of agreement before changing
        if is_fist:
            self.fist_frames, self.open_frames = self.fist_frames + 1, 0
        elif n_curled <= 1:
            self.open_frames, self.fist_frames = self.open_frames + 1, 0
        else:
            self.fist_frames = self.open_frames = 0
        if not self.grabbing and self.fist_frames >= 2 and now - self.zoom_ended > 0.4:
            self.grabbing, self.vel, self.palm = True, np.zeros(2), None
            self.pinched = self.fired = False
        elif self.grabbing and self.open_frames >= 2:
            self._release(now, ev)

        if self.grabbing:
            palm = self._palm(pts)
            if self.palm is not None and self.open_frames == 0:
                palm = 0.5 * palm + 0.5 * self.palm          # light smoothing against jitter
                dx, dy = palm - self.palm
                if np.hypot(dx, dy) < 0.15:                 # ignore tracking jumps
                    gain = 2 * np.pi * 0.7 * sensitivity
                    d = np.array([(-1.0 if reverse else 1.0) * dx * gain,
                                  (-1.0 if reverse_tilt else 1.0) * -dy * gain * 1.5])   # hand up = tilt up
                    # (tilt gets a boost: the frame is shorter than it is wide)
                    ev["rotate"] = (float(d[0]), float(d[1]))
                    self.vel = 0.6 * self.vel + 0.4 * (d / max(dt, 1e-3))
            self.palm = palm
            ev["grabbing"] = True
            self._reset_wave()
            self.swipe_hist.clear()
            return ev

        # ---- point and flick: panel
        if pointing:
            tip_x = float(pts[8][0])
            self.swipe_hist.append((now, tip_x))
            while self.swipe_hist and now - self.swipe_hist[0][0] > self.SWIPE_TIME:
                self.swipe_hist.popleft()
            dx = tip_x - self.swipe_hist[0][1]
            if abs(dx) > self.SWIPE_DIST and now - self.last_swipe > 1.0:
                ev["swipe"], self.last_swipe = (1 if dx > 0 else -1), now
                self.swipe_hist.clear()
        else:
            self.swipe_hist.clear()

        # ---- wave goodbye: open hand, not right after letting go of the model
        if n_curled <= 1 and now - self.last_release > 1.0:
            self._track_wave(float(self._palm(pts)[0]), now, ev)
        elif n_curled >= 2:
            self._reset_wave()

        # ---- pinch and hold = the booth button
        size = float(np.linalg.norm(pts[0] - pts[9])) + 1e-6
        ratio = float(np.linalg.norm(pts[4] - pts[8])) / size
        allowed = sum(curled[1:]) <= 1 and now - self.last_release > 0.6   # middle/ring/pinky open
        if self.pinched:
            if ratio > self.PINCH_OFF or not allowed:
                self.pinched = self.fired = False
        elif ratio < self.PINCH_ON and allowed:
            self.pinched, self.pinch_start = True, now
        if self.pinched and not self.fired:
            held = now - self.pinch_start
            ev["progress"] = min(held / self.PINCH_HOLD, 1.0)
            if held >= self.PINCH_HOLD and now - self.last_fire > self.COOLDOWN:
                self.fired, self.last_fire, ev["pinch"] = True, now, True
        ev["pinching"] = self.pinched
        return ev


# =============================================================== reconstruction

class Reconstructor:
    def __init__(self):
        import torch
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        self.torch = torch
        self.load = load_and_preprocess_images
        self.pose_to_cams = pose_encoding_to_extri_intri
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        print(f"Loading VGGT on {self.device} ...")
        t0 = time.time()
        self.model = VGGT.from_pretrained("facebook/VGGT-1B").to(self.device).eval()
        print(f"Model ready in {time.time() - t0:.1f}s")

    def run(self, paths):
        torch = self.torch
        images = self.load(paths).to(self.device)
        t0 = time.time()
        with torch.no_grad():
            if self.device == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    preds = self.model(images)
            else:
                preds = self.model(images)
        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()
        seconds = time.time() - t0

        extr, intr = self.pose_to_cams(preds["pose_enc"], images.shape[-2:])
        imgs = (images.float().cpu().numpy().transpose(0, 2, 3, 1).clip(0, 1) * 255).astype(np.uint8)
        return {
            "images": imgs,                                                 # (S, H, W, 3)
            "depth": preds["depth"][0, ..., 0].float().cpu().numpy(),       # (S, H, W)
            "conf": preds["depth_conf"][0].float().cpu().numpy(),           # (S, H, W)
            "extrinsics": extr[0].float().cpu().numpy(),                    # (S, 3, 4) camera-from-world
            "intrinsics": intr[0].float().cpu().numpy(),                    # (S, 3, 3)
            "seconds": seconds,
        }


class Scene:
    """Per-pixel geometry for one reconstruction.

    Every pixel lies on a ray from its camera:  X(d) = C + d * dir.
    VGGT predicts the distance d. Animating d from a small value (the photo, flat in front
    of the camera) to the predicted value is the 'unfolding': it is exactly how the model's
    depth maps become a point cloud.
    """

    CAM_TINTS = np.array([[255, 140, 70], [80, 170, 255], [120, 230, 140],
                          [230, 110, 220], [250, 220, 90]], np.uint8)

    def __init__(self, res):
        imgs, depth, conf = res["images"], res["depth"], res["conf"]
        S, H, W = depth.shape
        self.res = res
        self.S = S

        u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        pix = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3)           # (HW, 3)

        C, D, cam_ids, UV = [], [], [], []
        uv = np.stack([u.reshape(-1) / W, v.reshape(-1) / H], -1)
        self.cam_centers = np.zeros((S, 3))
        self.cam_R_wc = np.zeros((S, 3, 3))
        for i in range(S):
            R, t = res["extrinsics"][i][:, :3], res["extrinsics"][i][:, 3]
            K_inv = np.linalg.inv(res["intrinsics"][i])
            dirs = (pix @ K_inv.T) @ R                                        # R^T K^-1 p, per pixel
            center = -R.T @ t
            self.cam_centers[i] = center
            self.cam_R_wc[i] = R.T
            C.append(np.broadcast_to(center, dirs.shape))
            D.append(dirs)
            cam_ids.append(np.full(len(dirs), i))
            UV.append(uv)
        self.C = np.concatenate(C).astype(np.float32)
        self.dir = np.concatenate(D).astype(np.float32)
        self.cam = np.concatenate(cam_ids)
        self.uv = np.concatenate(UV)
        self.d = depth.reshape(-1).astype(np.float32)
        self.conf = conf.reshape(-1)
        self.color = imgs.reshape(-1, 3)

        # Where each camera's flat 'photo' sits before unfolding
        self.d_plane = np.zeros_like(self.d)
        for i in range(S):
            m = self.cam == i
            self.d_plane[m] = 0.35 * np.median(self.d[m])

        # Depth as grayscale (near = bright), normalized per camera
        self.depth_gray = np.zeros_like(self.color)
        for i in range(S):
            m = self.cam == i
            lo, hi = np.percentile(self.d[m], [2, 98])
            g = 1.0 - np.clip((self.d[m] - lo) / max(hi - lo, 1e-6), 0, 1)
            self.depth_gray[m] = (40 + 215 * g)[:, None].astype(np.uint8)

        self.tint = self.CAM_TINTS[self.cam % len(self.CAM_TINTS)]
        self.final = self.C + self.d[:, None] * self.dir

    def mask(self, conf_pct, near_pct):
        keep = self.conf >= np.percentile(self.conf, conf_pct)
        if near_pct < 100:
            dist = np.min(np.linalg.norm(self.final[:, None, :] - self.cam_centers[None], axis=2), axis=1)
            keep &= dist <= np.percentile(dist[keep], near_pct)
        return keep

    def normalization(self, keep):
        """Center and scale on the SUBJECT (the nearest things in the middle of the frame),
        not the whole scene, so the room behind you doesn't push the camera far away.
        After this, the subject's head and shoulders are roughly 1 unit in radius."""
        u, v = self.uv[:, 0], self.uv[:, 1]
        # middle of the frame, skipping the bottom edge where a desk or laptop might be
        central = keep & (np.abs(u - 0.5) < 0.3) & (v > 0.08) & (v < 0.78)
        if central.sum() < 200:
            central = keep
        subject = np.zeros_like(keep)
        for i in range(self.S):                         # nearest 40% of the middle, per camera = you
            m = central & (self.cam == i)
            if m.sum() > 0:
                subject[m] = self.d[m] <= np.percentile(self.d[m], 40)
        pts = self.final[subject]
        center = np.median(pts, axis=0)
        scale = np.percentile(np.linalg.norm(pts - center, axis=1), 90) or 1.0
        return center, scale

    def positions(self, idx, t, center, scale):
        d = self.d_plane[idx] + t * (self.d[idx] - self.d_plane[idx])
        return ((self.C[idx] + d[:, None] * self.dir[idx] - center) / scale).astype(np.float32)


def save_ply(path, points, colors):
    """ASCII PLY (opens in Blender and preview_ply.py)."""
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        np.savetxt(f, np.hstack([points, colors.astype(np.float32)]),
                   fmt="%.5f %.5f %.5f %d %d %d")


# =============================================================== typography

class Typeface:
    """Draws captions with a real font (PIL) instead of OpenCV's built-in one.
    Uses --font if given, otherwise the first clean system font it finds."""

    CANDIDATES = [
        "/System/Library/Fonts/SFNS.ttf",                       # macOS: SF Pro
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/Avenir Next.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/segoeui.ttf",                         # Windows: Segoe UI
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/opentype/inter/Inter-Regular.otf",    # Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    LIGHT = ["/System/Library/Fonts/SFNS.ttf", "C:/Windows/Fonts/segoeuil.ttf",
             "/usr/share/fonts/opentype/inter/Inter-Light.otf"]
    EMOJI = ["/System/Library/Fonts/Apple Color Emoji.ttc",              # macOS
             "C:/Windows/Fonts/seguiemj.ttf",                            # Windows
             "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"]       # Linux

    def __init__(self, path=None):
        from PIL import ImageFont
        self.ImageFont = ImageFont
        paths = ([path] if path else []) + self.CANDIDATES
        self.path = next((p for p in paths if p and os.path.exists(p)), None)
        self.light = path or next((p for p in self.LIGHT if os.path.exists(p)), self.path)
        self._cache = {}
        # Moodboard fonts, downloaded by setup_mac.sh into assets/fonts (fall back to the system font)
        import glob as _glob
        fdir = os.path.join(HERE, "assets", "fonts")
        found = lambda pat: sorted(_glob.glob(os.path.join(fdir, pat + ".ttf")) + _glob.glob(os.path.join(fdir, pat + ".woff")))
        # assets/fonts/Display.ttf (any headline font you drop in) wins over Instrument Serif
        self.display_path = next(iter(found("Display*") + found("InstrumentSerif*")), None)
        self.body_weights = {}                         # Inter-400.ttf, Inter-500.ttf, Inter-600.ttf ...
        for p in found("Inter-*"):
            m = re.search(r"Inter-(\d+)", os.path.basename(p))
            if m:
                self.body_weights[int(m.group(1))] = p
        self.body_path = self.body_weights.get(400) or next(iter(self.body_weights.values()), None)
        self._emoji_cache = {}
        self._emoji_font = False                     # False = not tried yet, None = unavailable
        print(f"Fonts: display {os.path.basename(self.display_path) if self.display_path else '(system)'}, "
              f"body {os.path.basename(self.body_path) if self.body_path else '(system)'}")

    def _load_emoji_font(self):
        """Color emoji fonts are often bitmaps that only load at specific sizes; try the usual ones."""
        from PIL import Image, ImageDraw
        path = next((p for p in self.EMOJI if os.path.exists(p)), None)
        self._emoji_font = None
        if path is None:
            print("No color emoji font found: gesture prompts will be text only.")
            return
        for size in (128, 160, 137, 109, 96, 64, 48, 40, 32, 20):
            try:
                f = self.ImageFont.truetype(path, size)
                test = Image.new("RGBA", (size * 2, size * 2))
                ImageDraw.Draw(test).text((0, 0), "\U0001F44B", font=f, embedded_color=True)
                if test.getbbox():
                    self._emoji_font = f
                    return
            except Exception:
                continue
        print("Emoji font found but could not be loaded: gesture prompts will be text only.")

    def emoji(self, text, height):
        """An emoji string as an RGBA image of the given height (or None if unavailable)."""
        from PIL import Image, ImageDraw
        key = (text, height)
        if key in self._emoji_cache:
            return self._emoji_cache[key]
        if self._emoji_font is False:
            self._load_emoji_font()
        img = None
        if self._emoji_font is not None and text:
            f = self._emoji_font
            canvas = Image.new("RGBA", (f.size * (len(text) + 1) * 2, f.size * 2))
            ImageDraw.Draw(canvas).text((0, 0), text, font=f, embedded_color=True)
            box = canvas.getbbox()
            if box:
                crop = canvas.crop(box)
                img = crop.resize((max(1, round(crop.width * height / crop.height)), height),
                                  Image.LANCZOS)
        self._emoji_cache[key] = img
        return img

    def _variable(self, path, size, weight):
        """A variable font at a weight (e.g. 600), falling back to the system font."""
        key = (path, size, weight)
        if key not in self._cache:
            f = None
            if path:
                try:
                    f = self.ImageFont.truetype(path, size)
                    try:
                        axes = f.get_variation_axes()
                        vals = []
                        for ax in axes:
                            name = ax.get("name", b"")
                            name = name.decode() if isinstance(name, bytes) else str(name)
                            vals.append(weight if "eight" in name else ax.get("default", 100))
                        f.set_variation_by_axes(vals)
                    except Exception:
                        pass
                except Exception:
                    f = None
            self._cache[key] = f or self.font(size)
        return self._cache[key]

    def display(self, size, weight=400):
        """Headline font (Instrument Serif, one weight). Serif runs small, so it is drawn a bit larger."""
        scale = 1.12 if self.display_path and "InstrumentSerif" in self.display_path else 1.0
        return self._variable(self.display_path, int(size * scale), 400)

    def body(self, size, weight=500):
        """Text font (Inter): the nearest weight that was downloaded."""
        if self.body_weights:
            w = min(self.body_weights, key=lambda x: abs(x - min(weight, 600)))
            return self._variable(self.body_weights[w], size, w)
        return self._variable(self.body_path, size, weight)

    def font(self, size, light=False):
        key = (size, light)
        if key not in self._cache:
            p = self.light if light else self.path
            try:
                f = self.ImageFont.truetype(p, size) if p else self.ImageFont.load_default(size)
                if light:
                    try:
                        f.set_variation_by_name("Light")    # variable fonts like SF Pro
                    except Exception:
                        pass
            except Exception:
                f = self.ImageFont.load_default(size)
            self._cache[key] = f
        return self._cache[key]


# =============================================================== the booth (viewer + state machine)

def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def blend(a, b, t):
    return (a.astype(np.float32) * (1 - t) + b.astype(np.float32) * t).astype(np.uint8)


GLOW_TINT = np.array([0.65, 0.9, 1.0])

# (stage, seconds, caption). Edit these to change the pacing or wording.
SEQUENCE = [
    ("photos", 3.0, "1   The photo: the camera sees you from one angle"),
    ("depth",  3.0, "2   VGGT guesses how far away every pixel is  (bright = near)"),
    ("unfold", 4.0, "3   Each pixel travels along its camera's line of sight to that distance"),
    ("merge",  3.5, "4   The views overlap into one shape in 3D"),
]
# Photobooth theme (from the moodboard): RGB
# Colour palettes (--palette). Keys are roles: "yellow" = main background, "pink" = second background
# (developing screen, dividers), "coral" = accent (frames, buttons, countdown), "plum" = outlines and text,
# "ink" = darkest text and icons, "window" = behind the 3D model, "white" = cards, "muted" = secondary text.
PALETTES = {
    "blush": {"yellow": (253, 247, 244), "pink": (248, 229, 227), "coral": (241, 167, 157),
              "plum": (78, 52, 64), "ink": (60, 38, 50), "window": (44, 40, 48), "white": (255, 255, 255),
              "muted": (130, 106, 116), "dash": (215, 165, 165)},
    "lilac": {"yellow": (247, 245, 252), "pink": (234, 230, 248), "coral": (184, 170, 242),
              "plum": (54, 48, 94), "ink": (38, 34, 70), "window": (36, 36, 52), "white": (255, 255, 255),
              "muted": (112, 106, 142), "dash": (172, 162, 212)},
    "sage":  {"yellow": (245, 247, 241), "pink": (227, 235, 223), "coral": (236, 160, 128),
              "plum": (46, 64, 54), "ink": (32, 46, 38), "window": (38, 44, 40), "white": (255, 255, 255),
              "muted": (100, 118, 106), "dash": (172, 192, 172)},
    "sky":   {"yellow": (244, 248, 252), "pink": (223, 236, 247), "coral": (255, 172, 145),
              "plum": (36, 58, 86), "ink": (24, 40, 64), "window": (30, 36, 48), "white": (255, 255, 255),
              "muted": (98, 118, 142), "dash": (162, 192, 216)},
    "sunny": {"yellow": (255, 241, 184), "pink": (255, 211, 211), "coral": (255, 143, 143),
              "plum": (74, 35, 64), "ink": (61, 21, 48), "window": (46, 42, 51), "white": (255, 255, 255),
              "muted": (90, 53, 80), "dash": (200, 110, 120)},
}
UI = dict(PALETTES["blush"])
# What the film strip and caption card say for each stage of the explanation
STAGE_UI = {
    "photos": ("photo", "The photo", "The camera sees you from one angle."),
    "depth":  ("depth", "Guessing distance", "VGGT guesses how far away every pixel is. Bright means near."),
    "unfold": ("unfold", "Lifting into 3D", "Each pixel travels along the camera's line of sight to that distance."),
    "merge":  ("merge", "Merging views", "The camera views overlap into one shape."),
}
FIT_RADIUS = 1.5            # head + shoulders, in normalized units: this much must fit inside the window
VIEW_FOV_DEG = 40           # narrow lens = less fisheye, fewer giant close-up dots
CLIP_RADIUS = 2.6           # points farther than this from you (the wall, the room) are not drawn
RADIUS = lambda k: int(4 * k)            # corner radius for every box (kept small on purpose)
LINE = lambda k: max(2, int(1.5 * k))    # hairline outline width
ATTRACT_IDLE_SECS = 20      # mirror with nobody's hand in view -> back to the attract screen
ORBIT_IDLE_SECS = 60        # reconstruction with nobody's hand in view -> back to the attract screen
ORBIT_CAPTION = ("Pinch to keep this angle\n"
                 "Fist to grab and turn  \u00b7  two fists to zoom  \u00b7  wave to start over")
IDLE_CAPTION = "Strike a pose, then pinch to take your photo"
# =============================================================== gesture icons
# Small hand skeletons in the style of the live MediaPipe tracking, one per gesture prompt.

# MediaPipe's 21-point hand: 0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky
HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

def _finger(base, splay_deg, lengths, flex_deg):
    """A finger as a 3D chain bending toward the viewer, seen from the front (x right, y down)."""
    pts, p, phi = [], np.array(base, float), 0.0
    s = math.radians(splay_deg)
    for L, f in zip(lengths, flex_deg):
        phi += math.radians(f)
        up = L * math.cos(phi)                     # the part of the segment still pointing up
        p = p + np.array([math.sin(s) * up, -math.cos(s) * up])
        pts.append(p.copy())
    return pts

def _thumb_to(cmc, target, bulge):
    """Thumb joints along a gentle curve from its base to a target point."""
    cmc, target = np.array(cmc, float), np.array(target, float)
    mid = (cmc + target) / 2 + np.array(bulge, float)
    return [(1 - t) ** 2 * cmc + 2 * (1 - t) * t * mid + t ** 2 * target for t in (0.35, 0.68, 1.0)]

def hand_pose(kind):
    """21 landmarks in a unit box for one of: open, pinch, fist."""
    wrist = np.array([0.50, 0.94])
    knuckles = {"index": (0.36, 0.50), "middle": (0.47, 0.46), "ring": (0.58, 0.48), "pinky": (0.68, 0.54)}
    splay = {"index": -10, "middle": -2, "ring": 7, "pinky": 16}
    lengths = {"index": (0.17, 0.10, 0.08), "middle": (0.19, 0.11, 0.08),
               "ring": (0.17, 0.10, 0.08), "pinky": (0.13, 0.08, 0.07)}
    if kind == "open":
        flex = {k: (0, 6, 4) for k in knuckles}
        splay = {"index": -16, "middle": -3, "ring": 10, "pinky": 24}
    elif kind == "fist":                            # knuckles spread so the curled fingers don't clump
        knuckles = {"index": (0.30, 0.48), "middle": (0.44, 0.45), "ring": (0.58, 0.47), "pinky": (0.71, 0.53)}
        splay = {"index": -4, "middle": 0, "ring": 3, "pinky": 7}
        flex = {k: (100, 95, 50) for k in knuckles}
    else:                                           # pinch / OK sign: middle, ring, pinky spread upward
        splay = {"index": -20, "middle": -6, "ring": 8, "pinky": 22}
        flex = {"index": (0, 0, 0), "middle": (2, 4, 2), "ring": (4, 6, 3), "pinky": (6, 8, 4)}
    lm = [wrist]
    fingers = {k: _finger(knuckles[k], splay[k], lengths[k], flex[k]) for k in knuckles}
    if kind == "pinch":                             # index curls over sideways to meet the thumb: a loop
        fingers["index"] = [np.array(p) for p in ((0.25, 0.40), (0.15, 0.42), (0.12, 0.52))]
    cmc = (0.34, 0.80)
    if kind == "open":
        thumb = _finger(cmc, -58, (0.13, 0.10, 0.08), (0, 5, 5))
    elif kind == "fist":
        thumb = _thumb_to(cmc, (0.47, 0.60), (-0.05, -0.02))
    else:
        thumb = [np.array(p) for p in ((0.24, 0.74), (0.16, 0.66), (0.125, 0.555))]
    lm += [np.array(cmc)] + thumb
    for k in ("index", "middle", "ring", "pinky"):
        lm += [np.array(knuckles[k])] + fingers[k]
    return np.array(lm)

def _draw_skeleton(d, pts, ink, bone, S):
    for a, b in HAND_BONES:
        d.line([tuple(pts[a]), tuple(pts[b])], fill=bone, width=max(1, int(1.5 * S)))
    r = 1.7 * S
    for p in pts:
        d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=ink)

def _arrow(d, a, b, color, S):
    d.line([a, b], fill=color, width=max(1, int(2.2 * S)))
    v = np.array(b, float) - np.array(a, float); v /= (np.linalg.norm(v) + 1e-9)
    n = np.array([-v[1], v[0]]); tip = np.array(b, float); k = 6 * S
    d.polygon([tuple(tip), tuple(tip - k * v + 0.6 * k * n), tuple(tip - k * v - 0.6 * k * n)], fill=color)

def gesture_icon(kind, height, dark=False):
    from PIL import Image, ImageDraw
    """A small MediaPipe-style hand skeleton for a gesture prompt: pinch, grab, zoom or wave.
    Drawn large and scaled down so the lines stay smooth. Returns an RGBA image."""
    S = 4                                            # supersampling
    ink = UI["ink"] + (255,) if dark else (245, 245, 245, 255)
    bone = UI["ink"] + (150,) if dark else (190, 190, 190, 255)
    accent = UI["ink"] + (255,) if dark else (120, 230, 120, 255)
    H = height * S
    one = lambda pose, x0, w, y0, h: [(x0 + p[0] * w, y0 + p[1] * h) for p in pose]
    if kind == "zoom":
        W = int(H * 1.9)
        img = Image.new("RGBA", (W, H)); d = ImageDraw.Draw(img)
        f = hand_pose("fist"); hw, hh = H * 0.62, H * 0.8
        left = one(f, W * 0.08, hw, H * 0.06, hh)
        right = [(W - x, y) for x, y in one(f, W * 0.08, hw, H * 0.06, hh)]   # mirrored second hand
        _draw_skeleton(d, left, ink, bone, S); _draw_skeleton(d, right, ink, bone, S)
        y = H * 0.86
        _arrow(d, (W * 0.42, y), (W * 0.06, y), accent, S); _arrow(d, (W * 0.58, y), (W * 0.94, y), accent, S)
    else:
        W = int(H * (1.35 if kind in ("wave", "grab") else 1.0))
        img = Image.new("RGBA", (W, H)); d = ImageDraw.Draw(img)
        pose = hand_pose({"pinch": "pinch", "grab": "fist", "wave": "open"}[kind])
        hw = H * 0.92
        pts = one(pose, (W - hw) / 2, hw, H * 0.02, H * (0.84 if kind == "grab" else 0.96))
        _draw_skeleton(d, pts, ink, bone, S)
        if kind == "pinch":
            c = np.array(pts[4]); r = 5 * S
            d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], outline=accent, width=int(2 * S))
        elif kind == "wave":
            for side in (-1, 1):
                cx = W / 2 + side * W * 0.44
                for i, rr in enumerate((0.12, 0.21)):
                    box = [cx - rr * H, H * 0.35 - rr * H, cx + rr * H, H * 0.35 + rr * H]
                    start, end = (150, 210) if side < 0 else (-30, 30)
                    d.arc(box, start, end, fill=accent, width=int(2.6 * S))
        elif kind == "grab":
            box = [W * 0.14, H * 0.62, W * 0.86, H * 1.02]
            d.arc(box, 25, 155, fill=accent, width=int(2.2 * S))
            _arrow(d, (W * 0.20, H * 0.90), (W * 0.15, H * 0.83), accent, S)
            _arrow(d, (W * 0.80, H * 0.90), (W * 0.85, H * 0.83), accent, S)
    out = img.resize((max(1, W // S), height), Image.LANCZOS)
    return out


# Gesture prompts shown as chips along the bottom, per stage: (icon, text, gesture that lights it up)
CHIPS = {
    "idle":      [("pinch", "Pinch and hold to take your photo", "pinch")],
    "countdown": [("wave", "Wave to cancel", "wave")],
    "sequence":  [("pinch", "Pinch to skip", "pinch")],
    "orbit":     [("grab", "Grab to turn", "grab"),
                  ("zoom", "Pull apart to zoom", "zoom"),
                  ("pinch", "Pinch to save", "pinch"),
                  ("wave", "Wave to start over", "wave")],
}
NO_GESTURE_HINT = {"idle": "Press the button to take your photo",
                   "orbit": "Press the button to save this angle"}
CHIP_RGBA, CHIP_BORDER, CHIP_ACTIVE = (255, 255, 255, 255), (74, 35, 64, 255), (255, 143, 143, 255)

COLORS_BGR = {"hand": (230, 230, 230), "pinch": (120, 230, 120), "ring": (120, 230, 120),
              "grab": (60, 190, 255), "point": (255, 190, 90)}


class Booth:
    IDLE, BUSY, SEQUENCE, ORBIT = "idle", "busy", "sequence", "orbit"

    def __init__(self, port, render_size, font_path=None, layout="auto"):
        self.server = viser.ViserServer(host="0.0.0.0", port=port)
        self.type = Typeface(font_path)
        self.layout_mode = layout
        self._icons = {}
        self._assets = {}
        self.attract = False         # (the attract screen is merged into the welcome screen)
        self.attract_since = 0.0
        self.hand_frames = 0
        self.last_hand = time.time()
        self.seq_stage = None
        self.panel_hidden = False
        self.port = port
        self.render_h, self.render_w = render_size
        self._lock = threading.RLock()
        self.state = self.IDLE
        self.scene = None
        self.keep = None
        self.center = None
        self.scale = 1.0
        self.anim_idx = None
        self.seq_t0 = 0.0
        self.angle = 0.0
        self.shot_dir = None
        self.n_saved = 0
        self.cam_handles = []
        self.last_client = None
        self.capture_requested = threading.Event()
        self.quit_requested = threading.Event()
        self._last_sent = None
        self._caption = IDLE_CAPTION
        self.seq = SEQUENCE
        self.countdown_end = None
        self.manual_until = 0.0
        self.spin_vel = 0.0
        self.pitch = 0.0
        self.tilt_vel = 0.0
        self.pitch_axis = np.array([1.0, 0.0, 0.0])
        self.suppress_bg = False
        self.gestures_available = False
        self.flash_until = 0.0
        self.sweep_phase = None

        try:
            self.server.gui.configure_theme(dark_mode=True, control_layout="collapsible")
        except Exception:
            pass
        self.server.scene.set_up_direction("-y")  # VGGT uses OpenCV coords (y points down)
        self.world = self.server.scene.add_frame("/world", show_axes=False)

        gui = self.server.gui
        self.status = gui.add_markdown("Starting...")
        self.button = gui.add_button("Take photo", icon=viser.Icon.CAMERA, color="pink")
        self.button.on_click(lambda e: self.press(e.client))
        self.new_btn = gui.add_button("New photo", icon=viser.Icon.REFRESH)
        self.new_btn.on_click(lambda e: self.reset())

        with gui.add_folder("Look"):
            self.mode = gui.add_dropdown("Color", ("True color", "Glow", "Depth", "By camera"),
                                         initial_value="True color")
            self.conf = gui.add_slider("Drop low confidence %", min=0, max=95, step=5, initial_value=30)
            self.near = gui.add_slider("Keep nearest %", min=5, max=100, step=5, initial_value=100)
            self.count = gui.add_slider("Points shown", min=2000, max=500000, step=2000, initial_value=200000)
            self.size = gui.add_slider("Point size", min=0.002, max=0.1, step=0.002, initial_value=0.02)
            self.show_cams = gui.add_checkbox("Show cameras", initial_value=False)
        with gui.add_folder("Motion"):
            self.autorotate = gui.add_checkbox("Auto-rotate", initial_value=True)
            self.speed = gui.add_slider("Rotation speed (sec / turn)", min=8, max=90, step=1, initial_value=20)
            self.sweep = gui.add_slider("Sweep range (deg, 360 = full turns)", min=0, max=360, step=10,
                                        initial_value=90)
            self.sweep_center = gui.add_slider("Sweep center (deg, 0 = camera's view)", min=-180, max=180,
                                               step=5, initial_value=0)
            self.sweep_center.on_update(lambda _: setattr(self, "sweep_phase", None))
            self.zoom = gui.add_slider("Zoom (distance)", min=2.2, max=20, step=0.05, initial_value=3.5)
            # (closer than ~2.2 and the model covers the captions, which sit behind the 3D view)
            self.zoom.on_update(lambda _: [self._aim_client(c) for c in self.server.get_clients().values()])
            self.anim_points = gui.add_slider("Points in animation", min=5000, max=150000,
                                              step=5000, initial_value=40000)
        with gui.add_folder("Gestures"):
            self.gestures_on = gui.add_checkbox("Hand gestures", initial_value=True)
            self.sensitivity = gui.add_slider("Spin sensitivity", min=0.2, max=3.0, step=0.1, initial_value=1.0)
            self.glide = gui.add_slider("Glide after letting go (sec)", min=0.2, max=4.0, step=0.1,
                                        initial_value=0.7)
            self.reverse = gui.add_checkbox("Reverse spin", initial_value=False)
            self.reverse_tilt = gui.add_checkbox("Reverse tilt", initial_value=False)
            self.max_tilt = gui.add_slider("Max tilt (deg)", min=0, max=85, step=5, initial_value=80)
            self.show_inset = gui.add_checkbox("Show hand camera in corner", initial_value=True)
            self.countdown_s = gui.add_slider("Countdown (sec)", min=0, max=5, step=1, initial_value=3)
        self.feed_folder = gui.add_folder("Cameras", expand_by_default=False)
        self.feeds = []
        self.quit_btn = gui.add_button("Quit", color="red")
        self.quit_btn.on_click(lambda _: self.quit_requested.set())

        for ctrl in (self.mode, self.conf, self.near, self.count, self.size, self.show_cams):
            ctrl.on_update(lambda _: self._on_look_change())

        @self.server.on_client_connect
        def _(client):
            self.last_client = client
            if self.panel_hidden:                      # a screen that joins later stays clean too
                try:
                    self.server.gui.main_panel.minimize()
                except Exception:
                    pass
            if self.scene is not None:
                self._aim_client(client)

        self.set_caption(IDLE_CAPTION)
        threading.Thread(target=self._animate_loop, daemon=True).start()

    # ---------- small helpers
    def urls(self):
        urls = [f"http://localhost:{self.port}"]
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            urls.append(f"http://{s.getsockname()[0]}:{self.port}")
            s.close()
        except OSError:
            pass
        return urls

    def set_status(self, text):
        self.status.content = text

    def set_caption(self, text):
        """Caption text; the background (where it is drawn) is repainted by paint_background."""
        if text == self._caption:
            return
        self._caption = text
        self.set_status("**" + text.replace("\n", "  \u00b7  ") + "**")

    def paint_background(self, frame=None, ev=None):
        """Repaint the photobooth screen behind the 3D view (~15x per second, from the main loop).
        welcome (explanation + live mirror + countdown) -> developing (the explanation) -> explore."""
        if self.suppress_bg:
            return
        with self._lock:
            state = self.state
        w, h = self._canvas()
        if state == self.IDLE:
            img = self._screen_pose(frame, ev, w, h)
        elif state in (self.BUSY, self.SEQUENCE):
            img = self._screen_developing(ev, w, h, busy=(state == self.BUSY))
        else:
            img = self._screen_explore(frame, ev, w, h)
        self.server.scene.set_background_image(img, format="jpeg", jpeg_quality=92)

    # ---------- screen helpers
    def _layout(self, w, h):
        """Where the 3D window and the areas above and below it go. The model is drawn at the
        centre of the screen, so the window is centred on it."""
        k = w / 720 if h > w else h / 720          # layout is designed at 720 px wide/tall
        if h > w:   # vertical screen
            win = (int(40 * k), h // 2 - int(340 * k), w - int(40 * k), h // 2 + int(340 * k))
        else:
            win = (int(w * 0.25), int(100 * k), int(w * 0.75), h - int(205 * k))   # room for 2 chip rows
        return {"win": win, "top": (0, 0, w, win[1]), "below": (0, win[3], w, h)}

    def _asset(self, name, box_w, box_h):
        """assets/<name>.png scaled to fit a box (RGBA), or None if the file isn't there."""
        from PIL import Image
        key = (name, box_w, box_h)
        if key not in self._assets:
            path = os.path.join(HERE, "assets", f"{name}.png")
            img = None
            if os.path.exists(path):
                try:
                    src = Image.open(path).convert("RGBA")
                    k = min(box_w / src.width, box_h / src.height)
                    img = src.resize((max(1, int(src.width * k)), max(1, int(src.height * k))), Image.LANCZOS)
                except Exception as e:
                    print(f"Could not load {path}: {e}")
            self._assets[key] = img
        return self._assets[key]

    def _place(self, canvas, draw, name, box, label=None):
        """Paste assets/<name>.png centred in box, or draw a dashed placeholder with a label."""
        x0, y0, x1, y1 = box
        img = self._asset(name, int(x1 - x0), int(y1 - y0)) if name else None
        if img is not None:
            canvas.alpha_composite(img, (int(x0 + (x1 - x0 - img.width) / 2), int(y0 + (y1 - y0 - img.height) / 2)))
            return
        self._dashed(draw, box, UI["dash"], 3)
        draw.text(((x0 + x1) / 2, (y0 + y1) / 2), label or name, font=self.type.body(20, 600),
                  fill=UI["muted"], anchor="mm")

    @staticmethod
    def _dashed(draw, box, color, width, dash=14, gap=10):
        x0, y0, x1, y1 = box
        for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
            length = math.hypot(bx - ax, by - ay)
            n = int(length // (dash + gap)) + 1
            for i in range(n):
                t0, t1 = i * (dash + gap) / length, min((i * (dash + gap) + dash) / length, 1.0)
                draw.line([(ax + (bx - ax) * t0, ay + (by - ay) * t0), (ax + (bx - ax) * t1, ay + (by - ay) * t1)],
                          fill=color, width=width)

    # ---------- typesetting: every line sits on a baseline taken from the font's own metrics,
    # so lines in a row line up no matter which letters they contain (no per-string bounding boxes)
    def _text_block(self, draw, text, top, font, fill, x0, x1, align="center", line_gap=1.2):
        """Word-wrapped text between x0 and x1, starting at `top`. Returns the y just below it."""
        lines = self._wrap(draw, text, font, x1 - x0)
        ascent, descent = font.getmetrics()
        step = int(font.size * line_gap)
        x, anchor = {"center": ((x0 + x1) / 2, "ms"), "left": (x0, "ls"), "right": (x1, "rs")}[align]
        for i, line in enumerate(lines):
            draw.text((x, top + ascent + i * step), line, font=font, fill=fill, anchor=anchor)
        return top + ascent + descent + (len(lines) - 1) * step

    def _center_text(self, draw, text, top, font, fill, w, max_w=None, line_gap=1.2):
        """Centred, word-wrapped text across the screen, starting at `top`; returns the y below it."""
        mw = max_w or (w - 80)
        return self._text_block(draw, text, top, font, fill, (w - mw) / 2, (w + mw) / 2, "center", line_gap)

    def _pill(self, canvas, d, box, label, font, icon_kind=None, icon_h=0, level=0.0, k=1.0,
              fill=None, active=None):
        """A rounded button-like label: icon + text centred as one unit, filling with `active` as level goes 0 -> 1."""
        x0, y0, x1, y1 = [int(v) for v in box]
        r, bw = RADIUS(k), LINE(k)
        fill, active = fill or UI["white"], active or UI["coral"]
        d.rounded_rectangle((x0, y0, x1, y1), radius=r, fill=fill, outline=UI["plum"], width=bw)
        if level > 0:
            d.rounded_rectangle((x0, y0, x0 + max(2 * r, int((x1 - x0) * min(level, 1.0))), y1), radius=r,
                                fill=active, outline=UI["plum"], width=bw)
        icon = self._icon(icon_kind, icon_h, dark=True) if icon_kind else None
        gap = int(14 * k) if icon else 0
        tw = d.textlength(label, font=font)
        total = (icon.width + gap if icon else 0) + tw
        x = (x0 + x1 - total) / 2
        cy = (y0 + y1) / 2
        if icon:
            canvas.alpha_composite(icon, (int(x), int(cy - icon.height / 2)))
            x += icon.width + gap
        d.text((x, cy), label, font=font, fill=UI["plum"], anchor="lm")

    def _paste_np(self, canvas, arr_bgr, box, radius, border=None):
        """Paste a camera image (BGR numpy, already sized to box) with rounded corners."""
        from PIL import Image, ImageDraw
        x0, y0, x1, y1 = [int(v) for v in box]
        tile = Image.fromarray(cv2.cvtColor(arr_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        mask = Image.new("L", tile.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, tile.width - 1, tile.height - 1), radius=radius, fill=255)
        canvas.paste(tile, (x0, y0), mask)
        if border:
            ImageDraw.Draw(canvas).rounded_rectangle((x0, y0, x1, y1), radius=radius, outline=border[0], width=border[1])

    def _mirror(self, frame, ev, mw, mh):
        """The camera image cropped to mw x mh, mirrored, with the hand's tracking dots on it."""
        img, (s, x0, y0, fw, fh) = self._fit_mirror(frame, mw, mh)
        aspect = fw / fh
        to_px = lambda p: (int(p[0] / aspect * fw * s - x0), int(p[1] * fh * s - y0))
        self._draw_hand(img, ev, to_px)
        return img

    def _new_canvas(self, w, h, bg):
        from PIL import Image, ImageDraw
        canvas = Image.new("RGBA", (w, h), bg + (255,))
        return canvas, ImageDraw.Draw(canvas)

    GESTURE_GUIDE = [("pinch", "Pinch & hold", "take the photo"),
                     ("grab", "Fist & move", "turn yourself"),
                     ("zoom", "Two fists", "pull apart to zoom"),
                     ("wave", "Wave", "start over")]

    def _gesture_card(self, canvas, d, box, cols, k):
        """White card with the four gestures in a grid; every cell has the same structure:
        icon centred in a fixed-height slot, then title and subtitle on shared baselines."""
        x0, y0, x1, y1 = box
        d.rounded_rectangle(box, radius=RADIUS(k), fill=UI["white"], outline=UI["plum"], width=LINE(k))
        rows = math.ceil(len(self.GESTURE_GUIDE) / cols)
        cw, rh = (x1 - x0) / cols, (y1 - y0) / rows
        tf, sf = self.type.body(int(19 * k), 600), self.type.body(int(16 * k), 400)
        icon_h = int(56 * k)
        block = icon_h + int(12 * k) + tf.size + int(6 * k) + sf.size      # height of one cell's content
        for i, (kind, title, sub) in enumerate(self.GESTURE_GUIDE):
            r, c = divmod(i, cols)
            cx = x0 + c * cw + cw / 2
            top = y0 + r * rh + (rh - block) / 2
            icon = self._icon(kind, icon_h, dark=True)
            canvas.alpha_composite(icon, (int(cx - icon.width / 2), int(top)))
            base1 = top + icon_h + int(12 * k) + tf.getmetrics()[0]
            d.text((cx, base1), title, font=tf, fill=UI["plum"], anchor="ms")
            d.text((cx, base1 + int(6 * k) + sf.getmetrics()[0]), sub, font=sf, fill=UI["muted"], anchor="ms")
            if c > 0:                                    # thin divider between columns
                lx = x0 + c * cw
                d.line((lx, y0 + r * rh + int(22 * k), lx, y0 + (r + 1) * rh - int(22 * k)), fill=UI["pink"],
                       width=max(2, int(2 * k)))
            if r > 0 and c == 0:
                ly = y0 + r * rh
                d.line((x0 + int(22 * k), ly, x1 - int(22 * k), ly), fill=UI["pink"], width=max(2, int(2 * k)))

    # ---------- 1 · welcome: what this is, the live mirror, the gestures, the countdown
    def _screen_pose(self, frame, ev, w, h):
        canvas, d = self._new_canvas(w, h, UI["yellow"])
        portrait = h > w
        k = w / 720 if portrait else h / 720
        counting = self.countdown_end is not None
        gest = self.gestures_available and self.gestures_on.value
        title_f = self.type.display(int(62 * k if portrait else 54 * k), 700)
        sub_f = self.type.body(int(25 * k if portrait else 23 * k), 600)
        title, sub = "Take a 3D picture", "Strike a pose. A machine rebuilds you in 3D from a single photo."
        if portrait:
            m = int(56 * k)
            y = self._center_text(d, title, int(64 * k), title_f, UI["plum"], w)
            y = self._center_text(d, sub, y + int(14 * k), sub_f, UI["plum"], w, max_w=int(560 * k), line_gap=1.35)
            frame_box = (m, y + int(30 * k), w - m, y + int(30 * k) + int(590 * k))
            card_box = (m, frame_box[3] + int(30 * k), w - m, frame_box[3] + int(30 * k) + int(160 * k))
            pill_y = card_box[3] + int(30 * k)
            col = (0, w)
            cols = 4
        else:
            m = int(56 * k)
            frame_box = (m, m, m + int(660 * k), h - m)
            rx0, rx1 = frame_box[2] + int(60 * k), w - m
            y = self._text_block(d, title, int(70 * k), title_f, UI["plum"], rx0, rx1, "left")
            y = self._text_block(d, sub, y + int(14 * k), sub_f, UI["plum"], rx0, rx1, "left", 1.35)
            card_box = (rx0, y + int(30 * k), rx1, y + int(30 * k) + int(250 * k))
            pill_y = card_box[3] + int(30 * k)
            col = (rx0, rx1)
            cols = 2
        # mirror in a coral frame; the flower tucks behind its top-right corner, the camera sits on the bottom-left
        fx0, fy0, fx1, fy1 = frame_box
        self._place(canvas, d, "flower", (fx1 - int(110 * k), fy0 - int(26 * k), fx1 + int(50 * k), fy0 + int(150 * k)))
        d.rectangle(frame_box, fill=UI["white"], outline=UI["plum"], width=LINE(k))
        inner = (fx0 + int(14 * k), fy0 + int(14 * k), fx1 - int(14 * k), fy1 - int(14 * k))
        if frame is not None:
            self._paste_np(canvas, self._mirror(frame, ev, inner[2] - inner[0], inner[3] - inner[1]), inner, 0)
        else:
            d.rounded_rectangle(inner, radius=RADIUS(k), fill=UI["window"])
        self._place(canvas, d, "camera", (fx0 - int(34 * k), fy1 - int(150 * k), fx0 + int(126 * k), fy1 + int(14 * k)))
        if counting:                                  # the number in a round badge, centred on the mirror
            n = str(max(1, math.ceil(self.countdown_end - time.time())))
            cx, cy, r = (inner[0] + inner[2]) / 2, (inner[1] + inner[3]) / 2, int(120 * k)
            d.rectangle((cx - r, cy - r, cx + r, cy + r), fill=UI["coral"])
            d.text((cx, cy), n, font=self.type.display(int(190 * k)), fill=UI["ink"], anchor="mm")
        self._gesture_card(canvas, d, card_box, cols, k)
        # the call to action
        if counting:
            label, kind, level = "Hold still · wave to cancel", "wave", self._chip_level(ev, "wave")
        elif gest:
            label, kind, level = "Pinch and hold to take your photo", "pinch", self._chip_level(ev, "pinch")
        else:
            label, kind, level = NO_GESTURE_HINT["idle"], None, 0.0
        avail = col[1] - col[0] - (2 * m if portrait else 0)
        size = int(28 * k)
        while True:
            pf = self.type.body(int(size * 0.9), 500)
            pw = d.textlength(label, font=pf) + (int(70 * k) if kind else 0) + int(80 * k)
            if pw <= avail or size <= 14:
                break
            size -= 1
        pcx = (col[0] + col[1]) / 2
        self._pill(canvas, d, (pcx - pw / 2, pill_y, pcx + pw / 2, pill_y + int(84 * k)), label, pf,
                   kind, int(56 * k), level, k)
        foot = self.type.body(int(17 * k), 600)
        if portrait:
            d.text((w / 2, h - int(34 * k)), "VGGT Photobooth · ARTT 479A", font=foot, fill=UI["muted"], anchor="ms")
        else:
            d.text((col[1], h - m), "VGGT Photobooth · ARTT 479A", font=foot, fill=UI["muted"], anchor="rs")
        return np.asarray(canvas.convert("RGB"))

    # ---------- 2 · developing: the explanation, with a film strip that fills in stage by stage
    def _screen_developing(self, ev, w, h, busy=False):
        canvas, d = self._new_canvas(w, h, UI["pink"])
        portrait = h > w
        k = w / 720 if portrait else h / 720
        L = self._layout(w, h)
        x0, y0, x1, y1 = L["win"]
        if portrait:                                  # a shorter window leaves room for the caption above
            y0, y1 = h // 2 - int(300 * k), h // 2 + int(300 * k)
        stages = [st for st, _, _ in self.seq] if self.seq else [st for st, _, _ in SEQUENCE]
        current = None if busy else self.seq_stage
        cur_i = stages.index(current) if current in stages else -1
        if busy or current not in STAGE_UI:
            title, sub = "Building you in 3D", "This takes a few seconds."
        else:
            title, sub = f"Step {cur_i + 1} · {STAGE_UI[current][1]}", STAGE_UI[current][2]
        head_f = self.type.display(int(50 * k if portrait else 34 * k), 700)
        tf, sf = self.type.display(int(30 * k), 600), self.type.body(int(23 * k if portrait else 20 * k), 600)
        if portrait:
            hy = self._center_text(d, "Developing your photo…", int(56 * k), head_f, UI["plum"], w)
            # caption card: title + description, left-aligned on a shared margin
            pad = int(26 * k)
            lines = self._wrap(d, sub, sf, x1 - x0 - 2 * pad)
            ch = pad * 2 + tf.getmetrics()[0] + tf.getmetrics()[1] + int(10 * k) + len(lines) * int(sf.size * 1.35)
            cy0 = min(hy + int(24 * k), y0 - ch - int(24 * k))
            d.rounded_rectangle((x0, cy0, x1, cy0 + ch), radius=RADIUS(k), fill=UI["yellow"], outline=UI["plum"],
                                width=LINE(k))
            ty = self._text_block(d, title, cy0 + pad, tf, UI["plum"], x0 + pad, x1 - pad, "left")
            self._text_block(d, sub, ty + int(10 * k), sf, UI["plum"], x0 + pad, x1 - pad, "left", 1.35)
        else:
            hy = self._center_text(d, "Developing your photo…", int(12 * k), head_f, UI["plum"], w)
            self._center_text(d, f"{title}: {sub}", hy + int(2 * k), sf, UI["plum"], w, max_w=w - int(120 * k))
        d.rectangle((x0 - int(12 * k), y0 - int(12 * k), x1 + int(12 * k), y1 + int(12 * k)), fill=UI["white"],
                    outline=UI["plum"], width=LINE(k))
        d.rectangle((x0, y0, x1, y1), fill=UI["window"])
        # film strip: equal cells, labels centred on one shared middle line
        sy0 = y1 + int(20 * k if portrait else 10 * k)
        sh = int(76 * k if portrait else 58 * k)
        d.rounded_rectangle((x0, sy0, x1, sy0 + sh), radius=RADIUS(k), fill=UI["ink"])
        n, gap = len(stages), int(10 * k)
        cw = (x1 - x0 - gap * (n + 1)) / n
        f = self.type.body(int(20 * k), 500)
        for i, st in enumerate(stages):
            cx0 = x0 + gap + i * (cw + gap)
            box = (cx0, sy0 + gap, cx0 + cw, sy0 + sh - gap)
            if i < cur_i:
                fill, ink = UI["yellow"], UI["ink"]
            elif i == cur_i:
                fill, ink = UI["coral"], UI["ink"]
            else:
                fill, ink = UI["muted"], UI["pink"]
            d.rounded_rectangle(box, radius=RADIUS(k), fill=fill)
            label = f"{i + 1}  {STAGE_UI[st][0]}"
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if i < cur_i:                       # a drawn check mark (no font needed), after the label
                tw, c = d.textlength(label, font=f), int(8 * k)
                cx -= (c * 2 + int(12 * k)) / 2
                bx = cx + tw / 2 + int(12 * k)
                d.line([(bx, cy), (bx + c * 0.7, cy + c * 0.7), (bx + c * 2, cy - c * 0.8)], fill=ink,
                       width=LINE(k), joint="curve")
            d.text((cx, cy), label, font=f, fill=ink, anchor="mm")
        if not busy and self.gestures_available and self.gestures_on.value:
            self._draw_chips(canvas, CHIPS["sequence"], ev, w, h, bottom=int(36 * k) if portrait else int(8 * k))
        return np.asarray(canvas.convert("RGB"))

    # ---------- 3 · explore: turn, tilt, zoom, save angles
    def _screen_explore(self, frame, ev, w, h):
        canvas, d = self._new_canvas(w, h, UI["yellow"])
        portrait = h > w
        k = w / 720 if portrait else h / 720
        L = self._layout(w, h)
        x0, y0, x1, y1 = L["win"]
        # header: title on the left, hand camera on the right, both inside the space above the window
        iw, ih = int(220 * k), int(124 * k)
        m = int(40 * k) if portrait else int(30 * k)
        title_f = self.type.display(int(52 * k if portrait else 40 * k), 700)
        if portrait:
            iy = max(m, (y0 - ih) // 2)
            ix = w - iw - m
            asc, desc = title_f.getmetrics()
            step = int(title_f.size * 1.08)
            top = iy + (ih - (asc + desc + step)) / 2          # two lines, centred on the inset
            d.text((m, top + asc), "Find your", font=title_f, fill=UI["plum"], anchor="ls")
            d.text((m, top + asc + step), "best angles", font=title_f, fill=UI["plum"], anchor="ls")
        else:
            iy, ix = m, w - iw - m
            self._text_block(d, "Find your best angles", m, title_f, UI["plum"], m, x0 - int(20 * k), "left", 1.08)
        if self.show_inset.value and frame is not None:
            self._paste_np(canvas, self._mirror(frame, ev, iw, ih), (ix, iy, ix + iw, iy + ih), 0,
                           border=(UI["plum"], max(3, int(3 * k))))
        d.rectangle((x0 - int(12 * k), y0 - int(12 * k), x1 + int(12 * k), y1 + int(12 * k)), fill=UI["white"],
                    outline=UI["plum"], width=LINE(k))
        d.rectangle((x0, y0, x1, y1), fill=UI["window"])
        if time.time() < self.flash_until:                       # "Saved" tab on the window's top edge
            f = self.type.body(int(22 * k), 600)
            tw, th = d.textlength("Saved", font=f) + int(48 * k), int(50 * k)
            tx, ty = (w - tw) / 2, y0 - th / 2
            d.rounded_rectangle((tx, ty, tx + tw, ty + th), radius=RADIUS(k), fill=UI["coral"], outline=UI["plum"],
                                width=LINE(k))
            d.text((w / 2, ty + th / 2), "Saved", font=f, fill=UI["plum"], anchor="mm")
        if self.gestures_available and self.gestures_on.value:
            self._draw_chips(canvas, CHIPS["orbit"], ev, w, h, bottom=int(40 * k) if portrait else int(8 * k))
        else:
            self._center_text(d, NO_GESTURE_HINT["orbit"], h - int(110 * k), self.type.body(int(26 * k), 700), UI["plum"], w)
        return np.asarray(canvas.convert("RGB"))

    @staticmethod
    def _fit_mirror(frame, w, h):
        fh, fw = frame.shape[:2]
        s = max(w / fw, h / fh)
        f = cv2.resize(frame, (int(fw * s), int(fh * s)))
        y0, x0 = (f.shape[0] - h) // 2, (f.shape[1] - w) // 2
        return cv2.flip(f[y0:y0 + h, x0:x0 + w], 1), (s, x0, y0, fw, fh)

    @staticmethod
    def _draw_hand(img, ev, to_px):
        """Draw tracking dots for every hand (and a filling ring while pinching) onto img."""
        if ev is None or ev.get("pts") is None:
            return
        bones = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 13),
                 (13, 17), (0, 17), (9, 10), (10, 11), (11, 12), (13, 14), (14, 15), (15, 16),
                 (17, 18), (18, 19), (19, 20)]
        active = ev.get("grabbing") or ev.get("zooming")
        for hand_i, hand in enumerate([ev["pts"]] + list(ev.get("others", []))):
            pts = [to_px(p) for p in hand]
            for a, b in bones:
                cv2.line(img, pts[a], pts[b], (150, 150, 150), 2, cv2.LINE_AA)
            dot = COLORS_BGR["grab"] if (ev.get("zooming") or (hand_i == 0 and active)) else COLORS_BGR["hand"]
            for p in pts:
                cv2.circle(img, p, 4, dot, -1, cv2.LINE_AA)
            if ev.get("zooming") or (hand_i == 0 and ev.get("grabbing")):   # filled palm = holding it
                palm = np.mean([pts[i] for i in (0, 5, 9, 13, 17)], axis=0).astype(int)
                cv2.circle(img, tuple(palm), 18, COLORS_BGR["grab"], -1, cv2.LINE_AA)
            elif hand_i == 0 and ev.get("pointing"):             # pointing: highlight the fingertip
                cv2.circle(img, pts[8], 12, COLORS_BGR["point"], 3, cv2.LINE_AA)
            elif hand_i == 0 and ev.get("wave_progress", 0) > 0:  # waving: ring fills per turn
                palm = np.mean([pts[i] for i in (0, 5, 9, 13, 17)], axis=0).astype(int)
                cv2.ellipse(img, tuple(palm), (34, 34), -90, 0, 360 * min(ev["wave_progress"], 1),
                            COLORS_BGR["point"], 4, cv2.LINE_AA)
            elif hand_i == 0:
                color = COLORS_BGR["pinch"] if ev["pinching"] else COLORS_BGR["hand"]
                cv2.line(img, pts[4], pts[8], color, 3, cv2.LINE_AA)
                if ev["progress"] > 0:
                    mid = ((pts[4][0] + pts[8][0]) // 2, (pts[4][1] + pts[8][1]) // 2)
                    cv2.ellipse(img, mid, (26, 26), -90, 0, 360 * ev["progress"],
                                COLORS_BGR["ring"], 4, cv2.LINE_AA)

    @staticmethod
    def _chip_level(ev, key):
        """How 'lit' a chip is (0..1) given what the hand is doing right now."""
        if ev is None or key is None:
            return 0.0
        if key == "pinch":
            return float(ev.get("progress", 0.0)) if ev.get("pinching") else 0.0
        if key == "grab":
            return 1.0 if ev.get("grabbing") and not ev.get("zooming") else 0.0
        if key == "zoom":
            return 1.0 if ev.get("zooming") else 0.0
        if key == "wave":
            return min(float(ev.get("wave_progress", 0.0)), 1.0)
        return 0.0

    def _canvas(self):
        """Background size: portrait for tall screens, landscape otherwise.
        viser stretches the background to the window, so it must match the window's shape."""
        mode = self.layout_mode
        if mode == "auto":
            aspect = None
            try:
                aspect = float(self.last_client.camera.aspect) if self.last_client else None
            except Exception:
                pass
            mode = "portrait" if (aspect is not None and aspect < 0.9) else "landscape"
        return (1080, 1920) if mode == "portrait" else (1920, 1080)   # full HD, so text stays sharp

    @staticmethod
    def _wrap(draw, text, font, max_w):
        """Split text into lines that fit max_w (keeps explicit line breaks)."""
        lines = []
        for para in text.split("\n"):
            words, line = para.split(), ""
            for word in words:
                trial = (line + " " + word).strip()
                if line and draw.textbbox((0, 0), trial, font=font)[2] > max_w:
                    lines.append(line)
                    line = word
                else:
                    line = trial
            lines.append(line)
        return [l for l in lines if l]

    def _draw_block(self, draw, text, y, size, fill, w, max_w=None, light=False, upward=False):
        """Centered, word-wrapped text. Draws down from y (or up from y if upward=True);
        returns the y just past the block."""
        f = self.type.font(size, light=light)
        lines = self._wrap(draw, text, f, max_w or (w - 80))
        line_h = int(size * 1.25)
        if upward:
            y -= line_h * len(lines)
        start = y
        for line in lines:
            box = draw.textbbox((0, 0), line, font=f)
            x = (w - (box[2] - box[0])) / 2 - box[0]
            draw.text((x + 2, y - box[1] + 2), line, font=f, fill=(0, 0, 0, 150))
            draw.text((x, y - box[1]), line, font=f, fill=fill)
            y += line_h
        return start if upward else y

    def _icon(self, kind, height, dark=False):
        key = (kind, height, dark)
        if key not in self._icons:
            self._icons[key] = gesture_icon(kind, height, dark)
        return self._icons[key]

    def _draw_chips(self, overlay, chips, ev, w, h, bottom=36):
        """Gesture prompts along the bottom as an even grid: every chip the same width, icon + label
        centred in it. One row if they all fit, otherwise two columns. Returns the top y of the chips."""
        from PIL import ImageDraw
        if not chips:
            return h - bottom
        draw = ImageDraw.Draw(overlay)
        k = w / 720 if h > w else h / 720
        size, ch, gap, icon_h = int(26 * k), int(72 * k), int(14 * k), int(52 * k)
        max_row = w - int(60 * k)
        n = len(chips)
        while True:
            f = self.type.body(size, 700)
            inner = max(draw.textlength(label, font=f) + self._icon(kind, icon_h, dark=True).width + int(14 * k)
                        for kind, label, _ in chips)
            cw = inner + int(64 * k)
            cols = n if n * cw + (n - 1) * gap <= max_row else min(n, 2)    # never a single tall column
            if cols * cw + (cols - 1) * gap <= max_row or size <= 14:
                break
            size, icon_h = size - 2, icon_h - 3
        rows = math.ceil(n / cols)
        top = h - bottom - rows * ch - (rows - 1) * gap
        for i, (kind, label, key) in enumerate(chips):
            r, c = divmod(i, cols)
            in_row = min(cols, n - r * cols)
            x = (w - (in_row * cw + (in_row - 1) * gap)) / 2 + c * (cw + gap)
            y = top + r * (ch + gap)
            self._pill(overlay, draw, (x, y, x + cw, y + ch), label, f, kind, icon_h, self._chip_level(ev, key), k)
        return top

    def add_camera_feeds(self, names):
        with self.feed_folder:
            blank = np.zeros((90, 160, 3), np.uint8)
            self.feeds = [self.server.gui.add_image(blank, label=n, format="jpeg", jpeg_quality=70)
                          for n in names]

    def update_feeds(self, frames, width=320):
        for handle, f in zip(self.feeds, frames):
            if f is not None:
                h = int(f.shape[0] * width / f.shape[1])
                handle.image = cv2.cvtColor(cv2.resize(f, (width, h)), cv2.COLOR_BGR2RGB)

    # ---------- the one button
    def press(self, client=None):
        if client is not None:
            self.last_client = client
        with self._lock:
            state = self.state
        if state == self.IDLE and self.attract:
            self.leave_attract()
        elif state == self.IDLE:
            if self.countdown_end is None:
                secs = float(self.countdown_s.value)
                if secs <= 0:
                    self.capture_requested.set()
                else:
                    self.countdown_end = time.time() + secs
        elif state == self.SEQUENCE:
            self._enter_orbit()
        elif state == self.ORBIT:
            threading.Thread(target=self.save_angle, args=(client,), daemon=True).start()

    def _apply_rotation(self):
        """Spin around the subject's vertical axis, then tilt around the screen's horizontal
        axis, so 'up' always means up from where the viewer is looking."""
        tilt = vtf.SO3.exp(self.pitch_axis * self.pitch)
        self.world.wxyz = (tilt @ vtf.SO3.from_y_radians(self.angle)).wxyz

    def _auto_step(self, dt, scale=1.0):
        """Auto-rotate. Sweeps back and forth across the front (easing at each end) instead of
        spending half its time on the empty back; 360 on the slider = full turns as before."""
        omega = 2 * np.pi / max(self.speed.value, 1) * scale
        rng = float(self.sweep.value)
        if rng >= 359:
            self.angle += dt * omega
            return
        A = np.radians(rng) / 2
        c = np.radians(self.sweep_center.value)             # middle of the sweep
        a = (self.angle - c + np.pi) % (2 * np.pi) - np.pi  # angle from the middle, -180..180 deg
        if self.sweep_phase is None:
            if abs(a) > A or A < 1e-3:                      # facing away: come round to the front
                step = min(dt * omega, max(abs(a) - A, 0.0))
                a = a - np.sign(a) * step
                if A < 1e-3 or step < 1e-6:
                    a = float(np.clip(a, -A, A))
                    if A >= 1e-3:
                        self.sweep_phase = math.asin(a / A)
                self.angle = c + a
                return
            self.sweep_phase = math.asin(a / A)
        self.sweep_phase += dt * omega / A
        self.angle = c + A * math.sin(self.sweep_phase)

    def _clamp_pitch(self):
        lim = np.radians(self.max_tilt.value)
        self.pitch = float(np.clip(self.pitch, -lim, lim))

    def set_panel(self, hidden):
        if hidden != self.panel_hidden:
            self.toggle_panel()

    def start_over(self):
        """Wave goodbye: cancel a countdown, or go back to the attract screen for the next person."""
        with self._lock:
            state = self.state
        if state == self.IDLE and self.countdown_end is not None:
            self.countdown_end = None
        elif state in (self.SEQUENCE, self.ORBIT) or (state == self.IDLE and not self.attract):
            self.reset()

    def leave_attract(self):
        self.attract = False
        self.hand_frames = 0
        self.last_hand = time.time()

    def note_hand(self, seen, now):
        """Called every tracked frame: a raised hand leaves the attract screen; nobody around
        for a while returns to it."""
        if seen:
            self.last_hand = now
            self.hand_frames += 1
            # ~1/4 s of hand, and not the hand that just waved goodbye (ignored for 2.5 s)
            if self.state == self.IDLE and self.attract and self.hand_frames >= 8 \
                    and now - self.attract_since > 2.5:
                self.leave_attract()
            return
        self.hand_frames = 0
        idle = now - self.last_hand
        if self.state == self.ORBIT and idle > ORBIT_IDLE_SECS:
            self.reset()

    def toggle_panel(self):
        """Hide / show viser's side panel (point-and-flick, or 'h' in the terminal)."""
        self.panel_hidden = not self.panel_hidden
        try:
            if self.panel_hidden:
                self.server.gui.main_panel.minimize()
            else:
                self.server.gui.main_panel.expand()
        except Exception as e:
            print(f"Could not toggle the panel: {e}")

    def zoom_by(self, factor):
        """Two-fist zoom: scale the viewing distance (factor < 1 = closer)."""
        if factor == 1.0 or self.scene is None or self.state == self.IDLE:
            return
        z = float(np.clip(self.zoom.value * factor, self.zoom.min, self.zoom.max))
        self.zoom.value = z
        self.manual_until = time.time() + 3.0
        for c in self.server.get_clients().values():
            self._aim_client(c)

    def tick_countdown(self):
        """Called from the main loop: fire the capture when the countdown runs out."""
        if self.countdown_end is not None and time.time() >= self.countdown_end:
            self.countdown_end = None
            self.capture_requested.set()

    def rotate_by(self, spin, tilt=0.0):
        """Manual turn from a gesture; pauses auto-rotate for a few seconds."""
        with self._lock:
            if self.state != self.ORBIT or (spin == 0 and tilt == 0):
                return
            self.angle += spin
            self.pitch += tilt
            self._clamp_pitch()
            self.spin_vel = self.tilt_vel = 0.0             # holding it stops any glide
            self.sweep_phase = None
            self._apply_rotation()
            self.manual_until = time.time() + 3.0

    def fling(self, vel):
        """Let go: keep the hand's spin and tilt speed and glide to a stop."""
        with self._lock:
            if self.state != self.ORBIT:
                return
            self.spin_vel = float(np.clip(vel[0], -4 * np.pi, 4 * np.pi))
            self.tilt_vel = float(np.clip(vel[1], -2 * np.pi, 2 * np.pi))
            self.sweep_phase = None
            self.manual_until = time.time() + 3.0

    def reset(self):
        with self._lock:
            self.state = self.IDLE
            self.world.visible = False
            self.countdown_end = None
            self.attract = False
            self.attract_since = time.time()
            self.hand_frames = 0
            self.seq_stage = None
        self.button.label = "Take photo"
        self._caption = None
        self.set_caption(IDLE_CAPTION)

    # ---------- showing a result
    def start_busy(self):
        with self._lock:
            self.state = self.BUSY
        self.button.label = "Working..."
        self.set_caption("Reconstructing...")

    def show(self, res, shot_dir, animate=True):
        scene = Scene(res)
        with self._lock:
            self.scene = scene
            self.shot_dir = shot_dir
            self.n_saved = 0
            self.keep = scene.mask(self.conf.value, self.near.value)
            self.center, self.scale = scene.normalization(self.keep)
            self.keep = self._clip_room(self.keep)
            idx = np.flatnonzero(self.keep)
            n = min(int(self.anim_points.value), len(idx))
            self.anim_idx = np.random.default_rng(0).choice(idx, n, replace=False)
            self.angle = 0.0
            self.pitch = self.spin_vel = self.tilt_vel = 0.0
            self.sweep_phase = None
            self.world.wxyz = (1.0, 0.0, 0.0, 0.0)
            self.world.visible = True
            self._last_sent = None
            self._draw_cameras(with_images=False)
            # 'merge' only makes sense with more than one camera
            self.seq = SEQUENCE if scene.S > 1 else [x for x in SEQUENCE if x[0] != "merge"]
        self.zoom.value = self.fit_distance()         # start with you sized to the window
        for client in self.server.get_clients().values():
            self._aim_client(client)
        if animate:
            with self._lock:
                self.state = self.SEQUENCE
                self.seq_t0 = time.time()
            self.button.label = "Skip"
        else:
            self._enter_orbit()

    def _clip_room(self, keep):
        """Drop points far from the subject (the wall behind you). When the view turns sideways
        they would swing right past the lens and show up as huge blurry dots."""
        idx = np.flatnonzero(keep)
        r = np.linalg.norm(self.scene.positions(idx, 1.0, self.center, self.scale), axis=1)
        keep = keep.copy()
        keep[idx[r > CLIP_RADIUS]] = False
        return keep

    def fit_distance(self):
        """Viewing distance that makes FIT_RADIUS fill the painted window, not the whole screen."""
        w, h = self._canvas()
        x0, y0, x1, y1 = self._layout(w, h)["win"]
        t = np.tan(np.radians(VIEW_FOV_DEG) / 2)
        frac = min((y1 - y0) / h, (x1 - x0) / w * (w / h))   # window height, or width if narrower
        return float(np.clip(FIT_RADIUS / (t * frac * 0.92), self.zoom.min, self.zoom.max))

    def _aim_client(self, client):
        """Point the viewer from roughly where the first camera stood, at the subject."""
        if self.scene is None:
            return
        direction = self.scene.cam_centers[0] - self.center   # from you toward the first camera
        n = np.linalg.norm(direction)
        direction = direction / n if n > 1e-6 else np.array([0.0, 0.0, -1.0])
        pos = direction * float(self.zoom.value)
        right = np.cross(-direction, np.array([0.0, -1.0, 0.0]))    # screen-horizontal axis
        if np.linalg.norm(right) > 1e-6:
            self.pitch_axis = right / np.linalg.norm(right)
        try:
            client.camera.fov = float(np.radians(VIEW_FOV_DEG))
            client.camera.up_direction = (0.0, -1.0, 0.0)
            client.camera.position = tuple(pos)
            client.camera.look_at = (0.0, 0.0, 0.0)
        except Exception:
            pass

    def _enter_orbit(self):
        with self._lock:
            if self.scene is None:
                return
            self.state = self.ORBIT
            self.seq_stage = None
            self._draw_static()
        self.button.label = "Take this angle"
        self.set_caption(ORBIT_CAPTION)

    def _on_look_change(self):
        with self._lock:
            if self.scene is None or self.state != self.ORBIT:
                return
            self.keep = self.scene.mask(self.conf.value, self.near.value)
            self.center, self.scale = self.scene.normalization(self.keep)
            self.keep = self._clip_room(self.keep)
            self._draw_static()

    def _colors_for_mode(self, idx):
        s, mode = self.scene, self.mode.value
        c = s.color[idx]
        if mode == "Glow":
            lum = (c.astype(np.float32) / 255.0) @ np.array([0.299, 0.587, 0.114])
            return (np.clip(GLOW_TINT * (0.35 + 0.9 * lum[:, None]), 0, 1) * 255).astype(np.uint8)
        if mode == "Depth":
            return s.depth_gray[idx]
        if mode == "By camera":
            return s.tint[idx]
        return c

    def _draw_static(self):
        s = self.scene
        idx = np.flatnonzero(self.keep)
        n = min(int(self.count.value), len(idx))
        idx = np.random.default_rng(0).choice(idx, n, replace=False)
        self.server.scene.add_point_cloud(
            "/world/points", points=s.positions(idx, 1.0, self.center, self.scale),
            colors=self._colors_for_mode(idx), point_size=float(self.size.value), point_shape="circle")
        self._draw_cameras(with_images=True, visible=self.show_cams.value)

    def _draw_cameras(self, with_images, visible=True):
        for h in self.cam_handles:
            h.remove()
        self.cam_handles = []
        if not visible:
            return
        s, res = self.scene, self.scene.res
        _, H, W, _ = res["images"].shape
        for i in range(s.S):
            fy = res["intrinsics"][i][1, 1]
            h = self.server.scene.add_camera_frustum(
                f"/world/cameras/cam{i}", fov=float(2 * np.arctan(H / (2 * fy))), aspect=W / H,
                scale=0.4, line_width=1.0, color=tuple(int(x) for x in Scene.CAM_TINTS[i % 5]),
                wxyz=vtf.SO3.from_matrix(s.cam_R_wc[i]).wxyz,
                position=(s.cam_centers[i] - self.center) / self.scale,
                image=res["images"][i][::4, ::4] if with_images else None)
            self.cam_handles.append(h)

    # ---------- animation thread: rotation always, the stage sequence when active
    def _animate_loop(self, fps=30):
        last = time.time()
        while not self.quit_requested.is_set():
            now = time.time()
            dt, last = now - last, now
            with self._lock:
                omega = 2 * np.pi / max(self.speed.value, 1)
                if self.state == self.SEQUENCE:
                    t = now - self.seq_t0
                    still = self.seq[0][1] + self.seq[1][1]   # photos + depth: keep them readable
                    if t < still:
                        # gentle sway so it still reads as 3D, without turning the photos edge-on
                        self.angle = np.radians(8) * np.sin(2 * np.pi * t / still)
                    elif self.autorotate.value:
                        self._auto_step(dt, smooth((t - still) / 2.0))   # ease into the sweep
                    self._apply_rotation()
                    self._sequence_frame(t)
                elif self.state == self.ORBIT:
                    if abs(self.spin_vel) > 0.03 or abs(self.tilt_vel) > 0.03:   # turntable glide
                        decay = math.exp(-dt / max(self.glide.value, 0.05))
                        self.angle += self.spin_vel * dt
                        self.pitch += self.tilt_vel * dt
                        self._clamp_pitch()
                        self.spin_vel *= decay
                        self.tilt_vel *= decay
                        self.manual_until = now + 2.0
                        self._apply_rotation()
                    elif self.autorotate.value and now > self.manual_until:
                        self._auto_step(dt)
                        self.pitch *= math.exp(-dt / 2.5)           # ease back to eye level
                        self._apply_rotation()
            time.sleep(max(0.0, 1.0 / fps - (time.time() - now)))

    def _sequence_frame(self, t):
        s, idx = self.scene, self.anim_idx
        start = 0.0
        for stage, dur, caption in self.seq:
            if t < start + dur:
                break
            start += dur
        else:
            self._enter_orbit()
            return
        local = (t - start) / dur
        self.seq_stage = stage
        self.set_caption(caption)

        photo, gray, tint = s.color[idx], s.depth_gray[idx], s.tint[idx]
        if stage == "photos":
            pos_t, colors, key = 0.0, photo, ("photos",)
        elif stage == "depth":
            k = smooth(local / 0.4)                      # fade photo -> depth in the first 40%
            pos_t, colors, key = 0.0, blend(photo, gray, k), ("depth", round(k, 2))
        elif stage == "unfold":
            pos_t = smooth(local / 0.85)                 # travel, then a short hold
            colors, key = gray, ("unfold", round(pos_t, 3))
        else:  # merge: depth -> one color per camera -> true color
            if local < 0.25:
                k = smooth(local / 0.25)
                colors = blend(gray, tint, k)
            elif local < 0.55:
                k, colors = 1.0, tint
            else:
                k = smooth((local - 0.55) / 0.4)
                colors = blend(tint, photo, k)
            pos_t, key = 1.0, ("merge", round(local, 2))

        if key != self._last_sent:                     # only resend points when something changed
            self._last_sent = key
            self.server.scene.add_point_cloud(
                "/world/points", points=s.positions(idx, pos_t, self.center, self.scale),
                colors=colors, point_size=float(self.size.value) * 1.6, point_shape="circle")

    # ---------- saving the chosen angle
    def save_angle(self, client=None):
        client = client or self.last_client
        if client is None:
            clients = list(self.server.get_clients().values())
            client = clients[-1] if clients else None
        if client is None:
            print("No browser connected, nothing to render.")
            return
        self.suppress_bg = True
        try:
            time.sleep(0.1)                     # let any in-flight background repaint finish
            self.server.scene.set_background_image(np.zeros((8, 8, 3), np.uint8))  # no caption in the photo
            time.sleep(0.15)
            img = client.get_render(height=self.render_h, width=self.render_w, transport_format="png")
        finally:
            self.suppress_bg = False
        out_dir = self.shot_dir or "captures"
        os.makedirs(out_dir, exist_ok=True)
        self.n_saved += 1
        path = os.path.join(out_dir, f"angle_{self.n_saved:02d}.png")
        cv2.imwrite(path, cv2.cvtColor(img[..., :3], cv2.COLOR_RGB2BGR))
        print(f"Saved {path}")
        self.flash_until = time.time() + 2.5
        self.set_status(f"**Saved {os.path.basename(path)}.** Take another angle, or press New photo.")


# =============================================================== main

def next_shot_dir(root):
    os.makedirs(root, exist_ok=True)
    i = 1
    while os.path.exists(os.path.join(root, f"shot_{i:03d}")):
        i += 1
    d = os.path.join(root, f"shot_{i:03d}")
    os.makedirs(d)
    return d


def terminal_input(booth):
    """ENTER = the button, n = new photo, q = quit."""
    for line in sys.stdin:
        cmd = line.strip().lower()
        if cmd == "q":
            booth.quit_requested.set()
            return
        if cmd == "n":
            booth.reset()
        elif cmd == "h":
            booth.toggle_panel()
        else:
            booth.press()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", type=int, nargs="+", default=[0], help="OpenCV camera indices")
    ap.add_argument("--blackfly", action="store_true", help="use the Blackfly rig instead")
    ap.add_argument("--list-cams", action="store_true")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--out", default="captures")
    ap.add_argument("--render-size", type=int, nargs=2, default=[1350, 1080], metavar=("H", "W"),
                    help="pixel size of saved angle images (default 1350 x 1080, portrait)")
    ap.add_argument("--no-sequence", action="store_true", help="skip the explanation sequence")
    ap.add_argument("--no-gestures", action="store_true", help="don't load MediaPipe")
    ap.add_argument("--font", default=None, help="path to a .ttf/.otf/.ttc font for captions")
    ap.add_argument("--hide-panel", action="store_true", help="start with the side panel hidden")
    ap.add_argument("--palette", choices=sorted(PALETTES), default="blush",
                    help="colour palette for the booth screens")
    ap.add_argument("--layout", choices=["auto", "portrait", "landscape"], default="auto",
                    help="screen shape for captions and prompts (auto = match the browser window)")
    ap.add_argument("--no-browser", action="store_true", help="don't open a browser tab (for run_booth.sh)")
    ap.add_argument("--rotate-camera", type=int, choices=[0, 90, 180, 270], default=0,
                    help="rotate camera images clockwise, for a webcam mounted on its side")
    args = ap.parse_args()
    UI.update(PALETTES[args.palette])

    if args.list_cams:
        list_cams()
        return

    recon = Reconstructor()
    booth = Booth(args.port, args.render_size, args.font, args.layout)
    if args.hide_panel:
        booth.toggle_panel()
    rig = BlackflyThreadedRig() if args.blackfly else OpenCVRig(args.cams)
    booth.add_camera_feeds(rig.names)
    booth.set_status(f"**{IDLE_CAPTION}**")
    tracker, gestures = None, Gestures()
    if not args.no_gestures:
        try:
            tracker = HandTracker()
            booth.gestures_available = True
            print("Hand gestures on: pinch-and-hold = button, fist = grab (move to spin/tilt),\n"
                  "                  two fists = zoom, wave = start over, point + flick = panel")
        except Exception as e:
            print(f"Hand gestures unavailable ({e}). Using the button / ENTER only.")
    urls = booth.urls()
    if not args.no_browser:
        webbrowser.open(urls[0])
    print(f"Cameras: {rig.names}")
    print("Viewer: " + "   or   ".join(urls) + "   (use the second address on the iPad)")
    print("ENTER here = the booth button,  n + ENTER = new photo,  h + ENTER = hide/show panel,  q + ENTER = quit")
    print("Tip: full-screen the browser and collapse the side panel for the installation.")
    threading.Thread(target=terminal_input, args=(booth,), daemon=True).start()

    def take_photo(frames):
        try:
            shot = next_shot_dir(args.out)
            paths = []
            for name, f in zip(rig.names, frames):
                p = os.path.join(shot, f"{name}.png")
                cv2.imwrite(p, f)
                paths.append(p)
            res = recon.run(paths)
            booth.show(res, shot, animate=not args.no_sequence)
            print(f"{os.path.basename(shot)}: {len(paths)} views, model {res['seconds']:.2f}s on {recon.device}")
            # Archive the point cloud after the show starts, so nobody waits for it
            sc = booth.scene
            keep = sc.conf >= np.percentile(sc.conf, 30)
            save_ply(os.path.join(shot, f"{os.path.basename(shot)}.ply"), sc.final[keep], sc.color[keep])
        except Exception as e:
            print(f"Reconstruction failed: {e}")
            booth.set_status(f"Error: {e}")
            booth.reset()

    rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
           270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(args.rotate_camera)

    def grab_frames():
        frames = rig.latest()
        if rot is not None:
            frames = [None if f is None else cv2.rotate(f, rot) for f in frames]
        return frames

    last_feed = last_bg = last_hand = 0.0
    ev = None
    try:
        while not booth.quit_requested.is_set():
            frames = grab_frames()
            now = time.time()

            # Hands: ~30 times a second, on the first camera
            if tracker is not None and booth.gestures_on.value and frames[0] is not None \
                    and now - last_hand > 0.033:
                last_hand = now
                fh, fw = frames[0].shape[:2]
                gestures.aspect = fw / fh
                ev = gestures.update(tracker.process(frames[0]), now, booth.sensitivity.value,
                                     booth.reverse.value, booth.reverse_tilt.value)
                booth.note_hand(ev["hand"], now)
                if ev["pinch"] and booth.state != booth.BUSY:
                    booth.press()
                if any(ev["rotate"]):
                    booth.rotate_by(*ev["rotate"])
                if ev["zoom"] != 1.0:
                    booth.zoom_by(ev["zoom"])
                if ev["wave"]:
                    booth.start_over()
                if ev["swipe"]:
                    booth.set_panel(hidden=ev["swipe"] > 0)       # flick right = push it away
                if ev["release_vel"] is not None:
                    booth.fling(ev["release_vel"])
            elif tracker is None or not booth.gestures_on.value:
                ev = None

            if now - last_bg > 0.066:                   # background ~15x per second
                booth.paint_background(frames[0], ev)
                last_bg = now
            if now - last_feed > 0.12:                  # side-panel thumbnails ~8x per second
                booth.update_feeds(frames)
                last_feed = now

            booth.tick_countdown()
            if booth.capture_requested.is_set():
                booth.capture_requested.clear()
                frames = grab_frames()                  # the moment the countdown ends
                if any(f is None for f in frames):
                    booth.set_status("Waiting for every camera to deliver a frame...")
                else:
                    booth.start_busy()
                    threading.Thread(target=take_photo, args=(frames,), daemon=True).start()
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        print("Closing cameras...")
        booth.quit_requested.set()
        rig.close()


if __name__ == "__main__":
    main()
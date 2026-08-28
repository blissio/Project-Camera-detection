"""
Volleyball Tracker v2 — Motion-Cued Detection + Kalman Filter
================================================================
Redesigned to fix two problems with the original script:

1. IT WASN'T DETECTING THE BALL.
   YOLOv8s (pretrained on COCO) has essentially never seen a small,
   motion-blurred volleyball at typical gym/broadcast distance.
   Lowering `conf` doesn't help — the network just doesn't produce a
   confident box for something that's a few pixels wide. Feeding a
   full-HD frame at imgsz=640 also shrinks the ball to near-nothing
   before the model even sees it.

2. IT WAS SLOW.
   Running YOLOv8s + ByteTrack on the *full* frame every loop is heavy
   for a 4GB GTX 1650.

NEW PIPELINE:
  a) MOG2 background subtraction finds every moving blob cheaply on
     CPU — this is what actually catches a tiny fast-moving ball,
     not a generic classifier trained on COCO.
  b) Blobs are filtered by size/shape/circularity down to a handful
     of "ball-like" candidates per frame.
  c) YOLOv8n (nano) runs ONLY on small crops around each candidate —
     an 80x80 crop is orders of magnitude cheaper than a 1920x1080
     frame, so this is fast even on a laptop GPU.
  d) A single Kalman filter (constant-velocity + gravity bias) tracks
     the one ball across frames, coasting through missed detections
     and motion blur instead of losing the track.
  e) Basic stats (speed in px/frame, touch/bounce events, rally
     length) are derived from the filtered trajectory.

IMPORTANT ASSUMPTION: this relies on a mostly-static camera. If your
footage pans/zooms, motion detection will pick up camera motion too
and this needs a different approach (e.g. optical-flow compensation
first, or a trained detector instead of background subtraction).

FOR REAL PRODUCTION ACCURACY: the next step beyond this is either
fine-tuning YOLOv8n on a volleyball-specific dataset (Roboflow has a
few open ones), or switching to a temporal network built specifically
for tiny fast ball tracking — TrackNetV2 (originally for
tennis/badminton, has been adapted to volleyball in a few open repos).
That's a bigger lift than a rewrite of this script, so I kept this
version as an immediately runnable improvement first.
"""

import cv2
import numpy as np
import time
from collections import deque
from ultralytics import YOLO
import torch

# ===================================================================
# CONFIG
# ===================================================================
VIDEO_PATH = "output.mp4"
MODEL_NAME = "yolov8n.pt"        # nano: several times faster than 's', plenty for crop-confirmation

DEVICE = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = torch.cuda.is_available()

print("CUDA Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Using Device:", torch.cuda.get_device_name(0))

# Motion detection (tune these to your footage/resolution)
MIN_BLOB_AREA = 2
MAX_BLOB_AREA = 1200
MIN_CIRCULARITY = 0.45           # 1.0 = perfect circle
MOG2_HISTORY = 300
MOG2_VAR_THRESHOLD = 24
MOTION_DOWNSCALE = 0.5           # run background subtraction at half res for speed

# Yellow volleyball candidates. These are detected directly because a
# COCO-pretrained model is not a reliable volleyball classifier.
YELLOW_LOWER = np.array([20, 160, 110], dtype=np.uint8)
YELLOW_UPPER = np.array([38, 255, 255], dtype=np.uint8)
MIN_YELLOW_AREA = 12
MAX_YELLOW_AREA = 500
YELLOW_ASPECT_RATIO = 1.7
YELLOW_CIRCULARITY = 0.65
MIN_YELLOW_PIXELS_IN_CROP = 12

# YOLO confirmation
CROP_PAD = 44                    # half-width/height of crop around each candidate
YOLO_CONF = 0.15
BALL_CLASSES = {32, 37, 38}      # sports ball / frisbee / kite — COCO often mislabels volleyballs as these
MAX_CANDIDATES_PER_FRAME = 6     # cap fallback YOLO calls per frame for speed
USE_YOLO_FALLBACK = False        # avoid generic sports-ball false positives for this yellow ball

# Kalman / track management
MAX_MISSED_FRAMES = 15           # coast this many frames on prediction before dropping the track
GRAVITY_PX = 0.6                 # empirical downward pixel-accel per frame; tune to your footage
PRED_TRAIL_FRAMES = 12

# Stats
TOUCH_VY_REVERSAL_THRESHOLD = 3.0  # px/frame change to count as a touch/hit event
RALLY_TIMEOUT_FRAMES = 45          # ball missing this long -> rally ends


# ===================================================================
# KALMAN TRACKER (single ball)
# ===================================================================
class BallTracker:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array(
            [[1, 0, 0, 0],
             [0, 1, 0, 0]], np.float32)
        self.kf.transitionMatrix = np.array(
            [[1, 0, 1, 0],
             [0, 1, 0, 1],
             [0, 0, 1, 0],
             [0, 0, 0, 1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 5e-1
        self.initialized = False
        self.missed = 0
        self.history = deque(maxlen=64)   # (x, y) for stats/trail drawing
        self.last_vy = 0.0

    def init(self, x, y):
        self.kf.statePre = np.array([[x], [y], [0], [0]], np.float32)
        self.kf.statePost = np.array([[x], [y], [0], [0]], np.float32)
        self.initialized = True
        self.missed = 0
        self.history.clear()
        self.history.append((x, y))

    def predict(self):
        pred = self.kf.predict()
        # bias vy toward gravity so coasting through blur still arcs down
        self.kf.statePre[3][0] += GRAVITY_PX
        return int(pred[0][0]), int(pred[1][0])

    def correct(self, x, y):
        prev_vy = self.kf.statePost[3][0]
        meas = np.array([[np.float32(x)], [np.float32(y)]])
        self.kf.correct(meas)
        self.missed = 0
        self.history.append((x, y))
        new_vy = self.kf.statePost[3][0]
        touch = abs(new_vy - prev_vy) > TOUCH_VY_REVERSAL_THRESHOLD and prev_vy > 0 and new_vy < prev_vy
        self.last_vy = new_vy
        return touch

    def velocity(self):
        return float(self.kf.statePost[2][0]), float(self.kf.statePost[3][0])

    def future_points(self, n=PRED_TRAIL_FRAMES):
        x, y = self.kf.statePost[0][0], self.kf.statePost[1][0]
        vx, vy = self.kf.statePost[2][0], self.kf.statePost[3][0]
        pts = []
        for _ in range(n):
            vy += GRAVITY_PX
            x += vx
            y += vy
            pts.append((int(x), int(y)))
        return pts


# ===================================================================
# MOTION CANDIDATES
# ===================================================================
def get_motion_candidates(fgmask, scale):
    candidates = []
    contours, _ = cv2.findContours(fgmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_BLOB_AREA or area > MAX_BLOB_AREA:
            continue
        perim = cv2.arcLength(c, True)
        if perim == 0:
            continue
        circularity = 4 * np.pi * area / (perim * perim)
        if circularity < MIN_CIRCULARITY:
            continue
        x, y, w, h = cv2.boundingRect(c)
        cx, cy = (x + w // 2), (y + h // 2)
        # map back to full-res coordinates
        candidates.append((int(cx / scale), int(cy / scale)))
    return candidates


def get_yellow_candidates(frame, scale):
    """Find yellow blobs independently of the generic YOLO classifier."""
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    candidates = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if not MIN_YELLOW_AREA <= area <= MAX_YELLOW_AREA:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        if max(width, height) / max(min(width, height), 1) > YELLOW_ASPECT_RATIO:
            continue
        candidates.append((int((x + width / 2) / scale), int((y + height / 2) / scale)))
    return candidates


# ===================================================================
# YOLO CROP CONFIRMATION
# ===================================================================
# imgsz for the crop pass: the crop is CROP_PAD*2 pixels wide (~88px).
# Round up to the nearest multiple of 32 (Ultralytics requires this)
# WITHOUT falling back to the 640 default — that default alone was
# almost certainly the entire slowdown: every ~88x88 crop was being
# upscaled to 640x640 before inference, once per candidate per frame.
CROP_IMGSZ = ((CROP_PAD * 2 + 31) // 32) * 32   # -> 96 for CROP_PAD=44


def confirm_candidates_with_yolo(model, frame, candidates):
    """Batch every candidate crop into a single model.predict() call
    instead of calling predict() once per candidate. Each separate call
    has fixed overhead (NMS setup, host->device transfer, etc.) that
    adds up fast when you're making up to MAX_CANDIDATES_PER_FRAME
    calls every single frame."""
    h, w = frame.shape[:2]
    crops = []
    origins = []  # (cx, cy) per crop, same order as crops
    for cx, cy in candidates:
        x1, y1 = max(0, cx - CROP_PAD), max(0, cy - CROP_PAD)
        x2, y2 = min(w, cx + CROP_PAD), min(h, cy + CROP_PAD)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        crops.append(crop)
        origins.append((cx, cy))

    if not crops:
        return []

    results = model.predict(
        crops,
        conf=YOLO_CONF,
        device=DEVICE,
        imgsz=CROP_IMGSZ,
        quantize=16 if USE_HALF else None,
        verbose=False,
    )

    confirmed = []
    for (cx, cy), r in zip(origins, results):
        for box in r.boxes:
            if int(box.cls[0]) in BALL_CLASSES:
                confirmed.append((cx, cy, float(box.conf[0])))
                break
    return confirmed


def is_yellow_ball(frame, cx, cy):
    """Accept only a compact, sufficiently large yellow blob at the center."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, cx - CROP_PAD), max(0, cy - CROP_PAD)
    x2, y2 = min(w, cx + CROP_PAD), min(h, cy + CROP_PAD)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
    center = mask[mask.shape[0] // 4: 3 * mask.shape[0] // 4,
                  mask.shape[1] // 4: 3 * mask.shape[1] // 4]
    if cv2.countNonZero(center) < MIN_YELLOW_PIXELS_IN_CROP:
        return False
    contours, _ = cv2.findContours(center, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False
    blob = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(blob)
    perimeter = cv2.arcLength(blob, True)
    circularity = 4 * np.pi * area / max(perimeter * perimeter, 1e-6)
    return area >= MIN_YELLOW_AREA and circularity >= YELLOW_CIRCULARITY


# ===================================================================
# STATS
# ===================================================================
class GameStats:
    def __init__(self):
        self.touches = 0
        self.rallies = 0
        self.current_rally_touches = 0
        self.frames_since_seen = 0
        self.rally_active = False

    def frame_tick(self, ball_seen):
        if ball_seen:
            self.frames_since_seen = 0
            if not self.rally_active:
                self.rally_active = True
                self.rallies += 1
                self.current_rally_touches = 0
        else:
            self.frames_since_seen += 1
            if self.rally_active and self.frames_since_seen > RALLY_TIMEOUT_FRAMES:
                self.rally_active = False

    def register_touch(self):
        self.touches += 1
        self.current_rally_touches += 1

    def draw(self, frame):
        cv2.rectangle(frame, (0, 0), (280, 90), (0, 0, 0), -1)
        cv2.putText(frame, f"Rallies: {self.rallies}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.putText(frame, f"Total touches: {self.touches}", (10, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.putText(frame, f"Rally touches: {self.current_rally_touches}", (10, 64),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)


# ===================================================================
# MAIN LOOP
# ===================================================================
def main():
    print("Loading YOLOv8n...")
    model = YOLO(MODEL_NAME)
    print("Model loaded. Opening video...")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {VIDEO_PATH}")

    bg = cv2.createBackgroundSubtractorMOG2(
        history=MOG2_HISTORY, varThreshold=MOG2_VAR_THRESHOLD, detectShadows=False
    )

    tracker = BallTracker()
    stats = GameStats()

    last_time = time.perf_counter()
    fps_avg = 30.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.perf_counter()
        dt = min(now - last_time, 0.1)
        fps_avg = 0.9 * fps_avg + 0.1 * (1.0 / max(dt, 1e-6))
        last_time = now

        # --- motion detection at reduced resolution for speed ---
        small = cv2.resize(frame, None, fx=MOTION_DOWNSCALE, fy=MOTION_DOWNSCALE)
        fgmask = bg.apply(small)
        fgmask = cv2.morphologyEx(fgmask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        motion_candidates = get_motion_candidates(fgmask, MOTION_DOWNSCALE)
        yellow_candidates = get_yellow_candidates(frame, MOTION_DOWNSCALE)
        candidates = motion_candidates[:]
        for candidate in yellow_candidates:
            if all(np.hypot(candidate[0] - existing[0], candidate[1] - existing[1]) >= 12
                         for existing in candidates):
                     candidates.append(candidate)

        # if we have an active track, prioritize candidates near the prediction
        ball_found = False
        touch_event = False

        if tracker.initialized:
            pred_x, pred_y = tracker.predict()
            candidates.sort(key=lambda p: (p[0] - pred_x) ** 2 + (p[1] - pred_y) ** 2)

        top_candidates = candidates[:MAX_CANDIDATES_PER_FRAME]
        confirmed = [
            (cx, cy, 1.0)
            for cx, cy in top_candidates
            if is_yellow_ball(frame, cx, cy)
        ]
        if not confirmed and USE_YOLO_FALLBACK:
            confirmed = confirm_candidates_with_yolo(model, frame, top_candidates)
        if confirmed:
            # top_candidates is sorted by distance to the predicted position
            # when a track is active, so the first confirmed hit is the one
            # closest to where we expected the ball — pick that, not just
            # whichever crop happened to have the highest confidence.
            cx, cy, conf = confirmed[0]
            if not tracker.initialized:
                tracker.init(cx, cy)
            else:
                touch_event = tracker.correct(cx, cy)
            ball_found = True

        if tracker.initialized and not ball_found:
            tracker.missed += 1
            if tracker.missed > MAX_MISSED_FRAMES:
                tracker.initialized = False

        stats.frame_tick(ball_found)
        if touch_event:
            stats.register_touch()

        # --- drawing ---
        if tracker.initialized:
            x, y = int(tracker.kf.statePost[0][0]), int(tracker.kf.statePost[1][0])
            vx, vy = tracker.velocity()
            spd = np.hypot(vx, vy)
            col = (0, 255, 120) if ball_found else (0, 150, 255)  # orange = coasting on prediction

            cv2.circle(frame, (x, y), 8, col, 2)
            if spd > 1:
                sc = min(spd * 5, 60)
                ex, ey = int(x + vx / max(spd, 1e-6) * sc), int(y + vy / max(spd, 1e-6) * sc)
                cv2.arrowedLine(frame, (x, y), (ex, ey), col, 2, tipLength=0.3)

            for i in range(1, len(tracker.history)):
                cv2.line(frame, tracker.history[i - 1], tracker.history[i], (60, 60, 60), 1)

            future_pts = tracker.future_points()
            for i in range(1, len(future_pts)):
                a = 1.0 - i / len(future_pts)
                faded = tuple(int(c * a) for c in col)
                cv2.line(frame, future_pts[i - 1], future_pts[i], faded, max(1, int(2 * a)), cv2.LINE_AA)

            label = f"spd:{spd:.0f}px/f  missed:{tracker.missed}"
            cv2.putText(frame, label, (x + 10, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

        cv2.putText(frame, f"FPS: {fps_avg:.1f}", (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        stats.draw(frame)

        cv2.imshow("Volleyball Tracker v2", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
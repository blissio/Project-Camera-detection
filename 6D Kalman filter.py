"""
Advanced Volleyball Tracker — Kalman Filter (6D) + Multi-Detector Fusion
"""

import cv2
import numpy as np
import time
from itertools import count
from collections import deque
from scipy.optimize import linear_sum_assignment

# ===================================================================
# CONFIGURATION
# ===================================================================
CAMERA_INDEX = "volleyball.mp4"

# --- Resolution for processing (lower = faster) ---
PROC_W, PROC_H = 1280, 720

# --- Detector fusion weights (must sum ≈ 1.0) ---
WEIGHT_COLOR = 0.45
WEIGHT_SHAPE = 0.35
WEIGHT_MOTION = 0.20
FUSION_THRESHOLD = 0.35

# --- Colour ranges (HSV) ---
LOWER_YELLOW = np.array([18,  80, 120])
UPPER_YELLOW = np.array([35, 255, 255])
LOWER_WHITE  = np.array([0,   0, 140])  # Broadened value to catch shadows on ball
UPPER_WHITE  = np.array([180, 60, 255])

# --- Ball geometry ---
MIN_RADIUS_PX      = 4
MAX_RADIUS_PX      = 40
CIRCULARITY_THRESH = 0.70   # Strict: 1.0 is perfect circle
ASPECT_RATIO_THRESH = 1.4   # Bounding box width/height must be close to 1.0
MIN_AREA           = 40   # Ignores tiny noise blobs

# --- CLAHE ---
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)

# --- Tracking ---
MAX_ASSOCIATION_DIST = 150   # Scaled down
MAX_MISSED_FRAMES    = 40
MIN_CONFIRM_HITS     = 3
TRAJECTORY_LENGTH    = 60
NMS_IOU_THRESH       = 0.40
MIN_TRACK_SEPARATION = 40   # Scaled down

# --- Kalman noise (per-state) ---
PROC_NOISE_POS = 0.5
PROC_NOISE_VEL = 5.0
PROC_NOISE_ACC = 20.0
MEAS_NOISE_BASE     = 4.0
MEAS_NOISE_OCCLUDED = 50.0
INIT_COV            = 100.0

# --- Mahalanobis gating (chi-square, 2 DOF; 99 % → 9.21) ---
GATE_THRESH = 9.21

# --- Pinhole depth ---
BALL_RADIUS_M = 0.105
FOCAL_PX      = 700   # Scaled down

# --- Occlusion / merged-blob ---
OCCLUSION_COAST         = 30
MERGED_RADIUS_RATIO     = 1.25
MERGED_ASPECT_RATIO     = 1.50
REID_SIM_THRESH         = 0.55
REID_MAX_DIST           = 100    # Scaled down for 640x360
GRAVEYARD_FRAMES        = 60

# --- Appearance ---
HIST_BINS = 32

# --- Prediction visualisation ---
PRED_FRAMES = 15

# --- Display flags ---
SHOW_COV   = True
SHOW_PRED  = True
SHOW_DEBUG = False  # Set to True to see masks

# --- Morphology kernel ---
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# --- Track colours ---
COLORS = [
    (0, 255, 120), (0, 180, 255), (255, 150, 0), (200, 0, 255),
    (255, 50, 100), (50, 255, 255), (255, 255, 100), (100, 255, 50),
]

# ===================================================================
# GLOBALS
# ===================================================================
_id_gen   = count()
_clahe    = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)
_prev_gray = None

# ===================================================================
# PREPROCESSING
# ===================================================================
def preprocess(frame: np.ndarray) -> np.ndarray:
    """CLAHE on the L channel of LAB space — normalises contrast."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = _clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

# ===================================================================
# APPEARANCE DESCRIPTOR
# ===================================================================
def compute_histogram(frame, cx, cy, r):
    h, w = frame.shape[:2]
    x1, y1 = max(int(cx - r), 0), max(int(cy - r), 0)
    x2, y2 = min(int(cx + r), w), min(int(cy + r), h)
    if x2 <= x1 or y2 <= y1: return None
    roi  = frame[y1:y2, x1:x2]
    hsv  = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    cv2.circle(mask, (int(cx - x1), int(cy - y1)), int(r), 255, -1)
    hist = cv2.calcHist([hsv], [0, 1], mask, [HIST_BINS, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist

def hist_similarity(h1, h2):
    if h1 is None or h2 is None: return 0.0
    return float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))

# ===================================================================
# KALMAN FILTER
# ===================================================================
class KalmanFilter6D:
    def __init__(self, pos):
        self.x = np.zeros((6, 1), dtype=np.float64)
        self.x[0:2, 0] = pos
        self.P = np.eye(6, dtype=np.float64) * INIT_COV
        self.Q_base = np.diag([PROC_NOISE_POS, PROC_NOISE_POS, PROC_NOISE_VEL, PROC_NOISE_VEL, PROC_NOISE_ACC, PROC_NOISE_ACC]).astype(np.float64)
        self.R_base      = np.eye(2, dtype=np.float64) * MEAS_NOISE_BASE
        self.R_occluded  = np.eye(2, dtype=np.float64) * MEAS_NOISE_OCCLUDED
        self.R_current   = self.R_base.copy()
        self.H = np.zeros((2, 6), dtype=np.float64)
        self.H[0, 0], self.H[1, 1] = 1.0, 1.0

    def predict(self, dt: float):
        d, d2 = dt, 0.5 * dt * dt
        F = np.array([[1, 0, d, 0, d2, 0], [0, 1, 0, d, 0, d2], [0, 0, 1, 0, d, 0], [0, 0, 0, 1, 0, d], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]], dtype=np.float64)
        Q = self.Q_base * max(dt, 0.001)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def innovation_covariance(self):
        return self.H @ self.P @ self.H.T + self.R_current

    def update(self, z, confidence=1.0, occluded=False):
        z = z.reshape(2, 1)
        if occluded:
            self.R_current = self.R_occluded.copy()
        else:
            scale = max(1.0 / (confidence + 0.1), 0.5)
            self.R_current = self.R_base * scale

        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R_current
        K = self.P @ self.H.T @ np.linalg.inv(S)
        I = np.eye(6, dtype=np.float64)
        IKH = I - K @ self.H
        self.P = IKH @ self.P @ IKH.T + K @ self.R_current @ K.T
        self.x = self.x + K @ y

    @property
    def position(self):     return float(self.x[0, 0]), float(self.x[1, 0])
    @property
    def velocity(self):     return float(self.x[2, 0]), float(self.x[3, 0])
    @property
    def acceleration(self): return float(self.x[4, 0]), float(self.x[5, 0])

    def predict_position_at(self, t):
        px, py = self.position
        vx, vy = self.velocity
        ax, ay = self.acceleration
        return (px + vx * t + 0.5 * ax * t * t, py + vy * t + 0.5 * ay * t * t)

# ===================================================================
# TRACK
# ===================================================================
class Track:
    def __init__(self, pos, radius=20.0, appearance=None):
        self.id = next(_id_gen)
        self.kf = KalmanFilter6D(pos)
        self.missed = 0
        self.hits = 1
        self.confirmed = False
        self.history = deque(maxlen=TRAJECTORY_LENGTH)
        self.radius_history = deque([radius], maxlen=15)
        self.appearance = appearance
        self.occluded = False
        self.occlusion_frames = 0
        self.alive = True

    def predict(self, dt):
        self.kf.predict(dt)
        self.history.append(self.kf.position)

    def update(self, z, radius=20.0, confidence=1.0, appearance=None, occluded=False):
        self.kf.update(z, confidence=confidence, occluded=occluded)
        self.missed = 0
        self.hits += 1
        if self.hits >= MIN_CONFIRM_HITS: self.confirmed = True
        if not occluded:
            self.occluded = False
            self.occlusion_frames = 0
            self.radius_history.append(radius)
            if appearance is not None:
                if self.appearance is not None:
                    self.appearance = 0.7 * self.appearance + 0.3 * appearance
                else:
                    self.appearance = appearance

    def mark_missed(self):
        self.missed += 1
        if self.occluded: self.occlusion_frames += 1

    @property
    def avg_radius(self):
        return float(np.median(self.radius_history)) if self.radius_history else 20.0

    def estimated_z(self):
        r = self.avg_radius
        return (FOCAL_PX * BALL_RADIUS_M) / r if r >= 1.0 else None

# ===================================================================
# DETECTORS
# ===================================================================
def check_geometry(cnt):
    """Strict filter to reject non-circular blobs (people, walls, shadows)."""
    area = cv2.contourArea(cnt)
    if area < MIN_AREA: return False
    peri = cv2.arcLength(cnt, True)
    circ = (4 * np.pi * area) / (peri * peri + 1e-6)
    if circ < CIRCULARITY_THRESH: return False
    _, (w, h), _ = cv2.fitEllipse(cnt) if len(cnt) >= 5 else (None, (0,0), None)
    if w > 0 and h > 0:
        aspect = max(w, h) / min(w, h)
        if aspect > ASPECT_RATIO_THRESH: return False
    return True

def detect_color(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask  = cv2.inRange(hsv, LOWER_YELLOW, UPPER_YELLOW)
    mask |= cv2.inRange(hsv, LOWER_WHITE,  UPPER_WHITE)
    mask  = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL, iterations=2)
    mask  = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  KERNEL, iterations=1)

    dets = []
    for cnt in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if not check_geometry(cnt): continue
        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        if MIN_RADIUS_PX <= r <= MAX_RADIUS_PX:
            dets.append((float(cx), float(cy), float(r), 0.85))
    return dets, mask

def detect_shape(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 2)
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=40,
                               param1=60, param2=28, # Stricter param2
                               minRadius=MIN_RADIUS_PX, maxRadius=MAX_RADIUS_PX)
    dets, viz = [], np.zeros_like(gray)
    if circles is not None:
        for c in circles[0]:
            cx, cy, r = int(c[0]), int(c[1]), int(c[2])
            # Validate with local contour
            m = np.zeros_like(gray); cv2.circle(m, (cx, cy), r, 255, -1)
            region = cv2.bitwise_and(gray, gray, mask=m)
            _, th = cv2.threshold(region, 60, 255, cv2.THRESH_BINARY)
            cnts = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if cnts:
                c2 = max(cnts, key=cv2.contourArea)
                if check_geometry(c2):
                    dets.append((float(cx), float(cy), float(r), 0.80))
                    cv2.circle(viz, (cx, cy), r, 255, 2)
    return dets, viz

def detect_motion(frame):
    global _prev_gray
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    if _prev_gray is None:
        _prev_gray = gray
        return [], np.zeros_like(gray)
    diff = cv2.absdiff(gray, _prev_gray)
    _, fg = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,  KERNEL, iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, KERNEL, iterations=2)
    _prev_gray = gray

    dets = []
    for cnt in cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if not check_geometry(cnt): continue
        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        if MIN_RADIUS_PX <= r <= MAX_RADIUS_PX:
            dets.append((float(cx), float(cy), float(r), 0.65))
    return dets, fg

# ===================================================================
# FUSION & ASSOCIATION
# ===================================================================
def fuse_detections(color_d, shape_d, motion_d, merge_dist=25.0):
    candidates = []
    for cx, cy, r, c in color_d:  candidates.append([cx, cy, r, c * WEIGHT_COLOR])
    for cx, cy, r, c in shape_d:  candidates.append([cx, cy, r, c * WEIGHT_SHAPE])
    for cx, cy, r, c in motion_d: candidates.append([cx, cy, r, c * WEIGHT_MOTION])
    if not candidates: return []

    used, merged = [False] * len(candidates), []
    for i, c in enumerate(candidates):
        if used[i]: continue
        cluster, used[i] = [c], True
        for j, d in enumerate(candidates):
            if not used[j] and np.hypot(c[0]-d[0], c[1]-d[1]) < merge_dist:
                cluster.append(d); used[j] = True

        tw = sum(x[3] for x in cluster)
        if tw < 1e-9: continue
        cx = sum(x[0]*x[3] for x in cluster) / tw
        cy = sum(x[1]*x[3] for x in cluster) / tw
        r  = sum(x[2]*x[3] for x in cluster) / tw
        fc = min(tw, 1.0)
        if fc >= FUSION_THRESHOLD:
            merged.append((cx, cy, r, fc))

    # NMS
    merged.sort(key=lambda d: -d[3])
    kept = []
    for det in merged:
        cx, cy, r, _ = det
        if all(np.hypot(cx-kx, cy-ky) >= (r+kr) * (1 - NMS_IOU_THRESH) for kx, ky, kr, _ in kept):
            kept.append(det)
    return kept

def associate_tracks(tracks, detections, dt, det_hists):
    nt, nd = len(tracks), len(detections)
    if nt == 0: return [], set(), set(range(nd))
    if nd == 0: return [], set(range(nt)), set()

    cost = np.full((nt, nd), 1e6, dtype=np.float64)
    for i, t in enumerate(tracks):
        px, py = t.kf.position
        vx, vy = t.kf.velocity
        pred_x, pred_y = px + vx * dt, py + vy * dt
        for j, (cx, cy, r, conf) in enumerate(detections):
            diff = np.array([cx - pred_x, cy - pred_y], dtype=np.float64)
            S = t.kf.innovation_covariance()
            try:
                mahal = float(diff.T @ np.linalg.solve(S, diff))
            except np.linalg.LinAlgError: mahal = 1e6
            if mahal > GATE_THRESH: continue
            dist = float(np.hypot(pred_x - cx, pred_y - cy))
            if dist > MAX_ASSOCIATION_DIST: continue
            size_diff = abs(r - t.avg_radius) / max(r, t.avg_radius, 1.0)
            app_sim = hist_similarity(t.appearance, det_hists[j]) if t.appearance is not None else 0.5
            app_factor = 1.0 - app_sim * 0.3
            cost[i, j] = dist * (1.0 + size_diff * 0.5) * app_factor / (conf + 0.2)

    row_ind, col_ind = linear_sum_assignment(cost)
    matches, ut, ud = [], set(range(nt)), set(range(nd))
    for ri, ci in zip(row_ind, col_ind):
        if cost[ri, ci] < 1e5:
            matches.append((ri, ci)); ut.discard(ri); ud.discard(ci)
    return matches, ut, ud

# ===================================================================
# MAIN LOOP
# ===================================================================
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {CAMERA_INDEX}")
    
    # Try to force camera to 30fps
    cap.set(cv2.CAP_PROP_FPS, 30)

    tracks, graveyard = [], []
    last_time = time.perf_counter()
    fps_avg = 30.0

    while True:
        ret, frame = cap.read()
        if not ret: break

        now = time.perf_counter()
        dt = min(now - last_time, 0.1)
        fps_avg = 0.9 * fps_avg + 0.1 * (1.0 / max(dt, 1e-6))
        last_time = now

        # ---- Downscale for massive FPS boost ----
        small = cv2.resize(frame, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)
        enhanced = preprocess(small)

        # ---- Detect ----
        color_d, mask_c = detect_color(enhanced)
        shape_d, mask_s = detect_shape(enhanced)
        motion_d, mask_m = detect_motion(enhanced)

        # ---- Fuse ----
        fused = fuse_detections(color_d, shape_d, motion_d)

        # ---- Predict all tracks ----
        for t in tracks: t.predict(dt)

        # ---- Merged-blob detection (overlapping balls) ----
        confirmed = [t for t in tracks if t.confirmed and t.alive]
        clean_dets = []
        for det in fused:
            cx, cy, r, conf = det
            nearby = [t for t in confirmed if np.hypot(t.kf.position[0]-cx, t.kf.position[1]-cy) < r * 1.2]
            if len(nearby) >= 2 and r / max(t.avg_radius for t in nearby) > 1.2:
                for t in nearby:
                    t.occluded = True
                    t.occlusion_frames = max(t.occlusion_frames, 1)
            else:
                clean_dets.append(det)

        # ---- Pre-compute appearance histograms ----
        det_hists = [compute_histogram(enhanced, cx, cy, r) for cx, cy, r, _ in clean_dets]

        # ---- Associate ----
        matches, unmatched_t, unmatched_d = associate_tracks(tracks, clean_dets, dt, det_hists)

        # ---- Update matched ----
        for ti, di in matches:
            cx, cy, r, conf = clean_dets[di]
            hist = det_hists[di]
            occ = tracks[ti].occluded and tracks[ti].occlusion_frames > 0
            tracks[ti].update(np.array([cx, cy]), radius=r, confidence=conf, appearance=hist, occluded=occ)

        # ---- Age unmatched tracks ----
        for ti in unmatched_t:
            t = tracks[ti]
            t.mark_missed()
            if t.occluded and t.occlusion_frames < OCCLUSION_COAST:
                t.missed = max(t.missed - 1, 0)

        # ---- Spawn new tracks ----
        for di in unmatched_d:
            cx, cy, r, conf = clean_dets[di]
            if any(np.hypot(cx - t.kf.position[0], cy - t.kf.position[1]) < MIN_TRACK_SEPARATION for t in tracks if t.alive):
                continue
            tracks.append(Track(np.array([cx, cy]), radius=r, appearance=det_hists[di]))

        # ---- Prune dead tracks ----
        tracks = [t for t in tracks if t.missed < MAX_MISSED_FRAMES]

        # ---- Draw on small frame ----
        for t in tracks:
            if not t.confirmed: continue
            col = COLORS[t.id % len(COLORS)]
            x, y = int(t.kf.position[0]), int(t.kf.position[1])
            r = int(t.avg_radius)
            vx, vy = t.kf.velocity

            if t.occluded:
                for a in range(0, 360, 45):
                    cv2.ellipse(small, (x, y), (r, r), 0, a - 15, a + 15, col, 2)
                extra = " [OCC]"
            else:
                cv2.circle(small, (x, y), r, col, 2)
                extra = ""

            spd = np.hypot(vx, vy)
            if spd > 2:
                sc = min(spd * 0.3, 30)
                cv2.arrowedLine(small, (x, y), (int(x + vx / spd * sc), int(y + vy / spd * sc)), col, 2, tipLength=0.3)

            z = t.estimated_z()
            z_str = f" Z~{z:.1f}m" if z else ""
            cv2.putText(small, f"ID{t.id}{extra} {spd:.0f}px/s{z_str}",
                        (x - r, y - r - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)

            if len(t.history) > 1:
                pts = [(int(p[0]), int(p[1])) for p in t.history]
                for i in range(1, len(pts)):
                    a = i / len(pts)
                    cv2.line(small, pts[i - 1], pts[i], tuple(int(c * a) for c in col), 2, cv2.LINE_AA)

        # ---- Draw HUD ----
        cv2.rectangle(small, (0, 0), (200, 50), (0, 0, 0), -1)
        cv2.putText(small, f"FPS: {fps_avg:.1f}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(small, f"Tracks: {sum(1 for t in tracks if t.confirmed)}  Dets: {len(clean_dets)}", (5, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # ---- Upscale for display ----
        display = cv2.resize(small, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
        cv2.imshow("Volleyball Tracker", display)

        if SHOW_DEBUG:
            cv2.imshow("Color Mask", mask_c)
            cv2.imshow("Motion Mask", mask_m)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()


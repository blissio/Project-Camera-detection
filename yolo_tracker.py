"""
Modern Volleyball Tracker — YOLOv8 Neural Network + ByteTrack
=============================================================
"""

import cv2
import numpy as np
import time
from collections import deque
from ultralytics import YOLO

# ===================================================================
# CONFIGURATION
# ===================================================================
CAMERA_INDEX = 0
# YOLOv8 nano model (downloads automatically on first run, ~6MB)
# It detects the COCO 'sports ball' class (class 32)
MODEL_NAME = "yolov8n.pt" 

CONF_THRESHOLD = 0.35  # Confidence threshold
IOU_THRESHOLD = 0.45   # Non-Maximum Suppression overlap threshold

# Display
PROC_W, PROC_H = 640, 480  # Processing resolution
SHOW_PRED = True
PRED_FRAMES = 15

# Colors for different track IDs
COLORS = [
    (0, 255, 120), (0, 180, 255), (255, 150, 0), (200, 0, 255),
    (255, 50, 100), (50, 255, 255), (255, 255, 100), (100, 255, 50),
]

# ===================================================================
# TRAJECTORY PREDICTOR (For drawing future rays)
# ===================================================================
class TrajectoryPredictor:
    """Lightweight physics model to draw future trajectory lines."""
    def __init__(self, track_id):
        self.id = track_id
        self.history = deque(maxlen=10)
        self.velocity = (0.0, 0.0)

    def update(self, cx, cy):
        self.history.append((cx, cy))
        if len(self.history) >= 3:
            # Calculate velocity from the last few frames
            x1, y1 = self.history[-3]
            x2, y2 = self.history[-1]
            self.velocity = ((x2 - x1) / 2.0, (y2 - y1) / 2.0)

    def predict_future_points(self, dt, num_frames):
        if len(self.history) < 3:
            return []
        
        px, py = self.history[-1]
        vx, vy = self.velocity
        # Simple gravity simulation for the prediction ray
        gravity = 9.8 * 50.0 * dt * dt  # Scaled for pixel space
        
        points = []
        curr_x, curr_y = px, py
        curr_vx, curr_vy = vx, vy
        
        for _ in range(num_frames):
            curr_vy += gravity  # Apply gravity
            curr_x += curr_vx
            curr_y += curr_vy
            points.append((int(curr_x), int(curr_y)))
        return points

# ===================================================================
# DRAWING HELPERS
# ===================================================================
def get_color(tid):
    return COLORS[tid % len(COLORS)]

def draw_tracks(frame, results, predictors, dt):
    if results[0].boxes is None or results[0].boxes.id is None:
        return 0

    boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
    ids = results[0].boxes.id.cpu().numpy().astype(int)
    confs = results[0].boxes.conf.cpu().numpy()
    clss = results[0].boxes.cls.cpu().numpy().astype(int)

    active_tracks = 0
    
    for box, track_id, conf, cls in zip(boxes, ids, confs, clss):
        # COCO class 32 is 'sports ball'. Filter out everything else.
        if cls != 32:
            continue

        active_tracks += 1
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        
        # Update predictor
        if track_id not in predictors:
            predictors[track_id] = TrajectoryPredictor(track_id)
        predictors[track_id].update(cx, cy)

        col = get_color(track_id)
        r = max((x2 - x1), (y2 - y1)) // 2

        # Draw bounding box and circle
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        cv2.circle(frame, (cx, cy), 3, col, -1)

        # Draw velocity arrow
        vx, vy = predictors[track_id].velocity
        spd = np.hypot(vx, vy)
        if spd > 1:
            sc = min(spd * 5, 50)
            ex, ey = int(cx + vx / spd * sc), int(cy + vy / spd * sc)
            cv2.arrowedLine(frame, (cx, cy), (ex, ey), col, 2, tipLength=0.3)

        # Draw prediction ray
        if SHOW_PRED:
            future_pts = predictors[track_id].predict_future_points(dt, PRED_FRAMES)
            for i in range(1, len(future_pts)):
                a = 1.0 - i / max(len(future_pts), 1)
                thick = max(1, int(2 * a))
                faded = tuple(int(c * a) for c in col)
                cv2.line(frame, future_pts[i - 1], future_pts[i], faded, thick, cv2.LINE_AA)
            if future_pts:
                cv2.circle(frame, future_pts[-1], 4, col, 1, cv2.LINE_AA)

        # Label
        label = f"ID:{track_id} Conf:{conf:.2f} Spd:{spd:.0f}"
        cv2.putText(frame, label, (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)

    return active_tracks

# ===================================================================
# MAIN LOOP
# ===================================================================
def main():
    print("Loading YOLOv8 Neural Network...")
    # Load the model
    model = YOLO(MODEL_NAME)
    print("Model loaded. Starting video stream...")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {CAMERA_INDEX}")

    # Try to force camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    predictors = {}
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

        # Downscale for faster neural network inference
        small = cv2.resize(frame, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)

        # ## RUN NEURAL NETWORK TRACKING ##
        # persist=True tells ByteTrack to keep track of IDs across frames
        # tracker='bytetrack.yaml' is the default, but we specify it for clarity
        results = model.track(
            small, 
            persist=True, 
            conf=CONF_THRESHOLD, 
            iou=IOU_THRESHOLD, 
            verbose=False
        )

        # Draw results
        n_tracks = draw_tracks(small, results, predictors, dt)

        # Draw HUD
        cv2.rectangle(small, (0, 0), (250, 60), (0, 0, 0), -1)
        cv2.putText(small, f"FPS: {fps_avg:.1f}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(small, f"NN Tracks: {n_tracks}", (10, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        # Upscale for display
        display = cv2.resize(small, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
        cv2.imshow("YOLOv8 Neural Tracker", display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
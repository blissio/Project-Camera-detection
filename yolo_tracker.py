"""
Modern Volleyball Tracker — YOLOv8 Neural Network + ByteTrack
=============================================================
"""

import cv2
import numpy as np
import time
from collections import deque
from ultralytics import YOLO
import torch

print("CUDA Available:", torch.cuda.is_available())
print("Using Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# ===================================================================
# CONFIGURATION
# ===================================================================
CAMERA_INDEX = "volleyball.mp4"
MODEL_NAME = "yolov8s.pt" 

CONF_THRESHOLD = 0.05  # Very low so it trusts tiny blurs
IOU_THRESHOLD = 0.45   

# Display
SHOW_PRED = True
PRED_FRAMES = 15

COLORS = [
    (0, 255, 120), (0, 180, 255), (255, 150, 0), (200, 0, 255),
    (255, 50, 100), (50, 255, 255), (255, 255, 100), (100, 255, 50),
]

# ===================================================================
# TRAJECTORY PREDICTOR 
# ===================================================================
class TrajectoryPredictor:
    def __init__(self, track_id):
        self.id = track_id
        self.history = deque(maxlen=10)
        self.velocity = (0.0, 0.0)

    def update(self, cx, cy):
        self.history.append((cx, cy))
        if len(self.history) >= 3:
            x1, y1 = self.history[-3]
            x2, y2 = self.history[-1]
            self.velocity = ((x2 - x1) / 2.0, (y2 - y1) / 2.0)

    def predict_future_points(self, dt, num_frames):
        if len(self.history) < 3: return []
        px, py = self.history[-1]
        vx, vy = self.velocity
        gravity = 9.8 * 50.0 * dt * dt 
        points = []
        curr_x, curr_y = px, py
        curr_vx, curr_vy = vx, vy
        for _ in range(num_frames):
            curr_vy += gravity 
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
        # Accept Sports Ball (32), Frisbee (37), or Kite (38)
        # YOLO frequently misclassifies small volleyballs as these!
        if cls not in [32, 37, 38]:
            continue

        active_tracks += 1
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        
        if track_id not in predictors:
            predictors[track_id] = TrajectoryPredictor(track_id)
        predictors[track_id].update(cx, cy)

        col = get_color(track_id)
        r = max((x2 - x1), (y2 - y1)) // 2

        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        cv2.circle(frame, (cx, cy), 3, col, -1)

        vx, vy = predictors[track_id].velocity
        spd = np.hypot(vx, vy)
        if spd > 1:
            sc = min(spd * 5, 50)
            ex, ey = int(cx + vx / spd * sc), int(cy + vy / spd * sc)
            cv2.arrowedLine(frame, (cx, cy), (ex, ey), col, 2, tipLength=0.3)

        if SHOW_PRED:
            future_pts = predictors[track_id].predict_future_points(dt, PRED_FRAMES)
            for i in range(1, len(future_pts)):
                a = 1.0 - i / max(len(future_pts), 1)
                thick = max(1, int(2 * a))
                faded = tuple(int(c * a) for c in col)
                cv2.line(frame, future_pts[i - 1], future_pts[i], faded, thick, cv2.LINE_AA)
            if future_pts:
                cv2.circle(frame, future_pts[-1], 4, col, 1, cv2.LINE_AA)

        label = f"ID:{track_id} Conf:{conf:.2f} Spd:{spd:.0f}"
        cv2.putText(frame, label, (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)

    return active_tracks

# ===================================================================
# MAIN LOOP
# ===================================================================
def main():
    print("Loading YOLOv8 Neural Network...")
    model = YOLO(MODEL_NAME)
    print("Model loaded. Starting video stream...")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {CAMERA_INDEX}")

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

        # ## RUN NEURAL NETWORK TRACKING ##
        # We pass the FULL HD 'frame' directly. No downscaling!
        # augment=True forces YOLO to flip/scale internally to find tiny objects.
        results = model.track(
            frame, 
            persist=True, 
            conf=CONF_THRESHOLD, 
            iou=IOU_THRESHOLD, 
            imgsz=1280,      
            augment=True,    # Secret weapon for small objects!
            verbose=True     # Print what it sees to the terminal
        )

        # Draw results on the full HD frame
        n_tracks = draw_tracks(frame, results, predictors, dt)

        # Draw HUD
        cv2.rectangle(frame, (0, 0), (250, 60), (0, 0, 0), -1)
        cv2.putText(frame, f"FPS: {fps_avg:.1f}", (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"NN Tracks: {n_tracks}", (10, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        # Show full HD frame
        cv2.imshow("YOLOv8 Neural Tracker", frame)

        # Change waitKey to 30 for normal video playback speed
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
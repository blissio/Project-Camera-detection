"""Volleyball tracker using VballNet ONNX with a yellow-ball fallback.

Optional VballNet setup:
    pip install onnxruntime-gpu
    This project includes a compatible model in the fast-volleyball-tracking
    repository folder referenced by MODEL_PATH below.

Without the ONNX file, the tracker uses yellow color, motion, and shape
filtering. The fallback is useful for this footage but is less accurate than
a volleyball-specific temporal model.
"""

from collections import deque
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

_dll_handles = []
_nvidia_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
if os.name == "nt" and _nvidia_root.exists():
    for _dll_dir in _nvidia_root.rglob("bin"):
        _dll_handles.append(os.add_dll_directory(str(_dll_dir)))

try:
    import onnxruntime as ort
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
except ImportError:
    ort = None


VIDEO_PATH = "output.mp4"
MODEL_PATH = Path(
    "fast-volleyball-tracking-inference-0.0.1/models/"
    "VballNetV1_seq9_grayscale_148_h288_w512.onnx"
)
INPUT_WIDTH = 512
INPUT_HEIGHT = 288
SEQ_LEN = 9
HEATMAP_THRESHOLD = 0.35
MIN_DETECTION_CONFIDENCE = 0.45
INITIAL_CONFIRM_DISTANCE = 120.0

MAX_MISSED = 15
GRAVITY_PX = 0.6
GATING_DISTANCE = 180.0
MAX_DYNAMIC_GATE = 420.0
TRAIL_LENGTH = 64
PRED_LENGTH = 15

TOUCH_ACCEL_THRESHOLD = 8.0
TOUCH_DEBOUNCE = 8
RALLY_TIMEOUT = 45

YELLOW_LOWER = np.array([15, 90, 70], dtype=np.uint8)
YELLOW_UPPER = np.array([45, 255, 255], dtype=np.uint8)
MIN_YELLOW_AREA = 8
MAX_YELLOW_AREA = 1500


class VballNetDetector:
    def __init__(self, model_path):
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        print(f"VballNet providers: {self.session.get_providers()}")

    def detect(self, frames):
        gray_frames = [
            cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                       (INPUT_WIDTH, INPUT_HEIGHT)).astype(np.float32) / 255.0
            for frame in frames
        ]
        tensor = np.transpose(np.stack(gray_frames, axis=2)[None], (0, 3, 1, 2))
        output = np.asarray(self.session.run([self.output_name], {self.input_name: tensor})[0])
        heatmaps = output[0] if output.ndim == 4 else output
        if heatmaps.ndim != 3:
            raise RuntimeError(f"Unexpected VballNet output shape: {output.shape}")

        height, width = frames[0].shape[:2]
        detections = []
        for heatmap in heatmaps[:len(frames)]:
            heatmap = heatmap.astype(np.float32)
            _, binary = cv2.threshold(heatmap, HEATMAP_THRESHOLD, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                detections.append(None)
                continue
            contour = max(contours, key=cv2.contourArea)
            moments = cv2.moments(contour)
            if moments["m00"] == 0:
                detections.append(None)
                continue
            x = moments["m10"] / moments["m00"] * width / INPUT_WIDTH
            y = moments["m01"] / moments["m00"] * height / INPUT_HEIGHT
            confidence = float(np.max(heatmap[binary > 0]))
            detections.append(
                (x, y, confidence)
                if confidence >= MIN_DETECTION_CONFIDENCE else None
            )
        return detections


def yellow_candidates(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    candidates = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if not MIN_YELLOW_AREA <= area <= MAX_YELLOW_AREA:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        aspect = max(width, height) / max(min(width, height), 1)
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / max(perimeter * perimeter, 1e-6)
        if aspect <= 1.8 and circularity >= 0.45:
            candidates.append((x + width / 2, y + height / 2, 0.8))
    return candidates


class BallTracker:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32)
        self.initialized = False
        self.missed = 0
        self.history = deque(maxlen=TRAIL_LENGTH)
        self.last_velocity = np.zeros(2, dtype=np.float32)

    def reset(self):
        self.initialized = False
        self.missed = 0
        self.history.clear()
        self.last_velocity[:] = 0

    def correct(self, x, y, confidence=1.0):
        if not self.initialized:
            state = np.array([[x], [y], [0], [0]], np.float32)
            self.kf.statePre = state.copy()
            self.kf.statePost = state.copy()
            self.initialized = True
            self.history.append((int(x), int(y)))
            return False

        predicted = self.kf.statePre[:2, 0]
        speed = float(np.linalg.norm(self.kf.statePre[2:4, 0]))
        gate = min(MAX_DYNAMIC_GATE, max(GATING_DISTANCE, 70.0 + speed * 2.5))
        if np.linalg.norm(np.array([x, y]) - predicted) > gate:
            return False

        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * max(0.2, 2.0 - confidence)
        self.kf.correct(np.array([[x], [y]], np.float32))
        velocity = self.kf.statePost[2:4, 0].copy()
        acceleration = float(np.linalg.norm(velocity - self.last_velocity))
        self.last_velocity = velocity
        self.missed = 0
        self.history.append((int(x), int(y)))
        return acceleration >= TOUCH_ACCEL_THRESHOLD

    def predict(self):
        if not self.initialized:
            return None
        prediction = self.kf.predict()
        self.kf.statePre[3, 0] += GRAVITY_PX
        return int(prediction[0, 0]), int(prediction[1, 0])

    def position(self):
        return int(self.kf.statePost[0, 0]), int(self.kf.statePost[1, 0])

    def velocity(self):
        return float(self.kf.statePost[2, 0]), float(self.kf.statePost[3, 0])

    def future_points(self):
        x, y = self.position()
        vx, vy = self.velocity()
        points = []
        for _ in range(PRED_LENGTH):
            vy += GRAVITY_PX
            x += vx
            y += vy
            points.append((int(x), int(y)))
        return points


class Stats:
    def __init__(self):
        self.rallies = 0
        self.touches = 0
        self.bounces = 0
        self.rally_touches = 0
        self.frames_missing = 0
        self.active = False
        self.cooldown = 0

    def update(self, visible, touch, y, vy, frame_height):
        if visible:
            self.frames_missing = 0
            if not self.active:
                self.active = True
                self.rallies += 1
                self.rally_touches = 0
            if touch and self.cooldown == 0:
                self.touches += 1
                self.rally_touches += 1
                self.cooldown = TOUCH_DEBOUNCE
            if y > frame_height * 0.72 and vy < -2:
                self.bounces += 1
        else:
            self.frames_missing += 1
            if self.frames_missing > RALLY_TIMEOUT:
                self.active = False
        self.cooldown = max(0, self.cooldown - 1)

    def draw(self, frame, fps, speed):
        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 8), (310, 132), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        color = (0, 255, 120) if self.active else (200, 200, 200)
        lines = [
            f"Rallies: {self.rallies}", f"Touches: {self.touches}",
            f"Rally touches: {self.rally_touches}", f"Bounces: {self.bounces}",
            f"Speed: {speed:.1f} px/frame  FPS: {fps:.1f}",
        ]
        for index, text in enumerate(lines):
            cv2.putText(frame, text, (16, 30 + index * 21),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)


def draw_tracker(frame, tracker, visible):
    if not tracker.initialized:
        return
    x, y = tracker.position()
    vx, vy = tracker.velocity()
    color = (0, 255, 120) if visible else (0, 160, 255)
    for index in range(1, len(tracker.history)):
        alpha = index / len(tracker.history)
        trail_color = tuple(int(channel * alpha) for channel in color)
        cv2.line(frame, tracker.history[index - 1], tracker.history[index], trail_color, 2)
    cv2.circle(frame, (x, y), 9, color, 2)
    speed = np.hypot(vx, vy)
    if speed > 1:
        length = min(speed * 4, 70)
        end = (int(x + vx / speed * length), int(y + vy / speed * length))
        cv2.arrowedLine(frame, (x, y), end, color, 2, tipLength=0.25)
    future = tracker.future_points()
    for index in range(1, len(future)):
        alpha = 1.0 - index / len(future)
        faded = tuple(int(channel * alpha) for channel in color)
        cv2.line(frame, future[index - 1], future[index], faded, 1, cv2.LINE_AA)


def main():
    video = Path(VIDEO_PATH)
    if not video.exists():
        raise FileNotFoundError(f"Video not found: {video.resolve()}")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video.resolve()}")

    detector = None
    if ort is not None and MODEL_PATH.exists():
        detector = VballNetDetector(MODEL_PATH)
    else:
        print("VballNet model unavailable; using yellow-ball fallback detector.")
        if ort is None:
            print("Install onnxruntime-gpu to enable VballNet.")

    tracker = BallTracker()
    stats = Stats()
    pending_detection = None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    display_fps = fps
    last_time = time.perf_counter()
    next_display = last_time

    while True:
        frames = []
        for _ in range(SEQ_LEN if detector is not None else 1):
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        if not frames:
            break

        if detector is not None:
            actual_frame_count = len(frames)
            if actual_frame_count < SEQ_LEN:
                frames_for_detection = frames + [frames[-1]] * (SEQ_LEN - actual_frame_count)
            else:
                frames_for_detection = frames
            detections = detector.detect(frames_for_detection)[:actual_frame_count]
        else:
            detections = [yellow_candidates(frames[0])]
        for frame, detection in zip(frames, detections):
            tracker.predict()
            visible = False
            touch = False
            if detector is not None:
                if detection is not None:
                    x, y, confidence = detection
                    if not tracker.initialized:
                        if (pending_detection is not None and
                                np.hypot(x - pending_detection[0], y - pending_detection[1])
                                <= INITIAL_CONFIRM_DISTANCE):
                            tracker.correct(x, y, confidence)
                            pending_detection = None
                            visible = True
                        else:
                            pending_detection = (x, y, confidence)
                    else:
                        pending_detection = None
                        touch = tracker.correct(x, y, confidence)
                        visible = tracker.missed == 0
                else:
                    pending_detection = None
            elif detection:
                candidates = sorted(detection, key=lambda item: item[2], reverse=True)
                if tracker.initialized:
                    px, py = tracker.position()
                    candidates.sort(key=lambda item: (item[0] - px) ** 2 + (item[1] - py) ** 2)
                x, y, confidence = candidates[0]
                touch = tracker.correct(x, y, confidence)
                visible = tracker.missed == 0

            if tracker.initialized and not visible:
                tracker.missed += 1
                if tracker.missed > MAX_MISSED:
                    tracker.reset()

            speed = np.hypot(*tracker.velocity()) if tracker.initialized else 0.0
            y = tracker.position()[1] if tracker.initialized else 0
            vy = tracker.velocity()[1] if tracker.initialized else 0.0
            stats.update(visible, touch, y, vy, frame.shape[0])
            now = time.perf_counter()
            display_fps = 0.9 * display_fps + 0.1 / max(now - last_time, 1e-6)
            last_time = now
            draw_tracker(frame, tracker, visible)
            stats.draw(frame, display_fps, speed)
            cv2.imshow("Volleyball Tracker v3", frame)
            next_display += 1.0 / fps
            remaining = next_display - time.perf_counter()
            if cv2.waitKey(max(1, round(1000 * remaining))) & 0xFF == ord("q"):
                cap.release()
                cv2.destroyAllWindows()
                return

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

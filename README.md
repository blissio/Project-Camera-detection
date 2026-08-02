# Obj-Detection

A compact object-detection and tracking project using YOLOv8 models and custom tracking utilities (Kalman filter + tracker).

## Contents

- `yolo_tracker.py`: detection + tracking pipeline (inference + simple tracker integration).
- `6D Kalman filter.py`: Kalman filter implementation used for smoothing/tracking object state.
- `volleyball/`: dataset, training scripts, and dataset config for a volleyball dataset.
- `yolov8n.pt`, `yolov8s.pt`: example YOLOv8 weights included for quick inference.
- `runs/`: outputs from detection and training runs (models, logs, predictions).

## Quickstart

1. Install dependencies (recommended Python 3.8+):

```bash
pip install ultralytics opencv-python numpy filterpy torch torchvision
# or, if you have a `requirements.txt`, run:
pip install -r requirements.txt
```

2. Run detection + tracking on a video or webcam using the tracking script:

```bash
python yolo_tracker.py --source path/to/video.mp4 --weights yolov8s.pt
```

Options for `yolo_tracker.py` (see the script header): source (file or device), weights, conf/score thresholds, and output folder.

3. Train or fine-tune on the volleyball dataset:

```bash
# Example — see volleyball/train.py for the exact training flow and args
python volleyball/train.py --data volleyball/data.yaml --weights yolov8s.pt
```

Training outputs and logs are saved under `volleyball/runs/` or the top-level `runs/` folder.

## Dataset

The volleyball dataset is in the `volleyball/` folder. Expected structure:

- `volleyball/data.yaml` — dataset config (class names, train/val paths).
- `volleyball/train/images`, `volleyball/train/labels` — training images and labels.
- `volleyball/valid/images`, `volleyball/valid/labels` — validation images and labels.
- `volleyball/test` — sample test images and labels.

Annotations are standard YOLO format (one line per object: `class x_center y_center width height`, normalized).

## Scripts & Notes

- `yolo_tracker.py` integrates YOLOv8 inference with a lightweight tracker. Adjust confidence and IOU thresholds in the script to tune detections.
- `6D Kalman filter.py` contains the state/measurement model used by the tracker; you can adapt process/measurement noise for your scenario.
- Use the provided `yolov8n.pt` or `yolov8s.pt` weights for quick testing. For production/accuracy, train a custom model on `volleyball/`.

## Outputs

- Detections, visualized frames, and per-run artifacts are saved under `runs/detect/` and `runs/train/`.
- Saved model weights from training appear under `runs/train/weights/`.

## Tips & Troubleshooting

- If detection is too noisy: increase `--conf` threshold or tune Kalman filter noise parameters.
- If tracking identity switches occur: try adjusting association logic (IOU vs. embedding) or increase tracker state dimensionality.
- For GPU acceleration, ensure `torch` is installed with CUDA support and the CUDA drivers are present.

## Next steps (recommended)

- Add a `requirements.txt` listing exact package versions used for reproducibility.
- Add example commands and expected outputs for common tasks (inference, training, evaluation).
- Add unit tests for the Kalman filter and tracker to guard future changes.

## License & Contact

This repository does not currently include a license. If you want to share or open-source it, add a `LICENSE` file (e.g., MIT).

Questions or improvements — open an issue or contact the repository owner.

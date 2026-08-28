# Volleyball Ball Tracker

This project detects and tracks a volleyball in `output.mp4` using a temporal VballNet ONNX model. It uses the NVIDIA GPU through ONNX Runtime when CUDA libraries are available, and falls back to CPU execution when they are not.

## Current entry point

Run `New_track.py`. It is the current tracker and is configured for the files already included in this workspace.

```powershell
.\.venv\Scripts\python.exe .\New_track.py
```

Press `Q` in the video window to stop.

## How it works

1. Nine consecutive grayscale frames are resized to `512 x 288` and normalized.
2. VballNet produces one heatmap for each frame.
3. The strongest heatmap region is converted into an `(x, y)` ball position.
4. A Kalman filter smooths the trajectory, predicts through short missed detections, and rejects implausible jumps.
5. The display shows the ball position, past trail, predicted path, speed, FPS, rallies, touches, and bounces.

The model is a volleyball-specific temporal detector, so it is more appropriate for tiny or motion-blurred balls than a generic COCO YOLO model.

## Included model and video

`New_track.py` currently uses:

```text
Video: output.mp4
Model: fast-volleyball-tracking-inference-0.0.1/models/VballNetV1_seq9_grayscale_148_h288_w512.onnx
```

The model comes from the included `fast-volleyball-tracking-inference-0.0.1` repository. The `148` model is used because that repository lists it as the highest-accuracy compatible heatmap model.

To use another video, edit `VIDEO_PATH` near the top of `New_track.py`. To use another compatible model, edit `MODEL_PATH`.

## Installation on Windows

Create or use the workspace virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The project is tested with Python 3.12. Use the `.venv` interpreter when running the script so the installed packages and CUDA libraries are found.

## NVIDIA GPU setup

The tracker uses `CUDAExecutionProvider` when ONNX Runtime can load the CUDA libraries. The script registers the NVIDIA DLL directories automatically on Windows.

Check the active providers:

```powershell
.\.venv\Scripts\python.exe -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

When GPU support is working, the list includes:

```text
CUDAExecutionProvider
```

When the model starts, it prints the session providers. The expected output includes:

```text
VballNet providers: ['CUDAExecutionProvider', 'CPUExecutionProvider']
```

If CUDA cannot load, the script still runs with `CPUExecutionProvider`. Confirm that `nvidia-smi` works and that the NVIDIA runtime packages in `requirements.txt` installed successfully.

## Fallback mode

If ONNX Runtime or the model file is unavailable, `New_track.py` falls back to yellow color, motion, and shape filtering. This fallback can run without the ONNX model, but it is less reliable and may produce false positives in scenes containing yellow objects.

## Tuning

Important settings are near the top of `New_track.py`:

- `HEATMAP_THRESHOLD`: increase to reject weak detections; decrease if the ball is missed.
- `MIN_DETECTION_CONFIDENCE`: minimum accepted heatmap confidence.
- `GATING_DISTANCE`: normal maximum correction distance.
- `MAX_DYNAMIC_GATE`: maximum distance allowed during fast movement.
- `MAX_MISSED`: number of missed frames before resetting the track.
- `GRAVITY_PX`: empirical downward acceleration used during prediction.

For fast passes, increase `MAX_DYNAMIC_GATE` moderately. If random objects are tracked, increase `HEATMAP_THRESHOLD` and `MIN_DETECTION_CONFIDENCE` together.

## Other scripts

- `yolo_tracker.py`: earlier YOLO and color-based tracker.
- `6D Kalman filter.py`: earlier classical detector-fusion tracker.
- `volleyball/`: YOLO training dataset, configuration, and training outputs.
- `fast-volleyball-tracking-inference-0.0.1/`: upstream VballNet inference repository, models, and reference scripts.
- `requirements.txt`: Python dependencies for the current tracker.

## Outputs

`New_track.py` currently displays the processed video and statistics but does not write an output video or CSV. The upstream repository contains headless inference scripts for generating `ball.csv` and processed videos if export is needed.

## Troubleshooting

**The wrong video opens**

Check `VIDEO_PATH` in `New_track.py` and run the script from the project directory.

**The model is not found**

Check that this file exists:

```text
fast-volleyball-tracking-inference-0.0.1/models/VballNetV1_seq9_grayscale_148_h288_w512.onnx
```

**CUDA is not active**

Use the workspace interpreter, check `onnxruntime.get_available_providers()`, and run `nvidia-smi`. The script will explicitly print whether the session is using CUDA or CPU.

**The ball is missed**

Try lowering `HEATMAP_THRESHOLD` slightly, or inspect the video resolution and lighting. The tracker is designed for a mostly fixed camera; large camera pans and zooms can reduce accuracy.

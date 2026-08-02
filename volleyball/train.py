from ultralytics import YOLO

# This wrapper is REQUIRED on Windows to prevent multiprocessing crashes!
if __name__ == '__main__':
    print("Loading base model...")
    model = YOLO('yolov8s.pt')

    print("Starting training! This will take a few minutes...")
    # Train the model on your volleyball dataset
    model.train(
        data='data.yaml', 
        epochs=50,       
        imgsz=640,       
        batch=8,         # Lowered to 8 to prevent Out-Of-Memory on 4GB GPU
        device=0         # 0 tells it to use your NVIDIA GPU
    )

    print("Training complete! Your custom model is saved in runs/detect/train/weights/best.pt")
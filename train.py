from ultralytics import YOLO
import multiprocessing

def main():
    model = YOLO("yolov8n-seg.pt")

    model.train(
        data="data.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        workers=0,
        device=0,
        project="runs"
    )

if __name__ == "__main__":
    multiprocessing.freeze_support()  # 🔥 important for Windows
    main()
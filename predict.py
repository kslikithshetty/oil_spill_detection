from ultralytics import YOLO
import os

def main():
    model = YOLO("best.pt")

    image_path = "samples/sample_test.jpg"
    
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return

    print("Running advanced inference...")
    # Advanced configuration to improve accuracy and reduce false positives
    results = model(
        image_path,
        conf=0.1,           # Lowered threshold for undertrained model
        iou=0.4,            # Tune Non-Max Suppression
        retina_masks=True,  # High resolution masks for smooth boundaries
        half=False,         # Use False since true may not work on CPU fallback
        save=True,          # Save the image automatically
        project="runs",     # Folder structure
        name="enhanced_predict",
        exist_ok=True
    )

    # Output metrics
    for res in results:
        count = len(res.boxes)
        print(f"Detected {count} oil spill(s) in {image_path}")
        print(f"Results saved to: {res.save_dir}")

if __name__ == "__main__":
    main()
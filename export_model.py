from ultralytics import YOLO

def main():
    print("Loading PyTorch model...")
    model = YOLO("best.pt")
    
    print("Exporting to ONNX format...")
    # opset 12 is widely supported for deployment (e.g. TensorRT, OpenVINO, ONNXRuntime)
    model.export(format="onnx", opset=12, dynamic=False, half=False)
    
    print("Export complete! You can now use best.onnx for production deployment.")

if __name__ == "__main__":
    main()

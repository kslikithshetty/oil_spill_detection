from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from ultralytics import YOLO
import cv2
import numpy as np

app = FastAPI(title="Oil Spill Detection API", description="REST API for YOLOv8 Oil Spill Segmentation")

# Pre-load the model to memory
model = YOLO("best.pt")

@app.post("/predict/")
async def predict_image(file: UploadFile = File(...), conf: float = 0.1):
    # Read the uploaded image bytes
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        return JSONResponse(status_code=400, content={"error": "Invalid image format"})
    
    # Run YOLO inference
    results = model(img, conf=conf, retina_masks=True)
    
    # Extract prediction data
    detections = []
    if results[0].boxes:
        for box in results[0].boxes:
            b = box.xyxy[0].tolist() # Bounding box coordinates
            c = float(box.conf)      # Confidence score
            detections.append({"bbox": b, "confidence": c, "class": "oil_spill"})
            
    return {"spills_detected": len(detections), "detections": detections}

if __name__ == "__main__":
    import uvicorn
    # Start the local development server (deploy with gunicorn or similar in production)
    uvicorn.run(app, host="0.0.0.0", port=8000)

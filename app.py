import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Oil Spill Detection", page_icon="🌊", layout="wide")

st.title("🛰️ Oil Spill Detection using SAR Imagery")
st.markdown("This dashboard demonstrates an AI model trained on Synthetic Aperture Radar (SAR) imagery to detect and segment oil spills.")

@st.cache_resource
def load_model():
    return YOLO("best.pt")

try:
    model = load_model()
except Exception as e:
    st.error(f"Failed to load model 'best.pt'. Ensure it exists in the current directory. Error: {e}")
    st.stop()

st.sidebar.header("Inference Settings")
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.01, 1.0, 0.10, 0.01)
iou_threshold = st.sidebar.slider("IoU Threshold (NMS)", 0.1, 1.0, 0.4, 0.05)
use_tta = st.sidebar.checkbox("Enable Test-Time Augmentation (TTA)", value=False, help="Increases accuracy by running inference on augmented variants, but slows down execution.")

uploaded_file = st.file_uploader("Upload SAR Image...", type=["jpg", "png", "jpeg", "tif"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Image")
        st.image(image, use_column_width=True)

    with st.spinner("Running AI Inference..."):
        results = model(image, conf=conf_threshold, iou=iou_threshold, retina_masks=True)
        
        # Plot results
        res_plotted = results[0].plot(labels=True, conf=True)
        
        with col2:
            st.subheader("Detection Results")
            st.image(res_plotted, use_column_width=True)
        
        st.subheader("Inference Metrics")
        num_spills = len(results[0].boxes) if results[0].boxes else 0
        speed_ms = results[0].speed['inference']
        
        met1, met2, met3 = st.columns(3)
        met1.metric("Detected Oil Spills", num_spills)
        met2.metric("Inference Speed", f"{speed_ms:.1f} ms")
        met3.metric("Deployment Format", "PyTorch (.pt)")
        
        if num_spills > 0:
            st.success("Oil spills detected! Review the segmentation mask above.")
        else:
            st.info("No reliable oil spills detected. Try lowering the confidence threshold if you suspect a missed target.")

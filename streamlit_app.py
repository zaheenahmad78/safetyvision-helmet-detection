import os
from collections import Counter

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
import cv2 # Import cv2 for color conversion

st.set_page_config(page_title="SafetyVision AI", page_icon="🪖", layout="wide")

MODEL_PATH = "best.pt"

NO_HELMET_CLASSES = {"head", "no helmet", "no_helmet", "without helmet", "without_helmet"}
HELMET_CLASSES = {"helmet", "hardhat", "hard hat"}


@st.cache_resource
def load_model():
    from ultralytics import YOLO

    if not os.path.exists(MODEL_PATH):
        return None
    return YOLO(MODEL_PATH)


st.title("🪖 SafetyVision AI - Construction Site Safety Monitor")
st.markdown("Upload a construction site image to detect helmets and workers.")

model = load_model()
if model is None:
    st.error("Model file (best.pt) not found!")
    st.stop()

conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image).convert("RGB")
    img_array = np.array(image)

    with st.spinner("Detecting..."):
        results = model(img_array, conf=conf)

    # Get annotated image in BGR (from YOLO)
    annotated_img_bgr = results[0].plot()
    
    # Convert BGR to RGB for correct colors in Streamlit
    annotated_img_rgb = cv2.cvtColor(annotated_img_bgr, cv2.COLOR_BGR2RGB)

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Original Image")
    with col2:
        # Removed channels="BGR" because we already converted to RGB
        st.image(annotated_img_rgb, caption="Detection Result")

    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        st.info("No objects detected")
    else:
        names = model.names
        counts = Counter(names[int(c)].lower() for c in boxes.cls.tolist())

        helmets = sum(v for k, v in counts.items() if k in HELMET_CLASSES)
        no_helmets = sum(v for k, v in counts.items() if k in NO_HELMET_CLASSES)
        persons = counts.get("person", 0)

        m1, m2, m3 = st.columns(3)
        m1.metric("Helmets", helmets)
        m2.metric("Without helmet", no_helmets)
        m3.metric("Persons", persons)

        if no_helmets > 0:
            st.warning(f"⚠️ {no_helmets} worker(s) detected without a helmet!")
        elif helmets > 0:
            st.success("✅ All detected workers are wearing helmets.")

        with st.expander("All detections by class"):
            st.write(dict(counts))

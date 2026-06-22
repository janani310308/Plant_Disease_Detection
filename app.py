import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load model
model = load_model("plant_disease_model.h5")
class_names = np.load("class_names.npy", allow_pickle=True)

# Title
st.title("🌿 AI Plant Disease Detection System")

# Upload image
uploaded_file = st.file_uploader("Upload Plant Leaf Image", type=["jpg", "jpeg", "png","webp"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, use_container_width=True)

    # preprocess
    img = img.resize((150, 150))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # prediction
    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    st.success(f"🌿 Disease: {predicted_class}")
    st.info(f"📊 Confidence: {confidence:.2f}%")
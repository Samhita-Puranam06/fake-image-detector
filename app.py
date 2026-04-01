import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page config
st.set_page_config(page_title="Fake Image Detector", layout="centered")

# Custom CSS
st.markdown("""
    <style>
    .main {
        background: linear-gradient(to right, #1e1e2f, #2b2b45);
        color: white;
    }
    .stButton>button {
        background-color: #ff4b4b;
        color: white;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# Load model
model = tf.keras.models.load_model("fake_image_model.h5")

IMG_SIZE = 224

# Prediction function
def predict_image(img):
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        return "🚨 Fake", prediction
    else:
        return "✅ Real", 1 - prediction

# UI
st.title("🧠 Fake Image Detection System")
st.write("Upload an image and detect whether it's real or AI-generated.")

uploaded_file = st.file_uploader("📤 Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    img = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.image(img, caption="Uploaded Image", use_column_width=True)

    with col2:
        label, score = predict_image(img)
        st.metric("Prediction", label)
        st.metric("Confidence", f"{score:.2f}")

        if "Fake" in label:
            st.error("This image is likely AI-generated.")
        else:
            st.success("This image appears real.")
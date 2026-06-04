import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# =========================
# Page Config
# =========================
st.set_page_config(
    page_title="Food Freshness Detection",
    page_icon="🍎",
    layout="centered"
)

# =========================
# Custom CSS Design
# =========================
st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }

    .title {
        
        text-align: center;.
        font-size: 42px;
        font-weight: 800;
        color: #1f2937;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        color: #6b7280;
        margin-bottom: 30px;
    }

    .card {
        background-color: white;
        padding: 25px;
        border-radius: 18px;
        box-shadow: 0px 4px 18px rgba(0, 0, 0, 0.08);
        margin-bottom: 25px;
    }

    .result-card {
        background-color: white;
        padding: 25px;
        border-radius: 18px;
        box-shadow: 0px 4px 18px rgba(0, 0, 0, 0.08);
        text-align: center;
        margin-top: 20px;
    }

    .fresh {
        color: #16a34a;
        font-size: 34px;
        font-weight: 800;
    }

    .rotten {
        color: #dc2626;
        font-size: 34px;
        font-weight: 800;
    }

    .normal {
        color: #2563eb;
        font-size: 30px;
        font-weight: 800;
    }

    .footer {
        text-align: center;
        color: #9ca3af;
        font-size: 14px;
        margin-top: 40px;
    }

    .stButton>button {
        width: 100%;
        border-radius: 12px;
        height: 50px;
        font-size: 18px;
        font-weight: 700;
        background-color: #2563eb;
        color: white;
        border: none;
    }

    .stButton>button:hover {
        background-color: #1d4ed8;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# =========================
# Header
# =========================
st.markdown("<div class='title'>🍎 Food Freshness Detection</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>Upload a fruit image and let the CNN model predict whether it is Fresh or Rotten.</div>",
    unsafe_allow_html=True
)

# =========================
# Paths
# =========================
MODEL_PATH = "food_freshness_model.h5"
CLASS_FILE = "class_names.json"
IMG_SIZE = 224

# =========================
# Load Model and Classes
# =========================
@st.cache_resource(show_spinner=False)
def load_cnn_model():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    # Warm-up prediction, reduces delay during first real prediction
    dummy_input = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    model.predict(dummy_input, verbose=0)

    return model


@st.cache_data(show_spinner=False)
def load_class_names():
    with open(CLASS_FILE, "r") as f:
        classes = json.load(f)

    # Handles both list and dictionary class formats
    if isinstance(classes, dict):
        classes = [classes[str(i)] if str(i) in classes else classes[i] for i in range(len(classes))]

    return classes


try:
    with st.spinner("Loading CNN model... Please wait."):
        model = load_cnn_model()
        class_names = load_class_names()
except Exception as e:
    st.error("❌ Model files not found.")
    st.warning("First run `main.ipynb` and generate these files:")
    st.code("""
food_freshness_model.h5
class_names.json
""")
    st.stop()

# =========================
# Upload Section
# =========================
st.markdown("<div class='card'>", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "📤 Upload Fruit Image",
    type=["jpg", "jpeg", "png"]
)

st.markdown("</div>", unsafe_allow_html=True)

# =========================
# Prediction Section
# =========================
if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### Uploaded Image")
        st.image(img, use_container_width=True)

    with col2:
        st.markdown("### Image Details")
        st.write(f"**File name:** {uploaded_file.name}")
        st.write(f"**Image size:** {img.size[0]} x {img.size[1]}")
        st.write(f"**Model input size:** {IMG_SIZE} x {IMG_SIZE}")

        predict_btn = st.button("🔍 Predict Freshness")

    if predict_btn:
        with st.spinner("Analyzing image using CNN model..."):
            img_resized = img.resize((IMG_SIZE, IMG_SIZE))
            img_array = np.array(img_resized, dtype=np.float32) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            prediction = model.predict(img_array, verbose=0)

            predicted_index = int(np.argmax(prediction))
            predicted_class = class_names[predicted_index]
            confidence = float(np.max(prediction) * 100)

        st.markdown("<div class='result-card'>", unsafe_allow_html=True)

        st.markdown("## Prediction Result")

        if "fresh" in predicted_class.lower():
            st.markdown("<div class='fresh'>Fresh Fruit ✅</div>", unsafe_allow_html=True)

        elif "rotten" in predicted_class.lower() or "rot" in predicted_class.lower():
            st.markdown("<div class='rotten'>Rotten Fruit ❌</div>", unsafe_allow_html=True)

        else:
            st.markdown(f"<div class='normal'>{predicted_class}</div>", unsafe_allow_html=True)

        st.write("---")
        st.write(f"**Predicted Class:** `{predicted_class}`")
        st.write(f"**Confidence:** `{confidence:.2f}%`")

        st.progress(int(confidence))

        if confidence < 60:
            st.warning("⚠️ Confidence is low. Try uploading a clearer image.")
        elif confidence >= 85:
            st.success("✅ Model is highly confident in this prediction.")
        else:
            st.info("ℹ️ Model confidence is moderate.")

        st.markdown("</div>", unsafe_allow_html=True)

else:
    st.info("👆 Upload an image to start prediction.")

# =========================
# Footer
# =========================
st.markdown(
    "<div class='footer'>Made with CNN + TensorFlow + Streamlit 🚀</div>",
    unsafe_allow_html=True
)
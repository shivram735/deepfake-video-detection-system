import streamlit as st
import cv2
import numpy as np
import joblib
import matplotlib.pyplot as plt
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# =================================================
# PAGE CONFIG
# =================================================
st.set_page_config(
    page_title="Deepfake Detection AI",
    page_icon="🧠",
    layout="wide"
)

# =================================================
# SESSION STATE
# =================================================
if "frame_probs" not in st.session_state:
    st.session_state.frame_probs = None
if "final_prob" not in st.session_state:
    st.session_state.final_prob = None
if "final_label" not in st.session_state:
    st.session_state.final_label = None

# =================================================
# STYLING (LANDING PAGE LOOK)
# =================================================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#0f2027,#203a43,#2c5364);
    font-family: 'Segoe UI', sans-serif;
    color: white;
}
.hero {
    text-align:center;
    padding:50px 0 30px;
}
.hero h1 {
    font-size:48px;
    font-weight:800;
}
.hero p {
    font-size:18px;
    color:#cfd8dc;
}
.card {
    background: rgba(255,255,255,0.1);
    border-radius:18px;
    padding:30px;
    margin-top:20px;
}
.result-fake {
    border:2px solid #ff4b4b;
    color:#ffb3b3;
}
.result-real {
    border:2px solid #2ecc71;
    color:#b7f7d0;
}
.metric {
    font-size:36px;
    font-weight:800;
}
.section-title {
    font-size:28px;
    font-weight:700;
    margin-top:40px;
}
footer {
    text-align:center;
    color:#9ca3af;
    padding:40px 0 10px;
}
</style>
""", unsafe_allow_html=True)

# =================================================
# HERO SECTION
# =================================================
st.markdown("""
<div class="hero">
    <h1>🧠 Deepfake Video Detection</h1>
    <p>AI-powered system to detect manipulated videos with explainable insights</p>
</div>
""", unsafe_allow_html=True)

# =================================================
# LOAD MODEL
# =================================================
@st.cache_resource
def load_models():
    cnn = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")
    clf = joblib.load("deepfake_model.pkl")
    return cnn, clf

feature_model, model = load_models()

# =================================================
# FEATURE EXTRACTION
# =================================================
def extract_feature(frame):
    frame = cv2.resize(frame, (224,224))
    frame = preprocess_input(frame)
    frame = np.expand_dims(frame, axis=0)
    return feature_model.predict(frame, verbose=0)[0]

# =================================================
# UPLOAD SECTION
# =================================================
import tempfile
import os

# ... (rest of imports are same, no change needed there)

# ... (rest of code until upload section)

# =================================================
# UPLOAD SECTION
# =================================================
st.markdown("<div class='section-title'>📤 Upload Video</div>", unsafe_allow_html=True)
uploaded_video = st.file_uploader("Upload MP4 video file", type=["mp4"])

if uploaded_video:
    # Use tempfile to handle video upload safely
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tfile.write(uploaded_video.read())
    tfile.close() # Close the file so OpenCV can open it

    try:
        cap = cv2.VideoCapture(tfile.name, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            st.error("Unable to open video. Please upload a valid MP4.")
            os.remove(tfile.name) # Clean up
            st.stop()

        frame_probs = []
        preview = st.empty()
        progress = st.progress(0)

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        processed = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            try:
                feat = extract_feature(frame)
                prob = model.predict_proba([feat])[0][1]
                frame_probs.append(prob)

                label = "FAKE" if prob > 0.5 else "REAL"
                color = (0,0,255) if label=="FAKE" else (0,255,0)

                cv2.putText(frame, f"{label} ({prob:.2f})",
                            (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

                preview.image(frame, channels="BGR")
                processed += 1
                progress.progress(min(processed/total,1.0))
            except Exception as e:
                st.error(f"Error processing frame {processed}: {str(e)}")
                break

        cap.release()
        
        # Clean up temp file
        try:
            os.remove(tfile.name) 
        except PermissionError:
            pass # Sometimes file is still locked, OS will clean up later

        if frame_probs:
            st.session_state.frame_probs = frame_probs
            st.session_state.final_prob = float(np.mean(frame_probs))
            st.session_state.final_label = "FAKE" if st.session_state.final_prob > 0.5 else "REAL"
        else:
            st.warning("No frames could be processed.")

    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        # enhancing error message
        st.code(str(e))

# =================================================
# RESULT SECTION
# =================================================
if st.session_state.frame_probs:

    st.markdown("<div class='section-title'>🔍 Detection Result</div>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    with col1:
        result_class = "result-fake" if st.session_state.final_label=="FAKE" else "result-real"
        st.markdown(
            f"<div class='card {result_class}'><h2>{st.session_state.final_label}</h2></div>",
            unsafe_allow_html=True)

    with col2:
        st.markdown(
            f"<div class='card'><div class='metric'>{st.session_state.final_prob:.2f}</div>"
            "<p>Fake Probability</p></div>",
            unsafe_allow_html=True)

    with col3:
        st.markdown(
            f"<div class='card'><div class='metric'>{len(st.session_state.frame_probs)}</div>"
            "<p>Frames Analyzed</p></div>",
            unsafe_allow_html=True)

    # =================================================
    # INSIGHTS SECTION
    # =================================================
    st.markdown("<div class='section-title'>📊 AI Insights</div>", unsafe_allow_html=True)

    g1, g2 = st.columns(2)

    with g1:
        fig1, ax1 = plt.subplots()
        ax1.plot(st.session_state.frame_probs)
        ax1.axhline(0.5, linestyle="--")
        ax1.set_xlabel("Frame Index")
        ax1.set_ylabel("Fake Probability")
        st.pyplot(fig1)
        plt.close(fig1) # Explicitly close figure

    with g2:
        fig2, ax2 = plt.subplots()
        ax2.pie(
            [1-st.session_state.final_prob, st.session_state.final_prob],
            labels=["Real","Fake"],
            autopct="%1.1f%%",
            startangle=90
        )
        st.pyplot(fig2)
        plt.close(fig2) # Explicitly close figure

# =================================================
# FOOTER
# =================================================
st.markdown("""
<footer>
    Deepfake Detection AI • Streamlit Deployment • Machine Learning Project
</footer>
""", unsafe_allow_html=True)

import streamlit as st
import cv2
from deepface import DeepFace
import pywhatkit as kit
import random
import time
import warnings

#Background image loading 
page_bg = """
<style>
/* Background for main app */
[data-testid="stAppViewContainer"] {
    background-image: url("https://imgs.search.brave.com/hWcAPynx9nUAR9cVoDB8Z9BPNJjaEtx5svUol_wEOKI/rs:fit:860:0:0:0/g:ce/aHR0cHM6Ly9jZG4u/d2FsbHBhcGVyc2Fm/YXJpLmNvbS85MS80/Ni9qRzFiS1kucG5n");
    background-size: cover;
    background-repeat: no-repeat;
    background-attachment: fixed;
    filter: brightness(1.2);
}

/* Remove Streamlit white header */
[data-testid="stHeader"] {
    background: rgba(0, 0, 0, 0);  /* fully transparent */
}

/* Optional: remove top padding for full coverage */
section.main > div {
    padding-top: 0rem;
}

/* Improve text contrast */
h1, h2, h3, h4, h5, h6, p, span, div {
    color: white;
    font-weight: 600;
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)



# Ignore warnings from DeepFace
warnings.filterwarnings("ignore")

# Load Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades +"haarcascade_frontalface_default.xml")

# Streamlit page setup
st.set_page_config(page_title="Emotion-Based YouTube Music Player", layout="wide")
st.title("🎵 Emotion-Based YouTube Music Player")
st.markdown("This app detects your **dominant emotion over 10 seconds** and plays a related song from **YouTube** 🎬")

# Webcam UI
run = st.checkbox("Start Webcam")
FRAME_WINDOW = st.image([])
emotion_placeholder = st.empty()

# Initialize session state variables
if "analyze_trigger" not in st.session_state:
    st.session_state.analyze_trigger = True  # triggers analysis on page load / refresh

if run:
    cap = cv2.VideoCapture(0)

    if st.button("🎶 RESTART 🎶"):
        # Reset trigger analysis 
        st.session_state.analyze_trigger = True

    # Start 10-second analysis automatically if triggered
    if st.session_state.analyze_trigger == True:
        try:
            st.info("Analyzing your face for 10 seconds...")
            end_time = time.time() + 10
            emotion_counts = {}

            while time.time() < end_time:
                ret, frame = cap.read()
                if not ret:
                    continue

                # Changed color of frame for displying in streamlit web 
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Detect face first using Haar Cascade
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=7)

                if len(faces) > 0:
                    (x, y, w, h) = faces[0]
                    face_roi = frame_rgb[y:y + h, x:x + w]

                    # Analyze only the face region
                    result = DeepFace.analyze(
                        face_roi,
                        actions=['emotion'],
                        enforce_detection=False,
                        detector_backend='opencv'
                    )
                    current_emotion = result[0]['dominant_emotion']

                    # Count each emotion
                    emotion_counts[current_emotion] = emotion_counts.get(current_emotion, 0) + 1

                    # Draw rectangle and emotion text
                    cv2.rectangle(frame_rgb, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(frame_rgb, f'EMOTION: {current_emotion.upper()}', (x, y - 10),cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 234, 0), 2)

                    # Show live emotion
                    emotion_placeholder.markdown(f"### 😄 Detecting... Current: **{current_emotion.upper()}**")

                FRAME_WINDOW.image(frame_rgb)   
            
            # Release webcam
            cap.release()
            cv2.destroyAllWindows()

            # If no face detected during 10s
            if not emotion_counts:
                st.warning("😕 No face detected! Please make sure your face is visible to the camera.")
                st.stop()

            # Determine dominant emotion
            dominant_emotion = max(emotion_counts, key=emotion_counts.get)
            st.success(f"🎯 Dominant Emotion Detected: **{dominant_emotion.upper()}**")

            # Random YouTube search variations
            variations = [
                f"{dominant_emotion} type some songs",
                f"{dominant_emotion} songs playlist",
                f"{dominant_emotion} songs",
                f"{dominant_emotion} type many song ",
                f"{dominant_emotion} bengali songs",
                f"{dominant_emotion} hindi songs",
                f"{dominant_emotion} time songs",
                f"{dominant_emotion} moment songs"
            ]
            search_query = random.choice(variations)

            st.info(f"🎶 Playing: {search_query}")
            kit.playonyt(search_query)

            # Update session state
            st.session_state.analyze_trigger = False  # reset trigger

        except Exception as e:
            st.error(f"Error: {e}")
            cap.release()
            cv2.destroyAllWindows()

else:
    st.write("✅ Turn on the webcam to start detecting emotions and play songs!")

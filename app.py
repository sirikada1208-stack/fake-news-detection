import streamlit as st
import joblib
import re

# Load model
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

# Page config
st.set_page_config(layout="wide")

# 🔥 CSS (Remove boxes + clean UI)
st.markdown("""
<style>

/* Hide Streamlit header/footer */
header {visibility: hidden;}
footer {visibility: hidden;}

/* 🔥 Remove empty top boxes */
div[data-testid="stHorizontalBlock"] > div:has(> div:empty) {
    display: none !important;
}
div[data-testid="stVerticalBlock"] > div:has(> div:empty) {
    display: none !important;
}

/* Remove top spacing */
.block-container {
    padding-top: 0.5rem;
    padding-left: 5rem;
    padding-right: 5rem;
}

/* Background */
body {
    background-color: #f5f6fa;
}

/* Title */
.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: gray;
    margin-bottom: 15px;
}

/* Cards */
.card {
    background: white;
    padding: 25px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}

/* Button */
.stButton>button {
    background-color: #2d6cdf;
    color: white;
    border-radius: 8px;
    height: 45px;
    width: 200px;
    display: block;
    margin: auto;
}

/* Result boxes */
.success-box {
    background-color: #d4edda;
    padding: 15px;
    border-radius: 8px;
    text-align: center;
    font-weight: bold;
}

.error-box {
    background-color: #f8d7da;
    padding: 15px;
    border-radius: 8px;
    text-align: center;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="title">📰 Fake News Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered system to detect fake news</div>', unsafe_allow_html=True)

# Layout
col1, col2 = st.columns([1, 3], gap="large")

# LEFT PANEL
with col1:
    st.markdown("### 📍 Project Info")
    st.markdown("- NLP (TF-IDF)")
    st.markdown("- Machine Learning Model (SVM)")
    st.markdown("- Streamlit Web App")

# RIGHT PANEL
with col2:
    st.markdown("### ✍️ Enter News Content")

    st.info("⚠️ Enter at least 2–3 lines for accurate prediction")

    user_input = st.text_area(
        "",
        placeholder="Paste your news article here...",
        height=180
    )

    if st.button("🔍 Analyze News"):
        if user_input.strip() == "":
            st.warning("⚠️ Please enter text")
        else:
            # 🔥 Fix: simulate title + text
            input_text = user_input + " " + user_input

            cleaned = clean_text(input_text)
            vectorized = vectorizer.transform([cleaned])
            prediction = model.predict(vectorized)[0]

            st.markdown("---")
            st.markdown("### 📊 Result")

            if prediction == "FAKE":
                st.markdown('<div class="error-box">❌ This is FAKE News</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="success-box">✅ This is REAL News</div>', unsafe_allow_html=True)

# Footer
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("<center>🚀 Developed by You | Data Science Project</center>", unsafe_allow_html=True)
import streamlit as st
import joblib
import numpy as np

# Load ML model
model = joblib.load("model.pkl")

# Page settings
st.set_page_config(
    page_title="Student Predictor",
    page_icon="🎓",
    layout="centered"
)

# Custom CSS Design
st.markdown("""
<style>

.main {
    background-color: #f4f6f9;
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #1f77b4;
}

.subtitle {
    text-align: center;
    color: gray;
    font-size: 18px;
    margin-bottom: 30px;
}

.stButton>button {
    width: 100%;
    background-color: #1f77b4;
    color: white;
    font-size: 20px;
    border-radius: 12px;
    height: 55px;
    border: none;
}

.stButton>button:hover {
    background-color: #125d98;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# Title
st.markdown(
    '<p class="title">🎓 Student Pass/Fail Predictor</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">AI Based Student Performance Prediction System</p>',
    unsafe_allow_html=True
)

# Sidebar
st.sidebar.title("📘 About")

st.sidebar.info(
    "This Machine Learning project predicts whether a student will PASS or FAIL."
)

st.sidebar.success("Created Using Python + ML + Streamlit")

# Inputs
st.subheader("📋 Enter Student Details")

hours = st.slider("📚 Study Hours", 0, 12, 5)

attendance = st.slider("🏫 Attendance Percentage", 0, 100, 70)

assignment = st.slider("📝 Assignment Marks", 0, 100, 60)

# Prediction
if st.button("Predict Result"):

    data = np.array([[hours, attendance, assignment]])

    prediction = model.predict(data)

    st.subheader("📊 Prediction Result")

    if prediction[0] == 1:

        st.success("✅ Student Will PASS")

        st.balloons()

        st.progress(100)

        st.info("Excellent Performance 🎉")

    else:

        st.error("❌ Student Will FAIL")

        st.progress(40)

        st.warning("Needs Improvement 📉")
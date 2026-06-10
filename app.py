import streamlit as st
import numpy as np
import pandas as pd
import pickle
from collections import Counter

# Set page configuration
st.set_page_config(
    page_title="Smart Crop Recommendation",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Inject custom CSS for premium modern look
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    /* Main container and font */
    .main .block-container {
        font-family: 'Outfit', sans-serif;
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1100px;
    }
    
    /* Title styling */
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #10B981 0%, #059669 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        font-size: 1.1rem;
        color: #6B7280;
        text-align: center;
        margin-bottom: 2.5rem;
    }
    
    /* Premium glassmorphic card for sections */
    .input-card {
        background: rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.05);
    }
    
    /* Header styling inside cards */
    .card-header {
        font-size: 1.3rem;
        font-weight: 600;
        color: #10B981;
        margin-bottom: 15px;
        display: flex;
        align-items: center;
        gap: 8px;
        border-bottom: 1px solid rgba(16, 185, 129, 0.2);
        padding-bottom: 8px;
    }
    
    /* Customize Streamlit widgets */
    div[data-testid="stSlider"] label {
        font-size: 0.95rem;
        font-weight: 500;
        color: #374151;
    }
    
    /* Styled Submit Button */
    div.stButton > button {
        background: linear-gradient(135deg, #10B981 0%, #059669 100%);
        color: white !important;
        font-weight: 600 !important;
        font-size: 1.1rem !important;
        padding: 0.6rem 2.5rem !important;
        border-radius: 50px !important;
        border: none !important;
        box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3) !important;
        transition: all 0.3s ease-important;
        width: 100%;
        margin-top: 10px;
    }
    
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(16, 185, 129, 0.4) !important;
        background: linear-gradient(135deg, #34D399 0%, #10B981 100%);
    }
    
    /* Result section wrapper */
    .result-container {
        background: rgba(16, 185, 129, 0.05);
        border: 1px solid rgba(16, 185, 129, 0.2);
        border-radius: 16px;
        padding: 24px;
        margin-top: 30px;
    }
    
    .final-crop-card {
        background: linear-gradient(135deg, #065F46 0%, #047857 100%);
        color: white;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        margin-top: 15px;
        box-shadow: 0 10px 25px rgba(4, 120, 87, 0.3);
    }
    
    .model-badge {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 10px 15px;
        border-radius: 8px;
        margin: 5px 0;
        display: flex;
        justify-content: space-between;
    }
    </style>
""", unsafe_allow_html=True)

# Load models
dt = pickle.load(open("dt_model.pkl", "rb"))
knn = pickle.load(open("knn_model.pkl", "rb"))
rf = pickle.load(open("rf_model.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

# Header section
st.markdown('<div class="main-title">🌱 Smart Crop Recommendation</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Enter soil characteristics and environmental factors to find the ideal crop for your land.</div>', unsafe_allow_html=True)

# Columns for parameters
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="card-header">🧪 Soil Nutrients</div>', unsafe_allow_html=True)
    N = st.slider("Nitrogen (N) - mg/kg", min_value=0, max_value=140, value=50)
    P = st.slider("Phosphorous (P) - mg/kg", min_value=0, max_value=140, value=50)
    K = st.slider("Potassium (K) - mg/kg", min_value=0, max_value=200, value=50)

with col2:
    st.markdown('<div class="card-header">🌦️ Environmental Factors</div>', unsafe_allow_html=True)
    temperature = st.slider("Temperature (°C)", min_value=0.0, max_value=50.0, value=25.0)
    humidity = st.slider("Humidity (%)", min_value=10.0, max_value=100.0, value=60.0)
    ph = st.slider("pH Level", min_value=0.0, max_value=14.0, value=6.5)
    rainfall = st.slider("Rainfall (mm)", min_value=0.0, max_value=300.0, value=100.0)

# Submit button container
st.markdown("<br>", unsafe_allow_html=True)
predict_clicked = st.button("Analyze & Recommend Crop")

# Predict Logic
if predict_clicked:
    # Create DataFrame (IMPORTANT to avoid warning)
    input_data = pd.DataFrame(
        [[N, P, K, temperature, humidity, ph, rainfall]],
        columns=['N','P','K','temperature','humidity','ph','rainfall']
    )
    
    # Predictions from all models
    pred_dt = dt.predict(input_data)[0]
    pred_knn = knn.predict(input_data)[0]
    pred_rf = rf.predict(input_data)[0]
    
    # Convert to labels
    crops = le.inverse_transform([pred_dt, pred_knn, pred_rf])
    
    # Majority Voting
    final_crop = Counter(crops).most_common(1)[0][0]
    
    # Capitalize crop name for display
    final_crop_display = final_crop.capitalize()
    
    # Display results
    st.markdown('<div class="result-container">', unsafe_allow_html=True)
    st.markdown('<h3>📊 Analysis & Recommendation Results</h3>', unsafe_allow_html=True)
    
    res_col1, res_col2 = st.columns([1, 1])
    
    with res_col1:
        st.markdown('<h4>Model Breakdown</h4>', unsafe_allow_html=True)
        st.markdown(f'<div class="model-badge"><span>🌿 Decision Tree:</span> <strong>{crops[0].capitalize()}</strong></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="model-badge"><span>🌿 KNN Classifier:</span> <strong>{crops[1].capitalize()}</strong></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="model-badge"><span>🌿 Random Forest:</span> <strong>{crops[2].capitalize()}</strong></div>', unsafe_allow_html=True)
        
    with res_col2:
        st.markdown('<div class="final-crop-card">', unsafe_allow_html=True)
        st.markdown('<h4>RECOMMENDED CROP</h4>', unsafe_allow_html=True)
        st.markdown(f'<h1 style="color: white; margin: 10px 0; font-size: 2.8rem;">🌾 {final_crop_display}</h1>', unsafe_allow_html=True)
        st.markdown('<p style="font-size: 0.9rem; opacity: 0.9;">Best suited for your specified soil and weather conditions.</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
    st.markdown('</div>', unsafe_allow_html=True)
# 🌱 Smart Crop Recommendation System

An interactive, premium web application built with **Streamlit** that helps farmers and agricultural researchers select the optimal crop to cultivate. By analyzing soil nutrients and climate parameters, the application leverages machine learning models to suggest the crop with the highest likelihood of success.

---

## 🎨 Modernized User Interface
The UI has been redesigned with a modern look:
- **Premium Glassmorphic Layout:** Clean sections dividing parameters logically.
- **Two-Column Input Dashboard:** Easily adjust soil nutrients and climate parameters side by side.
- **Modern Typography:** Styled with the Google Font **Outfit**.
- **Interactive Result Section:** Highlighted crop recommendation card featuring clear badges for model breakdown.

---

## 🧪 Machine Learning Models
To ensure high accuracy, the system uses an ensemble voting approach based on three trained models:
1. **Decision Tree Classifier**
2. **K-Nearest Neighbors (KNN)**
3. **Random Forest Classifier**

The application takes your inputs, runs predictions through all three models, and displays the **final recommended crop** determined by majority voting.

---

## 📁 Repository Structure
- `app.py` - The main Streamlit web application.
- `requirements.txt` - Required python packages.
- `dt_model.pkl` - Trained Decision Tree model.
- `knn_model.pkl` - Trained K-Nearest Neighbors model.
- `rf_model.pkl` - Trained Random Forest model.
- `label_encoder.pkl` - Encoded crop labels mapping back to names.
- `Crop_recommendation.csv` - The reference dataset containing soil and environmental crop requirements.

---

## 🚀 Local Setup & Installation

### Prerequisites
Make sure you have Python installed on your system.

### 1. Clone or Download the Repository
Navigate to the project folder:
```bash
cd "CROP RECOMENDATION"
```

### 2. Install Dependencies
Install the required packages using pip:
```bash
pip install -r requirements.txt
```

### 3. Run the Application
Start the Streamlit local server:
```bash
streamlit run app.py
```

The application will automatically open in your default browser at `http://localhost:8501`.

---

## 🌦️ Input Parameters Explained
- **Nitrogen (N):** Nitrogen content ratio in soil (mg/kg).
- **Phosphorous (P):** Phosphorous content ratio in soil (mg/kg).
- **Potassium (K):** Potassium content ratio in soil (mg/kg).
- **Temperature:** Temperature in Celsius (°C).
- **Humidity:** Relative humidity in percentage (%).
- **pH Level:** The acidity/alkalinity of the soil (0 to 14).
- **Rainfall:** Average annual rainfall (mm).

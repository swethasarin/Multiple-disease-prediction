import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -----------------------------------------------------
# Load models
# -----------------------------------------------------
kidney_model = joblib.load("kidney_model.pkl")
liver_model = joblib.load("liver_model.pkl")
parkinsons_model = joblib.load("parkinsons_model.pkl")

# Load feature orders
kidney_features = pd.read_csv("kidney_feature_order.csv").iloc[:,0].tolist()
liver_features = pd.read_csv("liver_feature_order.csv").iloc[:,0].tolist()
parkinsons_features = pd.read_csv("parkinsons_feature_order.csv").iloc[:,0].tolist()

# -----------------------------------------------------
# Dummy performance metrics (replace with your real ones)
# -----------------------------------------------------
model_metrics = {
    "Kidney Disease": {"Accuracy": 0.95, "Precision": 0.93, "Recall": 0.92, "F1-Score": 0.92},
    "Liver Disease": {"Accuracy": 0.89, "Precision": 0.87, "Recall": 0.85, "F1-Score": 0.86},
    "Parkinson's Disease": {"Accuracy": 0.97, "Precision": 0.96, "Recall": 0.95, "F1-Score": 0.96},
}

# -----------------------------------------------------
# Streamlit setup
# -----------------------------------------------------
st.set_page_config(page_title="AI Health Assistant", layout="wide")

# Background hospital image
st.markdown("""
    <style>
        .stApp {
            background-image: url("https://img.freepik.com/free-photo/blur-hospital_1203-7972.jpg");
            background-size: cover;
            background-attachment: fixed;
            background-repeat: no-repeat;
            background-position: center;
        }
        .main {
            background-color: rgba(255, 255, 255, 0.85); /* white overlay for readability */
            padding: 20px;
            border-radius: 12px;
        }
    </style>
""", unsafe_allow_html=True)

# Custom CSS
st.markdown("""
    <style>
        .main { background-color: #f8f9fa; padding: 20px; }
        .stButton>button {
            background-color: #007bff; color: white; border-radius: 10px;
            height: 3em; width: 100%; font-size: 16px;
        }
        .stButton>button:hover { background-color: #0056b3; }
        h1 { color: #003366; font-family: 'Segoe UI', sans-serif; }
        h2, h3 { color: #004080; }
        .result-card {
            padding: 15px; border-radius: 10px; background-color: #ffffff;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }
    </style>
""", unsafe_allow_html=True)

st.title("🏥 Disease Prediction System")

st.markdown("""
    <style>
        /* Sidebar background with gradient */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #e6f2ff, #ffffff);
            padding: 20px 15px;
        }

        /* Sidebar title */
        [data-testid="stSidebar"] h1, 
        [data-testid="stSidebar"] h2, 
        [data-testid="stSidebar"] h3 {
            color: #003366;
            font-family: 'Segoe UI', sans-serif;
            font-weight: 600;
        }

        /* Sidebar navigation radio buttons */
        [data-testid="stSidebar"] .stRadio > label {
            font-size: 16px;
            font-weight: 500;
            color: #004080;
            padding: 8px 12px;
            border-radius: 8px;
            transition: all 0.3s ease;
        }

        [data-testid="stSidebar"] .stRadio > label:hover {
            background-color: #cce0ff;
            cursor: pointer;
        }

        /* Divider style */
        [data-testid="stSidebar"] hr {
            margin: 15px 0;
            border: none;
            border-top: 1px solid #99bbff;
        }

        /* Sidebar info box */
        .sidebar-info {
            background-color: #f0f8ff;
            padding: 12px;
            border-radius: 10px;
            font-size: 14px;
            color: #003366;
            margin-top: 15px;
            text-align: center;
        }
    </style>
""", unsafe_allow_html=True)

# Sidebar Content
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2966/2966489.png", width=80)  # hospital/health logo
st.sidebar.title("🏥 Health Assistant Navigation Menu")

page = st.sidebar.radio("📂 Choose Module:", ["🏠 Dashboard", "Kidney Disease", "Liver Disease", "Parkinson's Disease"])

st.sidebar.markdown("---")

st.sidebar.markdown(
    """
    <div class="sidebar-info">
        💡 Tip: Enter patient values carefully for better predictions.
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------
# Helper Functions
# -----------------------------------------------------
def make_prediction(model, features, inputs):
    input_df = pd.DataFrame([inputs], columns=features)  # DataFrame for ColumnTransformer
    prediction = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]
    return prediction, prob

def plot_probability(prob, title="Risk Probability"):
    safe_prob = 1 - prob
    fig, ax = plt.subplots(figsize=(4,3))
    ax.bar(["Safe", "Risk"], [safe_prob, prob], color=["green","red"])
    ax.set_ylim(0,1)
    ax.set_title(title)
    st.pyplot(fig)

def get_input_widget(feat):
    """
    Assigns smart input widget based on feature name.
    """
    feat_lower = feat.lower()

    # Gender dropdown
    if "gender" in feat_lower:
        val = st.selectbox("Gender", ["Male", "Female"])
        return 1 if val == "Male" else 0

    # Age slider
    elif "age" in feat_lower:
        return st.slider("Age", 0, 100, 30)

    # Blood pressure
    elif "bp" in feat_lower or "blood pressure" in feat_lower:
        return st.slider("Blood Pressure", 50, 200, 120)

    # Lab values
    elif any(x in feat_lower for x in ["creatinine", "enzyme", "bilirubin", "urea", "sugar"]):
        return st.number_input(feat, min_value=0.0, value=1.0)

    # Parkinson’s acoustic features
    elif any(x in feat_lower for x in ["jitter", "shimmer", "hnr", "pitch", "rap", "ppq"]):
        return st.slider(feat, 0.0, 1.0, 0.5)

    # Default numeric
    else:
        return st.number_input(feat, value=0.0)

# -----------------------------------------------------
# Dashboard
# -----------------------------------------------------
if page == "🏠 Dashboard":
    st.header("📊 Hospital AI Dashboard")
    st.write("Overview of model performance across diseases.")

    metrics_df = pd.DataFrame(model_metrics).T

    # Display table
    st.subheader("📋 Model Performance Metrics")
    st.dataframe(metrics_df.style.highlight_max(color="lightgreen", axis=0))

    # Accuracy chart
    st.subheader("📊 Accuracy Comparison")
    fig, ax = plt.subplots(figsize=(6,4))
    ax.bar(metrics_df.index, metrics_df["Accuracy"], color=["#007bff","#28a745","#ff5733"])
    ax.set_ylim(0,1)
    ax.set_ylabel("Accuracy")
    st.pyplot(fig)

    # Precision / Recall / F1 chart
    st.subheader("📈 Precision / Recall / F1-Score")
    fig, ax = plt.subplots(figsize=(8,5))
    metrics_df[["Precision","Recall","F1-Score"]].plot(kind="bar", ax=ax)
    ax.set_ylim(0,1)
    ax.set_ylabel("Score")
    st.pyplot(fig)

    st.info("✅ All models show high performance. Parkinson’s model achieves the highest accuracy in this training set.")

# -----------------------------------------------------
# Kidney Disease
# -----------------------------------------------------
elif page == "Kidney Disease":
    st.header("🩸 Kidney Disease Prediction")
    st.write("Please enter the following values:")

    inputs = [get_input_widget(feat) for feat in kidney_features]

    if st.button("🔍 Predict Kidney Disease"):
        prediction, prob = make_prediction(kidney_model, kidney_features, inputs)
        with st.container():
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.subheader("📊 Prediction Result")
            st.write(f"**Prediction:** {'🩸 Kidney Disease' if prediction==1 else '✅ No Kidney Disease'}")
            st.write(f"**Risk Probability:** {prob:.2f}")
            plot_probability(prob, "Kidney Disease Risk")
            st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------------------------------
# Liver Disease
# -----------------------------------------------------
elif page == "Liver Disease":
    st.header("🧬 Liver Disease Prediction")
    st.write("Please enter the following values:")

    inputs = [get_input_widget(feat) for feat in liver_features]

    if st.button("🔍 Predict Liver Disease"):
        prediction, prob = make_prediction(liver_model, liver_features, inputs)
        with st.container():
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.subheader("📊 Prediction Result")
            st.write(f"**Prediction:** {'🧬 Liver Disease' if prediction==1 else '✅ No Liver Disease'}")
            st.write(f"**Risk Probability:** {prob:.2f}")
            plot_probability(prob, "Liver Disease Risk")
            st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------------------------------
# Parkinson’s Disease
# -----------------------------------------------------
elif page == "Parkinson's Disease":
    st.header("🧠 Parkinson's Disease Prediction")
    st.write("Please enter the following values:")

    inputs = [get_input_widget(feat) for feat in parkinsons_features]

    if st.button("🔍 Predict Parkinson's Disease"):
        prediction, prob = make_prediction(parkinsons_model, parkinsons_features, inputs)
        with st.container():
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.subheader("📊 Prediction Result")
            st.write(f"**Prediction:** {'🧠 Parkinson’s Disease' if prediction==1 else '✅ Healthy'}")
            st.write(f"**Risk Probability:** {prob:.2f}")
            plot_probability(prob, "Parkinson's Disease Risk")
            st.markdown('</div>', unsafe_allow_html=True)
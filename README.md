# Multiple-disease-prediction
# Objective: 
To build a scalable and accurate system that: Assists in early detection of diseases. Improves decision-making for healthcare providers. Reduces diagnostic time and cost by providing quick predictions.
# Description:
This project is an AI-powered Disease Prediction System built using Python, Streamlit, and Scikit-learn, designed to assist in the early detection of Chronic Kidney Disease, Liver Disease, and Parkinson’s Disease. The application provides a hospital-style professional interface with smart input handling through sliders, dropdowns, and numeric fields, making it user-friendly for non-technical users. Machine learning models (Random Forest, Logistic Regression) were trained on the datasets and evaluated using multiple metrics (Accuracy, Precision, Recall, F1-Score), achieving high performance across all three diseases. Challenges such as data imbalance, feature ordering mismatches, and input errors were addressed using feature order, and smart UI widgets. The app also integrates visual risk probability charts and a dashboard comparing model performance, offering both technical and medical insights. It can be run locally with streamlit run app.py after installing dependencies.
# Technologies Used
Programming Language: Python (v3.9+)
Framework:Streamlit – Interactive UI
Scikit-learn– ML models & pipelines
Pandas, NumPy– Data processing
Matplotlib- Data visualization
Joblib – Model persistence
Models Used:Random Forest (Kidney & Parkinson’s),Logistic Regression (Liver)
# Step by step process:
I loaded three medical datasets (Kidney Disease, Indian Liver Patient, Parkinson’s) and performed a full ML workflow: initial audit/EDA, data cleaning (standardized labels, fixed dtypes, removed duplicates), missing-value imputation (median/mean for numeric, most-frequent for categorical), categorical encoding via OneHotEncoder, and numeric scaling with StandardScaler inside sklearn Pipelines to prevent leakage. For each disease I have selected 10 meaningful features, created a stratified train/test split, and trained Logistic Regression, Random Forest, and XGBoost, using light hyperparameter tuning and cross-validation. Evaluated the models using Accuracy, Precision, Recall, F1-Score and confusion matrices, then saved the best end-to-end pipeline (preprocessing + model) with joblib, along with a CSV capturing feature order for safe inference. A professional Streamlit app (dashboard + disease pages) provides smart inputs (sliders, dropdowns, numeric fields), probability visualization and predicts each disease based on the input provided.

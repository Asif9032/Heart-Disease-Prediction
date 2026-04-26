import streamlit as st
import pandas as pd
import joblib
import os

# Set page configuration
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# Load the model
@st.cache_resource
def load_model():
    model_path = 'heart_disease_model.joblib'
    if os.path.exists(model_path):
        return joblib.load(model_path)
    else:
        return None

pipeline = load_model()

# Header
st.title("❤️ Heart Disease Prediction Demo")
st.markdown("""
This app predicts the presence of heart disease based on various clinical parameters.
Please fill in the details below to get a prediction.
""")

if pipeline is None:
    st.error("Model not found. Please run 'train_model.py' first.")
else:
    # Sidebar for inputs
    st.sidebar.header("Patient Data Input")
    
    def user_input_features():
        # Categorical features with descriptive labels
        thal_map = {'Normal': 'normal', 'Reversible Defect': 'reversible_defect', 'Fixed Defect': 'fixed_defect'}
        thal = st.sidebar.selectbox('Thalassemia (thal)', list(thal_map.keys()))
        
        chest_pain_type = st.sidebar.selectbox('Chest Pain Type', [1, 2, 3, 4], 
                                            help="1: Typical Angina, 2: Atypical Angina, 3: Non-anginal Pain, 4: Asymptomatic")
        
        slope = st.sidebar.selectbox('Slope of Peak Exercise ST Segment', [1, 2, 3],
                                   help="1: Upsloping, 2: Flat, 3: Downsloping")
        
        ekg = st.sidebar.selectbox('Resting EKG Results', [0, 1, 2],
                                 help="0: Normal, 1: ST-T wave abnormality, 2: Left ventricular hypertrophy")
        
        sex = st.sidebar.radio('Sex', ['Female', 'Male'])
        sex_val = 1 if sex == 'Male' else 0
        
        angina = st.sidebar.radio('Exercise Induced Angina', ['No', 'Yes'])
        angina_val = 1 if angina == 'Yes' else 0
        
        fbs = st.sidebar.radio('Fasting Blood Sugar > 120 mg/dl', ['No', 'Yes'])
        fbs_val = 1 if fbs == 'Yes' else 0
        
        # Numerical features
        age = st.sidebar.slider('Age', 1, 100, 50)
        rbp = st.sidebar.number_input('Resting Blood Pressure (mm Hg)', 80, 200, 120)
        chol = st.sidebar.number_input('Serum Cholesterol (mg/dl)', 100, 600, 240)
        max_hr = st.sidebar.slider('Maximum Heart Rate Achieved', 60, 220, 150)
        oldpeak = st.sidebar.number_input('ST Depression (oldpeak)', 0.0, 10.0, 1.0, step=0.1)
        vessels = st.sidebar.slider('Number of Major Vessels', 0, 4, 0)

        data = {
            'slope_of_peak_exercise_st_segment': slope,
            'thal': thal_map[thal],
            'resting_blood_pressure': rbp,
            'chest_pain_type': chest_pain_type,
            'num_major_vessels': vessels,
            'fasting_blood_sugar_gt_120_mg_per_dl': fbs_val,
            'resting_ekg_results': ekg,
            'serum_cholesterol_mg_per_dl': chol,
            'oldpeak_eq_st_depression': oldpeak,
            'sex': sex_val,
            'age': age,
            'max_heart_rate_achieved': max_hr,
            'exercise_induced_angina': angina_val
        }
        return pd.DataFrame(data, index=[0])

    input_df = user_input_features()

    # Display inputs
    st.subheader("Patient Summary")
    st.write(input_df)

    # Prediction
    if st.button("Predict"):
        prediction = pipeline.predict(input_df)[0]
        prediction_proba = pipeline.predict_proba(input_df)[0]

        st.subheader("Prediction Result")
        if prediction == 1:
            st.error(f"Prediction: **Heart Disease Present** (Probability: {prediction_proba[1]:.2%})")
        else:
            st.success(f"Prediction: **No Heart Disease** (Probability: {prediction_proba[0]:.2%})")
        
        # Feature Importance or other insights could be added here
        st.info("Note: This is a demo application based on a machine learning model. Please consult a doctor for medical advice.")

# Footer
st.markdown("---")
st.markdown("Built for Heart Disease Prediction Challenge")

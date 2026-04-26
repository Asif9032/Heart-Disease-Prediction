# Heart Disease Prediction Project

This project aims to predict the presence of heart disease in patients using clinical data and machine learning. It includes a complete data processing pipeline, a trained classification model, and an interactive Streamlit web application for real-time predictions.

## Project Structure

- `Data/`: Directory containing the dataset files (`values.csv`, `labels.csv`) and exploratory notebooks.
- `app.py`: The Streamlit web application for the interactive demo.
- `train_model.py`: Python script to train the machine learning model and save it.
- `heart_disease_model.joblib`: The saved trained model pipeline.
- `requirements.txt`: List of Python dependencies required to run the project.
- `.streamlit/config.toml`: Configuration for the Streamlit server.

## Features Used for Prediction

The model uses the following clinical parameters:
- **Slope of peak exercise ST segment**: (1: upsloping, 2: flat, 3: downsloping)
- **Thalassemia (thal)**: (normal, fixed_defect, reversible_defect)
- **Resting blood pressure**
- **Chest pain type**: (1-4)
- **Number of major vessels**: (0-3)
- **Fasting blood sugar > 120 mg/dl**
- **Resting EKG results**: (0, 1, 2)
- **Serum cholesterol**
- **ST depression (oldpeak)**
- **Sex**: (0 for Female, 1 for Male)
- **Age**
- **Max heart rate achieved**
- **Exercise induced angina**

## Getting Started

### 1. Install Dependencies
Make sure you have Python installed, then run:
```bash
pip install -r requirements.txt
```

### 2. Train the Model
To retrain the model on the latest data:
```bash
python train_model.py
```
This will generate the `heart_disease_model.joblib` file.

### 3. Run the Streamlit App
To launch the interactive demo:
```bash
streamlit run app.py
```
The app will be available at `http://localhost:8502` (or the port specified in your config).

## Model Performance
The current model is a **Random Forest Classifier** implemented within a `scikit-learn` Pipeline. It includes automated scaling for numerical features and one-hot encoding for categorical features.
- **Accuracy**: ~81%
- **F1-Score**: ~0.81

## Disclaimer
This application is for educational and demonstration purposes only. It should not be used for medical diagnosis. Always consult a healthcare professional for medical advice.

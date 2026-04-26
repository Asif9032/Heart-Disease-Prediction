import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

def train_model():
    # Load data
    data_dir = os.path.join(os.getcwd(), 'Data')
    values = pd.read_csv(os.path.join(data_dir, 'values.csv'))
    labels = pd.read_csv(os.path.join(data_dir, 'labels.csv'))

    # Merge data
    df = pd.merge(values, labels, on='patient_id')
    
    # Drop patient_id as it's not a feature
    X = df.drop(['patient_id', 'heart_disease_present'], axis=1)
    y = df['heart_disease_present']

    # Define features
    categorical_features = ['thal', 'chest_pain_type', 'slope_of_peak_exercise_st_segment', 'resting_ekg_results']
    numerical_features = [
        'resting_blood_pressure', 
        'num_major_vessels', 
        'serum_cholesterol_mg_per_dl', 
        'oldpeak_eq_st_depression', 
        'age', 
        'max_heart_rate_achieved',
        'sex',
        'exercise_induced_angina',
        'fasting_blood_sugar_gt_120_mg_per_dl'
    ]

    # Preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])

    # Model pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    print("Training model...")
    pipeline.fit(X_train, y_train)

    # Evaluate model
    y_pred = pipeline.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save model
    model_path = 'heart_disease_model.joblib'
    joblib.dump(pipeline, model_path)
    print(f"Model saved to {model_path}")

    return pipeline

if __name__ == "__main__":
    train_model()

import joblib
import numpy as np
import pandas as pd

class HeartDiseasePredictor:
    def __init__(self, model_path='models/random_forest.pkl', scaler_path='models/scaler.pkl'):
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_names = [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
        ]
    
    def preprocess(self, input_data):
        """Preprocess input data"""
        # Convert to DataFrame
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        else:
            df = pd.DataFrame(input_data)
        
        # Ensure correct column order
        df = df[self.feature_names]
        
        # Scale features
        scaled_data = self.scaler.transform(df)
        
        return scaled_data
    
    def predict(self, input_data):
        """Make prediction"""
        processed_data = self.preprocess(input_data)
        prediction = self.model.predict(processed_data)
        probability = self.model.predict_proba(processed_data)
        
        return {
            'prediction': int(prediction[0]),
            'probability': float(probability[0][1]),
            'class': 'heart disease' if prediction[0] == 1 else 'no heart disease'
        }

# Example usage
if __name__ == "__main__":
    # Sample input
    sample_input = {
        'age': 63, 'sex': 1, 'cp': 3, 'trestbps': 145, 'chol': 233,
        'fbs': 1, 'restecg': 0, 'thalach': 150, 'exang': 0,
        'oldpeak': 2.3, 'slope': 0, 'ca': 0, 'thal': 1
    }
    
    predictor = HeartDiseasePredictor()
    result = predictor.predict(sample_input)
    print("Prediction Result:", result)
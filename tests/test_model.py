import pytest
import pandas as pd
import numpy as np
from src.predict import HeartDiseasePredictor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def test_data_loading():
    """Test if data loads correctly"""
    try:
        df = pd.read_csv('data/processed/heart_cleaned.csv')
        assert df.shape[1] == 14  # 13 features + target
        assert 'target' in df.columns
        print("✓ Data loading test passed")
    except Exception as e:
        pytest.fail(f"Data loading failed: {str(e)}")

def test_model_prediction():
    """Test model prediction"""
    predictor = HeartDiseasePredictor()
    
    # Sample input
    sample_input = {
        'age': 63, 'sex': 1, 'cp': 3, 'trestbps': 145, 'chol': 233,
        'fbs': 1, 'restecg': 0, 'thalach': 150, 'exang': 0,
        'oldpeak': 2.3, 'slope': 0, 'ca': 0, 'thal': 1
    }
    
    result = predictor.predict(sample_input)
    
    assert 'prediction' in result
    assert 'probability' in result
    assert 'class' in result
    assert result['prediction'] in [0, 1]
    assert 0 <= result['probability'] <= 1
    
    print("✓ Model prediction test passed")
    return result

def test_batch_prediction():
    """Test batch prediction"""
    predictor = HeartDiseasePredictor()
    
    # Multiple samples
    batch_input = [
        {
            'age': 63, 'sex': 1, 'cp': 3, 'trestbps': 145, 'chol': 233,
            'fbs': 1, 'restecg': 0, 'thalach': 150, 'exang': 0,
            'oldpeak': 2.3, 'slope': 0, 'ca': 0, 'thal': 1
        },
        {
            'age': 45, 'sex': 0, 'cp': 2, 'trestbps': 120, 'chol': 180,
            'fbs': 0, 'restecg': 1, 'thalach': 160, 'exang': 0,
            'oldpeak': 1.2, 'slope': 2, 'ca': 0, 'thal': 2
        }
    ]
    
    results = [predictor.predict(data) for data in batch_input]
    
    assert len(results) == 2
    for result in results:
        assert 'prediction' in result
        assert 'probability' in result
    
    print("✓ Batch prediction test passed")

def test_model_accuracy():
    """Test model accuracy on test data"""
    try:
        # Load test data
        test_data = pd.read_csv('data/processed/test_data.csv')
        X_test = test_data.drop('target', axis=1)
        y_test = test_data['target']
        
        predictor = HeartDiseasePredictor()
        
        # Make predictions
        predictions = []
        for i in range(len(X_test)):
            input_data = X_test.iloc[i].to_dict()
            result = predictor.predict(input_data)
            predictions.append(result['prediction'])
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, predictions)
        
        assert accuracy > 0.7  # Model should have at least 70% accuracy
        print(f"✓ Model accuracy test passed: {accuracy:.4f}")
        
    except FileNotFoundError:
        print("⚠ Test data not found, skipping accuracy test")

if __name__ == "__main__":
    print("Running model tests...")
    test_data_loading()
    test_model_prediction()
    test_batch_prediction()
    test_model_accuracy()
    print("\n✅ All tests completed!")
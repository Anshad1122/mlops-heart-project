import pandas as pd 
import numpy as np 
import mlflow 
import mlflow.sklearn 
from sklearn.model_selection import train_test_split 
from sklearn.ensemble import RandomForestClassifier 
from sklearn.metrics import accuracy_score 
import joblib 
 
# Set MLflow 
mlflow.set_tracking_uri("http://localhost:5000") 
mlflow.set_experiment("heart_disease_fixed") 
 
# Load data 
df = pd.read_csv('data/processed/heart_cleaned.csv') 
X = df.drop('target', axis=1) 
y = df['target'] 
feature_names = X.columns.tolist() 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) 
 
# Train Random Forest with MLflow 
with mlflow.start_run(run_name="Random_Forest_Fixed"): 
    model = RandomForestClassifier(n_estimators=100, random_state=42) 
    model.fit(X_train, y_train) 
    predictions = model.predict(X_test) 
    accuracy = accuracy_score(y_test, predictions) 
    mlflow.log_param("n_estimators", 100) 
    mlflow.log_metric("accuracy", accuracy) 
    mlflow.sklearn.log_model(model, "random_forest_model") 
    joblib.dump(model, 'models/random_forest.pkl') 
    print(f"? Model trained! Accuracy: {accuracy:.4f}") 

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, classification_report
import joblib
import os

# Set MLflow tracking URI (local by default)
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("heart_disease_prediction")

def load_data():
    """Load and prepare data"""
    df = pd.read_csv('data/processed/heart_cleaned.csv')
    
    # Separate features and target
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    return X_train, X_test, y_train, y_test

def preprocess_data(X_train, X_test):
    """Scale features"""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler for inference
    joblib.dump(scaler, 'models/scaler.pkl')
    
    return X_train_scaled, X_test_scaled

def train_logistic_regression(X_train, y_train):
    """Train Logistic Regression with hyperparameter tuning"""
    with mlflow.start_run(run_name="Logistic_Regression"):
        # Define parameter grid
        param_grid = {
            'C': [0.001, 0.01, 0.1, 1, 10, 100],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga']
        }
        
        # Grid search
        grid_search = GridSearchCV(
            LogisticRegression(max_iter=1000, random_state=42),
            param_grid,
            cv=5,
            scoring='roc_auc'
        )
        
        grid_search.fit(X_train, y_train)
        
        # Log parameters
        mlflow.log_params(grid_search.best_params_)
        
        # Cross-validation scores
        cv_scores = cross_val_score(grid_search.best_estimator_, X_train, y_train, cv=5, scoring='roc_auc')
        mlflow.log_metric("cv_roc_auc_mean", cv_scores.mean())
        mlflow.log_metric("cv_roc_auc_std", cv_scores.std())
        
        # Log model
        mlflow.sklearn.log_model(grid_search.best_estimator_, "logistic_regression_model")
        
        return grid_search.best_estimator_

def train_random_forest(X_train, y_train):
    """Train Random Forest with hyperparameter tuning"""
    with mlflow.start_run(run_name="Random_Forest"):
        # Define parameter grid
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        # Grid search
        grid_search = GridSearchCV(
            RandomForestClassifier(random_state=42),
            param_grid,
            cv=5,
            scoring='roc_auc',
            n_jobs=-1
        )
        
        grid_search.fit(X_train, y_train)
        
        # Log parameters
        mlflow.log_params(grid_search.best_params_)
        
        # Cross-validation scores
        cv_scores = cross_val_score(grid_search.best_estimator_, X_train, y_train, cv=5, scoring='roc_auc')
        mlflow.log_metric("cv_roc_auc_mean", cv_scores.mean())
        mlflow.log_metric("cv_roc_auc_std", cv_scores.std())
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': X_train.columns,
            'importance': grid_search.best_estimator_.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Log feature importance as artifact
        feature_importance.to_csv("feature_importance.csv", index=False)
        mlflow.log_artifact("feature_importance.csv")
        
        # Log model
        mlflow.sklearn.log_model(grid_search.best_estimator_, "random_forest_model")
        
        return grid_search.best_estimator_

def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate model and log metrics"""
    predictions = model.predict(X_test)
    probas = model.predict_proba(X_test)[:, 1]
    
    metrics = {
        'accuracy': accuracy_score(y_test, predictions),
        'precision': precision_score(y_test, predictions),
        'recall': recall_score(y_test, predictions),
        'roc_auc': roc_auc_score(y_test, probas)
    }
    
    print(f"\n{model_name} Performance:")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))
    
    # Log metrics to MLflow
    for metric_name, metric_value in metrics.items():
        mlflow.log_metric(f"test_{metric_name}", metric_value)
    
    return metrics

def main():
    # Create directories if they don't exist
    os.makedirs('models', exist_ok=True)
    
    # Load data
    X_train, X_test, y_train, y_test = load_data()
    
    # Preprocess
    X_train_scaled, X_test_scaled = preprocess_data(X_train, X_test)
    
    # Train models
    print("Training Logistic Regression...")
    lr_model = train_logistic_regression(X_train_scaled, y_train)
    
    print("\nTraining Random Forest...")
    rf_model = train_random_forest(X_train_scaled, y_train)
    
    # Evaluate models
    print("\n" + "="*50)
    lr_metrics = evaluate_model(lr_model, X_test_scaled, y_test, "Logistic Regression")
    print("\n" + "="*50)
    rf_metrics = evaluate_model(rf_model, X_test_scaled, y_test, "Random Forest")
    
    # Select best model based on ROC-AUC
    if lr_metrics['roc_auc'] > rf_metrics['roc_auc']:
        best_model = lr_model
        best_model_name = "logistic_regression"
        print("\nBest Model: Logistic Regression")
    else:
        best_model = rf_model
        best_model_name = "random_forest"
        print("\nBest Model: Random Forest")
    
    # Save best model
    joblib.dump(best_model, f'models/{best_model_name}.pkl')
    print(f"Best model saved as 'models/{best_model_name}.pkl'")
    
    # Save test data for later use
    test_data = pd.DataFrame(X_test_scaled, columns=X_train.columns)
    test_data['target'] = y_test.values
    test_data.to_csv('data/processed/test_data.csv', index=False)

if __name__ == "__main__":
    main()
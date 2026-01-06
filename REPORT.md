# MLOps Assignment - Final Report 
 
## Tasks Completed 
 
- Downloaded Heart Disease UCI dataset 
- Performed data cleaning and visualization 
- Saved cleaned dataset to \`data/processed/heart_cleaned.csv\` 
 
- Trained Logistic Regression and Random Forest models 
- Random Forest achieved 86.89% accuracy 
- Best model saved as \`models/random_forest.pkl\` 
 
### 3. Experiment Tracking 
- Integrated MLflow for experiment tracking 
- Logged parameters, metrics, and artifacts 
- MLflow UI accessible at http://localhost:5000 
 
- Model saved in \`joblib\` format 
- Created \`requirements.txt\` for dependency management 
- Preprocessing pipeline ensures reproducibility 
 
- Created unit tests with \`pytest\` 
- GitHub Actions workflow for automated testing 
- Pipeline runs on push/pull requests 
 
### 6. Model Containerization 
- FastAPI application with \`/predict\` endpoint 
- Dockerfile for containerization 
- API accepts JSON input and returns predictions 
 
### 7. Production Deployment 
- API deployed locally on port 8000 
- Docker image build configuration ready 
- Kubernetes manifests provided 
 
- API includes request/response logging 
- Health check endpoint at \`/health\` 
- Structured logging for debugging 
 
## How to Run 
1. \`pip install -r requirements.txt\` 
2. \`mlflow server --host 127.0.0.1 --port 5000\` 
3. \`python src/train.py\` 
4. \`uvicorn api.app:app --reload --port 8000\` 
5. Test: \`pytest tests/\` 

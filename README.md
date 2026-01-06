# Heart Disease Prediction - MLOps Pipeline 
 
## Project Overview 
End-to-end MLOps pipeline for predicting heart disease risk. 
 
## Features 
- Data preprocessing and EDA 
- Model training (Logistic Regression, Random Forest) 
- Experiment tracking with MLflow 
- FastAPI REST API 
- Unit tests with pytest 
- CI/CD with GitHub Actions 
- Docker containerization 
 
## Installation 
\`\`\`bash 
python -m venv venv 
venv\Scripts\activate  # Windows 
pip install -r requirements.txt 
\`\`\` 
 
## MLflow Experiment Tracking 
1. Start MLflow server: \`mlflow server --host 127.0.0.1 --port 5000\` 
2. Run training: \`python src/train.py\` 
3. View experiments: http://localhost:5000 
 
![](screenshots/mlflow_experiments.png) 
 
## API Usage 
\`\`\`bash 
uvicorn api.app:app --reload --port 8000 
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"age\":50, \"sex\":1, \"cp\":0, \"trestbps\":120, \"chol\":240, \"fbs\":0, \"restecg\":0, \"thalach\":150, \"exang\":0, \"oldpeak\":1.2, \"slope\":2, \"ca\":0, \"thal\":2}" 
\`\`\` 
# mlops-heart-project

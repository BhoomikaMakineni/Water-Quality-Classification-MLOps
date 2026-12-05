# Water Quality Classification using MLOps

## Student Details
- Roll Number: 231FA04A84
- Experiment: SET 6
- Project: Water Quality Classification

## Aim
To develop an end-to-end MLOps workflow for classifying water quality as potable or non-potable.

## Dataset
The dataset contains 605 original records and 9 input features.
After removing duplicates, 600 records were used.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- MLflow
- FastAPI
- Pytest
- Docker
- GitHub Actions

## Models
1. Logistic Regression
2. Random Forest Classifier

## Model Performance

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 69.17% | 74.17% |
| Precision | 68.85% | 76.36% |
| Recall | 70.00% | 70.00% |
| F1 Score | 69.42% | 73.04% |

Best Model: Random Forest

## Project Structure
- data/: Dataset
- models/: Saved model and label encoder
- app/: FastAPI application
- src/: Pipeline implementation
- tests/: Automated tests
- .github/workflows/: CI/CD workflow
- Dockerfile: Container configuration

## API
GET / - Check API status

POST /predict - Predict potable or non-potable water.

## Docker
The application was containerized using Docker.
The API was tested successfully through the running container.

## Automated Testing
Three automated tests passed successfully.

## Result
The water quality classification system was implemented,
evaluated and deployed using an end-to-end MLOps workflow.

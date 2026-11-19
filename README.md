# Heart Disease Classification

## Project Overview

This project uses machine learning to classify whether a patient is likely to have heart disease based on clinical attributes.

The project follows an end-to-end machine learning workflow, including data collection, exploratory data analysis, preprocessing, model training, hyperparameter tuning, evaluation, and model saving.

## Dataset

- Source: UCI Machine Learning Repository
- Dataset: Heart Disease (ID 45)
- Dataset subset: Cleveland
- Expected number of records: 303

The original target variable contains values from 0 to 4. For this binary classification project:

- 0: No heart disease
- Greater than 0: Heart disease

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Joblib
- Jupyter Notebook

## Machine Learning Workflow

1. Data collection and loading
2. Data cleaning and preprocessing
3. Exploratory data analysis
4. Train-test splitting
5. Baseline model training
6. Model evaluation
7. Hyperparameter tuning using RandomizedSearchCV and GridSearchCV
8. Final model selection
9. Model serialization using Joblib
10. Testing the saved model

## Models

The project explores the following classification algorithms:

- Logistic Regression
- Decision Tree
- Random Forest

Decision Tree and Random Forest models are further optimized through hyperparameter tuning.

## Project Structure

```text
heart-disease-classifier/
│
├── notebooks/
│   └── 01_heart_disease_analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   └── evaluation.py
│
├── models/
│   └── final_heart_disease_model.joblib
│
├── reports/
│   ├── final_metrics.json
│   ├── final_confusion_matrix.png
│   └── classification_report.txt
│
├── requirements.txt
├── README.md
└── .gitignore

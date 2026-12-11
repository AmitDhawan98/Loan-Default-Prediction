# Loan Default Prediction

Predicting whether a borrower will default on a loan using machine learning classification models.

## Problem
Binary classification: predict loan default (Default = 1, No Default = 0). The dataset is highly imbalanced, so accuracy alone is misleading.

## Dataset
Loan Default Prediction dataset from Kaggle: https://www.kaggle.com/datasets/kmldas/loan-default-prediction

## Workflow
1. Data cleaning and preprocessing
2. Exploratory Data Analysis (EDA)
3. Feature encoding using One-Hot Encoding
4. Train/test split
5. Model training and comparison
6. Hyperparameter tuning with GridSearchCV
7. Evaluation using Accuracy, Precision, Recall, F1-score, and ROC-AUC

## Results (Test Set)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 97% | 0.65 | 0.33 | 0.44 | 0.951 |
| Decision Tree | 97% | 0.71 | 0.22 | 0.34 | 0.885 |
| Random Forest | 97% | 0.52 | 0.32 | 0.40 | 0.830 |
| XGBoost | 97% | 0.58 | 0.36 | 0.44 | 0.950 |

## Key Insight
All models reached 97% accuracy because most borrowers don't default. ROC-AUC, recall, and F1 gave a truer picture: Logistic Regression and XGBoost separated defaulters best, and XGBoost caught the most defaulters (highest recall). Improving recall, for example with class weights or resampling, is a clear next step.

## Tools & Libraries
Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost

## Author
**Amit Kumar Dhawan**, Aspiring Data Scientist | ML & Generative AI
Email: amitrampurakhurd@gmail.com

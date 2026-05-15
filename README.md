# House Price Prediction

This project predicts house prices using machine learning.

## Features

- Data preprocessing
- Feature scaling
- Regression models
- Evaluation metrics
- Prediction visualization

## Technologies

- Python
- Scikit-learn
- Pandas
- Matplotlib

## Run Training

```bash
python train.py

Run Predictions
python predict.py

---

# Machine Learning Concepts Used

## 1. Regression Modeling

Models used:
- Linear Regression
- Gradient Boosting Regressor

---

## 2. Feature Scaling

Numerical features are standardized using:

```python id="v4u4t4"
StandardScaler()
3. Categorical Encoding

Locations are converted using:

OneHotEncoder()
4. Evaluation Metrics

The project calculates:

Metric	Purpose
MAE	Average prediction error
RMSE	Penalizes large errors
R² Score	Overall model quality
# ============================================
# HOUSE PRICE PREDICTION PROJECT
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import joblib
import os

# ============================================
# LOAD DATASET
# ============================================

print("Loading dataset...")

df = pd.read_csv("data/house_prices.csv")

print("\nDataset Preview:")
print(df.head())

# ============================================
# CHECK MISSING VALUES
# ============================================

print("\nMissing Values:")
print(df.isnull().sum())

# ============================================
# DEFINE FEATURES AND TARGET
# ============================================

TARGET_COLUMN = "price"

X = df.drop(TARGET_COLUMN, axis=1)
y = df[TARGET_COLUMN]

# ============================================
# IDENTIFY NUMERIC & CATEGORICAL COLUMNS
# ============================================

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns

categorical_features = X.select_dtypes(include=["object"]).columns

print("\nNumeric Features:")
print(numeric_features)

print("\nCategorical Features:")
print(categorical_features)

# ============================================
# PREPROCESSING
# ============================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ============================================
# SPLIT DATA
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# ============================================
# CREATE MODELS
# ============================================

linear_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

gboost_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    ))
])

# ============================================
# TRAIN MODELS
# ============================================

print("\nTraining Linear Regression...")
linear_model.fit(X_train, y_train)

print("Training Gradient Boosting...")
gboost_model.fit(X_train, y_train)

# ============================================
# PREDICTIONS
# ============================================

linear_preds = linear_model.predict(X_test)
gboost_preds = gboost_model.predict(X_test)

# ============================================
# EVALUATION FUNCTION
# ============================================

def evaluate_model(name, y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    r2 = r2_score(y_true, y_pred)

    print(f"\n{name} Results")
    print("-" * 30)
    print("MAE :", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 2))

# ============================================
# EVALUATE MODELS
# ============================================

evaluate_model(
    "Linear Regression",
    y_test,
    linear_preds
)

evaluate_model(
    "Gradient Boosting",
    y_test,
    gboost_preds
)

# ============================================
# SAVE BEST MODEL
# ============================================

os.makedirs("model", exist_ok=True)

joblib.dump(
    gboost_model,
    "model/house_price_model.pkl"
)

print("\nBest model saved successfully!")

# ============================================
# VISUALIZATION
# ============================================

os.makedirs("outputs", exist_ok=True)

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    gboost_preds,
    alpha=0.7
)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")

plt.title("Actual vs Predicted House Prices")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)

plt.tight_layout()

plt.savefig("outputs/prediction_plot.png")

print("\nVisualization saved!")
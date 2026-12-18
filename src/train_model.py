
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# File paths
BASE_DIR = Path(__file__).resolve().parent.parent

data_path = BASE_DIR / "data/processed/cleaned_data.csv"
model_path = BASE_DIR / "models/carbon_model_v2.pkl"

# Load cleaned dataset
df = pd.read_csv(data_path)

# Separate features and target
X = df.drop(columns=["carbon_emission", "body_type", "sex"])
y = df["carbon_emission"]

# Identify categorical and numerical columns
categorical_features = X.select_dtypes(
    include=["object", "string"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include="number"
).columns.tolist()

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Define ML models
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=150,
        random_state=42
    )
}

best_model = None
best_model_name = ""
best_mae = float("inf")

# Compare models using cross-validation
for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=3,
        scoring="neg_mean_absolute_error"
    )

    cv_mae = -scores.mean()

    print("\nModel:", name)
    print("Cross-validation MAE:", round(cv_mae, 2))
    print("-" * 40)

    if cv_mae < best_mae:
        best_mae = cv_mae
        best_model_name = name
        best_model = pipeline

# Train selected model
best_model.fit(X_train, y_train)

# Evaluate on untouched test data
predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nBEST MODEL:", best_model_name)
print("Test MAE:", round(mae, 2))
print("Test RMSE:", round(rmse, 2))
print("Test R2 Score:", round(r2, 4))

# Save the complete trained pipeline
model_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(best_model, model_path)

print("\nModel saved successfully!")
print("Saved to:", model_path)

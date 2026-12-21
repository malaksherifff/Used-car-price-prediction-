
import pandas as pd
import time

from catboost import CatBoostRegressor

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, KFold, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# =====================================
# 1. Load original dataset
# =====================================

df = pd.read_csv(
    "../data/clean_synthetic_used_car_sample.csv"
)

# =====================================
# 2. Process posting date
# =====================================

posting_date = pd.to_datetime(
    df["posting_date"],
    errors="coerce"
)

df["posting_year"] = posting_date.dt.year
df["posting_month"] = posting_date.dt.month
df["posting_day"] = posting_date.dt.day
df["posting_dayofweek"] = posting_date.dt.day_of_week

df = df.drop(columns=["posting_date"])

# =====================================
# 3. Separate features and target
# =====================================

X = df.drop(columns=["price"]).copy()
y = df["price"].copy()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

# Prepare categorical values for CatBoost
X_cat = X.copy()

for column in categorical_features:
    X_cat[column] = (
        X_cat[column]
        .fillna("Missing")
        .astype(str)
    )

# =====================================
# 4. Split data
# =====================================

X_train, X_val, y_train, y_val = train_test_split(
    X_cat,
    y,
    test_size=0.20,
    random_state=42
)

print("DATA PREPARATION COMPLETED")
print("----------------------------------------")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Numerical features:", len(numerical_features))
print("Categorical features:", len(categorical_features))

# =====================================
# 5. Build Linear Regression pipeline
# =====================================

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])

linear_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

# =====================================
# 6. Generate out-of-fold predictions
# =====================================

print("\nGenerating Linear Regression OOF predictions...")

start_time = time.perf_counter()

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

linear_oof_predictions = cross_val_predict(
    linear_pipeline,
    X_train,
    y_train,
    cv=kf,
    n_jobs=-1
)

oof_time = time.perf_counter() - start_time

# =====================================
# 7. Calculate residuals
# =====================================

residuals = y_train.to_numpy() - linear_oof_predictions

print("\nResiduals calculated.")
print("Average residual:", round(residuals.mean(), 2))
print("OOF processing time:", round(oof_time, 2), "seconds")

# =====================================
# 8. Train final Linear Regression
# =====================================

print("\nTraining final Linear Regression...")

linear_start = time.perf_counter()

linear_pipeline.fit(X_train, y_train)

linear_time = time.perf_counter() - linear_start

linear_predictions = linear_pipeline.predict(X_val)

# =====================================
# 9. Train standalone Native CatBoost
# =====================================

print("\nTraining Native CatBoost baseline...")

baseline_model = CatBoostRegressor(
    iterations=100,
    learning_rate=0.1,
    depth=6,
    random_seed=42,
    verbose=0,
    thread_count=-1
)

baseline_start = time.perf_counter()

baseline_model.fit(
    X_train,
    y_train,
    cat_features=categorical_features
)

baseline_time = time.perf_counter() - baseline_start

baseline_predictions = baseline_model.predict(X_val)

# =====================================
# 10. Train CatBoost on residuals
# =====================================

print("\nTraining CatBoost Residual Model...")

residual_model = CatBoostRegressor(
    iterations=100,
    learning_rate=0.1,
    depth=6,
    random_seed=42,
    verbose=0,
    thread_count=-1
)

residual_start = time.perf_counter()

residual_model.fit(
    X_train,
    residuals,
    cat_features=categorical_features
)

residual_time = time.perf_counter() - residual_start

# =====================================
# 11. Generate final predictions
# =====================================

residual_predictions = residual_model.predict(X_val)

final_predictions = (
    linear_predictions + residual_predictions
)

# =====================================
# 12. Evaluation function
# =====================================

def evaluate_model(name, predictions, training_time):

    return {
        "Model": name,
        "R2": r2_score(y_val, predictions),
        "MAE": mean_absolute_error(y_val, predictions),
        "RMSE": mean_squared_error(
            y_val, predictions
        ) ** 0.5,
        "Training Time (seconds)": round(training_time, 2)
    }

# =====================================
# 13. Evaluate all approaches
# =====================================

results = [
    evaluate_model(
        "Linear Regression",
        linear_predictions,
        linear_time
    ),

    evaluate_model(
        "Native CatBoost",
        baseline_predictions,
        baseline_time
    ),

    evaluate_model(
        "Linear + CatBoost Residual",
        final_predictions,
        linear_time + residual_time + oof_time
    )
]

# =====================================
# 14. Display results
# =====================================

print("\nFINAL COMPARISON")
print("----------------------------------------")

for result in results:
    print(result)

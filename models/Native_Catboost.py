
import pandas as pd
import time

from catboost import CatBoostRegressor

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# =====================================
# 1. SETTINGS
# =====================================

#DATA_PATH = '../data/train_clean.csv.gz'
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / 'data' / 'train_clean.csv.gz'

MAX_RECORDS = None
# None = use all available records
# 50000 = use maximum 50,000 records
# 100000 = use maximum 100,000 records

VALIDATION_SIZE = 0.20
RANDOM_STATE = 42

# =====================================
# 2. LOAD DATASET
# =====================================

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)

# =====================================
# 3. LIMIT DATASET SIZE IF REQUESTED
# =====================================

if MAX_RECORDS is not None:
    df = df.head(MAX_RECORDS).copy()

print("Records selected:", len(df))

# =====================================
# 4. REMOVE IDENTIFIER COLUMNS
# =====================================

df = df.drop(
    columns=["Unnamed: 0", "id"],
    errors="ignore"
)

# =====================================
# 5. SEPARATE FEATURES AND TARGET
# =====================================

X = df.drop(
    columns=["price", "log_price", "Unnamed: 0"],
    errors="ignore"
).copy()

y = df["price"].copy()

# =====================================
# 6. PROCESS POSTING DATE
# =====================================

posting_date = pd.to_datetime(
    X["posting_date"],
    errors="coerce",
    utc=True
)

X["posting_year"] = posting_date.dt.year
X["posting_month"] = posting_date.dt.month
X["posting_day"] = posting_date.dt.day
X["posting_dayofweek"] = posting_date.dt.day_of_week

X = X.drop(columns=["posting_date"])

# =====================================
# 7. IDENTIFY CATEGORICAL FEATURES
# =====================================

categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

for column in categorical_features:
    X[column] = (
        X[column]
        .fillna("Missing")
        .astype(str)
    )

# =====================================
# 8. SPLIT DATASET
# =====================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE
)

print("\nDATA PREPARATION COMPLETED")
print("----------------------------------------")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Total features:", X.shape[1])
print("Categorical features:", len(categorical_features))

# =====================================
# 9. CREATE NATIVE CATBOOST
# =====================================

model = CatBoostRegressor(
    iterations=100,
    learning_rate=0.1,
    depth=6,
    random_seed=RANDOM_STATE,
    verbose=0,
    thread_count=-1
)

# =====================================
# 10. TRAIN MODEL
# =====================================

print("\nTraining Native CatBoost...")

start_time = time.perf_counter()

model.fit(
    X_train,
    y_train,
    cat_features=categorical_features
)

training_time = time.perf_counter() - start_time

# =====================================
# 11. GENERATE PREDICTIONS
# =====================================

pred_start = time.perf_counter()

predictions = model.predict(X_val)

prediction_time = time.perf_counter() - pred_start

# =====================================
# 12. EVALUATE MODEL
# =====================================

results = {
    "Model": "Native CatBoost - Real Dataset",
    "Records": len(df),
    "R2": r2_score(y_val, predictions),
    "MAE": mean_absolute_error(y_val, predictions),
    "RMSE": mean_squared_error(
        y_val,
        predictions
    ) ** 0.5,
    "Training Time (seconds)": round(training_time, 2),
    "Prediction Time (seconds)": round(prediction_time, 2)
}

# =====================================
# 13. DISPLAY RESULTS
# =====================================

print("\nREAL DATASET RESULTS")
print("----------------------------------------")

print(results)

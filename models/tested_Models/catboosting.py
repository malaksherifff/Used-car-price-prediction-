# # cat boosting can handle catigorical directly instead of doing one hot encoding

# from catboost import CatBoostRegressor
# from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# from models.test_prepared_data import prepare_data

# # Load prepared data
# X_train, X_val, y_train, y_val, preprocessor = prepare_data()

# # Create CatBoost model
# model = CatBoostRegressor(
#     iterations=100,
#     learning_rate=0.1,
#     depth=6,
#     random_seed=42,
#     verbose=0
# )

# # Train
# model.fit(X_train, y_train)

# # Predict
# predictions = model.predict(X_val)

# # Evaluate
# results = {
#     "Model": "CatBoost",
#     "R2": r2_score(y_val, predictions),
#     "MAE": mean_absolute_error(y_val, predictions),
#     "RMSE": mean_squared_error(y_val, predictions) ** 0.5
# }

# print(results)


# better version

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
# 1. Load original dataset
# =====================================

df = pd.read_csv(
    "../data/train.csv"
)

print("Dataset loaded:", df.shape)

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
df["posting_dayofweek"] = posting_date.dt.dayofweek

df.drop(columns=["posting_date"], inplace=True)

# =====================================
# 3. Separate features and target
# =====================================

X = df.drop(columns=["price"]).copy()
y = df["price"].copy()

# Identify categorical features
categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

# Convert categorical missing values to strings
for column in categorical_features:
    X[column] = X[column].fillna("Missing").astype(str)

# =====================================
# 4. Split data
# =====================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nDATA PREPARATION COMPLETED")
print("----------------------------------------")
print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Original features:", X.shape[1])
print("Categorical features:", len(categorical_features))
print("Categorical columns:", categorical_features)

# =====================================
# 5. Create CatBoost model
# =====================================

model = CatBoostRegressor(
    iterations=100,
    learning_rate=0.1,
    depth=6,
    random_seed=42,
    verbose=0,
    thread_count=-1
)

# =====================================
# 6. Train model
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
# 7. Generate predictions
# =====================================

predictions = model.predict(X_val)

# =====================================
# 8. Evaluate model
# =====================================

results = {
    "Model": "CatBoost Native",
    "R2": r2_score(y_val, predictions),
    "MAE": mean_absolute_error(y_val, predictions),
    "RMSE": mean_squared_error(y_val, predictions) ** 0.5,
    "Training Time (seconds)": round(training_time, 2)
}

# =====================================
# 9. Display results
# =====================================

print("\nNATIVE CATBOOST RESULTS")
print("----------------------------------------")
print(results)


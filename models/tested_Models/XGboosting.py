
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from models.test_prepared_data import prepare_data

# Load prepared data
X_train, X_val, y_train, y_val, preprocessor = prepare_data()

# Create XGBoost model
model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=6,
    random_state=42,
    n_jobs=-1,
    objective="reg:squarederror"
)

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_val)

# Evaluate
results = {
    "Model": "XGBoost",
    "R2": r2_score(y_val, predictions),
    "MAE": mean_absolute_error(y_val, predictions),
    "RMSE": mean_squared_error(y_val, predictions) ** 0.5
}

print(results)
# a very powerful G boosting where alot of pre processing is already built in
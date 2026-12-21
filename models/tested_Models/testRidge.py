
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from models.test_prepared_data import prepare_data

# Load prepared data
X_train, X_val, y_train, y_val, preprocessor = prepare_data()

# Create Ridge model
model = Ridge(alpha=10)  #to prevent model from relying on strong coefficents so it wouldnt rely on one feature

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_val)

# Evaluate
results = {
    "Model": "Ridge Regression",
    "R2": r2_score(y_val, predictions),
    "MAE": mean_absolute_error(y_val, predictions),
    "RMSE": mean_squared_error(y_val, predictions) ** 0.5
}

print(results)
# like regression but diffrence 
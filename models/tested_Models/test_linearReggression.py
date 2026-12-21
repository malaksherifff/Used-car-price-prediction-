
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error # help us predict model actual prices

from models.test_prepared_data import prepare_data


# Load prepared data
X_train, X_val, y_train, y_val, preprocessor = prepare_data() # model learns from y and gets asked with x as Y is target and x is features

# Create the Scikit-learn model
model = LinearRegression()

# Train
model.fit(X_train, y_train) #where the model makes the mathematical relationship using sum square of errors and learns

# Predict
predictions = model.predict(X_val) #predicts prices of cars without seeing actual prices and xval info used to generate predictions

# Evaluate
results = {
    "Model": "Linear Regression",
    "R2": r2_score(y_val, predictions),
    "MAE": mean_absolute_error(y_val, predictions),
    "RMSE": mean_squared_error(y_val, predictions) ** 0.5
} #comparison of models predictions with the actual which is y_val

print(results)

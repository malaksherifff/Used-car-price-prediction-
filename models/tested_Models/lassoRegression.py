
from sklearn.linear_model import Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from models.test_prepared_data import prepare_data

# Load prepared data
X_train, X_val, y_train, y_val, preprocessor = prepare_data()

# Create Lasso model
model = Lasso(alpha=1.0, max_iter=10000) # here ir takes the coefficent and reduces it to 0
# max iter as lasso model improves coeficcents and this is a cond to make it stop after 10k

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_val)

# Evaluate
results = {
    "Model": "Lasso Regression",
    "R2": r2_score(y_val, predictions),
    "MAE": mean_absolute_error(y_val, predictions),
    "RMSE": mean_squared_error(y_val, predictions) ** 0.5
}

print(results)
# also from the linear family
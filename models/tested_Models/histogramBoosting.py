
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from models.test_prepared_data import prepare_data

# Load prepared data
X_train, X_val, y_train, y_val, preprocessor = prepare_data()

# Convert sparse matrices to dense arrays and a sparse matrix is after the encoding of the catigorical features wheere it contains non 0's
# this type of data the model cant take it as an input so we convert it into dense
if hasattr(X_train, "toarray"):
    X_train = X_train.toarray()

if hasattr(X_val, "toarray"):
    X_val = X_val.toarray()

# Create HistGradientBoosting model
model = HistGradientBoostingRegressor(
    max_iter=100,
    learning_rate=0.1,
    max_leaf_nodes=31,
    max_depth=None,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_val)

# Evaluate
results = {
    "Model": "HistGradientBoosting",
    "R2": r2_score(y_val, predictions),
    "MAE": mean_absolute_error(y_val, predictions),
    "RMSE": mean_squared_error(y_val, predictions) ** 0.5
}

print(results)

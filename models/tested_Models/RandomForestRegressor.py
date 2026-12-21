
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from models.test_prepared_data import prepare_data

# Load prepared data
X_train, X_val, y_train, y_val, preprocessor = prepare_data()

# Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100, #create 100 descision trees 
    random_state=42, # this is a sequence number where it will keep makin the trees generate the same seeds
    n_jobs=-1 #allows algorithimn to be parallel used
) 

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_val)

# Evaluate
results = {
    "Model": "Random Forest",
    "R2": r2_score(y_val, predictions),
    "MAE": mean_absolute_error(y_val, predictions),
    "RMSE": mean_squared_error(y_val, predictions) ** 0.5
}

print(results)

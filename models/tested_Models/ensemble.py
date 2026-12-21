
from catboost import CatBoostRegressor

from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor
)

from sklearn.linear_model import Ridge

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from models.test_prepared_data import prepare_data


# =====================================
# 1. Load prepared data
# =====================================

X_train, X_val, y_train, y_val, preprocessor = prepare_data()


# =====================================
# 2. Define the three base models
# =====================================

estimators = [

    ("catboost", CatBoostRegressor(
        iterations=100,
        learning_rate=0.1,
        depth=6,
        random_seed=42,
        verbose=0
    )),

    ("gradient_boosting", GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )),

    ("random_forest", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
]


# =====================================
# 3. Create Stacking Regressor
# =====================================

model = StackingRegressor(
    estimators=estimators,
    final_estimator=Ridge(),
    cv=5,
    n_jobs=1
)


# =====================================
# 4. Train the stacking model
# =====================================

print("Training Stacking Regressor...")

model.fit(X_train, y_train)


# =====================================
# 5. Generate predictions
# =====================================

predictions = model.predict(X_val)


# =====================================
# 6. Evaluate individual models
# =====================================

results = []

for name, estimator in model.named_estimators_.items():

    individual_predictions = estimator.predict(X_val)

    results.append({
        "Model": name,
        "R2": r2_score(y_val, individual_predictions),
        "MAE": mean_absolute_error(y_val, individual_predictions),
        "RMSE": mean_squared_error(
            y_val, individual_predictions
        ) ** 0.5
    })


# =====================================
# 7. Evaluate Stacking
# =====================================

stacking_results = {
    "Model": "Top 3 Stacking Regressor",
    "R2": r2_score(y_val, predictions),
    "MAE": mean_absolute_error(y_val, predictions),
    "RMSE": mean_squared_error(y_val, predictions) ** 0.5
}

results.append(stacking_results)


# =====================================
# 8. Display results
# =====================================

for result in results:
    print(result)

print("\nLearned Meta-Model Coefficients:")
print(model.final_estimator_.coef_)
print("Meta-Model Intercept:", model.final_estimator_.intercept_)

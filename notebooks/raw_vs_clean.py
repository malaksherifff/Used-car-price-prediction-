# Same untuned CatBoost on the raw data and on the clean data.
# Run it from the notebooks/ folder (it only reads the two files in ../data/, it changes nothing).
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

raw = pd.read_csv("../data/train.csv").drop(columns=["id", "Unnamed: 0"])   # before cleaning
clean = pd.read_csv("../data/train_clean.csv.gz")                           # after cleaning


def get_X(data):
    X = data.drop(columns=["price", "log_price", "posting_date"], errors="ignore")  # never give the model the price
    text_cols = X.select_dtypes(exclude="number").columns.tolist()                  # columns with words
    X[text_cols] = X[text_cols].astype(object).fillna("nan").astype(str)            # CatBoost needs text, not blanks
    return X, text_cols


def train_model(data):
    X, text_cols = get_X(data)
    model = CatBoostRegressor(iterations=100, depth=6, learning_rate=0.1,           # same settings both times
                              random_seed=42, verbose=0, cat_features=text_cols)
    return model.fit(X, data["price"])


def show_scores(name, model, data):
    pred, real = model.predict(get_X(data)[0]), data["price"]
    print(f"{name}: R2 = {r2_score(real, pred):,.4f}, MAE = {mean_absolute_error(real, pred):,.2f}, "
          f"RMSE = {np.sqrt(mean_squared_error(real, pred)):,.2f}")


# Test 1: each dataset gets its own 80/20 split
raw_train, raw_test = train_test_split(raw, test_size=0.2, random_state=42)
clean_train, clean_test = train_test_split(clean, test_size=0.2, random_state=42)
clean_model = train_model(clean_train)
show_scores("Raw data", train_model(raw_train), raw_test)
show_scores("Clean data", clean_model, clean_test)

# Test 2: both models are tested on the same cars (the clean test cars)
car_cols = [c for c in raw.columns if c not in ["posting_date", "state", "lat", "long"]]
rows = raw.drop_duplicates(subset=car_cols)                                         # same rules as the cleaning
rows = rows[(rows["price"] >= 500) & (rows["price"] < 500_000) & (rows["year"] >= 1950)]
assert (rows["price"].values == clean["price"].values).all()                        # same cars in the same order
same_cars = rows.iloc[clean_test.index]                                             # the clean test cars, raw version
car_id = raw.groupby(car_cols, dropna=False).ngroup()                               # reposts share one number
raw_rest = raw[~car_id.isin(car_id.loc[same_cars.index])]                           # test cars + reposts not in training
show_scores("Raw model, same cars", train_model(raw_rest), same_cars)
show_scores("Clean model, same cars", clean_model, clean_test)

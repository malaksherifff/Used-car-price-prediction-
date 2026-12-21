
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def prepare_data():

    # Load dataset
    df = pd.read_csv(
        "../data/clean_synthetic_used_car_sample.csv"
    )

    # Convert posting date into numerical features
    posting_date = pd.to_datetime(df["posting_date"])

    df["posting_year"] = posting_date.dt.year
    df["posting_month"] = posting_date.dt.month
    df["posting_day"] = posting_date.dt.day
    df["posting_dayofweek"] = posting_date.dt.dayofweek

    df.drop(columns=["posting_date"], inplace=True)

    # Separate features and target
    X = df.drop(columns=["price"])
    y = df["price"]

    # Identify numerical and categorical columns
    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    # Numerical preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True
        ))
    ])

    # Combine preprocessing
    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    # Split before fitting preprocessing to prevent leakage
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # Fit only on training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform validation data using the same fitted preprocessing
    X_val_processed = preprocessor.transform(X_val)

    print("DATA PREPARATION COMPLETED")
    print("-" * 40)
    print("Training records:", X_train_processed.shape[0])
    print("Validation records:", X_val_processed.shape[0])
    print("Processed features:", X_train_processed.shape[1])
    print("Training target:", y_train.shape)
    print("Validation target:", y_val.shape)

    return (
        X_train_processed,
        X_val_processed,
        y_train,
        y_val,
        preprocessor
    )


if __name__ == "__main__":

    X_train, X_val, y_train, y_val, preprocessor = prepare_data()

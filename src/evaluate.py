import numpy as np
from sklearn.metrics import mean_squared_error
from src.features import add_features

def evaluate(mode, pipeline, test_set):
    X_test = test_set.drop("median_house_value", axis=1)
    y_test = test_set["median_house_value"].copy()

    X_test = add_features(X_test)
    X_prepared = pipeline.transform(X_test)

    predictions = mode.predict(X_prepared)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    print(f"Test RMSE: {rmse:,.0f}")

    return rmse
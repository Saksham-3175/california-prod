import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV
import warnings
warnings.filterwarnings("ignore")

from src.config import MODEL_PATH, PIPELINE_PATH, RANDOM_STATE, ARTIFACTS_DIR
from src.features import add_features


def build_pipeline(df_features):
    num_attribs = list(df_features.select_dtypes(include=[np.number]).columns)
    cat_attribs = ["ocean_proximity"]

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", OneHotEncoder(drop="first"), cat_attribs)
    ])

    return full_pipeline

def train(train_set):
    #Separate features and target variable
    X_train = train_set.drop("median_house_value", axis=1)
    y_train = train_set["median_house_value"].copy()

    #Feature engineering
    X_train = add_features(X_train)

    #Build and fit pipeline
    pipeline  = build_pipeline(X_train)
    X_prepared = pipeline.fit_transform(X_train)

    #Hyperparameter tuning
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20],
        "max_depth": [None, 10, 20]
    }

    model = RandomForestRegressor(random_state=RANDOM_STATE)
    search = RandomizedSearchCV(model, param_grid, n_iter=10, cv=5, scoring="neg_mean_squared_error", random_state=RANDOM_STATE)
    
    search.fit(X_prepared, y_train)
    
    best_model = search.best_estimator_
    print(f"Best param: {search.best_params_}")

    #Saving artifacts
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(pipeline, PIPELINE_PATH)
    print(f"Model Saved to {MODEL_PATH}")
    print(f"Pipeline Saved to {PIPELINE_PATH}")
    

    return best_model, pipeline, y_train, X_prepared
# California Housing Price Estimator

## What this is
An end-to-end ML system that predicts median house prices 
across California districts. Takes district-level features 
as input, returns a price prediction via REST API with a 
Streamlit frontend.

## Architecture
Deliberately structured as a modular pipeline instead of 
a notebook — separating data loading, feature engineering, 
training, evaluation, and serving into independent modules.

**Model choice:** Random Forest over Linear Regression.
California housing prices are driven by non-linear 
relationships — location clusters, income thresholds, 
proximity to coast. Linear Regression drew a straight line 
through this complexity and underfit badly (RMSE: $60,000+). 
Random Forest captured the non-linearity (RMSE: $45,685).

**Split strategy:** Stratified split on `median_income` 
instead of random split. Income is the strongest predictor 
of house value — a random split risks creating a biased 
test set with skewed income distribution, making evaluation 
metrics unreliable.

## Stack
- **Model:** Scikit-learn Random Forest + RandomizedSearchCV
- **API:** FastAPI + Pydantic validation
- **UI:** Streamlit
- **Serialization:** Joblib

## Problems hit in production

**1. Training-serving skew**
Engineered 3 features during training 
(`rooms_per_household`, `bedrooms_per_room`, 
`population_per_household`). The saved pipeline didn't 
include them. API crashed on every request with a missing 
columns error. Fix: moved feature engineering into a shared 
`features.py` module called identically during training 
and serving.

**2. Silent wrong results from notebook state**
Notebook cells executed out of order produced wrong model 
results with no errors — stale variables holding old 
dataframe versions. Impossible to debug incrementally. 
Fix: refactored entirely into modular Python files where 
execution order is deterministic.

**3. Feature engineering didn't improve Random Forest**
Adding derived features improved Linear Regression 
significantly but had negligible effect on Random Forest 
(RMSE change: <$600). Root cause: tree-based models 
internally discover feature interactions through splits — 
manual feature engineering adds no signal they can't 
already find.

## Results
**Final Test RMSE: $45,685**

In product terms: a user submitting a district's features 
gets a price estimate accurate to within ~$45k on average. 
For a $300k house, that's a 15% margin — usable as a 
ballpark estimator, not a valuation tool.

Cross-validation RMSE: $44,612 (5-fold)
Training RMSE: $16,390 (overfitting gap — expected for RF)

## What's next
- Docker containerization + deployment (Render/Railway)
- CI/CD with GitHub Actions — auto retrain on data update
- Model monitoring with Evidently AI — detect data drift
- XGBoost comparison — likely to outperform RF here

## Setup
1. Clone the repo
2. Run `python main.py` to train and generate artifacts
3. Run `uvicorn app:app` to start API
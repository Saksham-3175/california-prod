from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "housing.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
PIPELINE_PATH = ARTIFACTS_DIR / "pipeline.pkl"

# Model constants
TEST_SIZE = 0.2
RANDOM_STATE = 42
CAP_VALUE = 500001
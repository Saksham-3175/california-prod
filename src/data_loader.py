import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from src.config import DATA_PATH, CAP_VALUE, TEST_SIZE, RANDOM_STATE


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df

def clean_data(df):
    # Drop capped values(censored data)
    df = df[df["median_house_value"] < CAP_VALUE].copy()

    return df

def split_data(df):
    df["income_cat"] = pd.cut(df["median_income"],
                              bins=[0, 1.5, 3, 4.5, 6, np.inf],
                              labels=[1, 2, 3, 4, 5])
    
    split = StratifiedShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    for train_idx, test_idx in split.split(df, df["income_cat"]):
        train_set = df.iloc[train_idx]
        test_set = df.iloc[test_idx]

    train_set = train_set.drop("income_cat", axis=1)
    test_set = test_set.drop("income_cat", axis=1)

    return train_set, test_set
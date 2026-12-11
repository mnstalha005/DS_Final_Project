from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def clean_anomalies(df):

    df = df.copy()

    # preserve the employment anomaly before replacing it
    df["DAYS_EMPLOYED_ANOM"] = (
        df["DAYS_EMPLOYED"] == 365243
    ).astype("int8")

    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(
        365243, np.nan
    )

    # convert negative day counts into meaningful scales
    df["age_years"] = -df["DAYS_BIRTH"] / 365.25
    df["employment_years"] = -df["DAYS_EMPLOYED"] / 365.25
    df["id_publish_days"] = -df["DAYS_ID_PUBLISH"]

    df["CODE_GENDER"] = df["CODE_GENDER"].replace(
        "XNA", np.nan
    )

    # remove original columns to avoid redundant features
    df = df.drop(columns=[
        "DAYS_BIRTH",
        "DAYS_EMPLOYED",
        "DAYS_ID_PUBLISH"
    ])

    return df


def add_financial_features(df):

    # avoid division by zero or invalid denominators
    income = df["AMT_INCOME_TOTAL"].where(
        df["AMT_INCOME_TOTAL"] > 0
    )

    annuity = df["AMT_ANNUITY"].where(
        df["AMT_ANNUITY"] > 0
    )

    family_size = df["CNT_FAM_MEMBERS"].where(
        df["CNT_FAM_MEMBERS"] > 0
    )

    return df.assign(
        credit_income_ratio=df["AMT_CREDIT"] / income,

        annuity_income_ratio=df["AMT_ANNUITY"] / income,

        credit_annuity_ratio=df["AMT_CREDIT"] / annuity,

        income_per_person=df["AMT_INCOME_TOTAL"] / family_size,

        external_score_mean=df[[
            "EXT_SOURCE_1",
            "EXT_SOURCE_2",
            "EXT_SOURCE_3"
        ]].mean(axis=1)
    )

def prepare_data(train_df):
    # split before fitting preprocessing
    dev_idx, test_idx = train_test_split(
        train_df.index, test_size=0.20,
        stratify=train_df["TARGET"], random_state=42
    )
    fit_idx, val_idx = train_test_split(
        dev_idx, test_size=0.25,
        stratify=train_df.loc[dev_idx, "TARGET"], random_state=42
    )
    clean_df = clean_anomalies(train_df)
    x = clean_df.drop(columns=["TARGET", "SK_ID_CURR"])
    y = clean_df["TARGET"]
    return {
        name: (add_financial_features(x.loc[idx]), y.loc[idx])
        for name, idx in [("fit", fit_idx), ("val", val_idx), ("test", test_idx)]
    }


def load_training_data(data_dir):
    train_df = pd.read_csv(Path(data_dir) / "application_train.csv")
    if train_df.shape != (307511, 122):
        raise ValueError(f"Unexpected training dataset shape: {train_df.shape}")
    return train_df

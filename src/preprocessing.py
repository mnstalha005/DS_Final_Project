import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer

log_cols = ["AMT_INCOME_TOTAL", "AMT_CREDIT"]

class MissingValueHandler(BaseEstimator, TransformerMixin):

    def __init__(self, threshold=60):
        self.threshold = threshold

    def fit(self, x, y=None):

        missing = x.isna().mean() * 100

        self.drop_cols_ = [
            col for col in missing[missing > self.threshold].index
            if col != "OWN_CAR_AGE"
        ]

        retained = x.drop(columns=self.drop_cols_)

        self.indicator_cols_ = retained.columns[
            retained.isna().any()
        ].tolist()

        num_cols = retained.select_dtypes(
            include="number"
        ).columns

        cat_cols = retained.select_dtypes(
            exclude="number"
        ).columns

        # learn imputation values from training data only
        self.fill_values_ = retained[num_cols].median().to_dict()

        for col in cat_cols:
            self.fill_values_[col] = retained[col].mode().iloc[0]

        return self

    def transform(self, x):

        x = x.drop(columns=self.drop_cols_).copy()

        # preserve missingness before imputation
        indicators = x[self.indicator_cols_].isna().astype("int8")
        indicators.columns = indicators.columns + "_missing"

        x = x.fillna(self.fill_values_)

        return pd.concat([x, indicators], axis=1)


def low_cardinality_cols(df):

    categorical = df.select_dtypes(exclude="number")

    return categorical.columns[
        categorical.nunique() <= 10
    ].tolist()


def high_cardinality_cols(df):

    categorical = df.select_dtypes(exclude="number")

    return categorical.columns[
        categorical.nunique() > 10
    ].tolist()


class FrequencyEncoder(BaseEstimator, TransformerMixin):

    def fit(self, x, y=None):

        self.feature_names_in_ = x.columns.to_numpy()

        # learn category frequencies from training data only
        self.frequency_maps_ = {
            col: x[col].value_counts(normalize=True).to_dict()
            for col in x.columns
        }

        return self

    def transform(self, x):

        encoded = pd.DataFrame(index=x.index)

        for col in self.feature_names_in_:

            encoded[col] = (
                x[col].map(self.frequency_maps_[col])
                .fillna(0).astype(float)
            )

        return encoded

    def get_feature_names_out(self, input_features=None):

        return self.feature_names_in_


def other_numeric_cols(df):

    return [
        col for col in df.select_dtypes(include="number").columns
        if col not in log_cols
    ]


def build_preprocessor(scale=True):

    if scale:

        log_step = Pipeline([
            ("log_transform", FunctionTransformer(
                np.log1p,
                feature_names_out="one-to-one"
            )),
            ("scaler", StandardScaler())
        ])

        num_step = StandardScaler()

    else:

        # tree-based models do not require scaling
        log_step = "passthrough"
        num_step = "passthrough"

    columns = ColumnTransformer([
        ("log_numeric", log_step, log_cols),

        ("numeric", num_step, other_numeric_cols),

        ("one_hot", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True
        ), low_cardinality_cols),

        ("frequency", FrequencyEncoder(),
         high_cardinality_cols)

    ], sparse_threshold=0.0)

    return Pipeline([
        ("missing", MissingValueHandler(threshold=60)),
        ("columns", columns)
    ])



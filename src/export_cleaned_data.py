from pathlib import Path

import numpy as np
import pandas as pd

from .data_preparation import prepare_data, clean_anomalies, add_financial_features
from .preprocessing import MissingValueHandler


def main():
    project_dir = Path(__file__).resolve().parent.parent
    data_dir = project_dir / "data"
    output_dir = data_dir / "cleaned"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(data_dir / "application_train.csv")
    assert train_df.shape == (307511, 122)
    splits = prepare_data(train_df)
    handler = MissingValueHandler(threshold=60)
    handler.fit(splits["fit"][0])

    def export(name, features, ids, target=None):
        cleaned = handler.transform(features)
        assert not cleaned.isna().any().any(), f"Missing values in {name}"
        numeric = cleaned.select_dtypes(include="number")
        assert np.isfinite(numeric.to_numpy()).all(), f"Non-finite values in {name}"
        cleaned.insert(0, "SK_ID_CURR", ids.to_numpy())
        if target is not None:
            cleaned["TARGET"] = target.to_numpy()
        path = output_dir / f"{name}.csv.gz"
        cleaned.to_csv(path, index=False, compression="gzip")
        print(f"{path.name}: {cleaned.shape} | missing values: 0")

    for key, name in [("fit", "cleaned_train"), ("val", "cleaned_validation"), ("test", "cleaned_test")]:
        features, target = splits[key]
        export(name, features, train_df.loc[features.index, "SK_ID_CURR"], target)

    del train_df, splits
    inference_df = pd.read_csv(data_dir / "application_test.csv")
    assert inference_df.shape == (48744, 121)
    inference_features = add_financial_features(clean_anomalies(inference_df).drop(columns="SK_ID_CURR"))
    export("cleaned_inference", inference_features, inference_df["SK_ID_CURR"])

    (output_dir / "README.txt").write_text(
        "Cleaned datasets after anomaly correction, feature engineering, training-only "
        "column removal, missingness indicators and imputation. SK_ID_CURR is retained "
        "for traceability only. TARGET is the label and is absent from inference data. "
        "Encoding, log transformation and scaling are deliberately left to the model "
        "pipeline. For cross-validation, fit preprocessing independently inside each "
        "fold using the original inputs rather than these imputed exports.\n",
        encoding="utf-8"
    )
    print("Cleaned dataset export complete.")


if __name__ == "__main__":
    main()

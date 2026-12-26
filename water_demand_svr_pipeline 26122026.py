"""
Pipe-level water-demand forecasting pipeline
=============================================

Input:
    Processed_Water_Data(1).xlsx

Target:
    Y1 (next-day water demand, L/s)

Protocol:
    - Split by DMA pipe: 24 train pipes / 6 held-out test pipes.
    - K-means is fitted on static pipe attributes of training pipes only.
    - KNN assigns cluster labels to held-out pipes using static attributes.
    - Feature selection is performed inside each CV fold.
    - GroupKFold keeps all observations from a pipe in the same fold.
    - X features are standardized; the water-demand target is NOT scaled.

Install:
    pip install pandas numpy openpyxl scikit-learn joblib
"""

from pathlib import Path
import warnings
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR


# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------

INPUT_FILE = Path("Processed_Water_Data(1).xlsx")
OUTPUT_DIR = Path("water_demand_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TRAIN_PIPE_FRACTION = 0.80
N_SPLITS = 5
KNN_NEIGHBORS = 3

# The workbook contains these nine weather worksheets.
WEATHER_SHEETS = {
    "dewpoint": "2metre_dewpoint_temp_(K)",
    "temperature": "2metre_temperature_(K)",
    "wind_u": "10metre_U_wind_comp_(MperS)",
    "wind_v": "10metre_V_wind_comp_(MperS)",
    "pressure": "Mean_sea_level_pressure_(Pa)",
    "radiation": "Mean_surface_rad_flux_(WperSqM)",
    "humidity": "Relative_humidity_(%)",
    "cloud": "Total_cloud_cover_(Frac)",
    "precipitation": "Total_precipitation_(M)",
}

KEYS = ["Pipe", "PipeCol", "StartIdx"]
DEMAND_COLUMNS = [f"Y{i}" for i in range(-10, 2)]  # Y-10 ... Y0, Y1
HISTORY_COLUMNS = [f"Y{i}" for i in range(-10, 1)]  # Y-10 ... Y0
TARGET = "Y1"

# Static attributes available in Pipe_area_data.
# DMA is the pipe identifier, not a model predictor.
STATIC_CATEGORICAL = ["Pipe_Type", "Pipe_Material"]
STATIC_NUMERIC = [
    "Diameter",
    "Age_yrs",
    "Lat",
    "Long",
    "Percentage_Residential",
    "Percentage_NonResidential",
]
STATIC_COLUMNS = STATIC_CATEGORICAL + STATIC_NUMERIC

# Each weather worksheet has X-10 ... X0.
WEATHER_COLUMNS = [
    f"{variable}__X{i}"
    for variable in WEATHER_SHEETS
    for i in range(-10, 1)
]


# ---------------------------------------------------------------------
# 2. Read and integrate all worksheets
# ---------------------------------------------------------------------

def read_workbook(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find {path.resolve()}. Put the Excel workbook "
            "in the same directory as this script or update INPUT_FILE."
        )

    xls = pd.ExcelFile(path)

    required_sheets = [
        "Pipe_area_data",
        "Water_flow_demands_(LperS)",
        *WEATHER_SHEETS.values(),
    ]
    missing_sheets = sorted(set(required_sheets) - set(xls.sheet_names))
    if missing_sheets:
        raise ValueError(f"Missing worksheets: {missing_sheets}")

    static = pd.read_excel(xls, sheet_name="Pipe_area_data")
    demand = pd.read_excel(xls, sheet_name="Water_flow_demands_(LperS)")

    for frame_name, frame in [("static", static), ("demand", demand)]:
        if frame.duplicated("DMA" if frame_name == "static" else KEYS).any():
            raise ValueError(f"Duplicate keys found in {frame_name} data.")

    data = demand.copy()

    # Merge each weather table on the full observation key.
    for variable, sheet in WEATHER_SHEETS.items():
        weather = pd.read_excel(xls, sheet_name=sheet)
        missing = set(KEYS) - set(weather.columns)
        if missing:
            raise ValueError(f"{sheet} is missing merge keys: {missing}")

        x_columns = [c for c in weather.columns if c.startswith("X")]
        if len(x_columns) != 11:
            raise ValueError(
                f"{sheet}: expected 11 weather columns X-10...X0, "
                f"found {len(x_columns)}: {x_columns}"
            )

        weather = weather[KEYS + x_columns].rename(
            columns={c: f"{variable}__{c}" for c in x_columns}
        )
        data = data.merge(
            weather, on=KEYS, how="left", validate="one_to_one"
        )

    # Attach static pipe attributes. Pipe is the DMA identifier in the
    # time-series worksheets; DMA is the identifier in Pipe_area_data.
    static = static.rename(columns={"DMA": "Pipe"})
    data = data.merge(
        static[["Pipe"] + STATIC_COLUMNS],
        on="Pipe",
        how="left",
        validate="many_to_one",
    )

    expected = set(DEMAND_COLUMNS + WEATHER_COLUMNS + STATIC_COLUMNS)
    absent = sorted(expected - set(data.columns))
    if absent:
        raise ValueError(f"Integrated dataset is missing columns: {absent}")

    # Exclude rows with no target; retain other missing values for
    # fold-specific imputation in the modelling pipeline.
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=[TARGET]).copy()

    # Ensure numerical columns are numeric.
    numeric_columns = (
        DEMAND_COLUMNS + WEATHER_COLUMNS + STATIC_NUMERIC
    )
    for col in numeric_columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.sort_values(["Pipe", "StartIdx"]).reset_index(drop=True)

    # Verify that all expected pipes have static attributes.
    if data[STATIC_COLUMNS].isna().all(axis=1).any():
        raise ValueError("Some observations could not be matched to static pipe data.")

    return data, static


# ---------------------------------------------------------------------
# 3. Split by pipe, not by observation
# ---------------------------------------------------------------------

def split_by_pipe(data: pd.DataFrame):
    pipes = np.array(sorted(data["Pipe"].dropna().unique()))
    if len(pipes) != 30:
        warnings.warn(
            f"Workbook contains {len(pipes)} unique pipes, not 30. "
            "The split will still use an 80/20 pipe-level allocation."
        )

    rng = np.random.default_rng(RANDOM_STATE)
    shuffled = rng.permutation(pipes)

    n_train = int(round(TRAIN_PIPE_FRACTION * len(pipes)))
    train_pipes = sorted(shuffled[:n_train].tolist())
    test_pipes = sorted(shuffled[n_train:].tolist())

    train = data[data["Pipe"].isin(train_pipes)].copy()
    test = data[data["Pipe"].isin(test_pipes)].copy()

    assert set(train_pipes).isdisjoint(test_pipes)
    assert set(train["Pipe"]).isdisjoint(set(test["Pipe"]))

    return train, test, train_pipes, test_pipes


# ---------------------------------------------------------------------
# 4. Static-only K-means clustering and KNN test-pipe assignment
# ---------------------------------------------------------------------

def make_static_preprocessor():
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                STATIC_CATEGORICAL,
            ),
            (
                "numeric",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]),
                STATIC_NUMERIC,
            ),
        ],
        remainder="drop",
    )


def cluster_pipes(train: pd.DataFrame, test: pd.DataFrame):
    # One row per pipe: clustering must not be weighted by the number
    # of time-series observations belonging to a pipe.
    train_static = (
        train[["Pipe"] + STATIC_COLUMNS]
        .drop_duplicates("Pipe")
        .set_index("Pipe")
        .sort_index()
    )
    test_static = (
        test[["Pipe"] + STATIC_COLUMNS]
        .drop_duplicates("Pipe")
        .set_index("Pipe")
        .sort_index()
    )

    static_prep = make_static_preprocessor()
    train_matrix = static_prep.fit_transform(train_static)
    test_matrix = static_prep.transform(test_static)

    # Select k by silhouette score using training pipes only.
    max_k = min(6, len(train_static) - 1)
    candidate_ks = range(2, max_k + 1)
    scores = {}

    for k in candidate_ks:
        candidate = KMeans(
            n_clusters=k, random_state=RANDOM_STATE, n_init=20
        )
        labels = candidate.fit_predict(train_matrix)
        if len(np.unique(labels)) > 1:
            scores[k] = silhouette_score(train_matrix, labels)

    if not scores:
        raise ValueError("Could not identify a valid K-means cluster solution.")

    best_k = max(scores, key=scores.get)
    kmeans = KMeans(
        n_clusters=best_k, random_state=RANDOM_STATE, n_init=20
    )
    train_labels = kmeans.fit_predict(train_matrix)

    # KNN is trained on the training pipes' static representations
    # and their K-means labels. Test data never influences K-means.
    knn = KNeighborsClassifier(
        n_neighbors=min(KNN_NEIGHBORS, len(train_static)),
        weights="distance",
    )
    knn.fit(train_matrix, train_labels)
    test_labels = knn.predict(test_matrix)

    train_label_map = pd.Series(
        train_labels, index=train_static.index, name="CL"
    )
    test_label_map = pd.Series(
        test_labels, index=test_static.index, name="CL"
    )

    train = train.copy()
    test = test.copy()
    train["CL"] = train["Pipe"].map(train_label_map).astype(int)
    test["CL"] = test["Pipe"].map(test_label_map).astype(int)

    cluster_summary = pd.DataFrame({
        "Pipe": train_static.index,
        "CL": train_labels,
    })

    joblib.dump(
        {
            "static_preprocessor": static_prep,
            "kmeans": kmeans,
            "knn": knn,
            "train_cluster_labels": train_label_map,
            "test_cluster_labels": test_label_map,
            "selected_k": best_k,
            "silhouette_scores": scores,
        },
        OUTPUT_DIR / "static_clustering_and_knn.joblib",
    )

    return train, test, cluster_summary, best_k, scores


# ---------------------------------------------------------------------
# 5. Model feature construction and feature-selection pipeline
# ---------------------------------------------------------------------

def build_feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Build predictors only. Y1 is never included among the predictors."""
    columns = (
        STATIC_CATEGORICAL
        + STATIC_NUMERIC
        + WEATHER_COLUMNS
        + ["CL"]
        + HISTORY_COLUMNS
    )
    X = frame[columns].copy()

    # Explicitly keep the categorical static fields categorical.
    for col in STATIC_CATEGORICAL:
        X[col] = X[col].astype("string")

    return X


def make_model_pipeline(n_features: int, n_rows: int):
    categorical = STATIC_CATEGORICAL
    numerical = STATIC_NUMERIC + WEATHER_COLUMNS + ["CL"] + HISTORY_COLUMNS

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical,
            ),
            (
                "numerical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                ]),
                numerical,
            ),
        ],
        remainder="drop",
    )

    # Determine the encoded feature count from training data only.
    # SelectKBest is inside the CV pipeline, so selection is re-fitted
    # separately within every training fold.
    k_selected = max(1, int(np.ceil(n_features / 3)))

    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("select", SelectKBest(score_func=mutual_info_regression,
                               k=k_selected)),
        ("scale_X", StandardScaler()),
        ("svr", SVR(kernel="rbf")),
    ])

    return pipeline, k_selected


# ---------------------------------------------------------------------
# 6. Cross-validated SVR training and final held-out test evaluation
# ---------------------------------------------------------------------

def train_and_evaluate(train: pd.DataFrame, test: pd.DataFrame):
    X_train = build_feature_frame(train)
    y_train = train[TARGET].to_numpy(dtype=float)
    groups = train["Pipe"].to_numpy()

    X_test = build_feature_frame(test)
    y_test = test[TARGET].to_numpy(dtype=float)

    # Estimate encoded input count using training data only.
    count_preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                STATIC_CATEGORICAL,
            ),
            (
                "numerical",
                SimpleImputer(strategy="median"),
                STATIC_NUMERIC + WEATHER_COLUMNS + ["CL"] + HISTORY_COLUMNS,
            ),
        ],
        remainder="drop",
    )
    count_preprocessor.fit(X_train)
    encoded_feature_count = len(count_preprocessor.get_feature_names_out())

    pipeline, k_selected = make_model_pipeline(
        encoded_feature_count, len(X_train)
    )

    n_unique_pipes = pd.Series(groups).nunique()
    n_splits = min(N_SPLITS, n_unique_pipes)
    if n_splits < 2:
        raise ValueError("At least two training pipes are required for GroupKFold.")

    cv = GroupKFold(n_splits=n_splits)

    param_grid = {
        "svr__C": [1, 10, 100, 500],
        "svr__epsilon": [0.01, 0.1, 0.5, 1.0],
        "svr__gamma": ["scale", 0.01, 0.1],
    }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=1,
        return_train_score=True,
    )

    # y_train is used in its original L/s scale: no target scaler.
    search.fit(X_train, y_train, groups=groups)

    # Final evaluation: test pipes have not been used for fitting,
    # preprocessing, feature selection, clustering or hyperparameter tuning.
    predictions = search.best_estimator_.predict(X_test)

    metrics = {
        "test_pipe_count": int(test["Pipe"].nunique()),
        "test_observation_count": int(len(test)),
        "MAE_L_per_s": float(mean_absolute_error(y_test, predictions)),
        "RMSE_L_per_s": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2": float(r2_score(y_test, predictions)),
        "encoded_input_feature_count": int(encoded_feature_count),
        "selected_feature_count": int(k_selected),
        "selected_fraction": float(k_selected / encoded_feature_count),
        "cv_best_RMSE_L_per_s": float(-search.best_score_),
        "best_parameters": search.best_params_,
    }

    predictions_frame = test[
        ["Pipe", "PipeCol", "StartIdx", "CL", TARGET]
    ].copy()
    predictions_frame["Y1_predicted"] = predictions
    predictions_frame["residual"] = (
        predictions_frame[TARGET] - predictions_frame["Y1_predicted"]
    )

    # Recover the selected feature names from the refitted best pipeline.
    fitted_preprocessor = search.best_estimator_.named_steps["preprocess"]
    all_names = fitted_preprocessor.get_feature_names_out()
    selector = search.best_estimator_.named_steps["select"]
    selected_names = all_names[selector.get_support()].tolist()

    joblib.dump(search.best_estimator_, OUTPUT_DIR / "final_svr_pipeline.joblib")
    predictions_frame.to_csv(
        OUTPUT_DIR / "test_predictions.csv", index=False
    )
    pd.Series(selected_names, name="selected_feature").to_csv(
        OUTPUT_DIR / "selected_features.csv", index=False
    )
    pd.DataFrame(search.cv_results_).to_csv(
        OUTPUT_DIR / "svr_cross_validation_results.csv", index=False
    )

    with open(OUTPUT_DIR / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    return search, metrics, predictions_frame, selected_names


# ---------------------------------------------------------------------
# 7. Run complete workflow and save split information
# ---------------------------------------------------------------------

def main():
    data, static = read_workbook(INPUT_FILE)

    print("\nIntegrated data shape:", data.shape)
    print("Unique pipes:", data["Pipe"].nunique())
    print("Target:", TARGET, "(L/s; not scaled)")

    train, test, train_pipes, test_pipes = split_by_pipe(data)

    print("\nTRAIN PIPES:", train_pipes)
    print("TEST PIPES:", test_pipes)
    print("Training observations:", len(train))
    print("Testing observations:", len(test))

    # Save split membership so that the experiment is reproducible.
    pd.DataFrame({
        "Pipe": train_pipes,
        "Set": "train",
    }).to_csv(OUTPUT_DIR / "train_pipe_list.csv", index=False)
    pd.DataFrame({
        "Pipe": test_pipes,
        "Set": "test",
    }).to_csv(OUTPUT_DIR / "test_pipe_list.csv", index=False)

    train, test, cluster_summary, best_k, silhouette_scores = (
        cluster_pipes(train, test)
    )

    cluster_summary.to_csv(
        OUTPUT_DIR / "training_pipe_clusters.csv", index=False
    )
    pd.DataFrame({
        "Pipe": sorted(test["Pipe"].unique()),
        "CL": [
            int(test.loc[test["Pipe"] == pipe, "CL"].iloc[0])
            for pipe in sorted(test["Pipe"].unique())
        ],
    }).to_csv(OUTPUT_DIR / "test_pipe_knn_clusters.csv", index=False)

    print("\nSelected number of K-means clusters:", best_k)
    print("Training-only silhouette scores:", silhouette_scores)
    print("\nTraining cluster counts:")
    print(cluster_summary["CL"].value_counts().sort_index())

    # Save the prepared observation-level datasets.
    train.to_csv(OUTPUT_DIR / "prepared_train_data.csv", index=False)
    test.to_csv(OUTPUT_DIR / "prepared_test_data.csv", index=False)

    search, metrics, predictions, selected_features = train_and_evaluate(
        train, test
    )

    print("\nBEST SVR PARAMETERS")
    print(search.best_params_)

    print("\nFINAL HELD-OUT TEST METRICS")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nSELECTED FEATURES")
    for feature in selected_features:
        print(" -", feature)

    print(f"\nAll outputs saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()

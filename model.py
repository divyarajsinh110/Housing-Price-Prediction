"""ML pipeline, evaluation, prediction, and explainability utilities for Housing.csv."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET_COL = "price"
NUMERIC_COLS = ["area", "bedrooms", "bathrooms", "stories", "parking"]
BINARY_COLS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]
CATEGORICAL_COLS = ["furnishingstatus"]
FEATURE_COLS = NUMERIC_COLS + BINARY_COLS + CATEGORICAL_COLS

FURNISHING_OPTIONS = ["furnished", "semi-furnished", "unfurnished"]

FEATURE_LABELS: dict[str, str] = {
    "area": "Lot Area (sq. ft.)",
    "bedrooms": "Bedrooms",
    "bathrooms": "Bathrooms",
    "stories": "Stories",
    "parking": "Parking Spaces",
    "mainroad": "Main Road Access",
    "guestroom": "Guest Room",
    "basement": "Basement",
    "hotwaterheating": "Hot Water Heating",
    "airconditioning": "Air Conditioning",
    "prefarea": "Preferred Area",
    "furnishingstatus": "Furnishing Status",
    "furnishingstatus_semi-furnished": "Semi-Furnished (vs Furnished)",
    "furnishingstatus_unfurnished": "Unfurnished (vs Furnished)",
}

DEFAULT_DATA_PATH = Path(__file__).parent / "Housing.csv"
DEFAULT_BUNDLE_PATH = Path(__file__).parent / "models" / "housing_model_bundle.joblib"


def format_inr(value: float, show_short: bool = False) -> str:
    """Format a numeric price value as INR with optional Lakh/Crore shorthand."""
    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    formatted = f"{sign}₹{abs_val:,.0f}"
    if not show_short:
        return formatted
    if abs_val >= 1e7:
        short = f"{sign}₹{abs_val / 1e7:.2f} Cr"
    elif abs_val >= 1e5:
        short = f"{sign}₹{abs_val / 1e5:.2f} L"
    else:
        short = formatted
    return f"{formatted} ({short})"


def format_inr_short(value: float) -> str:
    """Format a numeric price value compactly in Lakhs or Crores."""
    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    if abs_val >= 1e7:
        return f"{sign}₹{abs_val / 1e7:.2f} Cr"
    if abs_val >= 1e5:
        return f"{sign}₹{abs_val / 1e5:.2f} L"
    return f"{sign}₹{abs_val:,.0f}"


def load_data(source: str | Path | Any = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load and validate the housing dataset."""
    df = pd.read_csv(source)
    df.columns = [c.strip().lower() for c in df.columns]

    missing = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    df = df[ [TARGET_COL] + FEATURE_COLS ].copy()
    for col in NUMERIC_COLS + [TARGET_COL]:
        df[col] = pd.to_numeric(df[col], errors="raise")
    for col in BINARY_COLS + CATEGORICAL_COLS:
        df[col] = df[col].astype(str).str.strip().str.lower()

    df = df.dropna().reset_index(drop=True)
    return df


def validate_inference_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize a feature DataFrame for single or batch inference."""
    out = df.copy()
    out.columns = [c.strip().lower() for c in out.columns]
    missing = [c for c in FEATURE_COLS if c not in out.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {', '.join(missing)}")

    out = out[FEATURE_COLS].copy()
    for col in NUMERIC_COLS:
        out[col] = pd.to_numeric(out[col], errors="raise")
    for col in BINARY_COLS:
        vals = out[col].astype(str).str.strip().str.lower()
        out[col] = vals.map(
            lambda v: "yes" if v in {"yes", "y", "true", "1"} else "no"
        )
    for col in CATEGORICAL_COLS:
        out[col] = out[col].astype(str).str.strip().str.lower()
    return out


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convert binary yes/no columns to 0/1 ints while preserving numeric and categorical columns."""
    out = df[FEATURE_COLS].copy()
    for col in BINARY_COLS:
        out[col] = (out[col].astype(str).str.strip().str.lower() == "yes").astype(int)
    return out


def _build_preprocessor(log_area: bool = False) -> ColumnTransformer:
    if log_area:
        other_nums = [c for c in NUMERIC_COLS if c != "area"]
        return ColumnTransformer(
            transformers=[
                (
                    "area",
                    Pipeline(
                        [
                            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    ["area"],
                ),
                ("num", StandardScaler(), other_nums),
                ("bin", "passthrough", BINARY_COLS),
                (
                    "cat",
                    OneHotEncoder(
                        categories=[FURNISHING_OPTIONS],
                        drop="first",
                        sparse_output=False,
                        handle_unknown="ignore",
                    ),
                    CATEGORICAL_COLS,
                ),
            ]
        )
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("bin", "passthrough", BINARY_COLS),
            (
                "cat",
                OneHotEncoder(
                    categories=[FURNISHING_OPTIONS],
                    drop="first",
                    sparse_output=False,
                    handle_unknown="ignore",
                ),
                CATEGORICAL_COLS,
            ),
        ]
    )


def _get_model_specs() -> dict[str, dict[str, Any]]:
    return {
        "Ridge Regression (Log-Log)": {
            "estimator": TransformedTargetRegressor(
                regressor=Ridge(alpha=1.0),
                func=np.log1p,
                inverse_func=np.expm1,
            ),
            "log_area": True,
            "is_log_target": True,
            "family": "linear",
            "description": "Log-transformed lot area and price with L2 regularization. Best cross-validated accuracy and smooth, non-negative predictions.",
        },
        "Linear Regression": {
            "estimator": LinearRegression(),
            "log_area": False,
            "is_log_target": False,
            "family": "linear",
            "description": "Classic ordinary least squares regression baseline with directly interpretable rupee coefficients.",
        },
        "Ridge Regression (Linear)": {
            "estimator": Ridge(alpha=1.0),
            "log_area": False,
            "is_log_target": False,
            "family": "linear",
            "description": "L2-regularized linear model on raw feature and price scales to reduce coefficient variance.",
        },
        "Gradient Boosting": {
            "estimator": GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=42,
            ),
            "log_area": False,
            "is_log_target": False,
            "family": "tree",
            "description": "Sequential ensemble of shallow decision trees capturing non-linear interactions between area and amenities.",
        },
        "Random Forest": {
            "estimator": RandomForestRegressor(
                n_estimators=250,
                min_samples_leaf=2,
                random_state=42,
            ),
            "log_area": False,
            "is_log_target": False,
            "family": "tree",
            "description": "Bagged ensemble of decision trees providing robust non-linear predictions.",
        },
    }


def _extract_feature_names(pipe: Pipeline, log_area: bool) -> list[str]:
    pre: ColumnTransformer = pipe.named_steps["pre"]
    if log_area:
        raw_names = (
            ["area"]
            + [c for c in NUMERIC_COLS if c != "area"]
            + BINARY_COLS
            + [f"furnishingstatus_{opt}" for opt in FURNISHING_OPTIONS[1:]]
        )
    else:
        raw_names = (
            NUMERIC_COLS
            + BINARY_COLS
            + [f"furnishingstatus_{opt}" for opt in FURNISHING_OPTIONS[1:]]
        )
    # Double-check length matches transformer output
    try:
        transformed_names = pre.get_feature_names_out()
        if len(transformed_names) == len(raw_names):
            return raw_names
        return list(transformed_names)
    except Exception:
        return raw_names


def _compute_baseline_property(df: pd.DataFrame) -> dict[str, Any]:
    """Compute a representative median/mode baseline property from the dataset."""
    baseline: dict[str, Any] = {}
    for col in NUMERIC_COLS:
        baseline[col] = int(round(float(df[col].median())))
    for col in BINARY_COLS + CATEGORICAL_COLS:
        baseline[col] = str(df[col].mode().iloc[0])
    return baseline


def _compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1.0))) * 100.0)


def train_and_evaluate(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_splits: int = 5,
) -> dict[str, Any]:
    """Train all candidate models, evaluate with CV and holdout split, and return a complete bundle."""
    X = encode_features(df)
    y = df[TARGET_COL].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    specs = _get_model_specs()
    models_out: dict[str, dict[str, Any]] = {}
    comparison_rows: list[dict[str, Any]] = []

    for name, spec in specs.items():
        pipe = Pipeline(
            [
                ("pre", _build_preprocessor(log_area=spec["log_area"])),
                ("model", spec["estimator"]),
            ]
        )

        cv_res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "r2": "r2",
                "neg_rmse": "neg_root_mean_squared_error",
                "neg_mae": "neg_mean_absolute_error",
            },
            n_jobs=-1,
        )
        cv_r2_mean = float(np.mean(cv_res["test_r2"]))
        cv_r2_std = float(np.std(cv_res["test_r2"]))
        cv_rmse_mean = float(-np.mean(cv_res["test_neg_rmse"]))
        cv_mae_mean = float(-np.mean(cv_res["test_neg_mae"]))

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_true_arr = y_test.to_numpy()

        test_r2 = float(r2_score(y_true_arr, y_pred))
        test_mae = float(mean_absolute_error(y_true_arr, y_pred))
        test_rmse = float(root_mean_squared_error(y_true_arr, y_pred))
        test_mape = _compute_mape(y_true_arr, y_pred)

        residuals = y_true_arr - y_pred
        if spec["is_log_target"]:
            ratios = y_true_arr / np.maximum(y_pred, 1.0)
            q10, q90 = np.quantile(ratios, [0.10, 0.90])
            interval_info = {"mode": "ratio", "q10": float(q10), "q90": float(q90)}
        else:
            q10, q90 = np.quantile(residuals, [0.10, 0.90])
            interval_info = {"mode": "additive", "q10": float(q10), "q90": float(q90)}

        # Global feature importance (permutation importance on holdout set for fair cross-model comparison)
        perm = permutation_importance(
            pipe,
            X_test,
            y_test,
            n_repeats=15,
            random_state=random_state,
            scoring="r2",
        )
        perm_df = pd.DataFrame(
            {
                "feature": FEATURE_COLS,
                "label": [FEATURE_LABELS[c] for c in FEATURE_COLS],
                "importance": perm.importances_mean,
                "std": perm.importances_std,
            }
        ).sort_values("importance", ascending=False).reset_index(drop=True)

        # Extract native coefficients / importances too
        feat_names = _extract_feature_names(pipe, log_area=spec["log_area"])
        model_step = pipe.named_steps["model"]
        coef_df = None
        if spec["family"] == "linear":
            est = model_step.regressor_ if isinstance(model_step, TransformedTargetRegressor) else model_step
            coefs = est.coef_
            coef_df = pd.DataFrame(
                {
                    "feature": feat_names,
                    "label": [FEATURE_LABELS.get(f, f) for f in feat_names],
                    "coefficient": coefs,
                    "abs_coef": np.abs(coefs),
                }
            ).sort_values("abs_coef", ascending=False).reset_index(drop=True)

        eval_df = df.loc[X_test.index, FEATURE_COLS].copy()
        eval_df["actual"] = y_true_arr
        eval_df["predicted"] = y_pred
        eval_df["residual"] = residuals
        eval_df["abs_error"] = np.abs(residuals)
        eval_df["pct_error"] = (residuals / np.maximum(y_true_arr, 1.0)) * 100.0

        models_out[name] = {
            "pipeline": pipe,
            "is_log_target": spec["is_log_target"],
            "family": spec["family"],
            "description": spec["description"],
            "metrics": {
                "cv_r2": cv_r2_mean,
                "cv_r2_std": cv_r2_std,
                "cv_rmse": cv_rmse_mean,
                "cv_mae": cv_mae_mean,
                "test_r2": test_r2,
                "test_mae": test_mae,
                "test_rmse": test_rmse,
                "test_mape": test_mape,
            },
            "interval_info": interval_info,
            "perm_importance": perm_df,
            "coef_df": coef_df,
            "eval_df": eval_df.reset_index(drop=True),
        }

        comparison_rows.append(
            {
                "Model": name,
                "CV R²": cv_r2_mean,
                "CV R² Std": cv_r2_std,
                "CV RMSE": cv_rmse_mean,
                "Test R²": test_r2,
                "Test MAE": test_mae,
                "Test RMSE": test_rmse,
                "Test MAPE (%)": test_mape,
            }
        )

    comparison_df = (
        pd.DataFrame(comparison_rows)
        .sort_values("CV R²", ascending=False)
        .reset_index(drop=True)
    )
    best_model_name = str(comparison_df.iloc[0]["Model"])

    return {
        "models": models_out,
        "comparison_df": comparison_df,
        "best_model_name": best_model_name,
        "baseline_property": _compute_baseline_property(df),
        "dataset_stats": {
            "n_rows": int(len(df)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "price_min": float(y.min()),
            "price_max": float(y.max()),
            "price_mean": float(y.mean()),
            "price_median": float(y.median()),
            "area_min": float(df["area"].min()),
            "area_max": float(df["area"].max()),
            "area_median": float(df["area"].median()),
        },
        "feature_cols": FEATURE_COLS,
    }


def predict_single(
    model_entry: dict[str, Any],
    input_dict: dict[str, Any],
    min_price_floor: float = 500_000.0,
) -> dict[str, float]:
    """Predict price and an empirical 80% prediction interval for a single property."""
    pipe: Pipeline = model_entry["pipeline"]
    input_df = validate_inference_df(pd.DataFrame([input_dict]))
    enc_df = encode_features(input_df)
    pred = float(pipe.predict(enc_df)[0])
    pred = max(pred, min_price_floor)

    interval = model_entry["interval_info"]
    if interval["mode"] == "ratio":
        low = pred * interval["q10"]
        high = pred * interval["q90"]
    else:
        low = pred + interval["q10"]
        high = pred + interval["q90"]

    low = max(low, min_price_floor)
    high = max(high, pred)
    return {"prediction": pred, "low": low, "high": high}


def predict_batch(
    model_entry: dict[str, Any],
    raw_df: pd.DataFrame,
    min_price_floor: float = 500_000.0,
) -> pd.DataFrame:
    """Run batch predictions and attach predicted price, interval, and price/sq.ft."""
    pipe: Pipeline = model_entry["pipeline"]
    validated = validate_inference_df(raw_df)
    enc_df = encode_features(validated)
    preds = np.maximum(pipe.predict(enc_df), min_price_floor)

    interval = model_entry["interval_info"]
    if interval["mode"] == "ratio":
        lows = np.maximum(preds * interval["q10"], min_price_floor)
        highs = np.maximum(preds * interval["q90"], preds)
    else:
        lows = np.maximum(preds + interval["q10"], min_price_floor)
        highs = np.maximum(preds + interval["q90"], preds)

    out = raw_df.copy()
    out["predicted_price"] = np.round(preds, 0)
    out["range_low_80"] = np.round(lows, 0)
    out["range_high_80"] = np.round(highs, 0)
    out["price_per_sqft"] = np.round(preds / np.maximum(validated["area"].to_numpy(), 1.0), 0)
    return out


def compute_local_drivers(
    model_entry: dict[str, Any],
    input_dict: dict[str, Any],
    baseline_dict: dict[str, Any],
) -> tuple[float, float, pd.DataFrame]:
    """Estimate how each feature shifts the prediction relative to a typical baseline home.

    Returns (baseline_prediction, actual_prediction, drivers_df).
    """
    pipe: Pipeline = model_entry["pipeline"]
    base_enc = encode_features(validate_inference_df(pd.DataFrame([baseline_dict])))
    actual_enc = encode_features(validate_inference_df(pd.DataFrame([input_dict])))

    base_pred = float(pipe.predict(base_enc)[0])
    actual_pred = float(pipe.predict(actual_enc)[0])

    rows: list[dict[str, Any]] = []
    for col in FEATURE_COLS:
        if str(input_dict[col]).lower() == str(baseline_dict[col]).lower():
            continue
        perturbed = dict(input_dict)
        perturbed[col] = baseline_dict[col]
        p_enc = encode_features(validate_inference_df(pd.DataFrame([perturbed])))
        p_pred = float(pipe.predict(p_enc)[0])
        delta = actual_pred - p_pred
        rows.append(
            {
                "feature": col,
                "label": FEATURE_LABELS[col],
                "input_value": str(input_dict[col]),
                "baseline_value": str(baseline_dict[col]),
                "impact": delta,
                "impact_pct": (delta / max(p_pred, 1.0)) * 100.0,
            }
        )

    drivers_df = pd.DataFrame(rows)
    if not drivers_df.empty:
        drivers_df = (
            drivers_df.assign(abs_impact=lambda d: d["impact"].abs())
            .sort_values("abs_impact", ascending=False)
            .drop(columns=["abs_impact"])
            .reset_index(drop=True)
        )
    return base_pred, actual_pred, drivers_df


def compute_area_sensitivity(
    model_entry: dict[str, Any],
    input_dict: dict[str, Any],
    area_min: float,
    area_max: float,
    n_points: int = 40,
) -> pd.DataFrame:
    """Compute predicted price curve as lot area varies while holding other attributes fixed."""
    grid = np.linspace(area_min, area_max, n_points)
    rows = []
    for a in grid:
        row = dict(input_dict)
        row["area"] = float(a)
        rows.append(row)
    grid_df = pd.DataFrame(rows)
    enc = encode_features(validate_inference_df(grid_df))
    preds = model_entry["pipeline"].predict(enc)
    interval = model_entry["interval_info"]
    if interval["mode"] == "ratio":
        low = preds * interval["q10"]
        high = preds * interval["q90"]
    else:
        low = preds + interval["q10"]
        high = preds + interval["q90"]
    return pd.DataFrame(
        {
            "area": grid,
            "predicted": preds,
            "low": np.maximum(low, 0.0),
            "high": np.maximum(high, preds),
        }
    )


def find_comparable_homes(
    df: pd.DataFrame,
    input_dict: dict[str, Any],
    k: int = 5,
) -> pd.DataFrame:
    """Find the k most similar listings from the dataset using standardized feature distance."""
    enc_all = encode_features(df).copy()
    enc_in = encode_features(validate_inference_df(pd.DataFrame([input_dict]))).copy()

    # Ordinal encode furnishingstatus for distance matching
    furn_map = {"unfurnished": 0, "semi-furnished": 1, "furnished": 2}
    enc_all["furnishingstatus"] = enc_all["furnishingstatus"].map(furn_map).fillna(1)
    enc_in["furnishingstatus"] = enc_in["furnishingstatus"].map(furn_map).fillna(1)

    # Weight area and key structural features slightly higher
    weights = np.array(
        [
            2.2,  # area
            1.4,  # bedrooms
            1.4,  # bathrooms
            1.1,  # stories
            0.9,  # parking
            0.6,  # mainroad
            0.6,  # guestroom
            0.6,  # basement
            0.4,  # hotwaterheating
            1.0,  # airconditioning
            1.0,  # prefarea
            0.9,  # furnishingstatus
        ]
    )

    mat = enc_all.astype(float).to_numpy()
    vec = enc_in.astype(float).to_numpy()[0]
    means = mat.mean(axis=0)
    stds = np.where(mat.std(axis=0) == 0, 1.0, mat.std(axis=0))

    diff = ((mat - means) / stds) - ((vec - means) / stds)
    dists = np.sqrt(np.sum((diff * weights) ** 2, axis=1))
    top_idx = np.argsort(dists)[:k]

    comps = df.iloc[top_idx].copy()
    comps["similarity"] = np.clip(100.0 * np.exp(-dists[top_idx] / 4.0), 0.0, 99.9)
    comps["price_per_sqft"] = comps["price"] / comps["area"]
    return comps.reset_index(drop=True)


def save_bundle(bundle: dict[str, Any], path: str | Path = DEFAULT_BUNDLE_PATH) -> Path:
    """Persist trained model bundle to disk with joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    return out_path


def load_bundle(path: str | Path = DEFAULT_BUNDLE_PATH) -> dict[str, Any]:
    """Load a persisted model bundle from disk."""
    return joblib.load(path)

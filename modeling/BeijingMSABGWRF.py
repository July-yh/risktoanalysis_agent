from __future__ import annotations

import gc
import math
import os
import re
import warnings
import zlib
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib import font_manager
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import BallTree
from sklearn.tree import DecisionTreeRegressor


def configure_chinese_font():
    windows_font_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    font_files = ["msyh.ttc", "simhei.ttf", "simsun.ttc", "msyhbd.ttc"]
    font_names = ["Microsoft YaHei", "SimHei", "SimSun", "Arial Unicode MS", "DejaVu Sans"]

    for font_file in font_files:
        font_path = windows_font_dir / font_file
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
            font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
            font_names.insert(0, font_name)
            break

    plt.rcParams["font.sans-serif"] = font_names
    plt.rcParams["axes.unicode_minus"] = False
    warnings.filterwarnings("ignore", message=r"Glyph .* missing from font")


configure_chinese_font()


# =============================================================================
# 路径与运行参数
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Beijing.xlsx"
RESULTS_DIR = BASE_DIR / "patent_msab_local_rf"
SHAP_PLOT_DIR = RESULTS_DIR / "shap_plots"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SHAP_PLOT_DIR.mkdir(parents=True, exist_ok=True)

STREET_RESULTS_XLSX = RESULTS_DIR / "street_results.xlsx"
ROLLING_PREDICTIONS_XLSX = RESULTS_DIR / "rolling_holdout_predictions.xlsx"
NEXT_PERIOD_FORECASTS_XLSX = RESULTS_DIR / "next_period_forecasts.xlsx"
OVERALL_METRICS_XLSX = RESULTS_DIR / "overall_metrics.xlsx"
BANDWIDTH_SWEEP_XLSX = RESULTS_DIR / "bandwidth_sweep.xlsx"
SPATIAL_SHAP_XLSX = RESULTS_DIR / "spatial_weighted_shap.xlsx"
SHAP_SAMPLE_VALUES_XLSX = RESULTS_DIR / "shap_sample_values.xlsx"
GLOBAL_SHAP_XLSX = RESULTS_DIR / "global_shap_importance.xlsx"
DATA_AUDIT_XLSX = RESULTS_DIR / "data_quality_audit.xlsx"
STREET_MODELS_FILE = RESULTS_DIR / "street_models.joblib"

RANDOM_STATE = 42
EARTH_RADIUS_KM = 6371.0088
EPS = 1e-12

# k 表示包含目标街道自身在内的自适应近邻数量。
K_LIST = [5, 8, 12, 16, 24, 32, 48, 64]
SIGMA_LIST = [0.25, 0.50, 0.75, 1.00, 1.25]

# 带宽搜索使用较小森林；选定带宽后再用较大森林评估与训练。
SEARCH_N_ESTIMATORS = 12
EVALUATION_N_ESTIMATORS = 60
FINAL_N_ESTIMATORS = 160
MAX_VALIDATION_FOLDS = 6
HOLDOUT_PERIODS = 8
MIN_TRAIN_TARGET_PERIODS = 20

TREE_PARAMS = {
    "criterion": "poisson",
    "max_depth": None,
    "max_features": "sqrt",
    "min_samples_leaf": 2,
    "min_samples_split": 4,
}

SHAP_SAMPLE_SIZE = 120
SHAP_MAX_TREES = 60
SAVE_STREET_SHAP_PLOTS = True
EXPORT_SHAP_SAMPLE_DETAILS = True

ID_COL = "Name"
DISTRICT_COL = "Name_1"
PERIOD_COL = "日期区间"
TARGET_COL = "Area_risk"
COUNT_COL = "accident_count"
AREA_COL = "Area(Square Km)"
COORD_COLS = ["latitude", "longitude"]

# 明确排除 Area_risk、accident_count、面积和经纬度。经纬度只用于空间距离。
RAW_FEATURES = [
    "人口密度（万人/平方千米）",
    "均衡度",
    "休闲娱乐密度",
    "汽车服务密度",
    "医疗设施密度",
    "居民区密度",
    "充电站密度",
    "拥堵指数",
    "平均气温",
    "高峰小时事故率",
    "非机动车事故率",
    "恶劣天气",
]


@dataclass(frozen=True)
class Neighborhood:
    weights: dict[str, float]
    distances_km: dict[str, float]
    bandwidth_km: float


class SpatialWeightedForestRegressor:
    """空间加权抽样、加权节点拟合及袋外误差加权聚合的回归森林。"""

    def __init__(
        self,
        n_estimators: int,
        random_state: int = RANDOM_STATE,
        tree_params: dict | None = None,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.random_state = int(random_state)
        self.tree_params = dict(tree_params or TREE_PARAMS)
        self.estimators_: list[DecisionTreeRegressor] = []
        self.tree_oob_errors_: np.ndarray | None = None
        self.tree_weights_: np.ndarray | None = None
        self.feature_importances_: np.ndarray | None = None
        self.n_features_in_: int | None = None

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X 和 y 的形状不匹配。")
        if len(y) < 2:
            raise ValueError("训练样本不足。")

        if sample_weight is None:
            spatial_w = np.ones(len(y), dtype=np.float64)
        else:
            spatial_w = np.asarray(sample_weight, dtype=np.float64)
        spatial_w = np.clip(spatial_w, 0.0, None)
        if not np.isfinite(spatial_w).all() or spatial_w.sum() <= EPS:
            raise ValueError("sample_weight 必须为有限的非负值，且权重和大于0。")

        # 抽样概率与节点分裂权重均由空间权重控制。
        sampling_p = spatial_w / spatial_w.sum()
        fitting_w = spatial_w / max(spatial_w.mean(), EPS)
        rng = np.random.default_rng(self.random_state)
        self.estimators_ = []
        oob_errors = []

        for tree_idx in range(self.n_estimators):
            sample_idx = rng.choice(len(y), size=len(y), replace=True, p=sampling_p)
            selected = np.bincount(sample_idx, minlength=len(y))
            oob_mask = selected == 0

            tree_params = dict(self.tree_params)
            y_sample = y[sample_idx]
            if tree_params.get("criterion") == "poisson" and (
                y_sample.sum() <= EPS or np.any(y_sample < 0)
            ):
                tree_params["criterion"] = "squared_error"

            tree = DecisionTreeRegressor(
                random_state=self.random_state + tree_idx + 1,
                **tree_params,
            )
            tree.fit(
                X[sample_idx],
                y_sample,
                sample_weight=fitting_w[sample_idx],
            )
            self.estimators_.append(tree)

            if oob_mask.sum() >= 3 and spatial_w[oob_mask].sum() > EPS:
                oob_pred = tree.predict(X[oob_mask])
                error = np.average(
                    (y[oob_mask] - oob_pred) ** 2,
                    weights=spatial_w[oob_mask],
                )
            else:
                inbag_pred = tree.predict(X)
                error = np.average((y - inbag_pred) ** 2, weights=spatial_w)
            oob_errors.append(float(error))

        self.tree_oob_errors_ = np.asarray(oob_errors, dtype=np.float64)
        finite_errors = self.tree_oob_errors_[np.isfinite(self.tree_oob_errors_)]
        fallback = float(np.median(finite_errors)) if len(finite_errors) else 1.0
        errors = np.where(np.isfinite(self.tree_oob_errors_), self.tree_oob_errors_, fallback)

        # 逆袋外误差形成树可靠性权重，并进行上限截断，避免单棵树支配森林。
        stabilizer = max(float(np.median(errors)) * 1e-3, EPS)
        reliability = 1.0 / (errors + stabilizer)
        if len(reliability) >= 4:
            reliability = np.minimum(reliability, np.quantile(reliability, 0.95))
        self.tree_weights_ = reliability / reliability.sum()

        importances = np.vstack([tree.feature_importances_ for tree in self.estimators_])
        self.feature_importances_ = np.average(
            importances,
            axis=0,
            weights=self.tree_weights_,
        )
        self.n_features_in_ = X.shape[1]
        return self

    def predict_trees(self, X) -> np.ndarray:
        self._check_is_fitted()
        X = np.asarray(X, dtype=np.float64)
        return np.column_stack([tree.predict(X) for tree in self.estimators_])

    def predict(self, X) -> np.ndarray:
        tree_predictions = self.predict_trees(X)
        return np.maximum(tree_predictions @ self.tree_weights_, 0.0)

    def predict_interval(self, X, lower=0.05, upper=0.95) -> tuple[np.ndarray, np.ndarray]:
        tree_predictions = self.predict_trees(X)
        low = np.array(
            [_weighted_quantile(row, self.tree_weights_, lower) for row in tree_predictions]
        )
        high = np.array(
            [_weighted_quantile(row, self.tree_weights_, upper) for row in tree_predictions]
        )
        return np.maximum(low, 0.0), np.maximum(high, 0.0)

    @property
    def effective_tree_count_(self) -> float:
        self._check_is_fitted()
        return float(1.0 / np.sum(self.tree_weights_**2))

    def _check_is_fitted(self) -> None:
        if not self.estimators_ or self.tree_weights_ is None:
            raise RuntimeError("模型尚未拟合。")


def _weighted_quantile(values, weights, quantile: float) -> float:
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights)
    cutoff = float(quantile) * cumulative[-1]
    return float(values[min(np.searchsorted(cumulative, cutoff), len(values) - 1)])


def _stable_seed(text: str, offset: int = 0) -> int:
    return int((RANDOM_STATE + zlib.crc32(text.encode("utf-8")) + offset) % (2**31 - 1))


def _safe_filename(text: str) -> str:
    return re.sub(r'[<>:"/\\|?*]+', "_", str(text))


def mean_absolute_percentage_error(y_true, y_pred, eps=1e-9) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    valid = np.abs(y_true) > eps
    if not valid.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[valid] - y_pred[valid]) / y_true[valid])) * 100)


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if len(y_true) == 0:
        return {m: np.nan for m in ["MAE", "MSE", "RMSE", "MAPE", "R2"]}

    mse = float(mean_squared_error(y_true, y_pred))
    if len(y_true) < 2 or np.var(y_true) <= EPS:
        r2 = np.nan
    else:
        r2 = float(r2_score(y_true, y_pred))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": mse,
        "RMSE": float(math.sqrt(mse)),
        "MAPE": mean_absolute_percentage_error(y_true, y_pred),
        "R2": r2,
    }


def load_and_preprocess():
    df = pd.read_excel(DATA_PATH, engine="openpyxl")
    df.columns = df.columns.astype(str).str.strip()

    required = {
        ID_COL,
        DISTRICT_COL,
        PERIOD_COL,
        COUNT_COL,
        AREA_COL,
        TARGET_COL,
        *COORD_COLS,
        *RAW_FEATURES,
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"输入数据缺少必要字段: {missing}")

    df["original_Name"] = df[ID_COL].astype(str).str.strip()
    df[ID_COL] = df["original_Name"]
    district = df[DISTRICT_COL].astype(str).str.strip()
    df.loc[(df[ID_COL] == "八里庄街道") & (district == "朝阳区"), ID_COL] = "八里庄街道1"
    df.loc[(df[ID_COL] == "八里庄街道") & (district == "海淀区"), ID_COL] = "八里庄街道2"

    numeric_cols = [COUNT_COL, AREA_COL, TARGET_COL, *COORD_COLS, *RAW_FEATURES]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if (df[AREA_COL] <= 0).any():
        bad = df.loc[df[AREA_COL] <= 0, [ID_COL, DISTRICT_COL, AREA_COL]]
        raise ValueError(f"存在非正面积，无法计算面积风险:\n{bad.head()}")

    df["original_Area_risk"] = df[TARGET_COL]
    df[TARGET_COL] = df[COUNT_COL] / df[AREA_COL]
    df["risk_abs_difference"] = (df["original_Area_risk"] - df[TARGET_COL]).abs()

    period_parts = df[PERIOD_COL].astype(str).str.split("~", n=1, expand=True)
    if period_parts.shape[1] != 2:
        raise ValueError("日期区间必须采用 YYYY-MM-DD~YYYY-MM-DD 格式。")
    df["period_start"] = pd.to_datetime(period_parts[0], errors="coerce")
    df["period_end"] = pd.to_datetime(period_parts[1], errors="coerce")
    if df[["period_start", "period_end"]].isna().any().any():
        raise ValueError("部分日期区间无法解析。")

    period_order = {
        date: idx for idx, date in enumerate(sorted(df["period_start"].drop_duplicates()))
    }
    df["period_idx"] = df["period_start"].map(period_order).astype(int)

    duplicate_mask = df.duplicated([ID_COL, "period_idx"], keep=False)
    if duplicate_mask.any():
        duplicates = df.loc[
            duplicate_mask,
            [ID_COL, DISTRICT_COL, PERIOD_COL, "longitude", "latitude"],
        ]
        raise ValueError(f"街道重命名后仍存在重复的街道-周期记录:\n{duplicates.head(10)}")

    required_non_null = [ID_COL, DISTRICT_COL, TARGET_COL, *COORD_COLS, *RAW_FEATURES]
    missing_summary = df[required_non_null].isna().sum()
    if missing_summary.sum() > 0:
        missing_summary = missing_summary[missing_summary > 0]
        raise ValueError(f"必要变量存在缺失值:\n{missing_summary}")

    df = df.sort_values([ID_COL, "period_idx"]).reset_index(drop=True)
    df["y_next"] = df.groupby(ID_COL, sort=False)[TARGET_COL].shift(-1)
    df["target_period_idx"] = df["period_idx"] + 1
    df["target_period_label"] = df.groupby(ID_COL, sort=False)[PERIOD_COL].shift(-1)

    latest_mask = df.groupby(ID_COL)["period_idx"].transform("max").eq(df["period_idx"])
    forecast_df = df.loc[latest_mask].copy()
    forecast_start = forecast_df["period_end"] + pd.Timedelta(days=1)
    forecast_end = forecast_start + pd.Timedelta(days=6)
    forecast_df["target_period_label"] = (
        forecast_start.dt.strftime("%Y-%m-%d")
        + "~"
        + forecast_end.dt.strftime("%Y-%m-%d")
    )

    model_df = df.dropna(subset=["y_next"]).copy()
    audit_summary = pd.DataFrame(
        [
            {"item": "input_rows", "value": len(df)},
            {"item": "street_units_after_rename", "value": df[ID_COL].nunique()},
            {"item": "periods", "value": df["period_idx"].nunique()},
            {
                "item": "risk_formula_mismatch_rows_tolerance_1e-4",
                "value": int((df["risk_abs_difference"] > 1e-4).sum()),
            },
            {
                "item": "max_risk_abs_difference",
                "value": float(df["risk_abs_difference"].max()),
            },
            {"item": "model_features", "value": len(RAW_FEATURES)},
        ]
    )
    mismatch_df = df.loc[
        df["risk_abs_difference"] > 1e-4,
        [
            ID_COL,
            DISTRICT_COL,
            PERIOD_COL,
            COUNT_COL,
            AREA_COL,
            "original_Area_risk",
            TARGET_COL,
            "risk_abs_difference",
        ],
    ].copy()
    return model_df, forecast_df, audit_summary, mismatch_df


def calculate_spatial_neighborhoods(coords_df, k=10, sigma=0.8):
    coords = coords_df[[ID_COL, "latitude", "longitude"]].drop_duplicates(ID_COL).copy()
    coords = coords.sort_values(ID_COL).reset_index(drop=True)
    names = coords[ID_COL].astype(str).tolist()
    coords_array = coords[["latitude", "longitude"]].to_numpy(dtype=np.float64)
    k_eff = max(2, min(int(k), len(names)))

    tree = BallTree(np.deg2rad(coords_array), metric="haversine")
    dists, idxs = tree.query(np.deg2rad(coords_array), k=k_eff)
    dists = dists * EARTH_RADIUS_KM

    neighborhoods = {}
    for row_idx, street in enumerate(names):
        local_dists = dists[row_idx]
        bandwidth = max(float(local_dists[-1]), EPS)
        normalized = local_dists / bandwidth
        weights = np.exp(-(normalized**2) / (2.0 * float(sigma) ** 2))
        weights = weights / weights.sum()
        neighbor_names = [names[j] for j in idxs[row_idx]]
        neighborhoods[street] = Neighborhood(
            weights=dict(zip(neighbor_names, weights.astype(float))),
            distances_km=dict(zip(neighbor_names, local_dists.astype(float))),
            bandwidth_km=bandwidth,
        )
    return neighborhoods


def build_neighborhood_cache(coords_df):
    cache = {}
    for k in K_LIST:
        for sigma in SIGMA_LIST:
            cache[(k, sigma)] = calculate_spatial_neighborhoods(coords_df, k, sigma)
    return cache


def _prepare_train_test(train_df, test_df):
    medians = train_df[RAW_FEATURES].median()
    X_train = train_df[RAW_FEATURES].fillna(medians).to_numpy(dtype=np.float64)
    X_test = test_df[RAW_FEATURES].fillna(medians).to_numpy(dtype=np.float64)
    y_train = train_df["y_next"].to_numpy(dtype=np.float64)
    weights = train_df["sample_weight"].to_numpy(dtype=np.float64)
    return X_train, y_train, weights, X_test


def _validation_periods(model_df):
    periods = np.array(sorted(model_df["target_period_idx"].unique()), dtype=int)
    max_target = int(periods.max())
    validation_end = max_target - HOLDOUT_PERIODS
    eligible = periods[
        (periods >= MIN_TRAIN_TARGET_PERIODS) & (periods <= validation_end)
    ]
    if len(eligible) <= MAX_VALIDATION_FOLDS:
        return eligible.tolist()
    selected = np.linspace(0, len(eligible) - 1, MAX_VALIDATION_FOLDS).round().astype(int)
    return eligible[np.unique(selected)].tolist()


def _holdout_periods(model_df):
    periods = sorted(model_df["target_period_idx"].unique())
    return periods[-min(HOLDOUT_PERIODS, len(periods)) :]


def evaluate_expanding_window(
    street,
    model_df,
    neighborhood,
    target_periods,
    n_estimators,
    seed_offset=0,
):
    neighbors = list(neighborhood.weights)
    local = model_df[model_df[ID_COL].isin(neighbors)].copy()
    local["sample_weight"] = local[ID_COL].map(neighborhood.weights).astype(float)
    records = []

    for fold_idx, target_idx in enumerate(target_periods):
        train_df = local[local["target_period_idx"] < target_idx].copy()
        test_df = local[
            (local["target_period_idx"] == target_idx) & (local[ID_COL] == street)
        ].copy()
        if len(train_df) < max(30, len(RAW_FEATURES) + 5) or len(test_df) != 1:
            continue

        X_train, y_train, weights, X_test = _prepare_train_test(train_df, test_df)
        model = SpatialWeightedForestRegressor(
            n_estimators=n_estimators,
            random_state=_stable_seed(street, seed_offset + fold_idx * 1009),
        )
        model.fit(X_train, y_train, sample_weight=weights)
        pred = float(model.predict(X_test)[0])
        low, high = model.predict_interval(X_test)

        target_history = model_df[
            (model_df[ID_COL] == street)
            & (model_df["target_period_idx"] < target_idx)
        ]["y_next"]
        baseline = float(target_history.mean()) if len(target_history) else float(y_train.mean())
        row = test_df.iloc[0]
        records.append(
            {
                ID_COL: street,
                DISTRICT_COL: row[DISTRICT_COL],
                "feature_period": row[PERIOD_COL],
                "target_period": row["target_period_label"],
                "target_period_idx": int(target_idx),
                "true": float(row["y_next"]),
                "pred": pred,
                "pred_lower_05": float(low[0]),
                "pred_upper_95": float(high[0]),
                "historical_mean_baseline": baseline,
                "training_rows": len(train_df),
            }
        )
    return records


def summarize_records(records):
    if not records:
        empty = compute_metrics([], [])
        return {**empty, "Baseline_RMSE": np.nan, "Skill_vs_Baseline": np.nan}
    frame = pd.DataFrame(records)
    metrics = compute_metrics(frame["true"], frame["pred"])
    baseline_rmse = math.sqrt(
        mean_squared_error(frame["true"], frame["historical_mean_baseline"])
    )
    metrics["Baseline_RMSE"] = float(baseline_rmse)
    metrics["Skill_vs_Baseline"] = (
        float(1.0 - metrics["RMSE"] / baseline_rmse)
        if baseline_rmse > EPS
        else np.nan
    )
    return metrics


def select_bandwidth_for_street(street, model_df, neighborhood_cache):
    periods = _validation_periods(model_df)
    sweep_rows = []
    best = None

    for k in K_LIST:
        for sigma in SIGMA_LIST:
            neighborhood = neighborhood_cache[(k, sigma)][street]
            records = evaluate_expanding_window(
                street,
                model_df,
                neighborhood,
                periods,
                SEARCH_N_ESTIMATORS,
                seed_offset=k * 10000 + int(sigma * 1000),
            )
            metrics = summarize_records(records)
            row = {
                ID_COL: street,
                "k": k,
                "sigma": sigma,
                "bandwidth_km": neighborhood.bandwidth_km,
                "validation_folds": len(records),
                **{f"Validation_{key}": value for key, value in metrics.items()},
            }
            sweep_rows.append(row)
            if not records or not np.isfinite(metrics["RMSE"]):
                continue
            key = (metrics["RMSE"], metrics["MAE"], k, sigma)
            if best is None or key < best["selection_key"]:
                best = {
                    "selection_key": key,
                    "k": k,
                    "sigma": sigma,
                    "neighborhood": neighborhood,
                    "validation_metrics": metrics,
                }

    if best is None:
        raise RuntimeError(f"{street} 未找到可用的带宽参数。")
    return best, sweep_rows


def fit_final_local_model(street, model_df, neighborhood, n_estimators):
    neighbors = list(neighborhood.weights)
    train_df = model_df[model_df[ID_COL].isin(neighbors)].copy()
    train_df["sample_weight"] = train_df[ID_COL].map(neighborhood.weights).astype(float)
    medians = train_df[RAW_FEATURES].median()
    X_train = train_df[RAW_FEATURES].fillna(medians).to_numpy(dtype=np.float64)
    model = SpatialWeightedForestRegressor(
        n_estimators=n_estimators,
        random_state=_stable_seed(street, 700000),
    )
    model.fit(
        X_train,
        train_df["y_next"].to_numpy(dtype=np.float64),
        sample_weight=train_df["sample_weight"].to_numpy(dtype=np.float64),
    )
    return model, train_df, medians


def compute_weighted_tree_shap(model, X):
    X = np.asarray(X, dtype=np.float64)
    order = np.argsort(model.tree_weights_)[::-1]
    selected = order[: min(SHAP_MAX_TREES, len(order))]
    selected_weights = model.tree_weights_[selected]
    coverage = float(selected_weights.sum())
    selected_weights = selected_weights / selected_weights.sum()

    shap_total = np.zeros((len(X), X.shape[1]), dtype=np.float64)
    expected_value = 0.0
    for tree_idx, tree_weight in zip(selected, selected_weights):
        explainer = shap.TreeExplainer(model.estimators_[int(tree_idx)])
        values = np.asarray(explainer.shap_values(X), dtype=np.float64)
        shap_total += float(tree_weight) * values
        expected_value += float(tree_weight) * float(np.asarray(explainer.expected_value).reshape(-1)[0])
    return shap_total, expected_value, coverage


def perform_spatial_weighted_shap(model, train_df, medians, street):
    rng = np.random.default_rng(_stable_seed(street, 900000))
    sample_n = min(SHAP_SAMPLE_SIZE, len(train_df))
    sample_idx = rng.choice(len(train_df), size=sample_n, replace=False)
    sample = train_df.iloc[sample_idx].copy()
    X_sample = sample[RAW_FEATURES].fillna(medians).to_numpy(dtype=np.float64)
    spatial_weights = sample["sample_weight"].to_numpy(dtype=np.float64)
    spatial_weights = spatial_weights / spatial_weights.sum()

    shap_values, expected_value, coverage = compute_weighted_tree_shap(model, X_sample)
    signed_mean = np.average(shap_values, axis=0, weights=spatial_weights)
    absolute_mean = np.average(np.abs(shap_values), axis=0, weights=spatial_weights)
    ranks = pd.Series(absolute_mean, index=RAW_FEATURES).rank(
        method="min", ascending=False
    )

    rows = []
    for feature_idx, feature in enumerate(RAW_FEATURES):
        signed = float(signed_mean[feature_idx])
        rows.append(
            {
                ID_COL: street,
                "feature": feature,
                "spatial_weighted_signed_shap": signed,
                "spatial_weighted_abs_shap": float(absolute_mean[feature_idx]),
                "direction": "提高风险" if signed > 0 else ("降低风险" if signed < 0 else "中性"),
                "local_rank": int(ranks[feature]),
                "expected_value": expected_value,
                "shap_tree_weight_coverage": coverage,
                "shap_samples": sample_n,
            }
        )

    sample_rows = []
    if EXPORT_SHAP_SAMPLE_DETAILS:
        for row_idx, (_, sample_row) in enumerate(sample.iterrows()):
            detail = {
                "target_Name": street,
                "sample_Name": sample_row[ID_COL],
                "feature_period": sample_row[PERIOD_COL],
                "target_period": sample_row["target_period_label"],
                "normalized_spatial_weight": float(spatial_weights[row_idx]),
                "expected_value": float(expected_value),
                "shap_tree_weight_coverage": float(coverage),
            }
            if DISTRICT_COL in sample.columns:
                detail["sample_district"] = sample_row[DISTRICT_COL]
            for feature_idx, feature in enumerate(RAW_FEATURES):
                detail[f"value__{feature}"] = float(X_sample[row_idx, feature_idx])
                detail[f"shap__{feature}"] = float(shap_values[row_idx, feature_idx])
            sample_rows.append(detail)

    if SAVE_STREET_SHAP_PLOTS:
        plot_df = pd.DataFrame(rows).nsmallest(15, "local_rank").sort_values(
            "spatial_weighted_signed_shap"
        )
        colors = np.where(
            plot_df["spatial_weighted_signed_shap"] >= 0, "#C73E1D", "#2E75B6"
        )
        plt.figure(figsize=(10, 7))
        plt.barh(
            plot_df["feature"],
            plot_df["spatial_weighted_signed_shap"],
            color=colors,
        )
        plt.axvline(0, color="black", linewidth=0.8)
        plt.xlabel("空间加权平均SHAP值（Area_risk）")
        plt.title(f"{street}关键致险因素及方向")
        plt.tight_layout()
        plt.savefig(
            SHAP_PLOT_DIR / f"spatial_shap_{_safe_filename(street)}.png",
            dpi=220,
        )
        plt.close()

    gc.collect()
    return rows, sample_rows


def train_validate_per_street(model_df, forecast_df):
    coords = (
        model_df.groupby(ID_COL, as_index=False)[["latitude", "longitude"]]
        .last()
        .sort_values(ID_COL)
    )
    neighborhood_cache = build_neighborhood_cache(coords)

    street_rows = []
    prediction_rows = []
    forecast_rows = []
    sweep_rows = []
    shap_rows = []
    shap_sample_rows = []
    models = {}

    for street in sorted(model_df[ID_COL].unique()):
        print(f"\n=== 处理目标街道: {street} ===")
        best, street_sweep = select_bandwidth_for_street(
            street, model_df, neighborhood_cache
        )
        sweep_rows.extend(street_sweep)

        holdout_records = evaluate_expanding_window(
            street,
            model_df,
            best["neighborhood"],
            _holdout_periods(model_df),
            EVALUATION_N_ESTIMATORS,
            seed_offset=500000,
        )
        prediction_rows.extend(holdout_records)
        holdout_metrics = summarize_records(holdout_records)

        final_model, train_df, medians = fit_final_local_model(
            street,
            model_df,
            best["neighborhood"],
            FINAL_N_ESTIMATORS,
        )
        local_shap_rows, local_shap_sample_rows = perform_spatial_weighted_shap(
            final_model, train_df, medians, street
        )
        shap_rows.extend(local_shap_rows)
        shap_sample_rows.extend(local_shap_sample_rows)
        top_features = (
            pd.DataFrame(local_shap_rows)
            .sort_values("local_rank")
            .head(5)["feature"]
            .tolist()
        )

        future = forecast_df[forecast_df[ID_COL] == street].copy()
        X_future = future[RAW_FEATURES].fillna(medians).to_numpy(dtype=np.float64)
        next_pred = float(final_model.predict(X_future)[0])
        next_low, next_high = final_model.predict_interval(X_future)
        future_row = future.iloc[0]
        forecast_rows.append(
            {
                ID_COL: street,
                DISTRICT_COL: future_row[DISTRICT_COL],
                "feature_period": future_row[PERIOD_COL],
                "forecast_period": future_row["target_period_label"],
                "predicted_Area_risk": next_pred,
                "prediction_lower_05": float(next_low[0]),
                "prediction_upper_95": float(next_high[0]),
                "best_k": best["k"],
                "best_sigma": best["sigma"],
                "bandwidth_km": best["neighborhood"].bandwidth_km,
                "top_risk_factors": "、".join(top_features),
            }
        )

        street_rows.append(
            {
                ID_COL: street,
                DISTRICT_COL: future_row[DISTRICT_COL],
                "best_k": best["k"],
                "best_sigma": best["sigma"],
                "bandwidth_km": best["neighborhood"].bandwidth_km,
                "Validation_RMSE": best["validation_metrics"]["RMSE"],
                "Validation_MAE": best["validation_metrics"]["MAE"],
                "Validation_R2": best["validation_metrics"]["R2"],
                "Holdout_RMSE": holdout_metrics["RMSE"],
                "Holdout_MAE": holdout_metrics["MAE"],
                "Holdout_R2": holdout_metrics["R2"],
                "Holdout_Baseline_RMSE": holdout_metrics["Baseline_RMSE"],
                "Holdout_Skill_vs_Baseline": holdout_metrics["Skill_vs_Baseline"],
                "mean_tree_oob_mse": float(np.mean(final_model.tree_oob_errors_)),
                "effective_tree_count": final_model.effective_tree_count_,
                "training_rows": len(train_df),
                "top_risk_factors": "、".join(top_features),
            }
        )
        models[street] = {
            "model": final_model,
            "feature_medians": medians.to_dict(),
            "features": RAW_FEATURES,
            "best_k": best["k"],
            "best_sigma": best["sigma"],
            "bandwidth_km": best["neighborhood"].bandwidth_km,
            "neighbor_weights": best["neighborhood"].weights,
        }
        print(
            f"最优 k={best['k']}, sigma={best['sigma']}, "
            f"验证RMSE={best['validation_metrics']['RMSE']:.4f}, "
            f"留出RMSE={holdout_metrics['RMSE']:.4f}"
        )

    return (
        pd.DataFrame(street_rows),
        pd.DataFrame(prediction_rows),
        pd.DataFrame(forecast_rows),
        pd.DataFrame(sweep_rows),
        pd.DataFrame(shap_rows),
        pd.DataFrame(shap_sample_rows),
        models,
    )


def save_outputs(
    street_results,
    predictions,
    forecasts,
    sweep,
    spatial_shap,
    shap_sample_values,
    models,
    audit_summary,
    mismatch_df,
):
    street_results.to_excel(STREET_RESULTS_XLSX, index=False)
    predictions.to_excel(ROLLING_PREDICTIONS_XLSX, index=False)
    forecasts.to_excel(NEXT_PERIOD_FORECASTS_XLSX, index=False)
    sweep.to_excel(BANDWIDTH_SWEEP_XLSX, index=False)
    spatial_shap.to_excel(SPATIAL_SHAP_XLSX, index=False)
    if not shap_sample_values.empty:
        shap_sample_values.to_excel(SHAP_SAMPLE_VALUES_XLSX, index=False)
    joblib.dump(models, STREET_MODELS_FILE)

    overall = compute_metrics(predictions["true"], predictions["pred"])
    baseline = compute_metrics(
        predictions["true"], predictions["historical_mean_baseline"]
    )
    pd.DataFrame(
        [
            {"scope": "spatial_weighted_forest", **overall},
            {"scope": "historical_mean_baseline", **baseline},
        ]
    ).to_excel(OVERALL_METRICS_XLSX, index=False)

    global_shap = (
        spatial_shap.groupby("feature", as_index=False)
        .agg(
            mean_abs_shap=("spatial_weighted_abs_shap", "mean"),
            mean_signed_shap=("spatial_weighted_signed_shap", "mean"),
            spatial_std=("spatial_weighted_signed_shap", "std"),
        )
        .sort_values("mean_abs_shap", ascending=False)
    )
    global_shap["global_rank"] = np.arange(1, len(global_shap) + 1)
    global_shap.to_excel(GLOBAL_SHAP_XLSX, index=False)

    with pd.ExcelWriter(DATA_AUDIT_XLSX, engine="openpyxl") as writer:
        audit_summary.to_excel(writer, sheet_name="审计摘要", index=False)
        mismatch_df.to_excel(writer, sheet_name="风险值修正明细", index=False)


def main():
    print("=" * 72)
    print("多尺度自适应带宽局部集成交通风险评估")
    print("目标: 使用第t期交通暴露与环境变量预测第t+1期面积事故风险")
    print("Area_risk 按 accident_count / Area(Square Km) 重新计算")
    print("模型不使用历史 Area_risk 或 accident_count 作为自变量")
    print("=" * 72)

    model_df, forecast_df, audit_summary, mismatch_df = load_and_preprocess()
    (
        street_results,
        predictions,
        forecasts,
        sweep,
        spatial_shap,
        shap_sample_values,
        models,
    ) = train_validate_per_street(model_df, forecast_df)
    save_outputs(
        street_results,
        predictions,
        forecasts,
        sweep,
        spatial_shap,
        shap_sample_values,
        models,
        audit_summary,
        mismatch_df,
    )
    print(f"\n全部完成。结果目录: {RESULTS_DIR}")


if __name__ == "__main__":
    main()

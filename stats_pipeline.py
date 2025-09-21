# 全流程統計處理：讀取 → 檢查 → 描述統計 → 分組 → 相關性 → 異常值 → 分割 → 標準化/正規化 →（可選）PCA → 匯出
# 需求：pandas, numpy, scikit-learn, scipy（選用, 可不用）
from __future__ import annotations
import os
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA

# ------------------------
# 1) 資料載入與基本信息
# ------------------------

def load_iris_dataframe() -> pd.DataFrame:
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    # 讓 target 名稱更語意化
    df.rename(columns={"target": "species_id"}, inplace=True)
    df["species"] = df["species_id"].map(dict(enumerate(iris.target_names)))
    # 移動欄位順序：特徵在前，分類在後
    feature_cols = iris.feature_names
    df = df[feature_cols + ["species_id", "species"]]
    return df

def basic_checks(df: pd.DataFrame) -> Dict[str, object]:
    result = {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_counts": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
    }
    return result

# ------------------------
# 2) 描述統計與分組聚合
# ------------------------

def descriptive_stats(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    desc = df[feature_cols].describe().T
    # 補充偏度/峰度（選用）
    desc["skew"] = df[feature_cols].skew(numeric_only=True)
    desc["kurtosis"] = df[feature_cols].kurt(numeric_only=True)
    return desc

def groupby_species_stats(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    # 常見聚合指標
    agg_dict = {c: ["count", "mean", "std", "min", "median", "max"] for c in feature_cols}
    grouped = df.groupby("species").agg(agg_dict)
    # 扁平化欄名
    grouped.columns = ["_".join(col).strip() for col in grouped.columns.values]
    return grouped

def correlation_matrix(df: pd.DataFrame, feature_cols: List[str], method: str = "pearson") -> pd.DataFrame:
    return df[feature_cols].corr(method=method)

# ------------------------
# 3) 異常值偵測（Z-score）
# ------------------------

def flag_outliers_zscore(df: pd.DataFrame, feature_cols: List[str], z_thresh: float = 3.0) -> pd.DataFrame:
    out = df.copy()
    for col in feature_cols:
        z = (out[col] - out[col].mean()) / out[col].std(ddof=0)
        out[f"{col}_is_outlier"] = (z.abs() > z_thresh)
    out["any_outlier"] = out[[f"{c}_is_outlier" for c in feature_cols]].any(axis=1)
    return out

# ------------------------
# 4) 分割與縮放（避免洩漏：只用 train 擬合）
# ------------------------

@dataclass
class SplitScaled:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train_scaled: pd.DataFrame
    X_test_scaled: pd.DataFrame
    scaler: object

def build_scaler(kind: str = "standard"):
    kind = kind.lower()
    if kind == "standard":
        return StandardScaler()
    if kind == "minmax":
        return MinMaxScaler()
    raise ValueError("Unsupported scaler kind. Use 'standard' or 'minmax'.")

def train_test_split_and_scale(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "species",
    test_size: float = 0.2,
    random_state: int = 42,
    scaler_kind: str = "standard",
) -> SplitScaled:
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    scaler = build_scaler(scaler_kind)
    X_train_scaled_np = scaler.fit_transform(X_train)
    X_test_scaled_np = scaler.transform(X_test)

    X_train_scaled = pd.DataFrame(X_train_scaled_np, columns=feature_cols, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled_np, columns=feature_cols, index=X_test.index)

    return SplitScaled(
        X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
        X_train_scaled=X_train_scaled, X_test_scaled=X_test_scaled, scaler=scaler
    )

# ------------------------
# 5) 可選：PCA（降維到2D，用於後續視覺化/檢查）
# ------------------------

@dataclass
class PCAResult:
    pca: PCA
    train_2d: pd.DataFrame
    test_2d: pd.DataFrame
    explained_variance_ratio_: np.ndarray

def pca_2d(X_train_scaled: pd.DataFrame, X_test_scaled: pd.DataFrame, random_state: int = 42) -> PCAResult:
    pca = PCA(n_components=2, random_state=random_state)
    train_2d_np = pca.fit_transform(X_train_scaled)
    test_2d_np = pca.transform(X_test_scaled)
    train_2d = pd.DataFrame(train_2d_np, columns=["PC1", "PC2"], index=X_train_scaled.index)
    test_2d = pd.DataFrame(test_2d_np, columns=["PC1", "PC2"], index=X_test_scaled.index)
    return PCAResult(
        pca=pca,
        train_2d=train_2d,
        test_2d=test_2d,
        explained_variance_ratio_=pca.explained_variance_ratio_,
    )

# ------------------------
# 6) 主流程（可在 Notebook 一格執行）
# ------------------------

def run_full_statistics_pipeline(
    scaler_kind: str = "standard",  # "standard" 或 "minmax"
    do_pca: bool = True,
    export_dir: Optional[str] = None
) -> Dict[str, object]:
    df = load_iris_dataframe()
    feature_cols = [c for c in df.columns if c not in ("species_id", "species")]

    # 基本檢查
    checks = basic_checks(df)

    # 描述統計
    desc = descriptive_stats(df, feature_cols)

    # 分組聚合（依 species）
    grouped = groupby_species_stats(df, feature_cols)

    # 相關性
    corr = correlation_matrix(df, feature_cols, method="pearson")

    # 異常值 Z-score
    df_with_outliers = flag_outliers_zscore(df, feature_cols, z_thresh=3.0)

    # 分割與縮放
    split_scaled = train_test_split_and_scale(
        df, feature_cols, target_col="species", test_size=0.2, random_state=42, scaler_kind=scaler_kind
    )

    # 可選 PCA
    pca_res = None
    if do_pca:
        pca_res = pca_2d(split_scaled.X_train_scaled, split_scaled.X_test_scaled)

    # 可選匯出
    if export_dir:
        os.makedirs(export_dir, exist_ok=True)
        df.to_csv(os.path.join(export_dir, "iris_raw.csv"), index=False)
        desc.to_csv(os.path.join(export_dir, "iris_descriptive_stats.csv"))
        grouped.to_csv(os.path.join(export_dir, "iris_groupby_species.csv"))
        corr.to_csv(os.path.join(export_dir, "iris_correlation.csv"))
        df_with_outliers.to_csv(os.path.join(export_dir, "iris_with_outliers.csv"), index=False)

        train_df = split_scaled.X_train.copy()
        train_df["species"] = split_scaled.y_train
        test_df = split_scaled.X_test.copy()
        test_df["species"] = split_scaled.y_test

        train_scaled_df = split_scaled.X_train_scaled.copy()
        train_scaled_df["species"] = split_scaled.y_train
        test_scaled_df = split_scaled.X_test_scaled.copy()
        test_scaled_df["species"] = split_scaled.y_test

        train_df.to_csv(os.path.join(export_dir, "train_raw.csv"))
        test_df.to_csv(os.path.join(export_dir, "test_raw.csv"))
        train_scaled_df.to_csv(os.path.join(export_dir, "train_scaled.csv"))
        test_scaled_df.to_csv(os.path.join(export_dir, "test_scaled.csv"))
        if pca_res:
            tr_pca = pca_res.train_2d.copy()
            tr_pca["species"] = split_scaled.y_train
            te_pca = pca_res.test_2d.copy()
            te_pca["species"] = split_scaled.y_test
            tr_pca.to_csv(os.path.join(export_dir, "train_pca2d.csv"))
            te_pca.to_csv(os.path.join(export_dir, "test_pca2d.csv"))

    return {
        "df": df,
        "checks": checks,
        "feature_cols": feature_cols,
        "descriptive_stats": desc,
        "groupby_species": grouped,
        "correlation": corr,
        "df_with_outliers": df_with_outliers,
        "split_scaled": split_scaled,
        "pca_result": pca_res,
    }

if __name__ == "__main__":
    # 範例執行：標準化 + 輸出 CSV 到當前資料夾的 "outputs"
    results = run_full_statistics_pipeline(
        scaler_kind="standard",  # "standard" 或 "minmax"
        do_pca=True,
        export_dir="outputs"
    )
    # 簡短輸出確認
    print("Shape:", results["checks"]["shape"])
    print("Descriptive stats head:\n", results["descriptive_stats"].head())
    print("Groupby species head:\n", results["groupby_species"].head())
    print("Correlation:\n", results["correlation"])
    if results["pca_result"]:
        print("PCA explained variance ratio:", results["pca_result"].explained_variance_ratio_)
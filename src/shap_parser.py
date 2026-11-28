import pandas as pd
from .config import LOCAL_SHAP_PATH, TOP_K_SHAP


class ShapParser:
    """读取可选的 local_shap_explanation.csv，提取 Top 正向风险因子。"""

    def __init__(self):
        self.shap_df = self._read_csv_optional(LOCAL_SHAP_PATH)
        self.available = self.shap_df is not None and not self.shap_df.empty
        if self.available:
            try:
                self._normalize_columns()
            except Exception:
                self.shap_df = pd.DataFrame()
                self.available = False

    @staticmethod
    def _read_csv_optional(path):
        if not path.exists():
            return pd.DataFrame()
        for enc in ["utf-8-sig", "utf-8", "gbk", "gb18030"]:
            try:
                return pd.read_csv(path, encoding=enc)
            except UnicodeDecodeError:
                continue
        return pd.read_csv(path)

    def _normalize_columns(self):
        self.shap_df.columns = [str(c).strip() for c in self.shap_df.columns]
        aliases = {
            "street": "Name",
            "date_range": "日期区间",
            "feature_name": "feature",
            "value": "feature_value",
            "SHAP": "shap_value",
            "shap": "shap_value",
        }
        for old, new in aliases.items():
            if old in self.shap_df.columns and new not in self.shap_df.columns:
                self.shap_df.rename(columns={old: new}, inplace=True)

        required = {"Name", "日期区间", "feature", "shap_value"}
        missing = required - set(self.shap_df.columns)
        if missing:
            raise ValueError(f"local_shap_explanation.csv 缺少字段：{missing}")

        if "feature_value" not in self.shap_df.columns:
            self.shap_df["feature_value"] = None
        self.shap_df["shap_value"] = pd.to_numeric(self.shap_df["shap_value"], errors="coerce")

    def get_top_positive_factors(self, street, date_range, top_k=TOP_K_SHAP):
        if not self.available:
            return []

        df = self.shap_df[
            (self.shap_df["Name"].astype(str) == str(street)) &
            (self.shap_df["日期区间"].astype(str) == str(date_range))
        ].copy()

        if df.empty:
            return []

        df = df[df["shap_value"] > 0].sort_values("shap_value", ascending=False).head(top_k)

        factors = []
        for idx, row in df.reset_index(drop=True).iterrows():
            factors.append({
                "feature": row["feature"],
                "feature_value": None if pd.isna(row.get("feature_value")) else row.get("feature_value"),
                "shap_value": float(row["shap_value"]),
                "effect": "增加风险",
                "rank": idx + 1
            })
        return factors

    def summary(self):
        if not self.available:
            return {
                "shape": "未加载/不存在",
                "columns": [],
                "feature_count": 0,
                "available": False,
            }
        return {
            "shape": self.shap_df.shape,
            "columns": list(self.shap_df.columns),
            "feature_count": self.shap_df["feature"].nunique(),
            "available": True,
        }

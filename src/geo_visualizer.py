from pathlib import Path
import pandas as pd
from .config import GEO_DIR, MAP_DIR
from .risk_level import assign_risk_level


class GeoVisualizer:
    """
    生成风险地图。
    支持：
    1. GEO_DIR 下的 .geojson / .json / .shp 街道边界；
    2. 如果没有边界文件，则退化为经纬度点地图。
    """

    def __init__(self):
        MAP_DIR.mkdir(parents=True, exist_ok=True)

    def _find_geo_file(self):
        if not GEO_DIR.exists():
            return None
        candidates = []
        for ext in ["*.geojson", "*.json", "*.shp"]:
            candidates.extend(GEO_DIR.glob(ext))
        return candidates[0] if candidates else None

    def create_risk_map(self, df, date_range, output_name=None):
        output_name = output_name or f"risk_map_{str(date_range).replace('/', '-')}.html"
        output_path = MAP_DIR / output_name

        geo_file = self._find_geo_file()
        if geo_file:
            return self._create_boundary_map(df, date_range, geo_file, output_path)
        return self._create_point_map(df, date_range, output_path)

    def _create_boundary_map(self, df, date_range, geo_file, output_path):
        try:
            import geopandas as gpd
            import folium
        except ImportError as exc:
            raise ImportError("绘制边界地图需要安装 geopandas 和 folium：pip install geopandas folium") from exc

        gdf = gpd.read_file(geo_file)
        gdf.columns = [str(c).strip() for c in gdf.columns]

        # 尝试寻找边界文件中的街道名称字段
        name_candidates = ["Name", "name", "街道", "街道名称", "乡镇街道", "JDBH", "NAME"]
        geo_name_col = next((c for c in name_candidates if c in gdf.columns), None)
        if geo_name_col is None:
            raise ValueError(f"无法在地理文件中识别街道名称字段。现有字段：{list(gdf.columns)}")

        plot_df = df.copy()
        risk_col = "pred_area_risk" if "pred_area_risk" in plot_df.columns else "Area_risk"
        plot_df["risk_level"] = plot_df[risk_col].apply(assign_risk_level)

        merged = gdf.merge(plot_df, left_on=geo_name_col, right_on="Name", how="left")
        merged = merged.to_crs(epsg=4326)

        center = [39.9042, 116.4074]
        if "latitude" in plot_df.columns and "longitude" in plot_df.columns:
            center = [plot_df["latitude"].mean(), plot_df["longitude"].mean()]

        fmap = folium.Map(location=center, zoom_start=11, tiles="cartodbpositron")

        color_map = {
            "低风险": "#2ca25f",
            "中风险": "#fee08b",
            "高风险": "#fdae61",
            "极高风险": "#d7191c",
            "未知风险": "#bdbdbd",
        }

        def style_function(feature):
            level = feature["properties"].get("risk_level", "未知风险")
            return {
                "fillColor": color_map.get(level, "#bdbdbd"),
                "color": "#555555",
                "weight": 0.8,
                "fillOpacity": 0.65,
            }

        tooltip_fields = [geo_name_col]
        for c in ["Name_1", "pred_area_risk", "Area_risk", "risk_level"]:
            if c in merged.columns:
                tooltip_fields.append(c)

        folium.GeoJson(
            merged,
            name="街道风险",
            style_function=style_function,
            tooltip=folium.GeoJsonTooltip(fields=tooltip_fields, aliases=tooltip_fields),
        ).add_to(fmap)

        folium.LayerControl().add_to(fmap)
        fmap.save(output_path)
        return str(output_path)

    def _create_point_map(self, df, date_range, output_path):
        try:
            import folium
        except ImportError as exc:
            raise ImportError("绘制点地图需要安装 folium：pip install folium") from exc

        if "latitude" not in df.columns or "longitude" not in df.columns:
            raise ValueError("无边界文件时，需要 df 中包含 latitude 和 longitude。")

        center = [df["latitude"].mean(), df["longitude"].mean()]
        fmap = folium.Map(location=center, zoom_start=11, tiles="cartodbpositron")

        color_map = {
            "低风险": "green",
            "中风险": "orange",
            "高风险": "red",
            "极高风险": "darkred",
            "未知风险": "gray",
        }

        for _, row in df.iterrows():
            risk_value = row.get("pred_area_risk", row.get("Area_risk"))
            level = assign_risk_level(risk_value)
            popup = (
                f"街道：{row.get('Name')}<br>"
                f"区县：{row.get('Name_1', '')}<br>"
                f"日期：{date_range}<br>"
                f"风险值：{risk_value}<br>"
                f"风险等级：{level}"
            )
            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=6,
                color=color_map.get(level, "gray"),
                fill=True,
                fill_opacity=0.8,
                popup=popup,
            ).add_to(fmap)

        fmap.save(output_path)
        return str(output_path)

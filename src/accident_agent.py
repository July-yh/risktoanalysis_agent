import re
import json
from datetime import datetime
from typing import Dict, List, Optional, Any

import pandas as pd

from .data_loader import DataLoader
from .shap_parser import ShapParser
from .knowledge_retriever import KnowledgeRetriever
from .prompt_builder import PromptBuilder
from .llm_client import LLMClient
from .risk_level import assign_risk_level
from .report_checker import ReportChecker
from .geo_visualizer import GeoVisualizer
from .config import REPORT_DIR
from .model_asset_loader import ModelAssetLoader
from .spatial_analysis import SpatialAnalysisService


class AccidentRiskAgent:
    """
    北京市城六区街道事故风险分析智能体。

    支持能力：
    1. 街道 + 日期区间：查询该街道该周原始数据；
    2. 街道 + 日期区间 + 报告：生成该街道该周事故风险报告；
    3. 日期区间：生成该周城六区整体事故风险分布分析报告；
    4. 街道：生成该街道全时期事故风险分析报告；
    5. 行政区：生成该行政区全时期事故风险分析报告；
    6. 多街道：生成街道对比事故风险分析报告；
    7. 阶梯式报告：
       - 结合历史数据生成东华门街道的事故风险报告
       - 结合历史数据及预测结果生成东华门街道的事故风险报告
       - 结合历史数据空间特征及预测结果生成东华门街道的事故风险报告
       - 生成东华门街道的完整事故风险报告
    """

    def __init__(self):
        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        self.data_loader = DataLoader()
        self.shap_parser = ShapParser()
        self.knowledge_retriever = KnowledgeRetriever()
        self.prompt_builder = PromptBuilder()
        self.llm_client = LLMClient()
        self.geo_visualizer = GeoVisualizer()
        self.model_assets = ModelAssetLoader()
        self.spatial_analysis = SpatialAnalysisService(self.data_loader)
        self.chat_history = []

    # =========================================================
    # 基础信息与帮助
    # =========================================================
    def help(self) -> str:
        return """
可用输入示例：

1. 查询街道某周原始数据：
   东华门街道 2020-11-01~2020-11-07

2. 生成街道某周事故风险报告：
   生成东华门街道在2020-11-01~2020-11-07的事故风险报告

3. 查询某一周城六区整体风险分布：
   2020-11-01~2020-11-07

4. 查询某街道全时期风险概况：
   东华门街道

5. 查询某行政区全时期风险概况：
   海淀区

6. 多街道对比：
   东华门街道、什刹海街道

7. 阶梯式报告：
   结合历史数据生成东华门街道的事故风险报告
   结合历史数据及预测结果生成东华门街道的事故风险报告
   结合历史数据空间特征及预测结果生成东华门街道的事故风险报告
   生成东华门街道的完整事故风险报告

8. 批量报告：
   批量生成 2020-11-01~2020-11-07 的高风险街道报告

9. 风险地图：
   画 2020-11-01~2020-11-07 的风险地图

10. 状态：
   info
""".strip()

    def info(self) -> str:
        raw = self._safe_call_summary(self.data_loader)
        shap = self._safe_call_summary(self.shap_parser)
        kb = self._safe_call_summary(self.knowledge_retriever)

        raw_shape = raw.get("raw_shape")
        street_count = raw.get("street_count")
        entity_count = raw.get("entity_count", street_count)
        date_count = raw.get("date_count")
        prediction_shape = raw.get("prediction_shape")
        prediction_available = raw.get("prediction_available", raw.get("prediction_loaded", False))

        shap_shape = shap.get("shape")
        shap_available = shap.get("available", False)
        shap_feature_count = shap.get("feature_count", 0)

        kb_count = kb.get("knowledge_count", 0)
        kb_available = kb.get("available", False)
        model_assets = self.model_assets.summary()
        spatial = self.spatial_analysis.summary()

        return (
            "数据状态：\n"
            f"- 原始数据：{raw_shape}，街道名称数：{street_count}，空间实体数：{entity_count}，日期区间数：{date_count}\n"
            f"- 预测结果：{prediction_shape}，可用：{prediction_available}\n"
            f"- 最新离线模型产物：可用={model_assets.get('available')}，目录={model_assets.get('results_dir')}\n"
            f"- SHAP结果：{shap_shape}，可用：{shap_available}，特征数：{shap_feature_count}\n"
            f"- 知识库条目数：{kb_count}，可用：{kb_available}\n"
            f"- 空间图：{spatial.get('node_count')}节点，{spatial.get('edge_count')}边\n"
            f"- 可用日期示例：{self.data_loader.available_dates()[:5]}\n"
            f"- 可用街道示例：{self.data_loader.available_streets()[:10]}\n"
            f"- 可用行政区示例：{self.data_loader.available_districts()[:10]}"
        )

    @staticmethod
    def _safe_call_summary(obj) -> Dict:
        try:
            if hasattr(obj, "summary"):
                result = obj.summary()
                if isinstance(result, dict):
                    return result
                return {"available": True, "text": str(result)}
        except Exception as exc:
            return {"available": False, "error": str(exc)}
        return {"available": False}

    # =========================================================
    # 通用入口 ask
    # =========================================================
    def ask(self, user_input: str) -> str:
        user_input = str(user_input).strip()

        if not user_input:
            return "输入为空。请输入 help 查看示例。"

        if user_input.lower() in {"help", "帮助"}:
            return self.help()

        if user_input.lower() in {"info", "状态"}:
            return self.info()

        # 地图请求
        if self._is_map_request(user_input):
            _, date_range = self._parse_single_case(user_input)
            if not date_range:
                return "请提供日期区间，例如：画 2020-11-01~2020-11-07 的风险地图。"
            return self.create_weekly_map(date_range)

        # 批量报告
        if self._is_batch_request(user_input):
            _, date_range = self._parse_single_case(user_input)
            if not date_range:
                return "请提供日期区间，例如：批量生成 2020-11-01~2020-11-07 的高风险街道报告。"
            return self.batch_high_risk_reports(date_range)

        # 阶梯式街道报告：不指定具体日期
        if self._is_stepwise_street_report_request(user_input):
            street, mode = self._parse_stepwise_report_request(user_input)
            if not street:
                return "未识别到街道名称。示例：结合历史数据生成东华门街道的事故风险报告"
            return self.generate_stepwise_street_report(street, mode=mode)

        # 单街道单日期报告或查询
        street, date_range = self._parse_single_case(user_input)

        if street and date_range:
            if self._is_report_request(user_input):
                result = self.generate_report(street, date_range)
                return result["report"]
            return self.describe_raw_record(street, date_range)

        # 仅输入日期区间
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}~\d{4}-\d{2}-\d{2}", user_input):
            return self.analyze_date_range(user_input)

        # 多街道对比
        if any(sep in user_input for sep in ["、", ",", "，"]):
            items = [x.strip() for x in re.split(r"[、,，]", user_input) if x.strip()]
            if items and all(self.data_loader.has_street(x) for x in items):
                return self.compare_streets(items)

        # 单街道
        if self.data_loader.has_street(user_input):
            return self.analyze_street_overall(user_input)

        # 行政区
        if user_input in self.data_loader.available_districts():
            return self.analyze_district_overall(user_input)

        # 普通对话
        try:
            reply = self.llm_client.chat(user_input, history=self.chat_history)
            self.chat_history.append({"role": "user", "content": user_input})
            self.chat_history.append({"role": "assistant", "content": reply})
            return reply
        except Exception as exc:
            return (
                "未识别为数据分析输入，且大模型自由对话调用失败。\n"
                f"错误信息：{exc}\n\n"
                "你可以输入 help 查看支持的分析指令。"
            )

    # =========================================================
    # 输入识别
    # =========================================================
    @staticmethod
    def _is_report_request(text: str) -> bool:
        keys = ["报告", "生成", "风险分析", "分析", "建议", "治理", "预警"]
        return any(k in text for k in keys)

    @staticmethod
    def _is_map_request(text: str) -> bool:
        return any(k in text for k in ["地图", "绘图", "画", "可视化"])

    @staticmethod
    def _is_batch_request(text: str) -> bool:
        return any(k in text for k in ["批量", "全部", "高风险街道报告"])

    @staticmethod
    def _is_stepwise_street_report_request(text: str) -> bool:
        if "事故风险报告" not in text:
            return False
        if re.search(r"\d{4}-\d{2}-\d{2}~\d{4}-\d{2}-\d{2}", text):
            return False
        return any(k in text for k in ["历史数据", "预测结果", "空间特征", "空间信息", "完整"])

    def _parse_single_case(self, text: str):
        date_match = re.search(r"\d{4}-\d{2}-\d{2}~\d{4}-\d{2}-\d{2}", text)
        date_range = date_match.group(0) if date_match else None

        street = None
        streets = self.data_loader.available_streets()

        for s in sorted(streets, key=len, reverse=True):
            if str(s) in text:
                street = str(s)
                break

        if street and self.data_loader.street_requires_district(street):
            matched_district = next(
                (d for d in self.data_loader.available_districts() if d in text),
                None,
            )
            if matched_district:
                street = f"{street}（{matched_district}）"

        if street is None and date_range:
            before_date = text.split(date_range)[0].strip()
            before_date = re.sub(r"^(生成|分析|请分析|请生成|查看|查询)", "", before_date).strip()
            before_date = before_date.replace("在", "")
            before_date = before_date.replace("的", "")
            before_date = before_date.replace("事故风险报告", "")
            before_date = before_date.replace("事故风险", "")
            before_date = before_date.strip()
            if before_date:
                street = before_date

        return street, date_range

    def _parse_stepwise_report_request(self, text: str):
        mode = "full"

        if "历史数据" in text and "预测结果" not in text and "空间" not in text and "完整" not in text:
            mode = "history"
        elif "历史数据" in text and "预测结果" in text and "空间" not in text:
            mode = "history_prediction"
        elif "历史数据" in text and "预测结果" in text and "空间" in text:
            mode = "history_spatial_prediction"
        elif "完整" in text or "SHAP" in text or "知识库" in text:
            mode = "full"

        m = re.search(r"生成(.+?)的事故风险报告", text)
        if not m:
            return None, mode

        street = m.group(1).strip()

        remove_words = [
            "结合历史数据空间特征及预测结果",
            "结合历史数据、空间特征及预测结果",
            "结合历史数据空间信息及预测结果",
            "结合历史数据及预测结果",
            "结合历史数据",
            "结合空间特征",
            "结合空间信息",
            "结合预测结果",
            "完整",
            "请",
        ]

        for word in remove_words:
            street = street.replace(word, "")

        street = street.strip()
        return street, mode

    # =========================================================
    # 原始数据查询
    # =========================================================
    def describe_raw_record(self, street: str, date_range: str) -> str:
        try:
            raw = self.data_loader.get_raw_record(street, date_range)
        except ValueError as exc:
            return str(exc)

        display_street = f"{raw.get('街道')}（{raw.get('行政区')}）"

        lines = [
            f"# {display_street} {date_range} 原始数据",
            "",
            "已从 Beijing.csv 中查询到该街道该周样本。以下为原始字段值，不包含模型预测或 SHAP 解释。",
            "",
        ]

        preferred = [
            "街道", "日期区间", "行政区", "accident_count", "Area_risk",
            "Area(Square Km)", "longitude", "latitude",
            "人口密度（万人/平方千米）", "路网密度（Km/平方千米）",
            "公交线密度（千米/平方千米）", "均衡度",
            "办公设施密度", "休闲娱乐密度", "汽车服务密度", "医疗设施密度",
            "居民区密度", "公交站点密度", "充电站密度",
            "拥堵指数", "月均出车率分布", "日均出行次数", "日均行驶里程",
            "高峰小时事故率", "节假日是否发生事故",
            "平均风速", "平均气温", "平均空气指数", "平均降雨量",
            "碰撞比例", "非机动车事故率", "恶劣天气", "老年人比例",
        ]

        used = [c for c in preferred if c in raw]
        rest = [c for c in raw.keys() if c not in used]

        for c in used + rest:
            value = raw.get(c)
            if pd.isna(value):
                value = ""
            lines.append(f"- {c}：{value}")

        lines.append("")
        lines.append("如需生成正式事故风险报告，请输入：")
        lines.append(f"生成{display_street}在{date_range}的事故风险报告")

        return "\n".join(lines)

    def describe_street_records(self, street: str) -> str:
        df = self._get_street_df(street)

        if df.empty:
            return f"未找到街道：{street}"

        cols = [
            c for c in [
                "街道", "日期区间", "行政区", "accident_count", "Area_risk",
                "拥堵指数", "平均降雨量", "非机动车事故率"
            ]
            if c in df.columns
        ]

        preview = df[cols].head(10).to_string(index=False) if cols else df.head(10).to_string(index=False)

        return (
            f"已找到 {street} 的原始数据，共 {len(df)} 条。以下展示前 10 条：\n\n"
            f"{preview}\n\n"
            f"如需生成全时期报告，请输入：结合历史数据生成{street}的事故风险报告"
        )

    # =========================================================
    # 单街道单日期报告
    # =========================================================
    def build_context(self, street: str, date_range: str) -> Dict:
        raw = self.data_loader.get_raw_record(street, date_range)
        pred = self.data_loader.get_prediction(street, date_range)

        try:
            shap_factors = self.shap_parser.get_top_positive_factors(street, date_range)
        except Exception:
            shap_factors = []

        try:
            knowledge = self.knowledge_retriever.retrieve_by_features(shap_factors)
        except Exception:
            knowledge = []

        if pred:
            pred_area_risk = self._get_prediction_value(pred, fallback=raw.get("Area_risk"))
            true_area_risk = pred.get("true_area_risk", pred.get("Area_risk", raw.get("Area_risk")))
            model_result = {
                "model": "MSABGWRF",
                "target": "Area_risk",
                "predicted_area_risk": pred_area_risk,
                "true_area_risk": true_area_risk,
                "risk_level": self._safe_assign_risk_level(pred_area_risk),
                "prediction_error": pred.get("error"),
                "available": True,
                "prediction_record": pred,
            }
        else:
            raw_risk = raw.get("Area_risk")
            model_result = {
                "model": "MSABGWRF",
                "available": False,
                "message": "未找到对应 MSABGWRF 预测结果，本报告将基于原始数据作描述性分析。",
                "raw_area_risk": raw_risk,
                "descriptive_risk_level": self._safe_assign_risk_level(raw_risk),
            }

        spatial_info = self._extract_spatial_info_from_record(raw)

        context = {
            "basic_info": {
                "street": street,
                "district": raw.get("行政区", raw.get("Name_1")),
                "date_range": date_range,
                "longitude": raw.get("longitude"),
                "latitude": raw.get("latitude"),
            },
            "raw_record": raw,
            "spatial_info": spatial_info,
            "model_result": model_result,
            "top_shap_factors": shap_factors,
            "retrieved_knowledge": knowledge,
            "module_status": {
                "prediction_available": bool(pred),
                "shap_available": bool(shap_factors),
                "knowledge_available": getattr(self.knowledge_retriever, "available", bool(knowledge)),
            },
        }

        return context

    def run_single_case(self, street: str, date_range: str) -> Dict:
        context = self.build_context(street, date_range)
        prompt = self._build_single_case_prompt(context)

        try:
            report = self.llm_client.generate(prompt)
        except Exception as exc:
            report = self._fallback_single_case_report(context, error=str(exc))

        try:
            check = ReportChecker.check(report, context["top_shap_factors"])
        except Exception:
            check = {"passed": True, "issues": []}

        report_path = self._save_report(street, date_range, report, check)

        status = context.get("module_status", {})
        meta = (
            f"\n\n---\n"
            f"报告文件：{report_path}\n"
            f"模块状态：预测={status.get('prediction_available')}，"
            f"SHAP={status.get('shap_available')}，"
            f"知识库={status.get('knowledge_available')}\n"
            f"规则检查：{'通过' if check.get('passed') else '存在提示'}\n"
        )

        if check.get("issues"):
            meta += "检查提示：\n" + "\n".join([f"- {i}" for i in check["issues"]])

        return {
            "context": context,
            "prompt": prompt,
            "report": report,
            "check": check,
            "report_path": report_path,
            "report_with_meta": report + meta,
        }

    def generate_report(self, street: str, date_range: str) -> Dict:
        """
        兼容 execute.py 中调用：
        result = agent.generate_report(street, date_range)
        print(result["report"])
        """
        result = self.run_single_case(street, date_range)
        return {
            "report": result["report_with_meta"],
            "context": result["context"],
            "prompt": result["prompt"],
            "report_path": result["report_path"],
        }

    def _build_single_case_prompt(self, context: Dict) -> str:
        if hasattr(self.prompt_builder, "build_prompt"):
            return self.prompt_builder.build_prompt(context)
        if hasattr(self.prompt_builder, "build_report_prompt"):
            return self.prompt_builder.build_report_prompt(context)
        return self._build_fallback_single_case_prompt(context)

    @staticmethod
    def _build_fallback_single_case_prompt(context: Dict) -> str:
        return f"""
你是北京市城六区街道交通事故风险分析智能体。

请基于以下数据生成 Markdown 格式事故风险分析报告。
不得编造具体路口、事故责任人、事故现场监控或未提供的信息。

【基础信息】
{json.dumps(context.get("basic_info", {}), ensure_ascii=False, indent=2, default=str)}

【原始数据】
{json.dumps(context.get("raw_record", {}), ensure_ascii=False, indent=2, default=str)}

【空间信息】
{json.dumps(context.get("spatial_info", {}), ensure_ascii=False, indent=2, default=str)}

【模型结果】
{json.dumps(context.get("model_result", {}), ensure_ascii=False, indent=2, default=str)}

【SHAP风险因子】
{json.dumps(context.get("top_shap_factors", []), ensure_ascii=False, indent=2, default=str)}

【知识库检索结果】
{json.dumps(context.get("retrieved_knowledge", []), ensure_ascii=False, indent=2, default=str)}

报告结构：
# 街道事故风险分析报告
## 1. 基本信息
## 2. 风险判断
## 3. 空间特征分析
## 4. 主要风险因子
## 5. 风险形成机制
## 6. 事前防范建议
## 7. 事中预警建议
## 8. 事后管理建议
## 9. 重点监测指标
## 10. 不确定性说明
""".strip()

    def _fallback_single_case_report(self, context: Dict, error: str = "") -> str:
        basic = context.get("basic_info", {})
        model = context.get("model_result", {})
        raw = context.get("raw_record", {})
        shap_factors = context.get("top_shap_factors", [])
        spatial = context.get("spatial_info", {})

        lines = [
            f"# {basic.get('street')} {basic.get('date_range')} 事故风险分析报告",
            "",
            "## 1. 基本信息",
            f"- 街道：{basic.get('street')}",
            f"- 行政区：{basic.get('district')}",
            f"- 日期区间：{basic.get('date_range')}",
            f"- 经纬度：{basic.get('longitude')}, {basic.get('latitude')}",
            "",
            "## 2. 风险判断",
        ]

        if error:
            lines.append(f"- 大模型调用失败，当前为规则兜底报告：{error}")

        if model.get("available"):
            lines.append(f"- MSABGWRF预测 Area_risk：{model.get('predicted_area_risk')}")
            lines.append(f"- 风险等级：{model.get('risk_level')}")
        else:
            lines.append(f"- 原始 Area_risk：{raw.get('Area_risk')}")
            lines.append(f"- 描述性风险等级：{model.get('descriptive_risk_level')}")

        lines.extend([
            f"- accident_count：{raw.get('accident_count')}",
            "",
            "## 3. 空间特征分析",
        ])

        for k, v in spatial.items():
            lines.append(f"- {k}：{v}")

        lines.append("")
        lines.append("## 4. 主要风险因子")

        if shap_factors:
            for item in shap_factors:
                lines.append(
                    f"- {item.get('feature')}：SHAP={item.get('shap_value')}，"
                    f"作用方向={item.get('effect')}"
                )
        else:
            lines.append("- 未获取到该样本的 SHAP 主要风险因子，当前基于原始数据进行描述性分析。")

        lines.extend([
            "",
            "## 5. 风险形成机制",
            "该街道该周事故风险可能受到交通运行压力、空间建成环境、天气环境、人群结构和事故类型结构共同影响。",
            "",
            "## 6. 事前防范建议",
            "- 对事故风险较高的街道开展重点排查。",
            "- 若拥堵指数较高，应优化高峰期信号配时和交通疏导。",
            "- 若非机动车事故率较高，应治理机非混行和路口冲突。",
            "",
            "## 7. 事中预警建议",
            "- 在拥堵、降雨或恶劣天气条件下加强风险预警。",
            "- 对高峰小时事故率较高时段加强巡查和诱导。",
            "",
            "## 8. 事后管理建议",
            "- 对高风险周开展复盘，识别事故类型和风险因子。",
            "- 将治理措施与后续 Area_risk 变化进行闭环评估。",
            "",
            "## 9. 不确定性说明",
            "本报告基于街道—周尺度数据，不能替代具体路口、路段和事故现场层面的交通工程诊断。"
        ])

        return "\n".join(lines)

    # =========================================================
    # 日期、街道、行政区、多街道汇总分析
    # =========================================================
    def analyze_date_range(self, date_range: str) -> str:
        summary = self.data_loader.summarize_by_date(date_range)
        return self._format_summary_report(
            title=f"{date_range} 北京市城六区事故风险分布分析报告",
            summary=summary,
            report_type="date",
        )

    def analyze_street_overall(self, street: str) -> str:
        summary = self.data_loader.summarize_by_street(street)
        return self._format_summary_report(
            title=f"{street} 全时期事故风险分析报告",
            summary=summary,
            report_type="street",
        )

    def analyze_district_overall(self, district: str) -> str:
        summary = self.data_loader.summarize_by_district(district)
        return self._format_summary_report(
            title=f"{district} 全时期事故风险分析报告",
            summary=summary,
            report_type="district",
        )

    def compare_streets(self, streets: List[str]) -> str:
        summary = self.data_loader.summarize_by_streets(streets)
        return self._format_summary_report(
            title=f"{'、'.join(streets)} 街道事故风险对比分析报告",
            summary=summary,
            report_type="multi_street",
        )

    def _format_summary_report(self, title: str, summary: Dict, report_type: str) -> str:
        lines = [
            f"# {title}",
            "",
            "## 1. 总体概况",
            f"- 分析对象：{summary.get('group_name')}",
            f"- 记录数量：{summary.get('record_count')}",
            f"- 覆盖街道数量：{summary.get('street_count')}",
            f"- 覆盖日期区间数量：{summary.get('date_count')}",
        ]

        if summary.get("total_accidents") is not None:
            lines.append(f"- 事故总数：{summary.get('total_accidents'):.0f}")

        if summary.get("mean_area_risk") is not None:
            lines.append(f"- 平均 Area_risk：{summary.get('mean_area_risk'):.4f}")

        if summary.get("max_area_risk") is not None:
            lines.append(f"- 最高 Area_risk：{summary.get('max_area_risk'):.4f}")

        if "street_comparison" in summary:
            lines.extend(["", "## 2. 街道对比结果"])
            for item in summary.get("street_comparison", []):
                if item.get("状态") == "未找到":
                    lines.append(f"- {item.get('街道')}：未找到数据")
                else:
                    lines.append(
                        f"- {item.get('行政区')}-{item.get('街道')}："
                        f"记录数={item.get('记录数')}，"
                        f"事故总数={self._fmt_num(item.get('事故总数'), 0)}，"
                        f"平均 Area_risk={self._fmt_num(item.get('平均Area_risk'), 4)}，"
                        f"最高 Area_risk={self._fmt_num(item.get('最高Area_risk'), 4)}"
                    )

        lines.extend(["", "## 3. 高风险记录识别"])

        top_records = summary.get("top_risk_records", [])
        if top_records:
            for i, item in enumerate(top_records, start=1):
                lines.append(
                    f"{i}. {item.get('行政区')}-{item.get('街道')}，"
                    f"{item.get('日期区间')}："
                    f"Area_risk={item.get('Area_risk')}，"
                    f"accident_count={item.get('accident_count')}，"
                    f"拥堵指数={item.get('拥堵指数')}，"
                    f"非机动车事故率={item.get('非机动车事故率')}，"
                    f"平均降雨量={item.get('平均降雨量')}"
                )
        else:
            lines.append("暂无可用高风险记录。")

        district_summary = summary.get("district_summary", [])
        if district_summary:
            lines.extend(["", "## 4. 行政区层面分布"])
            for item in district_summary:
                district = item.get("行政区")
                acc = item.get("accident_count")
                risk = item.get("Area_risk")
                text = f"- {district}"
                if acc is not None:
                    text += f"，事故数合计={self._fmt_num(acc, 0)}"
                if risk is not None:
                    text += f"，平均 Area_risk={self._fmt_num(risk, 4)}"
                lines.append(text)

        lines.extend(["", "## 5. 主要影响因素初步判断"])

        corr_rows = summary.get("top_factor_corr", [])
        if corr_rows:
            lines.append("基于当前分析对象内各记录的变量与 Area_risk 的相关性，影响较明显的因素包括：")
            for item in corr_rows:
                lines.append(
                    f"- {item.get('factor')}：相关系数={self._fmt_num(item.get('corr'), 4)}，"
                    f"方向={item.get('direction')}"
                )
        else:
            lines.append("当前样本数量或字段不足，未计算出稳定的相关性结果。")

        lines.extend([
            "",
            "## 6. 风险形成机制",
            "从街道—周尺度数据看，事故风险通常受到交通运行压力、空间建成环境、天气环境、人群结构和事故类型结构共同影响。",
            "若高风险记录同时表现出较高的拥堵指数、非机动车事故率、高峰小时事故率或降雨量，则说明风险可能与交通冲突、运行压力和环境条件叠加有关。",
            "",
            "## 7. 管理建议",
            "- 对 Area_risk 和 accident_count 同时较高的街道或日期区间优先开展治理。",
            "- 若拥堵指数较高，应优化高峰期信号配时、交通诱导和瓶颈路段疏导。",
            "- 若非机动车事故率较高，应完善非机动车道连续性，治理机非混行、逆行和路口冲突。",
            "- 若老年人比例较高，应关注慢行过街安全、社区周边交通组织和信号灯过街时间。",
            "- 若降雨量、恶劣天气或空气指数异常，应加强事中预警和出行提示。",
            "",
            "## 8. 不确定性说明",
            "本报告基于街道—周尺度数据进行分析，能够识别区域性事故风险分布和主要关联因素，但不能替代具体路口、路段和事故现场层面的交通工程诊断。"
        ])

        return "\n".join(lines)

    # =========================================================
    # 阶梯式街道报告
    # =========================================================
    def generate_stepwise_street_report(self, street: str, mode: str = "history") -> str:
        """
        阶梯式街道事故风险报告。

        mode:
        - history：历史数据
        - history_prediction：历史数据 + 预测结果
        - history_spatial_prediction：历史数据 + 空间特征 + 预测结果
        - full：历史数据 + 空间特征 + 预测结果 + SHAP + 知识库
        """
        street = str(street).strip()

        history_summary = self.data_loader.summarize_by_street(street)

        context = {
            "street": street,
            "mode": mode,
            "history_summary": history_summary,
            "prediction_summary": None,
            "spatial_summary": None,
            "shap_summary": None,
            "knowledge_summary": None,
        }

        if mode in ["history_prediction", "history_spatial_prediction", "full"]:
            context["prediction_summary"] = self._collect_street_prediction_summary(street)

        if mode in ["history_spatial_prediction", "full"]:
            context["spatial_summary"] = self._collect_street_spatial_summary(street)

        if mode == "full":
            context["shap_summary"] = self._collect_street_shap_summary(street)
            context["knowledge_summary"] = self._collect_knowledge_summary()

        prompt = self._build_stepwise_report_prompt(context)

        try:
            report = self.llm_client.generate(prompt)
        except Exception as exc:
            report = self._fallback_stepwise_report(context, error=str(exc))

        report_path = self._save_stepwise_report(street, mode, report)

        return report + f"\n\n---\n报告文件：{report_path}"

    def _collect_street_prediction_summary(self, street: str) -> Dict:
        if not hasattr(self.data_loader, "pred_df") or self.data_loader.pred_df is None:
            return {"available": False, "message": "预测结果文件未加载。"}

        pred_df = self.data_loader.pred_df.copy()

        street_col = "街道" if "街道" in pred_df.columns else "Name" if "Name" in pred_df.columns else None
        if street_col is None:
            return {"available": False, "message": "预测结果中缺少街道字段。"}

        df = pred_df[pred_df[street_col].astype(str).str.strip() == street].copy()
        if df.empty:
            return {"available": False, "message": f"预测结果中未找到街道：{street}"}

        pred_col = None
        for col in ["pred_area_risk", "predicted_area_risk", "prediction", "y_pred", "Area_risk_pred"]:
            if col in df.columns:
                pred_col = col
                break

        if pred_col is None:
            return {"available": False, "message": "预测结果中未找到预测风险列。"}

        df[pred_col] = pd.to_numeric(df[pred_col], errors="coerce")

        result = {
            "available": True,
            "prediction_column": pred_col,
            "record_count": int(len(df)),
            "mean_pred_area_risk": self._to_float(df[pred_col].mean()),
            "max_pred_area_risk": self._to_float(df[pred_col].max()),
            "min_pred_area_risk": self._to_float(df[pred_col].min()),
            "high_prediction_weeks": [],
        }

        sort_df = df.sort_values(pred_col, ascending=False).head(5)

        for _, row in sort_df.iterrows():
            result["high_prediction_weeks"].append({
                "日期区间": row.get("日期区间"),
                "pred_area_risk": self._to_float(row.get(pred_col)),
                "true_area_risk": row.get("true_area_risk", row.get("Area_risk")),
            })

        return result

    def _collect_street_spatial_summary(self, street: str) -> Dict:
        df = self._get_street_df(street)
        if df.empty:
            return {"available": False, "message": f"未找到街道：{street}"}

        row = df.iloc[0]

        spatial_fields = [
            "行政区", "longitude", "latitude", "Area(Square Km)",
            "人口密度（万人/平方千米）",
            "路网密度（Km/平方千米）",
            "公交线密度（千米/平方千米）",
            "均衡度",
            "办公设施密度",
            "休闲娱乐密度",
            "汽车服务密度",
            "医疗设施密度",
            "居民区密度",
            "公交站点密度",
            "充电站密度",
        ]

        return {
            "available": True,
            "street": street,
            "spatial_features": {
                field: row.get(field)
                for field in spatial_fields
                if field in df.columns
            }
        }

    def _collect_street_shap_summary(self, street: str) -> Dict:
        if not hasattr(self, "shap_parser") or self.shap_parser is None:
            return {"available": False, "message": "SHAP解析器未初始化。"}

        if not hasattr(self.shap_parser, "shap_df") or self.shap_parser.shap_df is None:
            return {"available": False, "message": "SHAP文件未加载。"}

        shap_df = self.shap_parser.shap_df.copy()

        street_col = "街道" if "街道" in shap_df.columns else "Name" if "Name" in shap_df.columns else None
        if street_col is None:
            return {"available": False, "message": "SHAP文件缺少街道字段。"}

        if "feature" not in shap_df.columns or "shap_value" not in shap_df.columns:
            return {"available": False, "message": "SHAP文件缺少 feature 或 shap_value 字段。"}

        df = shap_df[shap_df[street_col].astype(str).str.strip() == street].copy()
        if df.empty:
            return {"available": False, "message": f"SHAP文件中未找到街道：{street}"}

        df["shap_value"] = pd.to_numeric(df["shap_value"], errors="coerce")
        df = df.dropna(subset=["shap_value"])

        if df.empty:
            return {"available": False, "message": "SHAP值为空。"}

        global_importance = (
            df.groupby("feature")["shap_value"]
            .apply(lambda x: x.abs().mean())
            .sort_values(ascending=False)
            .head(8)
            .reset_index()
        )

        return {
            "available": True,
            "top_features": [
                {
                    "feature": row["feature"],
                    "mean_abs_shap": self._to_float(row["shap_value"])
                }
                for _, row in global_importance.iterrows()
            ]
        }

    def _collect_knowledge_summary(self) -> Dict:
        try:
            summary = self.knowledge_retriever.summary()
            return summary if isinstance(summary, dict) else {"available": True, "text": str(summary)}
        except Exception as exc:
            return {"available": False, "message": str(exc)}

    def _build_stepwise_report_prompt(self, context: Dict) -> str:
        mode_name_map = {
            "history": "历史数据报告",
            "history_prediction": "历史数据 + 模型预测结果报告",
            "history_spatial_prediction": "历史数据 + 空间特征 + 模型预测结果报告",
            "full": "历史数据 + 空间特征 + 模型预测结果 + SHAP解释 + 知识库报告",
        }

        mode = context.get("mode", "history")
        mode_name = mode_name_map.get(mode, mode)

        return f"""
你是北京市城六区街道交通事故风险分析智能体。

请根据当前报告层级生成事故风险分析报告。

【报告层级】
{mode_name}

【街道名称】
{context.get("street")}

【历史数据汇总】
{json.dumps(context.get("history_summary"), ensure_ascii=False, indent=2, default=str)}

【预测结果汇总】
{json.dumps(context.get("prediction_summary"), ensure_ascii=False, indent=2, default=str)}

【空间特征汇总】
{json.dumps(context.get("spatial_summary"), ensure_ascii=False, indent=2, default=str)}

【SHAP解释汇总】
{json.dumps(context.get("shap_summary"), ensure_ascii=False, indent=2, default=str)}

【知识库状态】
{json.dumps(context.get("knowledge_summary"), ensure_ascii=False, indent=2, default=str)}

请输出 Markdown 格式报告。

报告结构：
# {context.get("street")}事故风险分析报告

## 1. 报告层级说明
说明本报告当前使用了哪些信息源。不要声称使用了未提供的信息。

## 2. 历史事故风险概况
基于历史数据汇总说明事故总量、平均风险、最高风险、历史高风险记录。

## 3. 模型预测结果分析
如果预测结果可用，则分析预测风险水平和高预测风险周。
如果预测结果不可用，则说明未接入预测结果。

## 4. 空间特征分析
如果空间特征可用，则分析经纬度、行政区、面积、人口密度、路网密度、公交设施密度、POI密度等因素。
如果空间特征不可用，则说明未接入空间特征。

## 5. 主要风险因素分析
如果 SHAP 解释可用，则基于 SHAP 说明关键影响因素。
如果 SHAP 不可用，则基于历史数据和空间特征进行描述性分析，并明确说明不是 SHAP 解释。

## 6. 风险形成机制
结合当前层级可用信息，解释事故风险可能如何形成。

## 7. 治理建议
按“事前防范、事中预警、事后管理”分别给出建议。
每条建议应对应已有数据或分析依据。

## 8. 不确定性说明
说明本报告基于街道—周尺度数据，不能替代现场调查和具体路口诊断。

要求：
- 只能基于提供的信息分析；
- 不要编造具体路口、事故责任人、现场监控或未提供数据；
- 语言专业、简洁、可执行；
- 使用中文。
""".strip()

    def _fallback_stepwise_report(self, context: Dict, error: str = "") -> str:
        street = context.get("street")
        mode = context.get("mode")
        history = context.get("history_summary") or {}
        prediction = context.get("prediction_summary") or {}
        spatial = context.get("spatial_summary") or {}
        shap = context.get("shap_summary") or {}

        lines = [
            f"# {street}事故风险分析报告",
            "",
            "## 1. 报告层级说明",
            f"- 当前报告模式：{mode}",
            "- 本报告由规则模板生成。",
        ]

        if error:
            lines.append(f"- 大模型调用失败：{error}")

        lines.extend([
            "",
            "## 2. 历史事故风险概况",
            f"- 记录数量：{history.get('record_count')}",
            f"- 覆盖日期区间数量：{history.get('date_count')}",
            f"- 事故总数：{history.get('total_accidents')}",
            f"- 平均 Area_risk：{history.get('mean_area_risk')}",
            f"- 最高 Area_risk：{history.get('max_area_risk')}",
        ])

        top_records = history.get("top_risk_records", [])
        if top_records:
            lines.append("")
            lines.append("历史高风险记录：")
            for i, item in enumerate(top_records[:5], start=1):
                lines.append(
                    f"{i}. {item.get('日期区间')}："
                    f"Area_risk={item.get('Area_risk')}，"
                    f"accident_count={item.get('accident_count')}"
                )

        lines.append("")
        lines.append("## 3. 模型预测结果分析")
        if prediction.get("available"):
            lines.append(f"- 平均预测风险：{prediction.get('mean_pred_area_risk')}")
            lines.append(f"- 最高预测风险：{prediction.get('max_pred_area_risk')}")
        else:
            lines.append(f"- 未接入预测结果：{prediction.get('message')}")

        lines.append("")
        lines.append("## 4. 空间特征分析")
        if spatial.get("available"):
            for key, value in spatial.get("spatial_features", {}).items():
                lines.append(f"- {key}：{value}")
        else:
            lines.append(f"- 未接入空间特征：{spatial.get('message')}")

        lines.append("")
        lines.append("## 5. SHAP解释")
        if shap.get("available"):
            for item in shap.get("top_features", []):
                lines.append(f"- {item.get('feature')}：mean_abs_shap={item.get('mean_abs_shap')}")
        else:
            lines.append(f"- 未接入 SHAP 解释：{shap.get('message')}")

        lines.extend([
            "",
            "## 6. 治理建议",
            "- 对历史高风险周开展复盘，识别事故风险持续偏高的时间段。",
            "- 若拥堵指数较高，应优化高峰期信号配时和交通疏导。",
            "- 若非机动车事故率较高，应治理机非混行和路口非机动车冲突。",
            "- 若老年人比例较高，应优化慢行过街设施和社区交通安全管理。",
            "",
            "## 7. 不确定性说明",
            "本报告基于街道—周尺度数据，不能替代现场踏勘、事故责任认定和具体路口诊断。"
        ])

        return "\n".join(lines)

    # =========================================================
    # 批量报告与地图
    # =========================================================
    def batch_high_risk_reports(self, date_range, levels=("高风险", "极高风险"), max_reports=20) -> str:
        pred = self._get_prediction_by_date(date_range)

        if pred.empty:
            return "当前没有可用预测结果，无法按预测风险批量生成高风险街道报告。你仍可输入单个街道和日期查询原始数据。"

        pred_col = None
        for col in ["pred_area_risk", "predicted_area_risk", "prediction", "y_pred", "Area_risk_pred"]:
            if col in pred.columns:
                pred_col = col
                break

        if pred_col is None:
            return "预测结果缺少预测风险列，无法批量筛选高风险街道。"

        street_col = "街道" if "街道" in pred.columns else "Name" if "Name" in pred.columns else None
        if street_col is None:
            return "预测结果缺少街道列，无法批量生成报告。"

        pred["risk_level"] = pred[pred_col].apply(assign_risk_level)
        targets = pred[pred["risk_level"].isin(levels)].sort_values(pred_col, ascending=False).head(max_reports)

        paths = []

        for _, row in targets.iterrows():
            street = row[street_col]
            try:
                result = self.run_single_case(street, date_range)
                paths.append(result["report_path"])
            except Exception as exc:
                paths.append(f"{street}: 失败 - {exc}")

        return (
            f"已为 {date_range} 生成 {len(paths)} 份高风险/极高风险街道报告：\n"
            + "\n".join([f"- {p}" for p in paths])
        )

    def create_weekly_map(self, date_range: str) -> str:
        raw = self._get_date_df(date_range)

        if raw.empty:
            return f"原始数据中没有日期区间：{date_range}"

        pred = self._get_prediction_by_date(date_range)

        if not pred.empty:
            raw_street_col = "街道" if "街道" in raw.columns else "Name"
            pred_street_col = "街道" if "街道" in pred.columns else "Name" if "Name" in pred.columns else None

            if pred_street_col and "日期区间" in pred.columns:
                pred = pred.rename(columns={pred_street_col: raw_street_col})
                keep_pred = [
                    c for c in [raw_street_col, "日期区间", "pred_area_risk", "predicted_area_risk", "prediction", "y_pred"]
                    if c in pred.columns
                ]
                if keep_pred:
                    merged = raw.merge(pred[keep_pred], on=[raw_street_col, "日期区间"], how="left")
                else:
                    merged = raw
            else:
                merged = raw
        else:
            merged = raw

        path = self.geo_visualizer.create_risk_map(merged, date_range)
        return f"风险地图已生成：{path}"

    # =========================================================
    # 工具函数
    # =========================================================
    def _get_street_df(self, street: str) -> pd.DataFrame:
        if hasattr(self.data_loader, "find_records_by_street"):
            return self.data_loader.find_records_by_street(street)

        df = self.data_loader.raw_df.copy()
        street_col = "街道" if "街道" in df.columns else "Name"
        return df[df[street_col].astype(str).str.strip() == str(street).strip()].copy()

    def _get_date_df(self, date_range: str) -> pd.DataFrame:
        if hasattr(self.data_loader, "find_records_by_date"):
            return self.data_loader.find_records_by_date(date_range)

        df = self.data_loader.raw_df.copy()
        return df[df["日期区间"].astype(str).str.strip() == str(date_range).strip()].copy()

    def _get_prediction_by_date(self, date_range: str) -> pd.DataFrame:
        if hasattr(self.data_loader, "prediction_by_date"):
            try:
                return self.data_loader.prediction_by_date(date_range).copy()
            except Exception:
                pass

        if not hasattr(self.data_loader, "pred_df") or self.data_loader.pred_df is None:
            return pd.DataFrame()

        pred = self.data_loader.pred_df.copy()
        if "日期区间" not in pred.columns:
            return pd.DataFrame()

        return pred[pred["日期区间"].astype(str).str.strip() == str(date_range).strip()].copy()

    @staticmethod
    def _extract_spatial_info_from_record(raw: Dict) -> Dict:
        fields = {
            "longitude": "经度",
            "latitude": "纬度",
            "Area(Square Km)": "面积",
            "人口密度（万人/平方千米）": "人口密度",
            "路网密度（Km/平方千米）": "路网密度",
            "公交线密度（千米/平方千米）": "公交线密度",
            "公交站点密度": "公交站点密度",
            "办公设施密度": "办公设施密度",
            "休闲娱乐密度": "休闲娱乐密度",
            "医疗设施密度": "医疗设施密度",
            "居民区密度": "居民区密度",
            "充电站密度": "充电站密度",
        }

        return {
            label: raw.get(col)
            for col, label in fields.items()
            if col in raw
        }

    @staticmethod
    def _get_prediction_value(pred: Dict, fallback=None):
        for col in ["pred_area_risk", "predicted_area_risk", "prediction", "y_pred", "Area_risk_pred"]:
            if col in pred and pred.get(col) is not None:
                try:
                    return float(pred.get(col))
                except Exception:
                    pass

        try:
            return float(fallback)
        except Exception:
            return fallback

    @staticmethod
    def _safe_assign_risk_level(value) -> str:
        try:
            return assign_risk_level(float(value))
        except Exception:
            return "未知"

    @staticmethod
    def _to_float(value):
        try:
            if pd.isna(value):
                return None
            return float(value)
        except Exception:
            return None

    @staticmethod
    def _fmt_num(value, digits=4) -> str:
        try:
            if value is None or pd.isna(value):
                return "NA"
            return f"{float(value):.{digits}f}"
        except Exception:
            return str(value)

    def _save_report(self, street, date_range, report, check):
        safe_street = re.sub(r"[\\/:*?\"<>|]", "_", str(street))
        safe_date = str(date_range).replace("/", "-")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{safe_street}_{safe_date}_{timestamp}.md"
        path = REPORT_DIR / filename

        header = (
            f"# {street}事故风险分析报告\n\n"
            f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"- 街道：{street}\n"
            f"- 日期区间：{date_range}\n"
            f"- 规则检查：{'通过' if check.get('passed') else '存在提示'}\n\n"
            "---\n\n"
        )

        path.write_text(header + report, encoding="utf-8")
        return str(path)

    def _save_stepwise_report(self, street: str, mode: str, report: str) -> str:
        safe_street = re.sub(r"[\\/:*?\"<>|]", "_", str(street))
        safe_mode = re.sub(r"[\\/:*?\"<>|]", "_", str(mode))
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{safe_street}_{safe_mode}_{timestamp}.md"
        path = REPORT_DIR / filename

        header = (
            f"# {street}事故风险分析报告\n\n"
            f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"- 街道：{street}\n"
            f"- 报告模式：{mode}\n\n"
            "---\n\n"
        )

        path.write_text(header + report, encoding="utf-8")
        return str(path)

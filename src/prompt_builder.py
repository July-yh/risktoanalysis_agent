import json


class PromptBuilder:
    """
    事故风险报告 Prompt 构造器。
    负责把原始数据、模型预测结果、SHAP 解释结果、知识库结果组织成大模型可理解的提示词。
    """

    def build_prompt(self, context: dict) -> str:
        """
        构造事故风险分析报告 Prompt。
        """

        return f"""
你是北京市城六区街道交通事故风险分析智能体。

你需要基于以下信息生成一份街道事故风险分析报告。
请严格基于输入信息分析，不要编造具体路口、事故责任人、事故现场监控、执法结论等未提供的信息。

【基础信息】
{json.dumps(context.get("basic_info", {}), ensure_ascii=False, indent=2)}

【街道原始数据】
{json.dumps(context.get("raw_record", {}), ensure_ascii=False, indent=2)}

【空间信息】
{json.dumps(context.get("spatial_info", {}), ensure_ascii=False, indent=2)}

【MSABGWRF 模型预测结果】
{json.dumps(context.get("model_result", {}), ensure_ascii=False, indent=2)}

【SHAP 主要风险因子】
{json.dumps(context.get("top_shap_factors", []), ensure_ascii=False, indent=2)}

【风险因子知识库检索结果】
{json.dumps(context.get("retrieved_knowledge", []), ensure_ascii=False, indent=2)}

请输出 Markdown 格式的《街道事故风险分析报告》，必须包含以下部分：

# 街道事故风险分析报告

## 1. 基本信息
说明街道、行政区、日期区间、经纬度等基础信息。

## 2. 风险判断
说明 Area_risk 或预测 Area_risk、风险等级。
如果存在 MSABGWRF 预测结果，请说明该判断来自模型预测。
如果预测结果缺失，请说明当前判断主要依据原始数据中的 Area_risk。

## 3. 空间特征分析
结合经纬度、所属行政区、面积、人口密度、路网密度、公交线密度、公交站点密度、办公设施密度、医疗设施密度、充电站密度等空间或建成环境变量进行分析。
注意：如果没有提供邻接街道、街道边界或具体路口信息，不要编造邻近关系和具体路口名称。

## 4. 主要风险因子
优先基于 SHAP 主要风险因子进行解释。
如果 SHAP 结果缺失，则基于原始数据中的高风险相关变量进行描述性分析，并明确说明“未接入 SHAP 解释结果”。

## 5. 风险形成机制
结合交通运行、空间建成环境、天气环境、人群结构和事故类型结构解释风险形成机制。

## 6. 事前防范建议
每条建议都应尽量对应一个风险因子，例如拥堵指数、路网密度、非机动车事故率、老年人比例、降雨量等。

## 7. 事中预警建议
给出适合交通管理部门在风险时段进行监测和预警的措施。

## 8. 事后管理建议
给出适合事故复盘、设施优化、交通组织调整和治理闭环的建议。

## 9. 重点监测指标
列出后续应重点监测的指标。

## 10. 不确定性说明
说明本报告基于街道—周尺度数据，不能替代现场勘查、事故责任认定和专业交通工程诊断。

要求：
- 使用中文；
- 语言面向交通管理部门；
- 建议具体、可执行；
- 不要编造没有提供的数据；
- 不要输出 JSON；
- 只输出报告正文。
""".strip()

    # 兼容其他模块可能调用的旧方法名
    def build(self, context: dict) -> str:
        return self.build_prompt(context)

    def create_prompt(self, context: dict) -> str:
        return self.build_prompt(context)
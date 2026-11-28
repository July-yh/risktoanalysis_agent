import re
from src.accident_agent import AccidentRiskAgent
DATE_PATTERN = r"\d{4}-\d{2}-\d{2}~\d{4}-\d{2}-\d{2}"
def print_welcome():
    print("\n" + "=" * 70)
    print("=== 北京市城六区街道事故风险分析智能体已就绪 ===")
    print("输入 'quit' 退出；输入 'help' 查看示例；输入 'info' 查看数据状态")
    print("示例：东华门街道 2020-11-01~2020-11-07")
    print("报告：生成东华门街道在2020-11-01~2020-11-07的事故风险报告")
    print("=" * 70)
def help_text() -> str:
    return """
示例输入：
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
def split_multi_items(text: str) -> list:
    """按中文顿号、中文逗号、英文逗号切分输入。"""
    return [item.strip() for item in re.split(r"[、,，]", text) if item.strip()]
def clean_report_prefix(text: str) -> str:
    remove_words = [
        "结合历史数据空间特征及预测结果",
        "结合历史数据、空间特征及预测结果",
        "结合历史数据空间信息及预测结果",
        "结合历史数据及预测结果",
        "结合历史数据和预测结果",
        "结合历史数据",
        "结合空间特征以及模型预测结果",
        "结合空间信息以及模型预测结果",
        "结合空间特征及预测结果",
        "结合空间信息及预测结果",
        "结合空间特征",
        "结合空间信息",
        "结合模型预测结果",
        "结合预测结果",
        "请生成",
        "生成",
        "完整",
        "请",
    ]
    result = text.strip()
    for word in remove_words:
        result = result.replace(word, "")

    return result.strip()
def detect_stepwise_mode(user_input: str) -> str:
    """
    识别阶梯式报告层级。
    """
    text = user_input.strip()

    if "历史数据" in text and "预测结果" not in text and "空间" not in text and "完整" not in text:
        return "history"
    if "历史数据" in text and "预测结果" in text and "空间" not in text:
        return "history_prediction"
    if "历史数据" in text and "预测结果" in text and "空间" in text:
        return "history_spatial_prediction"
    if "完整" in text or "SHAP" in text or "知识库" in text:
        return "full"
    return "full"

def process_user_input(agent: AccidentRiskAgent, user_input: str) -> str:
    """
    多模式输入解析与任务调度。
    每个输入只进入一个分支，避免重复输出“输入不完整”。
    """
    user_input = user_input.strip()

    if not user_input:
        return "⚠️ 输入为空。请输入 help 查看示例。"

    lower_input = user_input.lower()
    # 0. 退出 / 帮助 / 状态
    if lower_input in {"quit", "exit", "退出"}:
        return "__EXIT__"
    if lower_input in {"help", "帮助"}:
        return help_text()
    if lower_input in {"info", "状态"}:
        return agent.info()
    # 1. 地图请求
    if any(key in user_input for key in ["地图", "绘图", "画", "可视化"]):
        date_match = re.search(DATE_PATTERN, user_input)
        if not date_match:
            return "⚠️ 请提供日期区间，例如：画 2020-11-01~2020-11-07 的风险地图。"
        date_range = date_match.group(0)
        try:
            return agent.create_weekly_map(date_range)
        except Exception as exc:
            return f"❌ 风险地图生成失败：{exc}"

    # 2. 批量报告
    if any(key in user_input for key in ["批量", "全部", "高风险街道报告"]):
        date_match = re.search(DATE_PATTERN, user_input)
        if not date_match:
            return "⚠️ 请提供日期区间，例如：批量生成 2020-11-01~2020-11-07 的高风险街道报告。"

        date_range = date_match.group(0)
        try:
            return agent.batch_high_risk_reports(date_range)
        except Exception as exc:
            return f"❌ 批量报告生成失败：{exc}"
    if "事故风险报告" in user_input and not re.search(DATE_PATTERN, user_input):
        try:
            mode = detect_stepwise_mode(user_input)

            match = re.search(r"生成(.+?)的事故风险报告", user_input)
            if not match:
                return "⚠️ 未识别到街道名称。示例：结合历史数据生成东华门街道的事故风险报告"

            street = clean_report_prefix(match.group(1))

            if not street:
                return "⚠️ 未识别到街道名称。示例：结合历史数据生成东华门街道的事故风险报告"

            # 如果用户输入的是行政区，也允许生成行政区整体分析
            if street in agent.data_loader.available_districts():
                return agent.analyze_district_overall(street)

            if not agent.data_loader.has_street(street):
                return (
                    f"⚠️ 未找到街道：{street}\n"
                    f"可用街道示例：{agent.data_loader.available_streets()[:10]}"
                )

            return agent.generate_stepwise_street_report(street, mode=mode)

        except Exception as exc:
            return f"❌ 阶梯式报告生成失败：{exc}"

    if "事故风险报告" in user_input and re.search(DATE_PATTERN, user_input):
        try:
            match = re.search(
                rf"(.+?)在({DATE_PATTERN})的事故风险报告",
                user_input
            )

            if not match:
                return "⚠️ 输入格式错误，请参考：生成东华门街道在2020-11-01~2020-11-07的事故风险报告"

            street_part = clean_report_prefix(match.group(1))
            date_range = match.group(2).strip()

            streets = split_multi_items(street_part)

            if not streets:
                return "⚠️ 未识别到街道名称。"

            reports = []
            for street in streets:
                if not agent.data_loader.has_street(street):
                    reports.append(f"⚠️ 未找到街道：{street}")
                    continue

                try:
                    result = agent.generate_report(street, date_range)
                    reports.append(result["report"])
                except Exception as exc:
                    reports.append(f"❌ {street} {date_range} 报告生成失败：{exc}")

            return "\n\n".join(reports)

        except Exception as exc:
            return f"❌ 生成报告失败：{exc}"

    # 5. 仅输入日期区间
    # 示例：2020-11-01~2020-11-07
    if re.fullmatch(DATE_PATTERN, user_input):
        try:
            return agent.analyze_date_range(user_input)
        except Exception as exc:
            return f"❌ 日期区间分析失败：{exc}"

    # 6. 输入街道 + 日期区间，输出原始数据
    # 示例：东华门街道 2020-11-01~2020-11-07
    match = re.fullmatch(rf"(.+?)\s+({DATE_PATTERN})", user_input)
    if match:
        street = match.group(1).strip()
        date_range = match.group(2).strip()

        if not agent.data_loader.has_street(street):
            return (
                f"⚠️ 未找到街道：{street}\n"
                f"可用街道示例：{agent.data_loader.available_streets()[:10]}"
            )

        try:
            return agent.describe_raw_record(street, date_range)
        except Exception as exc:
            return f"❌ 原始数据查询失败：{exc}"

    # 7. 多街道对比
    # 示例：东华门街道、什刹海街道
    if any(sep in user_input for sep in ["、", ",", "，"]):
        items = split_multi_items(user_input)

        if not items:
            return "⚠️ 未识别到有效街道名称。"

        missing = [item for item in items if not agent.data_loader.has_street(item)]
        if missing:
            return (
                f"⚠️ 以下街道未找到：{missing}\n"
                f"可用街道示例：{agent.data_loader.available_streets()[:10]}"
            )

        try:
            return agent.compare_streets(items)
        except Exception as exc:
            return f"❌ 多街道对比分析失败：{exc}"

    # 8. 单街道全时期分析
    # 示例：东华门街道
    if agent.data_loader.has_street(user_input):
        try:
            return agent.analyze_street_overall(user_input)
        except Exception as exc:
            return f"❌ 街道整体分析失败：{exc}"

    # 9. 行政区全时期分析
    # 示例：海淀区
    if user_input in agent.data_loader.available_districts():
        try:
            return agent.analyze_district_overall(user_input)
        except Exception as exc:
            return f"❌ 行政区整体分析失败：{exc}"

    # 10. 其他普通问题：转给 agent.ask，让其尝试自由对话
    try:
        return agent.ask(user_input)
    except Exception as exc:
        return (
            "⚠️ 未识别输入。你可以输入：\n"
            "- 东华门街道\n"
            "- 海淀区\n"
            "- 2020-11-01~2020-11-07\n"
            "- 东华门街道 2020-11-01~2020-11-07\n"
            "- 东华门街道、什刹海街道\n"
            "- 生成东华门街道在2020-11-01~2020-11-07的事故风险报告\n"
            "- 结合历史数据生成东华门街道的事故风险报告\n\n"
            f"自由对话调用失败：{exc}"
        )


def main():
    agent = AccidentRiskAgent()
    print_welcome()

    while True:
        try:
            user_input = input("\n👤 你：").strip()
        except KeyboardInterrupt:
            print("\n👋 已退出。")
            break

        result = process_user_input(agent, user_input)

        if result == "__EXIT__":
            print("👋 再见！")
            break

        if result:
            print("\n" + result)


if __name__ == "__main__":
    main()
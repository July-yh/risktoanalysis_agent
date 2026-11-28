class ReportChecker:
    """简单规则校验：检查报告是否引用了 SHAP 因子，是否出现高风险幻觉词。"""

    FORBIDDEN_PATTERNS = [
        "现场监控显示",
        "警方认定",
        "事故责任人",
        "肇事司机",
        "具体路口发生",
        "经现场勘查确认",
    ]

    @classmethod
    def check(cls, report, shap_factors):
        issues = []
        factor_names = [str(item["feature"]) for item in shap_factors]
        mentioned = [f for f in factor_names if f in report]

        if factor_names and not mentioned:
            issues.append("报告未提及任何 SHAP 主要风险因子。")

        for pattern in cls.FORBIDDEN_PATTERNS:
            if pattern in report:
                issues.append(f"报告可能包含未提供依据的信息：{pattern}")

        return {
            "passed": len(issues) == 0,
            "mentioned_factors": mentioned,
            "issues": issues,
        }

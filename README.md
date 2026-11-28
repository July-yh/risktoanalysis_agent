# 城市交通事故风险分析智能体

Urban Traffic Crash Risk Analysis Agent

本项目使用街道级历史风险、空间邻接和离线模型结果，为交通安全分析提供地图、证据报告和治理建议。项目是面向北京街道历史数据的研究原型，预测与 SHAP 结果由离线程序生成。

- [app.py](app.py) 提供 Streamlit 页面，包括风险图、历史趋势、预测、SHAP 和邻域证据。
- [execute.py](execute.py) 提供命令行入口。[src/](src/) 实现数据加载、风险分析、空间证据、知识匹配和报告校验。
- [docs/](docs/) 说明系统架构、数据接口和功能边界。[治理知识原型](files/KNOWLEDGE/risk_factor_knowledge.json) 收录待审查的通用建议。

## 安装与运行

```sh
python -m pip install -r requirements.txt
python -m pytest -q
```

未准备本地数据时，测试只运行独立于研究数据的用例。配置完整数据与模型产物后，同一命令会运行集成测试。

准备有权使用的历史数据和离线模型产物后，运行：

```sh
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8517
python execute.py
```

在浏览器打开 [本地应用](http://127.0.0.1:8517/)。可选 LLM 配置由 [.env.example](.env.example) 提供模板，密钥保存在本地 `.env`。网页中的证据问答采用确定性路由。

## 本地数据

将经授权的街道历史面板放在 `files/DATA/Beijing.csv`，并把 `all_streets_merged.geojson` 和 `street_adjacency_edges.csv` 放在 `files/DATA/GEOSION/topology_output/`。将 `next_period_forecasts.xlsx`、`rolling_holdout_predictions.xlsx`、`spatial_weighted_shap.xlsx`、`street_results.xlsx` 和 `overall_metrics.xlsx` 放在 `model_assets/`，也可用 `MODEL_RESULTS_DIR` 指定产物目录。字段说明见[数据与模型接口](docs/03_数据与模型接口.md)。

本仓库提供源码和测试。原始研究数据、街道空间文件和离线模型产物由使用者在本地提供。模型训练依赖见 [MSABGWRF](https://github.com/July-yh/MSABGWRF)。

![交通风险决策智能体架构图](docs/交通风险决策智能体架构图.png)

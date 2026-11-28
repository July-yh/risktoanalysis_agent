# 空间证据链与LLM约束

## 要解决的问题

现有做法把边界或邻接数据直接写进Prompt，容易出现四类失败：

1. LLM忽略邻接关系，只做普通属性解释。
2. LLM编造邻居、排名、风险值或传播路径。
3. 结论没有可回溯的计算依据。
4. 地图和文字报告使用不同逻辑，空间联系显得薄弱。

## 基本原则

LLM不负责计算空间关系。Python空间服务先产生结构化事实，LLM只解释这些事实。没有证据的空间结论不得生成。

## 空间分析服务输出

每次街道分析生成一个 `SpatialEvidencePacket`：

```text
entity_id
district
street_name
period
direct_neighbors[]
degree_centrality
betweenness_centrality
local_risk
neighbor_weighted_risk
spillover_pressure
quadrant
top_contributing_neighbors[]
evidence_ids[]
source_files[]
calculation_version
```

邻域压力第一版采用可解释公式：

```text
neighbor_weighted_risk(i) = sum(w_ij * risk_j) / sum(w_ij)
```

其中 `w_ij` 先使用是否邻接或共享边界长度归一化。若以后取得可靠交通流，再增加交通流权重，不能凭空设定。

## 证据ID

不同类型统一编号：

- `H-*`：历史数据证据。
- `M-*`：模型预测或模型质量证据。
- `X-*`：SHAP解释证据。
- `S-*`：空间关系与空间计算证据。
- `K-*`：知识库机制和治理建议证据。

示例：

```text
东华门街道本期风险为3.01 [H-001]；其邻域加权风险为1.84 [S-003]，
因此属于“本地高风险—邻域中风险”类型 [S-004]。
```

## 防止LLM编造

1. Prompt只提供证据包，不把全量CSV交给LLM自由推断。
2. 要求每个带数字或空间关系的结论引用证据ID。
3. 报告生成后提取全部数字，与证据包数字白名单核对。
4. 检查报告中的街道名称是否属于当前实体或已计算邻居。
5. 出现“最高、最低、相邻、传播、增长”等词时，必须存在对应证据类型。
6. 检查失败时不直接保存正式报告，先使用规则模板或标记待审核。

## 加强空间联系的表达

每个报告至少回答：

1. 当前街道自身风险怎样？
2. 它与哪些街道直接相邻？
3. 邻域风险压力高不高？
4. 它是局部风险源、受外溢影响区域，还是低风险缓冲区？
5. 哪些邻居对空间压力贡献最大？
6. 治理应以本地干预为主，还是需要跨街道协同？

地图、分析卡片和报告必须读取同一个 `SpatialEvidencePacket`，这是空间证据强度的核心保障。

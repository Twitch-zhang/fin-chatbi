# Fin-ChatBI v3：企业级金融智能问数与定量归因系统（含 MCP Stdio + PTC 动态计算 + Context/Token 治理）

针对企业级/金融级智能问数的 **7 大核心工程深水区** 进行全栈重构与深度落地的生产级参考实现。内置多表星型金融数仓与持久化治理库（SQLite），**无需外部 API Key 即可离线复现全链路编译、跨进程 MCP Stdio 通信、PTC 动态代码生成与多轮报错自修复、递归 AST 脱敏与拦截、多算法沙箱归因及 70 题四组架构消融实验**，并原生支持接入 OpenAI / Qwen / DeepSeek / vLLM 大小模型分层路由。

---

## 六大核心工程深度亮点（面试 Code Review 核心看点）

### 1. 图语义引擎：多事实表防 Fan-out 对称预聚合 + 时间智能编译器
- **代码位置**：[join_graph.py](app/semantic/join_graph.py)、[compiler.py](app/semantic/compiler.py)
- **解决痛点**：星型模型中 `dim_corp_customer (1)` 同时关联 `fact_corp_deposit_acct (N=2)` 与 `fact_corp_loan_contract (M=3)` 时，直接 `JOIN` 会产生 `N×M` 笛卡尔扇出导致金额膨胀 2~3 倍。
- **工程实现**：`SemanticJoinGraph` 通过 BFS 寻路并自动检测多 `ONE_TO_MANY` 汇聚陷阱（Chasm/Fan-out Trap），由编译器自动生成 **Symmetric Pre-Aggregated Multi-CTE**（各事实表先按共享维表粒度独立预聚合，再向维表左连接对齐）；同时内置 **YoY（同比）、MoM（环比）、YTD（较年初）、Rolling 7D（SQL 窗口函数移动平均）** 自动 CTE 编译与比率指标强制 `SUM(分子)/SUM(分母)` 编译。

### 2. 标准 JSON-RPC 2.0 MCP 协议层 + 双引擎混合语义 NLU
- **代码位置**：[protocol.py](app/mcp/protocol.py)、[grounding.py](app/semantic/grounding.py)
- **工程实现**：完整实现 MCP `initialize`、`tools/list`、`tools/call` JSON-RPC 2.0 服务端与零依赖递归 **JSON Schema Draft-07 校验器**；前置语义对齐融合 **LLM Structured JSON Output + BM25/TF-IDF RRF 混合语义检索 + 金融确定性日历引擎 + 多口径主动反问消歧**。

### 3. 工业级递归 SQL AST 零信任安全与查询代价护栏
- **代码位置**：[sql_guard.py](app/security/sql_guard.py)
- **四大硬防线**：
  1. **全深度递归 RLS 注入**：穿透 `WITH` 多层 CTE、`FROM (SELECT ...)` 派生子查询、`WHERE IN (SELECT ...)`、`UNION ALL` 所有分支及多表 `JOIN` 别名，按物理表别名精准注入 `(原条件) AND alias.org_id IN (...)`，彻底封死 `OR 1=1` 与联合查询越权；
  2. **基于角色的列级动态脱敏改写（Dynamic Column Masking）**：普通角色访问 `cust_name`/`id_card`/`phone` 硬阻断；合规审计专员角色（`COMPLIANCE_AUDITOR`）在 AST 层自动将裸列改写为 `SUBSTR(...) || '****'` 脱敏掩码表达式；
  3. **静态 OLAP 代价护栏**：静态阻断物理表 `CROSS JOIN` / 隐式逗号笛卡尔积，以及大分区事实表缺失分区键（`biz_date`/`month_id`）的全表扫描；
  4. **只读强约束与外层 `LIMIT` 硬封顶**。

### 4. 循环自愈 StateGraph Data Agent + 三大金融定量归因算法库
- **代码位置**：[state_graph.py](app/engines/state_graph.py)、[financial_algorithms.py](app/analytics/financial_algorithms.py)、[l3_agent_engine.py](app/engines/l3_agent_engine.py)
- **状态机闭环**：`planner -> parallel_fetcher (线程池并发受控取数) -> sandbox_analyzer (隔离 Python 子进程) -> report_drafter -> fact_check_critic`；**当 Critic 检测到报告存在任何未溯源数字时，自动沿条件边携带反馈打回重写（有界自愈闭环）**。
- **三大定量算法**：
  - **Adtributor 多维根因定位**：联合计算解释力（Explanatory Power）与 **Jensen-Shannon 散度惊奇度（JS Divergence Surprise）**；
  - **LMDI 对数平均迪氏指数法**：对公贷款利息收入变动的**规模效应 vs 利率效应零残差分解**（量化 LPR 降息背景下的“以量补价”）；
  - **Rolling Local-Median Z-Score + IQR 时序异动检测**：在连续 37 天日序列上自动捕获异常结算尖峰。

### 5. 65 题分级金融 Benchmark + 规范化 ResultSet 等价评测 + 四组架构消融实验
- **代码位置**：[result_comparator.py](eval/result_comparator.py)、[benchmark_cases.py](eval/benchmark_cases.py)、[ablation_study.py](eval/ablation_study.py)
- **实证说服力**：实现列名无关、浮点容差、有序/多重集自适应的规范化 ResultSet 数学等价评测器；一键运行 **4 组架构对照消融实验**（`Naive Text-to-SQL` $\rightarrow$ `+3-Way RAG & AST Guard` $\rightarrow$ `+L1 JoinGraph & MCP` $\rightarrow$ `Full Fin-ChatBI v2`），用真实 SQL 执行数据实证每一层架构带来的准确率跃升。

### 6. SQLite 持久化治理底座 + OpenTelemetry Span 追踪 + 可视化白盒工作台
- **代码位置**：[persistence.py](app/storage/persistence.py)、[tracer.py](app/observability/tracer.py)、[index.html](app/web/index.html)
- **生产设施**：多轮会话上下文、含 Span 耗时的合规审计日志、以及 `PENDING -> APPROVED` Bad Case 飞轮队列全部持久化落库（重启不丢状态）；FastAPI 根路径 `/` 直接提供可视化金融问数工作台（支持切换 SSO 角色对比脱敏与拦截、点选反问卡片、展开查看 AST 改写前后 SQL 与 Span 耗时条）。

---

## 快速验证命令

```bash
cd /Users/zhang/interview_workspace/fin-chatbi

# 1. 运行 9 大深度工程场景端到端演示（含 Fan-out 膨胀实证对比、动态脱敏、LMDI/Adtributor/Z-Score）
python3 demo.py

# 2. 运行 65 道分级金融 Golden Benchmark 评测
python3 eval/run_eval.py

# 3. 运行 4 组架构对照消融实验（面试核心实证数据表）
python3 eval/ablation_study.py

# 4. 运行全套 pytest 自动化测试
pytest -v

# 5. 启动可视化白盒 Web 工作台与 FastAPI 服务（浏览器打开 http://127.0.0.1:8000）
uvicorn app.api.server:app --reload --port 8000
```

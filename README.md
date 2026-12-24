# 面向课程资料问答的轻量级 RAG 与工具调用助手

本项目是本科生学期论文《面向课程资料问答的轻量级 RAG 与工具调用助手设计与实验分析》的配套开源实现。它摒弃了臃肿的重型框架，全部核心链路用可读性强的原生 Python 构建，可在普通笔记本 CPU 上直接运行，支持**多格式文档入库清洗、BM25/向量/混合检索、最小可行工具集（Skill 路由封装）、引用校验与拒答门控、以及一键单变量对照实验与 Pandas 图表汇总**。

> **诚实说明**：仓库自带的 `data/sample_docs/` 与 `data/eval_questions_demo.csv` 仅用于**代码链路烟雾测试与课堂快速演示**；仓库本身不包含任何虚构的论文实验数据。正式论文表格与图表需由使用者放入真实课程资料、配置 `.env` 后本地实跑生成。

---

## 一、核心架构与文件结构

```text
course-rag-assistant/
├── src/
│   ├── config.py            # 路径、模型、阈值与公式3权重配置（读取 .env）
│   ├── ingest.py            # PDF/TXT/MD 解析、页眉页脚去噪、代码块保护滑窗分块与质检报告
│   ├── retriever.py         # BM25（rank-bm25/纯Python兜底）+ 向量（BGE/API/离线TF-IDF）+ 混合检索
│   ├── tools.py             # 3 个最小工具函数 + 参数校验 + CSV 目录白名单防越界 + 统一返回字典
│   ├── skill_router.py      # 轻型 Agent 意图路由、单轮最多2次工具调用硬上限、正则引用校验
│   ├── prompts.py           # P0 / P1 / P2 三个递进式提示词模板
│   └── llm_client.py        # OpenAI 兼容 API 调用封装 + 离线烟雾测试摘录后端
├── scripts/
│   ├── build_kb.py          # 离线建库并导出 chunks.csv 与 ingest_qc_report.csv
│   ├── demo_cli.py          # 交互式/单句问答演示 CLI（打印路由、证据、得分、引用校验）
│   ├── calibrate_threshold.py # 开发集余弦相似度正负样本分布与拒答阈值校准
│   ├── run_eval.py          # 批量运行 G1~G6 与 E-P0~E-P2+T 对照实验，导出原始日志与盲审表
│   └── analyze_results.py   # Pandas 汇总表、公式3综合得分核算及 matplotlib 对比图
├── data/
│   ├── docs/                # 放置本人真实课程 PDF/MD/TXT（已被 .gitignore 排除）
│   ├── sample_docs/         # 3 份原创简明示例笔记（仅作流程演示）
│   ├── eval_questions_demo.csv     # 10 题示例测试集（覆盖 5 类，用于烟雾测试）
│   └── eval_questions_template.csv # 空白测试题模板（供扩展 40~60 题真实评测）
└── tests/test_core.py       # 基础单元测试（切分、工具边界校验、路径穿越拦截、引用校验）

```

---

## 二、快速上手（普通 Windows 笔记本）

### 1. 安装环境

双击运行 `setup_windows.bat`，或在终端执行：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

```

### 2. 零联网烟雾测试（无 API Key 也能演示给老师看）

```bash
# 运行单元测试
python -m unittest discover -s tests -v

# 用示例笔记启动单句演示
python scripts/demo_cli.py --backend offline --docs-dir data/sample_docs --query "Python里浅拷贝和深拷贝有什么核心区别？"

# 跑通全流程对照实验与图表汇总（产物输出到 outputs/，带 [离线烟雾测试] 标记）
python scripts/run_eval.py --backend offline --docs-dir data/sample_docs --questions data/eval_questions_demo.csv --suite all
python scripts/analyze_results.py

```

### 3. 接入真实课程资料与大模型 API

1. 将 `.env.example` 复制为 `.env`，填入你自己的 OpenAI 兼容接口密钥（如阿里云百炼、DeepSeek、OpenAI 或本地 Ollama）；**切勿将 `.env` 提交到 GitHub**。
2. 将课程 PDF/TXT/MD 放入 `data/docs/`。
3. 离线建库并查看质检报告：
```bash
python scripts/build_kb.py --docs-dir data/docs --chunk-size 400 --overlap 60 --embed-backend api

```


（若已安装 `sentence-transformers`，将 `--embed-backend` 设为 `local_bge` 可本地免费调用 `BAAI/bge-small-zh-v1.5`。）
4. 编写你的真实评测集 `data/eval_questions_real.csv`（参考 `eval_questions_template.csv`），先校准拒答阈值：
```bash
python scripts/calibrate_threshold.py --docs-dir data/docs --questions data/eval_questions_real.csv --mode hybrid

```


把参考阈值按检索模式填回 `.env` 的 `SIM_THRESHOLD_VECTOR`、`SIM_THRESHOLD_TFIDF` 或 `SIM_THRESHOLD_BM25` 后，执行正式对照实验。BM25 使用原始 BM25 分数，不能套用余弦相似度阈值；未安装 `rank-bm25` 时，纯 Python 后备实现单独使用 `SIM_THRESHOLD_BM25_BUILTIN`。如果校准集正负分数重叠，脚本会提示没有单一阈值能完全分开：

低分查询若含有可识别的函数名或代码标识符，且检索证据片段中有完整匹配，门控会把这个精确命中作为补充依据，并在日志备注中说明。

`--backend offline` 使用固定摘录后端，只检查链路；不会调用模型 API，Token 与 API 费用记为 0，也不代表真实模型的答案质量或生成耗时。

```bash
python scripts/run_eval.py --backend api --docs-dir data/docs --questions data/eval_questions_real.csv --suite exp1
python scripts/run_eval.py --backend api --docs-dir data/docs --questions data/eval_questions_real.csv --suite exp2 --best-chunk 400 --best-overlap 60

```


5. 打开 `outputs/manual_review.csv` 盲审打分（`human_correctness`、`human_faithfulness`、`human_refusal_ok`、`error_type`），再执行汇总与画图：
```bash
python scripts/analyze_results.py

```


输出的 `summary_metrics.csv` 与 PNG 图表可直接核对并填入论文表 3-1、表 4-3、表 4-4 和图 4-1~4-3。

---

## 三、三个最小可行工具说明（对应论文表 2-2）

所有工具统一返回 `{"status": "ok"|"error", "data": ..., "error_msg": ...}`，并经 `src/skill_router.py` 强制限制单轮最多调用 **2 次**。

| 工具名 | 作用 | 主要安全/校验措施 |
| --- | --- | --- |
| `search_course_kb(query, top_k=3, mode="hybrid")` | 课程知识库检索 | 校验非空 query、`top_k ∈ [1, 8]`、`mode ∈ {vector, bm25, hybrid}` |
| `lookup_exact_term(term, max_hits=5)` | 函数名/报错码精确扫描 | 大小写不敏感字面匹配，`max_hits` 截断上限 |
| `summarize_eval_csv(csv_path, group_by)` | 本地评测日志描述性统计 | **路径白名单校验**（仅限 `outputs/` 与 `data/`），拦截 `../` 越界与非 `.csv` 文件 |

---

## 四、工具使用与开源声明

* 外部依赖：`numpy`、`pandas`、`matplotlib`、`scikit-learn`、`pypdf`、`rank-bm25`、`jieba`、`python-dotenv`、`openai`（可选：`sentence-transformers`、`faiss-cpu`）。
* 协议：MIT License。
* AI 辅助说明：本项目工程骨架与部分样板代码在编写过程中使用了 AI 编程助手辅助整理，核心参数、实验设计及最终运行日志均由使用者本地核查复现。


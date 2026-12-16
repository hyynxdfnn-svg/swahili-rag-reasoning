# KilimoRAG：面向低资源语言的检索增强推理系统

> 《人工智能》课程期末课程论文配套代码 · 研究主线 C（系统/应用型）  
> 斯瓦希里语农业问答 · A*/MCTS 路径搜索 · 特征校准 · FastAPI + 原生 Web 前端

**GitHub 仓库**：https://github.com/fangzidong/swahili-rag-reasoning  
（若你的 GitHub 用户名不同，请将仓库推送至自己的账号后替换此链接；论文封面与附录同步替换即可。）

---

## 1. 项目简介

低资源语言（如斯瓦希里语）的农业问答同时面临两个困难：**词项失配**（同义表达、英文借词、拼写变体多）与**多跳推理**（答案分散在“作物—灾害—措施—资源/效果”的知识链路上）。KilimoRAG 以自建的斯瓦希里语农业知识图谱 SwahiliAgri-KG（46 个实体、102 条三元组、5 类关系）为知识源，实现了完整的检索增强推理流水线：

1. **实体链接**：最长别名匹配（斯瓦希里语 / 英文借词 / 中文）+ 编辑相似度模糊匹配；
2. **意图识别**：线索词规则判定目标答案类型（土壤 / 措施 / 资源 / 效果）与期望关系；
3. **混合检索**：Okapi BM25 + 词级 TF-IDF + 字符 4-gram TF-IDF，缓解黏着形态与 OOV；
4. **路径搜索**：
   - **A\***：语义边代价 + 类型图剩余跳数启发式，毫秒级返回 Top-K 路径；
   - **MCTS**：UCT 选择、语义启发式 rollout、复合奖励回传（语义对齐 + 实体覆盖 + BM25 + 类型/关系匹配 − 长度惩罚）；
5. **特征校准**：15 维路径特征 → L2 正则逻辑回归（Platt 缩放），输出可比较的答案置信度；
6. **系统实现**：FastAPI 后端（REST 接口 + 静态前端托管）与单页前端（答案、中文对照、推理路径、候选排序、特征贡献、检索证据）；
7. **评测**：规范测试集、同义改写集、英文借词/拼写噪声集，对比实验 + 参数敏感性 + 人工抽检。

## 2. 目录结构

```text
swahili-rag-reasoning/
├── backend/app.py                 # FastAPI 服务与接口
├── frontend/                      # 原生 HTML/CSS/JS 单页应用
│   ├── index.html
│   ├── style.css
│   └── app.js
├── src/                           # 核心算法库
│   ├── kg.py                      # 知识图谱加载、三元组文本化、类型图
│   ├── text.py                    # 分词、BM25、字符 n-gram TF-IDF
│   ├── retrieval.py               # 检索器封装
│   ├── linker.py                  # 实体链接与意图识别
│   ├── search.py                  # A* 与 MCTS(UCT)
│   ├── calibration.py             # 特征工程、逻辑回归校准、ECE
│   └── pipeline.py                # SwahiliRAG 推理流水线与答案生成
├── data/
│   ├── kg.json                    # SwahiliAgri-KG
│   ├── queries.jsonl              # 97 条规范评测问句（dev 30 / test 67）
│   ├── hard.jsonl                 # 67 条同义改写泛化问句
│   └── robustness.jsonl           # 16 条代码切换/拼写噪声问句
├── scripts/
│   ├── build_data.py              # 构建知识图谱与评测集
│   ├── build_hard.py              # 构造同义改写集
│   ├── paraphrase.py              # 同义改写工具（训练增强复用）
│   ├── train_calibrator.py        # 开发集训练校准器（含同义改写增强）
│   ├── evaluate.py                # 主对比 + 泛化/鲁棒性实验
│   ├── sensitivity.py             # 参数敏感性实验
│   ├── human_eval.py              # 人工评估抽样
│   ├── summarize_human_eval.py    # 人工评估汇总
│   └── make_figures.py            # 论文图表
├── results/                       # 指标、逐题记录、图表、校准器参数
├── assets/                        # 界面截图
├── tests/test_smoke.py            # 冒烟测试（标准库 unittest）
├── requirements.txt
└── README.md
```

## 3. 快速开始

环境：Python 3.9+（已在 Windows / Python 3.13 验证）。

```bash
pip install -r requirements.txt

# 启动系统（默认 http://127.0.0.1:8000）
python backend/app.py
```

打开浏览器访问 `http://127.0.0.1:8000`，在左侧选择推理方法、点击示例问题，或输入斯瓦希里语问句（如 `Kwa tatizo la ukame kwenye kilimo cha mahindi, mbinu mwafaka inahitaji rasilimali gani?`）。

### API 调用

```bash
curl -X POST http://127.0.0.1:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query":"Nifanyeje ili kutatua tatizo la ukame kwenye kilimo cha mahindi?","method":"full","top_k":8}'
```

`method` 可选：`bm25_rag` | `astar` | `mcts` | `hybrid` | `full`。

## 4. 复现实验

```bash
python scripts/build_data.py            # 1. 重建知识图谱与评测集
python scripts/build_hard.py            # 2. 构造同义改写集
python scripts/train_calibrator.py      # 3. 训练置信度校准器
python scripts/evaluate.py              # 4. 主实验、同义改写与鲁棒性实验
python scripts/sensitivity.py           # 5. 参数敏感性
python scripts/human_eval.py            # 6. 人工评估抽样（30 条）
python scripts/summarize_human_eval.py  # 7. 人工评估汇总
python scripts/make_figures.py          # 8. 生成论文图表
python -m unittest discover -s tests -v # 9. 冒烟测试
```

> 结果位于 `results/`：`main_metrics.json`、`per_query.jsonl`、`table_main.csv`、`table_by_category.csv`、`table_hard.csv`、`sensitivity.json`、`human_eval_summary.json`、`calibrator.json` 及 `figures/`。

## 5. 主要结果

测试集 67 条规范问句（开发集 30 条仅用于训练校准器）；同义改写集为对测试集实体名做同义/借词替换得到的 67 条问句，不参与训练。

| 方法 | 规范集 AnsHit@1 | 规范集 ECE | 改写集 AnsHit@1 | 改写集 ECE | 规范集平均延迟 |
|---|---:|---:|---:|---:|---:|
| BM25-RAG（单跳） | 58.2% | 0.195 | 44.8% | 0.183 | 3.3 ms |
| A* 路径搜索 | 100.0% | 0.684 | 88.1% | 0.559 | 6.9 ms |
| MCTS 路径搜索 | 100.0% | 0.599 | 100.0% | 0.630 | 84.4 ms |
| A*+MCTS 混合（未校准） | 100.0% | 0.548 | 100.0% | 0.675 | 174.0 ms |
| **完整系统（混合+校准）** | **100.0%** | **0.035** | **100.0%** | **0.091** | 169.2 ms |

关键结论：A* 在规范问句上已接近上限，但同义改写下降到 88.1%；MCTS 凭借实体覆盖率奖励保持 100%；未校准方法的置信度严重偏低（ECE 0.55–0.68），经 15 维特征校准后 ECE 降至 0.035（规范集）与 0.091（改写集）。人工抽检 30 条输出：事实正确性 5.00、完整性 4.53、斯瓦希里语流畅度 4.53（5 分制）。

## 6. 提交到 GitHub

本目录已初始化本地 Git 仓库并完成提交。由于本机没有 GitHub 凭据，请在你的账号下创建空仓库后推送：

```bash
# 1) 在 GitHub 上新建空仓库 swahili-rag-reasoning（不要勾选 README）
# 2) 关联远程并推送
git remote add origin https://github.com/<你的用户名>/swahili-rag-reasoning.git
git branch -M main
git push -u origin main
```

推送后，请将论文封面、附录与 README 中的仓库链接替换为实际地址（若用户名不是 `fangzidong`）。

## 7. 说明与局限

- SwahiliAgri-KG 与评测集为课程项目自建的小规模受控基准，问句由模板 + 同义替换生成并经作者校验，结论不代表开放域性能；
- 回答由双语模板生成，不依赖外部大语言模型，优势是可控、可复现、可解释，局限是表达多样性有限；
- 人工评估为作者单评价者抽检，存在主观偏差；
- 系统仅用于课程学习与研究演示，不构成实际农业技术指导。

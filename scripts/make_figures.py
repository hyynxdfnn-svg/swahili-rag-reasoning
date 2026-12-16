# -*- coding: utf-8 -*-
"""生成论文图表（架构图、图谱模式图、主结果图、可靠性图、参数敏感性图）。

运行：python scripts/make_figures.py
输出：results/figures/*.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "results", "figures")
os.makedirs(FIG, exist_ok=True)

# 中文字体
for cand in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc"]:
    if os.path.exists(cand):
        try:
            font_manager.fontManager.addfont(cand)
            mn = font_manager.FontProperties(fname=cand).get_name()
            plt.rcParams["font.sans-serif"] = [mn, "DejaVu Sans"]
            break
        except Exception:
            pass
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#ffffff"
plt.rcParams["savefig.facecolor"] = "#ffffff"
plt.rcParams["axes.edgecolor"] = "#cfc8b8"
plt.rcParams["text.color"] = "#1b2a22"
plt.rcParams["axes.labelcolor"] = "#1b2a22"
plt.rcParams["xtick.color"] = "#4b5a51"
plt.rcParams["ytick.color"] = "#4b5a51"

INK = "#1b2a22"
MUTED = "#6b7a70"
GREEN = "#1f5d45"
GREEN2 = "#2f855a"
AMBER = "#b9721b"
BLUE = "#2b5f8e"
RED = "#b4443a"
PURPLE = "#66469a"

TYPE_COLORS = {
    "crop": ("#e7f1eb", "#2f855a", "#1d5b42"),
    "soil": ("#f3e9dd", "#8b5e3c", "#6f4627"),
    "problem": ("#f8e7e3", "#c53030", "#96382f"),
    "practice": ("#e6eef6", "#2b6cb0", "#25557f"),
    "resource": ("#efe9f7", "#6b46c1", "#5a3d8a"),
    "outcome": ("#f8eed3", "#b7791f", "#855b0c"),
}


def rounded(ax, x, y, w, h, fc, ec, lw=1.2, radius=1.4, alpha=1.0, z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", linewidth=lw, edgecolor=ec, facecolor=fc, alpha=alpha, zorder=z)
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color="#8a958d", lw=1.6, style="-|>", rad=0.0, z=3):
    p = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, linewidth=lw, color=color, connectionstyle=f"arc3,rad={rad}", zorder=z)
    ax.add_patch(p)


# ------------------------------------------------------------------ 图1 架构
def fig_architecture():
    fig, ax = plt.subplots(figsize=(12.6, 7.6), dpi=220)
    ax.set_xlim(0, 100); ax.set_ylim(0, 64); ax.axis("off")

    # 分层背景
    bands = [
        (48.5, 63, "#eef4ef", "交互层", "浏览器单页应用 · 原生 HTML/CSS/JS"),
        (40.8, 47.2, "#f3f0e8", "服务层", "FastAPI · REST /api/query"),
        (12.5, 39.5, "#fbf4e6", "算法层", "检索增强推理流水线"),
        (0.8, 11.3, "#eef1f7", "数据层", "离线构建 · 运行时只读"),
    ]
    for y0, y1, fc, name, sub in bands:
        rounded(ax, 0.6, y0, 98.8, y1 - y0, fc, "#e0d9c8", lw=1.0, radius=1.8, z=0)
        ax.text(2.0, y1 - 1.5, name, fontsize=11.5, fontweight="bold", color=INK, va="top", ha="left")
        ax.text(2.0, y1 - 3.7, sub, fontsize=7.8, color=MUTED, va="top", ha="left")

    def node(x, y, w, h, title, sub="", fc="#ffffff", ec="#c9c2b1", tc=INK, fs=10.2, sfs=7.6, lw=1.2):
        rounded(ax, x, y, w, h, fc, ec, lw=lw, radius=1.2, z=2)
        if sub:
            ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=4)
            ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=sfs, color=MUTED, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=4)

    # 交互层
    node(13.5, 50.0, 18.5, 8.6, "提问输入", "斯瓦希里语 / 英文借词 / 中文", "#ffffff", "#b9d3c3")
    node(35.0, 50.0, 20.5, 8.6, "答案卡片", "斯瓦希里语回答 + 中文对照", "#ffffff", "#b9d3c3")
    node(58.5, 50.0, 19.0, 8.6, "证据链可视化", "实体类型着色 · 关系标签", "#ffffff", "#b9d3c3")
    node(80.5, 50.0, 16.5, 8.6, "分析面板", "候选排序 · 特征贡献", "#ffffff", "#b9d3c3")
    arrow(ax, 32.0, 54.3, 35.0, 54.3)
    arrow(ax, 55.5, 54.3, 58.5, 54.3)
    arrow(ax, 77.5, 54.3, 80.5, 54.3)

    # 服务层
    node(13.5, 41.8, 62.0, 4.4, "FastAPI 服务    GET /api/stats · /api/examples · /api/entity/{id}    POST /api/query", "", "#ffffff", "#d6cfbe", fs=8.6)
    node(78.5, 41.8, 18.5, 4.4, "JSON 响应", "路径 / 候选 / 置信度", "#ffffff", "#d6cfbe", fs=8.6, sfs=6.8)
    arrow(ax, 48.0, 50.0, 48.0, 46.2, color="#9aa69e")
    arrow(ax, 75.5, 44.0, 78.5, 44.0, color="#9aa69e")
    arrow(ax, 87.7, 46.2, 87.7, 50.0, color="#9aa69e")

    # 算法层 row1
    y1, h1 = 28.6, 8.2
    node(13.5, y1, 18.0, h1, "① 实体链接", "最长别名 + 模糊匹配", "#ffffff", "#d9c9a8")
    node(35.5, y1, 18.0, h1, "② 意图识别", "线索词 → 目标答案类型", "#ffffff", "#d9c9a8")
    node(57.5, y1, 19.5, h1, "③ 混合检索", "BM25 + 词级/字符 n-gram", "#ffffff", "#d9c9a8")
    node(80.5, y1, 16.5, h1, "④ 路径搜索", "A*  /  MCTS(UCT)", fc="#ffffff", ec=GREEN2, lw=1.8)
    for x1, x2 in [(31.5, 35.5), (53.5, 57.5), (77.0, 80.5)]:
        arrow(ax, x1, y1 + h1 / 2, x2, y1 + h1 / 2)

    # 算法层 row2（自右向左）
    y2, h2 = 16.0, 8.2
    node(80.5, y2, 16.5, h2, "⑤ 特征工程", "15 维路径特征", fc="#ffffff", ec=GREEN2, lw=1.8)
    node(57.5, y2, 19.5, h2, "⑥ 置信度校准", "逻辑回归 / Platt 缩放", fc="#ffffff", ec=GREEN2, lw=1.8)
    node(35.5, y2, 18.0, h2, "⑦ 答案生成", "多答案聚合 · 双语模板", "#ffffff", "#d9c9a8")
    node(13.5, y2, 18.0, h2, "⑧ 结果封装", "延迟 · 路由 · 证据", "#ffffff", "#d9c9a8")
    arrow(ax, 88.75, y1, 88.75, y2 + h2, color="#9aa69e")
    for x1, x2 in [(80.5, 77.0), (57.5, 53.5), (35.5, 31.5)]:
        arrow(ax, x1, y2 + h2 / 2, x2, y2 + h2 / 2)

    # 算法层说明标签
    ax.text(13.5, 26.3, "查询 → 链接实体 → 目标类型", fontsize=7.6, color=MUTED, ha="left")
    ax.text(61.0, 26.3, "候选并集：A* Top-12 ∪ MCTS 终止节点", fontsize=7.6, color=MUTED, ha="left")
    ax.text(57.5, 13.8, "输出校准概率 → 排序答案 → 生成回答", fontsize=7.6, color=MUTED, ha="left")

    # 数据层
    y0, h0 = 2.2, 7.0
    node(13.5, y0, 20.0, h0, "SwahiliAgri-KG", "46 实体 · 102 三元组 · 5 类关系", "#ffffff", "#c3cede", fs=9.2, sfs=7.2)
    node(35.8, y0, 19.0, h0, "双语别名词典", "斯瓦希里语 / 英文 / 中文", "#ffffff", "#c3cede", fs=9.2, sfs=7.2)
    node(57.1, y0, 19.0, h0, "评测集", "97 条规范问句 + 67 条改写", "#ffffff", "#c3cede", fs=9.2, sfs=7.2)
    node(78.4, y0, 18.6, h0, "校准器参数", "w, b, μ, σ（开发集训练）", "#ffffff", "#c3cede", fs=9.2, sfs=7.2)
    # 数据层到算法层的虚线
    for x in [23.5, 45.3, 66.6, 87.7]:
        ax.plot([x, x], [9.2, 12.5], linestyle=(0, (2, 2)), color="#9aa69e", lw=1.0)

    ax.text(50, 63.2, "", ha="center")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(os.path.join(FIG, "fig1_architecture.png"), dpi=220)
    plt.close(fig)


# ------------------------------------------------------------------ 图2 图谱模式
def fig_kg_schema():
    kg = json.load(open(os.path.join(ROOT, "data", "kg.json"), encoding="utf-8"))
    cnt = {}
    for e in kg["entities"].values():
        cnt[e["type"]] = cnt.get(e["type"], 0) + 1
    fig, ax = plt.subplots(figsize=(11.6, 5.6), dpi=220)
    ax.set_xlim(0, 100); ax.set_ylim(0, 54); ax.axis("off")

    def ebox(cx, cy, w, h, typ, title, examples):
        fc, ec, tc = TYPE_COLORS[typ]
        rounded(ax, cx - w / 2, cy - h / 2, w, h, fc, ec, lw=1.5, radius=1.6, z=2)
        ax.text(cx, cy + h * 0.18, f"{title}（{cnt[typ]}）", ha="center", va="center", fontsize=11.5, fontweight="bold", color=tc, zorder=4)
        ax.text(cx, cy - h * 0.2, examples, ha="center", va="center", fontsize=7.6, color=tc, zorder=4)

    ebox(12, 30, 18, 10, "crop", "作物 zao", "mahindi · mpunga · nyanya")
    ebox(38, 46, 16, 9, "soil", "土壤 udongo", "kichanga · mfinyanzi")
    ebox(38, 30, 16, 9, "problem", "问题 tatizo", "ukame · wadudu · magonjwa")
    ebox(64, 30, 18, 10, "practice", "农艺措施 mbinu", "umwagiliaji · matandazo")
    ebox(88, 43, 16, 9, "resource", "资源 rasilimali", "maji · pesa · kazi")
    ebox(88, 17, 16, 9, "outcome", "效果 matokeo", "mavuno mengi · rutuba")

    def rel(x1, y1, x2, y2, sw, zh, rad=0.0, color="#7d8a82"):
        arrow(ax, x1, y1, x2, y2, color=color, lw=1.7, rad=rad)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        bb = dict(facecolor="#fbf9f3", edgecolor="none", alpha=0.92, pad=0.8)
        ax.text(mx, my + 1.9, sw, ha="center", va="bottom", fontsize=8.6, color=GREEN, style="italic", bbox=bb, zorder=5)
        ax.text(mx, my - 1.5, zh, ha="center", va="top", fontsize=7.6, color=MUTED, bbox=bb, zorder=5)

    rel(21, 33.5, 30, 42.5, "hupendwa na udongo", "适宜土壤", rad=-0.15)
    rel(21, 30, 30, 30, "husumbuliwa na", "易受……危害")
    rel(46, 30, 55, 30, "hutatuliwa na", "可通过……解决")
    rel(73, 33.5, 80, 39.5, "hutumia", "需要利用", rad=-0.12)
    rel(73, 26.5, 80, 20.5, "huongeza", "有助于提升", rad=0.12)

    # 示例路径
    rounded(ax, 3, 2.3, 94, 8.8, "#f7f4eb", "#ded6c3", lw=1.0, radius=1.2, z=1)
    ax.text(5.2, 8.1, "示例推理链（3 跳）", fontsize=8.8, fontweight="bold", color=INK, va="top")
    ax.text(5.2, 4.7, "mahindi（玉米）  ──husumbuliwa na→  ukame（干旱）  ──hutatuliwa na→  umwagiliaji（灌溉）  ──hutumia→  maji（水）",
            fontsize=9.8, color=INK, va="center", family=plt.rcParams["font.sans-serif"][0])
    ax.text(5.2, 2.9, "问题：Kwa tatizo la ukame kwenye kilimo cha mahindi, mbinu mwafaka inahitaji rasilimali gani?",
            fontsize=7.6, color=MUTED, va="center", style="italic")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(os.path.join(FIG, "fig2_kg_schema.png"), dpi=220)
    plt.close(fig)


# ------------------------------------------------------------------ 图3 主结果
def fig_main_results():
    m = json.load(open(os.path.join(ROOT, "results", "main_metrics.json"), encoding="utf-8"))
    methods = ["bm25_rag", "astar", "mcts", "hybrid", "full"]
    labels = ["BM25-RAG", "A*", "MCTS", "混合\n（未校准）", "完整系统\n（校准）"]
    colors = ["#a7b3aa", "#e0a458", "#5b8db8", "#8b6bb8", GREEN2]
    x = np.arange(len(methods)); w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5), dpi=220, gridspec_kw={"width_ratios": [1.15, 1.0]})

    ax = axes[0]
    v_test = [m["main"][k]["AnsHit@1"] * 100 for k in methods]
    v_hard = [m["hard"][k]["AnsHit@1"] * 100 for k in methods]
    b1 = ax.bar(x - w / 2, v_test, w, label="规范测试集（n=67）", color=colors, edgecolor="white", linewidth=0.8, alpha=0.95)
    b2 = ax.bar(x + w / 2, v_hard, w, label="同义改写集（n=67）", color=colors, edgecolor="#4a4a4a", linewidth=0.9, hatch="///", alpha=0.55)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8.2, color=INK)
    ax.set_ylim(0, 118); ax.set_ylabel("AnsHit@1（%）", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("(a) 答案命中率：规范问句 vs. 同义改写", fontsize=11.2, loc="left", fontweight="bold", pad=10)
    ax.legend(loc="upper center", fontsize=8, frameon=False, ncol=2, bbox_to_anchor=(0.5, -0.20))
    ax.grid(axis="y", color="#e9e4d8", lw=0.8); ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="both", labelsize=8.6)

    ax = axes[1]
    e_test = [m["main"][k]["ECE"] for k in methods]
    e_hard = [m["hard"][k]["ECE"] for k in methods]
    ax.bar(x - w / 2, e_test, w, color=colors, edgecolor="white", linewidth=0.8, alpha=0.95)
    ax.bar(x + w / 2, e_hard, w, color=colors, edgecolor="#4a4a4a", linewidth=0.9, hatch="///", alpha=0.55)
    for i, (a, b) in enumerate(zip(e_test, e_hard)):
        ax.text(i - w / 2, a + 0.016, f"{a:.2f}", ha="center", va="bottom", fontsize=8.2, color=INK)
        ax.text(i + w / 2, b + 0.016, f"{b:.2f}", ha="center", va="bottom", fontsize=8.2, color=INK)
    ax.set_ylim(0, 0.85); ax.set_ylabel("ECE（越低越好）", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_title("(b) 置信度校准误差（10 个等宽分箱）", fontsize=11.2, loc="left", fontweight="bold", pad=10)
    ax.grid(axis="y", color="#e9e4d8", lw=0.8); ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="both", labelsize=8.6)
    fig.tight_layout(pad=1.6)
    fig.savefig(os.path.join(FIG, "fig3_main_results.png"), dpi=220)
    plt.close(fig)


# ------------------------------------------------------------------ 图4 可靠性图
def fig_reliability():
    recs = [json.loads(l) for l in open(os.path.join(ROOT, "results", "per_query.jsonl"), encoding="utf-8")]
    recs = [r for r in recs if r.get("split") != "hard"]
    m = json.load(open(os.path.join(ROOT, "results", "main_metrics.json"), encoding="utf-8"))
    methods = ["bm25_rag", "astar", "mcts", "hybrid", "full"]
    labels = {"bm25_rag": "BM25-RAG", "astar": "A*", "mcts": "MCTS", "hybrid": "混合（未校准）", "full": "完整系统（校准）"}
    colors = {"bm25_rag": "#8a958d", "astar": "#e0a458", "mcts": "#5b8db8", "hybrid": "#8b6bb8", "full": GREEN2}
    markers = {"bm25_rag": "o", "astar": "s", "mcts": "^", "hybrid": "D", "full": "P"}
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=220, gridspec_kw={"width_ratios": [1.0, 0.95]})

    # (a) 可靠性图：选取代表方法，避免多条曲线在顶部重叠
    ax = axes[0]
    ax.plot([0, 1], [0, 1], linestyle="--", color="#9aa69e", lw=1.1, label="理想校准")
    for k in ["bm25_rag", "mcts", "full"]:
        rows = [r for r in recs if r["method"] == k]
        conf = np.array([r["confidence"] for r in rows]); hit = np.array([r["hit"] for r in rows])
        bins = np.linspace(0, 1, 6)
        xs, ys = [], []
        for i in range(5):
            mask = (conf >= bins[i]) & (conf < bins[i + 1] if i < 4 else conf <= 1.0)
            if mask.sum() == 0:
                continue
            xs.append(conf[mask].mean()); ys.append(hit[mask].mean())
        ax.plot(xs, ys, marker=markers[k], markersize=6.0, lw=1.8, color=colors[k],
                label=f"{labels[k]}  ECE={m['main'][k]['ECE']:.3f}")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.06)
    ax.set_xlabel("预测置信度（分箱均值）", fontsize=9.5); ax.set_ylabel("实际正确率", fontsize=9.5)
    ax.set_title("(a) 可靠性图（规范测试集，代表性方法）", fontsize=11.2, loc="left", fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.95, edgecolor="#e3dccb")
    ax.grid(color="#eee9dd", lw=0.7); ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.text(0.04, 0.92, "未校准方法整体欠自信：\n准确率高但置信度仅 0.3~0.45", fontsize=7.4, color=MUTED, va="top")

    # (b) 平均置信度 vs 准确率
    ax = axes[1]
    acc = [m["main"][k]["AnsHit@1"] * 100 for k in methods]
    conf = [m["main"][k]["AvgConf"] * 100 for k in methods]
    ax.scatter(conf, acc, s=92, c=[colors[k] for k in methods], zorder=4, edgecolor="white", linewidth=1.2)
    offsets = {"bm25_rag": (8, 2), "astar": (-12, 14), "mcts": (6, 12), "hybrid": (8, -18), "full": (-10, -22)}
    for i, k in enumerate(methods):
        ax.annotate(labels[k], (conf[i], acc[i]), textcoords="offset points", xytext=offsets[k], fontsize=8.0, color=INK,
                    ha="center" if k in ("astar", "full") else "left", zorder=5)
    ax.axhline(100, color="#cfc8b8", lw=1.0, ls=":")
    ax.axvline(100, color="#cfc8b8", lw=1.0, ls=":")
    ax.set_xlim(20, 108); ax.set_ylim(40, 112)
    ax.set_xlabel("平均置信度（%）", fontsize=9.5); ax.set_ylabel("答案命中率（%）", fontsize=9.5)
    ax.set_title("(b) 置信度与准确率的匹配", fontsize=11.2, loc="left", fontweight="bold", pad=10)
    ax.text(23, 108, "越靠右上：越准确且越自信", fontsize=7.6, color=GREEN)
    ax.text(23, 44, "左上区域：欠自信（ECE 偏大）", fontsize=7.4, color=MUTED)
    ax.grid(color="#eee9dd", lw=0.7); ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=1.5)
    fig.savefig(os.path.join(FIG, "fig4_reliability.png"), dpi=220)
    plt.close(fig)


# ------------------------------------------------------------------ 图5 参数敏感性
def fig_sensitivity():
    d = json.load(open(os.path.join(ROOT, "results", "sensitivity.json"), encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=220)
    sims = [x["value"] for x in d["sims"]]
    lat = [x["latency_ms"] for x in d["sims"]]
    f1h = [x["hard_f1"] for x in d["sims"]]
    ax = axes[0]
    l1, = ax.plot(sims, lat, marker="o", color=AMBER, lw=1.9, label="平均延迟（ms）")
    ax.set_xlabel("MCTS 模拟次数", fontsize=9.5); ax.set_ylabel("平均延迟（ms）", fontsize=9.5, color=AMBER)
    ax.tick_params(axis="y", labelcolor=AMBER)
    ax.set_title("(a) 模拟次数：延迟与集合覆盖", fontsize=11.2, loc="left", fontweight="bold", pad=10)
    ax2 = ax.twinx()
    l2, = ax2.plot(sims, f1h, marker="s", color=GREEN2, lw=1.9, ls="--", label="同义改写集 SetF1@3")
    ax2.set_ylabel("SetF1@3", fontsize=9.5, color=GREEN2); ax2.tick_params(axis="y", labelcolor=GREEN2)
    ax2.set_ylim(0.88, 0.955)
    ax.grid(color="#eee9dd", lw=0.7); ax.set_axisbelow(True)
    ax.legend(handles=[l1, l2], loc="lower right", fontsize=7.6, frameon=False)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)

    ax = axes[1]
    cs = [x["value"] for x in d["c"]]
    f1c = [x["hard_f1"] for x in d["c"]]
    ac = [x["hard_hit"] for x in d["c"]]
    ax.plot(cs, f1c, marker="o", color=BLUE, lw=1.9, label="同义改写集 SetF1@3")
    ax.plot(cs, ac, marker="^", color=GREEN2, lw=1.6, ls=":", label="同义改写集 AnsHit@1")
    ax.axvline(1.0, color="#c9bca0", lw=1.0, ls="--")
    ax.text(1.03, 0.905, "默认 c=1.0", fontsize=7.4, color=MUTED)
    ax.set_xlabel("UCT 探索系数 c", fontsize=9.5); ax.set_ylabel("指标值", fontsize=9.5)
    ax.set_ylim(0.88, 1.015)
    ax.set_title("(b) 探索系数 c 的影响", fontsize=11.2, loc="left", fontweight="bold", pad=10)
    ax.legend(loc="lower left", fontsize=7.6, frameon=False)
    ax.grid(color="#eee9dd", lw=0.7); ax.set_axisbelow(True)
    for a in axes:
        for s in ["top", "right"]:
            a.spines[s].set_visible(False)
    fig.tight_layout(pad=1.5)
    fig.savefig(os.path.join(FIG, "fig5_sensitivity.png"), dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    fig_architecture()
    fig_kg_schema()
    fig_main_results()
    fig_reliability()
    fig_sensitivity()
    print("figures saved to", FIG)
    print(os.listdir(FIG))

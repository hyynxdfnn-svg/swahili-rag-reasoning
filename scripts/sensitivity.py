# -*- coding: utf-8 -*-
"""参数敏感性实验：MCTS 模拟次数、探索系数 c、A* 启发式权重。

运行：python scripts/sensitivity.py
输出：results/sensitivity.json, results/fig_sensitivity.png
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.pipeline import SwahiliRAG
from src.search import SearchConfig


def load(name):
    return [json.loads(l) for l in open(os.path.join(ROOT, "data", name), encoding="utf-8")]


def hit_rate(rag, queries, method):
    hit = 0
    lat = 0.0
    f1s = []
    for q in queries:
        r = rag.answer(q["query"], method=method)
        gold = set(q["gold_answers"])
        hit += int(r["answer"] in gold)
        lat += r["latency_ms"]
        ranked = []
        for c in r.get("candidates", []):
            if c["answer"] not in ranked:
                ranked.append(c["answer"])
        ps = set(ranked[:3])
        inter = len(ps & gold)
        p = inter / len(ps) if ps else 0.0
        rec = inter / len(gold) if gold else 0.0
        f1s.append(2 * p * rec / (p + rec) if (p + rec) > 0 else 0.0)
    return round(hit / len(queries), 4), round(lat / len(queries), 2), round(sum(f1s) / len(f1s), 4)


def main():
    test = [q for q in load("queries.jsonl") if q["split"] == "test"]
    hard = load("hard.jsonl")
    out = {"sims": [], "c": [], "astar_w": []}

    for sims in [20, 40, 80, 120, 180, 300]:
        cfg = SearchConfig(mcts_simulations=sims)
        rag = SwahiliRAG(cfg=cfg)
        h1, l1, f1 = hit_rate(rag, test, "mcts")
        h2, l2, f2 = hit_rate(rag, hard, "mcts")
        out["sims"].append({"value": sims, "test_hit": h1, "hard_hit": h2, "test_f1": f1, "hard_f1": f2, "latency_ms": l1})
        print("sims", sims, out["sims"][-1])

    for c in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
        cfg = SearchConfig(mcts_c=c)
        rag = SwahiliRAG(cfg=cfg)
        h1, l1, f1 = hit_rate(rag, test, "mcts")
        h2, l2, f2 = hit_rate(rag, hard, "mcts")
        out["c"].append({"value": c, "test_hit": h1, "hard_hit": h2, "test_f1": f1, "hard_f1": f2, "latency_ms": l1})
        print("c", c, out["c"][-1])

    for w in [0.0, 0.15, 0.35, 0.55, 0.8]:
        cfg = SearchConfig(astar_heuristic_weight=w)
        rag = SwahiliRAG(cfg=cfg)
        h1, l1, f1 = hit_rate(rag, test, "astar")
        h2, l2, f2 = hit_rate(rag, hard, "astar")
        out["astar_w"].append({"value": w, "test_hit": h1, "hard_hit": h2, "test_f1": f1, "hard_f1": f2, "latency_ms": l1})
        print("astar w", w, out["astar_w"][-1])

    with open(os.path.join(ROOT, "results", "sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved")


if __name__ == "__main__":
    main()

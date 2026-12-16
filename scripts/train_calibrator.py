# -*- coding: utf-8 -*-
"""在开发集上训练特征校准器（逻辑回归 / Platt Scaling）。

运行：python scripts/train_calibrator.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.calibration import LogisticCalibrator, expected_calibration_error, extract_features
from src.pipeline import SwahiliRAG
from paraphrase import paraphrase


def main():
    rag = SwahiliRAG()
    queries = [json.loads(l) for l in open(os.path.join(ROOT, "data", "queries.jsonl"), encoding="utf-8")]
    dev = [q for q in queries if q["split"] == "dev"]
    Xs, ys = [], []
    pos_queries = 0
    # 同义改写数据增强：规范问句 + 1 条同义变体，提升校准器在词汇失配下的泛化
    variants = []
    for i, q in enumerate(dev):
        variants.append((q, q["query"], "canonical"))
        variants.append((q, paraphrase(q["query"], seed=101 + i), "paraphrase"))
    for q, text, kind in variants:
        analysis = rag.analyze(text)
        if analysis["space"] is None:
            print("NO SEED", q["id"], kind, text)
            continue
        astar, mcts_all, union, a_map, m_map = rag._candidate_union(analysis)
        bm25_norm = rag.retriever.normalized_bm25(text)
        gold = {(tuple(p["nodes"]), tuple(p["preds"])) for p in q["gold_paths"]}
        n_pos = 0
        for p in union:
            x = extract_features(analysis["space"], p, a_map, m_map, bm25_norm, rag.doc_index)
            y = 1.0 if (tuple(p["nodes"]), tuple(p["preds"])) in gold else 0.0
            n_pos += int(y)
            Xs.append(x); ys.append(y)
        pos_queries += int(n_pos > 0)
        if n_pos == 0:
            print("NO POSITIVE CANDIDATE", q["id"], kind, text, "gold", q["gold_answers"], "astar", [(p["answer"], round(p["cost"], 2)) for p in astar[:4]])
    X = np.vstack(Xs); y = np.asarray(ys)
    cal = LogisticCalibrator(l2=0.08, lr=0.25, iters=4000).fit(X, y)
    probs = cal.predict_proba(X)
    print("dev variants:", len(dev) * 2, "candidates:", len(y), "positives:", int(y.sum()), "variants with positives:", pos_queries, "/", len(dev) * 2)
    print("train ECE:", round(expected_calibration_error(probs, y), 4), "train acc:", round(float(((probs >= 0.5) == y).mean()), 3))
    for name, w in sorted(zip(cal.feature_names, cal.w), key=lambda kv: -abs(kv[1])):
        print(f"  {name:18s} w={w:+.3f}")
    out = os.path.join(ROOT, "results", "calibrator.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(cal.to_dict(), f, ensure_ascii=False, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()

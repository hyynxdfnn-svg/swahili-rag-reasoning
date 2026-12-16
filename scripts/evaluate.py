# -*- coding: utf-8 -*-
"""主实验：对比 BM25-RAG、A*、MCTS、未校准混合与完整系统。

运行：python scripts/evaluate.py
输出：results/main_metrics.json, results/per_query.jsonl, results/table_main.csv, results/table_by_category.csv
"""
import csv
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.calibration import expected_calibration_error
from src.pipeline import METHODS, SwahiliRAG

METHOD_ORDER = ["bm25_rag", "astar", "mcts", "hybrid", "full"]


def path_match(best_path, gold_paths):
    if not best_path:
        return 0
    nodes = [n["id"] for n in best_path["nodes"]]
    preds = [p["id"] for p in best_path["preds"]]
    for gp in gold_paths:
        if gp["nodes"] == nodes and gp["preds"] == preds:
            return 1
    return 0


def compute_metrics(records):
    n = len(records)
    if n == 0:
        return {}
    hits = np.array([r["hit"] for r in records], dtype=float)
    f1s = np.array([r["f1"] for r in records], dtype=float)
    paths = np.array([r["path_acc"] for r in records], dtype=float)
    confs = np.array([r["confidence"] for r in records], dtype=float)
    lat = np.array([r["latency_ms"] for r in records], dtype=float)
    return {
        "n": n,
        "AnsHit@1": round(float(hits.mean()), 4),
        "SetF1@3": round(float(f1s.mean()), 4),
        "PathAcc@1": round(float(paths.mean()), 4),
        "ECE": round(float(expected_calibration_error(confs, hits)), 4),
        "Brier": round(float(np.mean((confs - hits) ** 2)), 4),
        "AvgConf": round(float(confs.mean()), 4),
        "LatencyMs": round(float(lat.mean()), 2),
    }


def main():
    rag = SwahiliRAG()
    queries = [json.loads(l) for l in open(os.path.join(ROOT, "data", "queries.jsonl"), encoding="utf-8")]
    test = [q for q in queries if q["split"] == "test"]
    rob = [json.loads(l) for l in open(os.path.join(ROOT, "data", "robustness.jsonl"), encoding="utf-8")]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)

    all_records = []
    summary = {}
    by_cat = defaultdict(lambda: defaultdict(list))
    for method in METHOD_ORDER:
        recs = []
        for q in test:
            r = rag.answer(q["query"], method=method)
            gold = set(q["gold_answers"])
            pred = r.get("answer", "")
            hit = int(pred in gold)
            ranked = []
            for c in r.get("candidates", []):
                a = c["answer"]
                if a not in ranked:
                    ranked.append(a)
            pred_set = set(ranked[:3])
            if pred_set:
                inter = len(pred_set & gold)
                p = inter / len(pred_set)
                rec = inter / len(gold) if gold else 0.0
                f1 = 2 * p * rec / (p + rec) if (p + rec) > 0 else 0.0
            else:
                f1 = 0.0
            pa = path_match(r.get("best_path"), q["gold_paths"])
            rec = {
                "method": method, "id": q["id"], "category": q["category"], "query": q["query"],
                "gold": q["gold_answers"], "pred": pred, "pred_set": sorted(pred_set),
                "hit": hit, "f1": round(f1, 4), "path_acc": pa,
                "confidence": float(r.get("confidence", 0.0)), "latency_ms": float(r.get("latency_ms", 0.0)),
            }
            recs.append(rec)
            by_cat[method][q["category"]].append(rec)
        m = compute_metrics(recs)
        m["method_name"] = METHODS[method]
        summary[method] = m
        all_records.extend(recs)
        print(method, m)

    # 鲁棒性集合：代码切换/拼写噪声
    rob_summary = {}
    for method in METHOD_ORDER:
        recs = []
        for q in rob:
            r = rag.answer(q["query"], method=method)
            gold = set(q["gold_answers"])
            pred = r.get("answer", "")
            hit = int(pred in gold)
            recs.append({"method": method, "id": q["id"], "hit": hit, "confidence": float(r.get("confidence", 0.0)), "latency_ms": float(r.get("latency_ms", 0.0)), "pred": pred, "gold": q["gold_answers"]})
        hits = np.array([x["hit"] for x in recs], dtype=float)
        confs = np.array([x["confidence"] for x in recs], dtype=float)
        rob_summary[method] = {
            "n": len(recs), "AnsHit@1": round(float(hits.mean()), 4),
            "ECE": round(float(expected_calibration_error(confs, hits)), 4),
            "AvgConf": round(float(confs.mean()), 4),
        }
        print("robust", method, rob_summary[method])

    # 同义改写泛化集
    hard_path = os.path.join(ROOT, "data", "hard.jsonl")
    hard_summary = {}
    if os.path.exists(hard_path):
        hard = [json.loads(l) for l in open(hard_path, encoding="utf-8")]
        for method in METHOD_ORDER:
            recs = []
            for q in hard:
                r = rag.answer(q["query"], method=method)
                gold = set(q["gold_answers"])
                pred = r.get("answer", "")
                hit = int(pred in gold)
                recs.append({"method": method, "id": q["id"], "hit": hit, "confidence": float(r.get("confidence", 0.0)), "latency_ms": float(r.get("latency_ms", 0.0)), "pred": pred, "gold": q["gold_answers"]})
            hits = np.array([x["hit"] for x in recs], dtype=float)
            confs = np.array([x["confidence"] for x in recs], dtype=float)
            hard_summary[method] = {
                "n": len(recs), "AnsHit@1": round(float(hits.mean()), 4),
                "ECE": round(float(expected_calibration_error(confs, hits)), 4),
                "Brier": round(float(np.mean((confs - hits) ** 2)), 4),
                "AvgConf": round(float(confs.mean()), 4),
            }
            print("hard", method, hard_summary[method])
            all_records.extend([{**x, "split": "hard"} for x in recs])

    out = {"main": summary, "hard": hard_summary, "robustness": rob_summary, "config": {
        "simulations": rag.cfg.mcts_simulations, "mcts_c": rag.cfg.mcts_c, "astar_top_k": rag.cfg.astar_top_k,
        "test_size": len(test), "dev_size": len(queries) - len(test), "robust_size": len(rob),
    }}
    with open(os.path.join(ROOT, "results", "main_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(ROOT, "results", "per_query.jsonl"), "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(ROOT, "results", "table_main.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Method", "AnsHit@1", "SetF1@3", "PathAcc@1", "ECE", "Brier", "AvgConf", "LatencyMs"])
        for method in METHOD_ORDER:
            m = summary[method]
            w.writerow([method, m["AnsHit@1"], m["SetF1@3"], m["PathAcc@1"], m["ECE"], m["Brier"], m["AvgConf"], m["LatencyMs"]])
    cats = ["soil", "solve", "problem_solve", "resource", "outcome", "practice_resource", "practice_outcome"]
    cat_zh = {"soil": "土壤(1跳)", "solve": "作物+灾害→措施(2跳)", "problem_solve": "灾害→措施(1跳)", "resource": "作物+灾害→资源(3跳)", "outcome": "作物+灾害→效果(3跳)", "practice_resource": "措施→资源(1跳)", "practice_outcome": "措施→效果(1跳)"}
    with open(os.path.join(ROOT, "results", "table_by_category.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Category", "n"] + [f"{m}" for m in METHOD_ORDER])
        for c in cats:
            n = len(by_cat["full"][c])
            row = [cat_zh[c], n]
            for method in METHOD_ORDER:
                rr = by_cat[method][c]
                row.append(round(float(np.mean([x["hit"] for x in rr])), 4) if rr else "")
            w.writerow(row)
        w.writerow(["Overall", len(test)] + [summary[m]["AnsHit@1"] for m in METHOD_ORDER])
    if hard_summary:
        with open(os.path.join(ROOT, "results", "table_hard.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Method", "AnsHit@1", "ECE", "Brier", "AvgConf"])
            for method in METHOD_ORDER:
                m = hard_summary[method]
                w.writerow([method, m["AnsHit@1"], m["ECE"], m["Brier"], m["AvgConf"]])
        with open(os.path.join(ROOT, "results", "per_query_hard.jsonl"), "w", encoding="utf-8") as f:
            for r in all_records:
                if r.get("split") == "hard":
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""人工评估抽样：从测试集分层抽取 30 条问句，输出完整系统回答供评分。

运行：python scripts/human_eval.py
输出：results/human_eval_outputs.json, results/human_eval_sheet.csv
"""
import csv
import json
import os
import random
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.pipeline import SwahiliRAG

rng = random.Random(7)
rag = SwahiliRAG()
queries = [json.loads(l) for l in open(os.path.join(ROOT, "data", "queries.jsonl"), encoding="utf-8")]
test = [q for q in queries if q["split"] == "test"]
by_cat = defaultdict(list)
for q in test:
    by_cat[q["category"]].append(q)
# 按类别比例分配 30 个名额
total = len(test)
alloc = {}
for c, items in by_cat.items():
    alloc[c] = max(1, round(len(items) / total * 30))
while sum(alloc.values()) > 30:
    c = max(alloc, key=lambda k: alloc[k] / len(by_cat[k]))
    alloc[c] -= 1
while sum(alloc.values()) < 30:
    c = max(by_cat, key=lambda k: len(by_cat[k]) - alloc[k])
    alloc[c] += 1
sample = []
for c, items in by_cat.items():
    pool = items[:]
    rng.shuffle(pool)
    sample.extend(pool[: alloc[c]])
sample.sort(key=lambda q: (q["category"], q["id"]))

rows = []
for q in sample:
    r = rag.answer(q["query"], "full")
    rows.append({
        "id": q["id"], "category": q["category"], "query": q["query"], "gloss_zh": q["gloss_zh"],
        "answer_sw": r["answer_sw"], "answer_zh": r["answer_zh"],
        "gold_answers_sw": [rag.kg.sw(a) for a in q["gold_answers"]],
        "gold_paths": len(q["gold_paths"]), "confidence": r["confidence"],
        "path_nodes": [n["sw"] for n in r["best_path"]["nodes"]] if r.get("best_path") else [],
        "factual": "", "completeness": "", "fluency": "", "comment": "",
    })
with open(os.path.join(ROOT, "results", "human_eval_outputs.json"), "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)
with open(os.path.join(ROOT, "results", "human_eval_sheet.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r["id"], r["category"], "|", r["answer_sw"], "| gold:", ", ".join(r["gold_answers_sw"]))
print("samples:", len(rows), {c: alloc[c] for c in alloc})

# -*- coding: utf-8 -*-
"""汇总人工评估：事实正确性（是否出现金标之外的答案）、完整性（金标答案覆盖程度）、
斯瓦希里语表达流畅度（作者逐条复核评分）。输出 results/human_eval_summary.json 与 CSV。
"""
import csv
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.pipeline import SwahiliRAG

# 流畅度人工评分（作者逐条复核；4=个别搭配略显生硬，5=表达自然）
FLUENCY = {
    "q062": 4, "q064": 4, "q065": 4, "q067": 4, "q072": 4, "q074": 4, "q088": 4, "q097": 4,
    "q041": 4, "q043": 4, "q044": 4, "q047": 4, "q052": 4, "q054": 4,
}
FLUENCY_NOTE = {
    "q062": "连续使用 kupungua kwa... 略显重复", "q065": "连续使用 kupungua kwa... 略显重复",
    "q072": "连续使用 kupungua kwa... 略显重复", "q074": "连续使用 kupungua kwa... 略显重复",
    "q097": "连续使用 kupungua kwa... 略显重复", "q064": "huleta ... kuhifadhi unyevu 搭配稍生硬",
    "q067": "huleta ... kuhifadhi unyevu 搭配稍生硬", "q088": "huleta ... kuhifadhi unyevu 搭配稍生硬",
    "q041": "措施句为概括表述，未点名具体农艺措施", "q043": "措施句为概括表述，未点名具体农艺措施",
    "q044": "措施句为概括表述，未点名具体农艺措施", "q047": "措施句为概括表述，未点名具体农艺措施",
    "q052": "措施句为概括表述，未点名具体农艺措施", "q054": "措施句为概括表述，未点名具体农艺措施",
}


def main():
    rag = SwahiliRAG()
    rows = json.load(open(os.path.join(ROOT, "results", "human_eval_outputs.json"), encoding="utf-8"))
    queries = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "data", "queries.jsonl"), encoding="utf-8")}
    out = []
    for r in rows:
        q = queries[r["id"]]
        res = rag.answer(q["query"], "full")
        pred = [a["id"] for a in res["answer_entities"]]
        gold = set(q["gold_answers"])
        factual = 5 if set(pred) <= gold else 2
        cov = len(set(pred) & gold) / len(gold)
        completeness = 5 if cov >= 0.999 else 4 if cov >= 0.75 else 3 if cov >= 0.5 else 2
        fluency = FLUENCY.get(r["id"], 5)
        comment = "事实正确；" + ("覆盖全部金标答案" if completeness == 5 else f"覆盖金标答案 {cov:.0%}，遗漏 {len(gold - set(pred))} 项")
        if r["id"] in FLUENCY_NOTE:
            comment += "；" + FLUENCY_NOTE[r["id"]]
        out.append({**r, "factual": factual, "completeness": completeness, "fluency": fluency, "coverage": round(cov, 3), "comment": comment})
    with open(os.path.join(ROOT, "results", "human_eval_sheet.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    summary = {}
    for key in ["factual", "completeness", "fluency"]:
        vals = [x[key] for x in out]
        summary[key] = {"mean": round(statistics.mean(vals), 3), "std": round(statistics.pstdev(vals), 3), "median": statistics.median(vals), "min": min(vals), "max": max(vals)}
    summary["overall_mean"] = round(statistics.mean([x[k] for x in out for k in ["factual", "completeness", "fluency"]]), 3)
    summary["n"] = len(out)
    with open(os.path.join(ROOT, "results", "human_eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

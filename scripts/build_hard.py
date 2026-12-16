# -*- coding: utf-8 -*-
"""由测试集构造“同义改写”泛化集：用斯瓦希里语同义表达/借词替换规范实体名。

该集合不参与训练与校准，用于检验系统在词汇失配下的鲁棒性。
运行：python scripts/build_hard.py
"""
import json
import os

from paraphrase import paraphrase

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def main():
    queries = [json.loads(l) for l in open(os.path.join(DATA, "queries.jsonl"), encoding="utf-8")]
    test = [q for q in queries if q["split"] == "test"]
    out = []
    for i, q in enumerate(test):
        r = dict(q)
        r["id"] = f"h{i+1:03d}"
        r["original_query"] = q["query"]
        r["query"] = paraphrase(q["query"], seed=i)
        r["split"] = "hard"
        out.append(r)
    with open(os.path.join(DATA, "hard.jsonl"), "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for r in out[:6]:
        print(r["id"], "|", r["original_query"], "=>", r["query"])
    print("hard queries:", len(out))


if __name__ == "__main__":
    main()

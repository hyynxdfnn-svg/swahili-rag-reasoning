# -*- coding: utf-8 -*-
"""知识图谱加载与遍历工具。"""
from __future__ import annotations

import json
import os
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")


class KnowledgeGraph:
    def __init__(self, path: Optional[str] = None):
        path = path or os.path.join(DATA_DIR, "kg.json")
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.types = raw["types"]
        self.relations = raw["relations"]
        self.entities: Dict[str, dict] = raw["entities"]
        self.triples: List[dict] = raw["triples"]
        self.triple_by_key: Dict[Tuple[str, str, str], dict] = {
            (t["head"], t["pred"], t["tail"]): t for t in self.triples
        }
        self.out_edges: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self.in_edges: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self.triples_by_head: Dict[str, List[dict]] = defaultdict(list)
        self.triples_by_tail: Dict[str, List[dict]] = defaultdict(list)
        for t in self.triples:
            self.out_edges[t["head"]].append((t["pred"], t["tail"]))
            self.in_edges[t["tail"]].append((t["head"], t["pred"]))
            self.triples_by_head[t["head"]].append(t)
            self.triples_by_tail[t["tail"]].append(t)
        # 类型图：用于 A* 的剩余跳数启发式与 MCTS 的动作剪枝
        self.type_edges: Dict[str, set] = defaultdict(set)
        for rel in self.relations.values():
            self.type_edges[rel["src"]].add(rel["dst"])

    # ---------- 展示 ----------
    def sw(self, eid: str) -> str:
        return self.entities[eid]["sw"]

    def zh(self, eid: str) -> str:
        return self.entities[eid]["zh"]

    def label(self, eid: str) -> str:
        e = self.entities[eid]
        return f"{e['sw']}（{e['zh']}）"

    def type_zh(self, t: str) -> str:
        return self.types[t]["zh"]

    # ---------- 文本化 ----------
    def edge_text(self, head: str, pred: str, tail: str) -> str:
        """将三元组转写为自然的斯瓦希里语陈述句，作为检索文档。"""
        h, t = self.sw(head), self.sw(tail)
        if pred == "hupendwa_na_udongo":
            return f"{h} hupendelewa na {t}."
        rel_sw = self.relations[pred]["sw"]
        return f"{h} {rel_sw} {t}."

    def path_text(self, nodes: List[str], preds: List[str]) -> str:
        return " ".join(self.edge_text(nodes[i], preds[i], nodes[i + 1]) for i in range(len(preds)))

    # ---------- 图算法辅助 ----------
    def type_distance(self, src: str, dst: str) -> Optional[int]:
        if src == dst:
            return 0
        seen = {src}
        q = deque([(src, 0)])
        while q:
            cur, d = q.popleft()
            for nxt in self.type_edges.get(cur, ()):  # type: ignore[arg-type]
                if nxt == dst:
                    return d + 1
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, d + 1))
        return None

    def stats(self) -> dict:
        type_counts = defaultdict(int)
        for e in self.entities.values():
            type_counts[e["type"]] += 1
        rel_counts = defaultdict(int)
        for t in self.triples:
            rel_counts[t["pred"]] += 1
        return {
            "entities": len(self.entities),
            "triples": len(self.triples),
            "types": dict(type_counts),
            "relations": dict(rel_counts),
            "avg_out_degree": round(len(self.triples) / len(self.entities), 2),
        }

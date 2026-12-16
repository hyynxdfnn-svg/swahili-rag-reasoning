# -*- coding: utf-8 -*-
"""SwahiliRAG 推理流水线：检索 → 实体链接/意图识别 → A*/MCTS 路径搜索 → 特征校准 → 答案生成。"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .calibration import FEATURE_NAMES, LogisticCalibrator, extract_features, softmax
from .kg import KnowledgeGraph
from .linker import TARGET_ZH, EntityLinker, IntentClassifier
from .retrieval import Retriever
from .search import SearchConfig, SearchSpace, astar_search, mcts_search, path_key

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CALIBRATOR = os.path.join(ROOT, "results", "calibrator.json")

METHODS = {
    "bm25_rag": "BM25-RAG（单跳检索基线）",
    "astar": "A* 路径搜索",
    "mcts": "MCTS 路径搜索",
    "hybrid": "A*+MCTS 混合搜索（未校准）",
    "full": "A*+MCTS 混合搜索 + 特征校准（完整系统）",
}


class SwahiliRAG:
    def __init__(self, cfg: Optional[SearchConfig] = None, calibrator_path: Optional[str] = None):
        self.cfg = cfg or SearchConfig()
        self.kg = KnowledgeGraph()
        self.retriever = Retriever(self.kg)
        self.linker = EntityLinker(self.kg)
        self.intent = IntentClassifier()
        self.doc_index = {d["id"]: i for i, d in enumerate(self.retriever.docs)}
        self.calibrator: Optional[LogisticCalibrator] = None
        cal_path = calibrator_path or DEFAULT_CALIBRATOR
        if os.path.exists(cal_path):
            with open(cal_path, "r", encoding="utf-8") as f:
                self.calibrator = LogisticCalibrator.from_dict(json.load(f))
        self.examples = self._load_examples()

    # ---------------- 基础分析 ----------------
    def _load_examples(self) -> List[dict]:
        path = os.path.join(ROOT, "data", "queries.jsonl")
        out = []
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    out.append({"id": r["id"], "query": r["query"], "gloss_zh": r["gloss_zh"], "category": r["category"]})
        # 挑 6 条不同类型示例
        picked, seen = [], set()
        for r in out:
            if r["category"] not in seen:
                picked.append(r)
                seen.add(r["category"])
        return picked[:8]

    def choose_primary(self, links: List[dict], target_type: str) -> Optional[str]:
        ents = [self.kg.entities[m["entity"]] for m in links]
        def first(t: str):
            for e in ents:
                if e["type"] == t:
                    return e["id"]
            return None
        if target_type == "soil":
            return first("crop") or (ents[0]["id"] if ents else None)
        for t in ("crop", "problem", "practice", "resource", "outcome"):
            x = first(t)
            if x:
                return x
        return None

    def analyze(self, query: str) -> dict:
        links = self.linker.link(query)
        intent = self.intent.classify(query)
        seed = self.choose_primary(links, intent["target_type"])
        linked_ids = [m["entity"] for m in links]
        space = None
        if seed is not None:
            space = SearchSpace(self.kg, self.retriever, query, seed, intent["target_type"], intent["expected_rel"], linked_ids)
        return {"links": links, "intent": intent, "seed": seed, "linked": linked_ids, "space": space}

    def _candidate_union(self, analysis: dict):
        space: SearchSpace = analysis["space"]
        astar = astar_search(space, top_k=self.cfg.astar_top_k, cfg=self.cfg)
        mcts_all = mcts_search(space, cfg=self.cfg)
        mcts_top = mcts_all[:12]
        a_map = {path_key(r["nodes"], r["preds"]): r for r in astar}
        m_map = {path_key(r["nodes"], r["preds"]): r for r in mcts_all}
        union, seen = [], set()
        for r in astar + mcts_top:
            k = path_key(r["nodes"], r["preds"])
            if k in seen:
                continue
            seen.add(k)
            union.append(r)
        return astar, mcts_all, union, a_map, m_map

    # ---------------- 路径记录与答案合成 ----------------
    def _path_json(self, nodes: Sequence[str], preds: Sequence[str], score: Optional[float] = None, prob: Optional[float] = None) -> dict:
        return {
            "nodes": [{"id": n, "sw": self.kg.sw(n), "zh": self.kg.zh(n), "type": self.kg.entities[n]["type"], "type_zh": self.kg.type_zh(self.kg.entities[n]["type"])} for n in nodes],
            "preds": [{"id": p, "sw": self.kg.relations[p]["sw"], "zh": self.kg.relations[p]["zh"]} for p in preds],
            "text": self.kg.path_text(list(nodes), list(preds)),
            "score": None if score is None else round(float(score), 4),
            "prob": None if prob is None else round(float(prob), 4),
        }

    def _join_sw(self, names: List[str]) -> str:
        names = [n for n in dict.fromkeys(names) if n]
        if not names:
            return ""
        if len(names) == 1:
            return names[0]
        return ", ".join(names[:-1]) + " na " + names[-1]

    def _join_zh(self, names: List[str]) -> str:
        names = [n for n in dict.fromkeys(names) if n]
        return "、".join(names)

    def compose(self, query: str, analysis: dict, ranked_answers: List[str], best: dict) -> Tuple[str, str]:
        """根据答案类型与最佳路径生成斯瓦希里语回答及中文对照。"""
        kg = self.kg
        tgt = analysis["intent"]["target_type"]
        nodes, preds = best["nodes"], best["preds"]
        ans_sw = [kg.sw(a) for a in ranked_answers]
        ans_zh = [kg.zh(a) for a in ranked_answers]
        start_type = kg.entities[nodes[0]]["type"]

        if tgt == "soil":
            crop = kg.sw(nodes[0])
            sw = f"Kwa kilimo cha {crop}, udongo unaofaa ni {self._join_sw(ans_sw)}."
            zh = f"种植{kg.zh(nodes[0])}适宜{self._join_zh(ans_zh)}。"
            return sw, zh

        if tgt == "practice":
            if start_type == "crop" and len(nodes) >= 3:
                sw = f"Kwa kilimo cha {kg.sw(nodes[0])}, tatizo la {kg.sw(nodes[1])} hutatuliwa kwa {self._join_sw(ans_sw)}."
                zh = f"对于{kg.zh(nodes[0])}的{kg.zh(nodes[1])}问题，可通过{self._join_zh(ans_zh)}等措施解决。"
            elif start_type == "problem":
                sw = f"Tatizo la {kg.sw(nodes[0])} hutatuliwa kwa {self._join_sw(ans_sw)}."
                zh = f"{kg.zh(nodes[0])}问题可通过{self._join_zh(ans_zh)}等措施解决。"
            else:
                sw = f"Mbinu mwafaka ni {self._join_sw(ans_sw)}."
                zh = f"合适的措施是{self._join_zh(ans_zh)}。"
            return sw, zh

        if tgt == "resource":
            best_practice = nodes[-2]
            if start_type == "crop" and len(nodes) >= 4:
                sw = f"Ili kutatua tatizo la {kg.sw(nodes[1])} kwa kilimo cha {kg.sw(nodes[0])}, mbinu mwafaka zinahitaji {self._join_sw(ans_sw)}."
                zh = f"为解决{kg.zh(nodes[0])}的{kg.zh(nodes[1])}问题，相应农艺措施需要{self._join_zh(ans_zh)}。"
            elif start_type == "practice":
                sw = f"Mbinu ya {kg.sw(nodes[0])} inahitaji {self._join_sw(ans_sw)}."
                zh = f"{kg.zh(nodes[0])}措施需要{self._join_zh(ans_zh)}。"
            else:
                sw = f"Mbinu mwafaka inahitaji {self._join_sw(ans_sw)}."
                zh = f"相应措施需要{self._join_zh(ans_zh)}。"
            return sw, zh

        # outcome
        if start_type == "crop" and len(nodes) >= 4:
            sw = f"Kwa tatizo la {kg.sw(nodes[1])} kwa kilimo cha {kg.sw(nodes[0])}, mbinu mwafaka huleta {self._join_sw(ans_sw)}."
            zh = f"针对{kg.zh(nodes[0])}的{kg.zh(nodes[1])}问题，相应农艺措施有助于提升{self._join_zh(ans_zh)}。"
        elif start_type == "practice":
            sw = f"Mbinu ya {kg.sw(nodes[0])} huleta {self._join_sw(ans_sw)}."
            zh = f"{kg.zh(nodes[0])}措施有助于提升{self._join_zh(ans_zh)}。"
        else:
            sw = f"Mbinu mwafaka huleta {self._join_sw(ans_sw)}."
            zh = f"相应措施有助于提升{self._join_zh(ans_zh)}。"
        return sw, zh

    def _base_result(self, query: str, method: str, analysis: dict, t0: float) -> dict:
        return {
            "query": query,
            "method": method,
            "method_name": METHODS.get(method, method),
            "intent": {
                "target_type": analysis["intent"]["target_type"],
                "target_zh": TARGET_ZH.get(analysis["intent"]["target_type"], analysis["intent"]["target_type"]),
                "expected_rel": analysis["intent"]["expected_rel"],
                "cues": analysis["intent"]["cues"],
            },
            "links": [
                {"entity": m["entity"], "sw": self.kg.sw(m["entity"]), "zh": self.kg.zh(m["entity"]), "type": self.kg.entities[m["entity"]]["type"], "alias": m["alias"], "method": m["method"]}
                for m in analysis["links"]
            ],
            "primary_seed": analysis["seed"],
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    def _empty_result(self, query: str, method: str, analysis: dict, t0: float, msg: str) -> dict:
        r = self._base_result(query, method, analysis, t0)
        r.update({"answer": "", "answer_sw": "", "answer_zh": "", "answer_entities": [], "confidence": 0.0,
                  "best_path": None, "candidates": [], "features": {}, "contributions": [], "retrieval": {}, "note": msg})
        return r

    # ---------------- 四种方法 ----------------
    def run_bm25_rag(self, query: str, top_k: int = 8, **kw) -> dict:
        t0 = time.perf_counter()
        analysis = self.analyze(query)
        r = self._base_result(query, "bm25_rag", analysis, t0)
        docs = self.retriever.bm25_docs(query, top_k=6)
        raw = self.retriever.bm25.search(query, top_k=6)
        maxs = max([s for _, s in raw], default=1.0) or 1.0
        tgt = analysis["intent"]["target_type"]
        by_ans: Dict[str, dict] = {}
        evidence = []
        for idx, sc in docs:
            d = self.retriever.docs[idx]
            evidence.append({"id": d["id"], "text": d["text"], "score": round(sc, 4), "head": d["head"], "pred": d["pred"], "tail": d["tail"]})
            cand = None
            if self.kg.entities[d["tail"]]["type"] == tgt:
                cand = d["tail"]
            elif self.kg.entities[d["head"]]["type"] == tgt:
                cand = d["head"]
            if cand and cand not in by_ans:
                by_ans[cand] = {"answer": cand, "score": sc / maxs, "doc": d, "path": ([d["head"], d["tail"]], [d["pred"]])}
        ranked = sorted(by_ans.values(), key=lambda x: -x["score"])
        if not ranked:
            return self._empty_result(query, "bm25_rag", analysis, t0, "top 文档中未找到目标类型答案")
        norm = [x["score"] for x in ranked]
        probs = softmax(norm, temp=0.25)
        for p, x in zip(probs, ranked):
            x["prob"] = p
        best = ranked[0]
        ans_ids = [x["answer"] for x in ranked[:3]]
        sw, zh = self.compose(query, analysis, ans_ids, {"nodes": best["path"][0], "preds": best["path"][1]})
        r.update({
            "answer": ans_ids[0], "answer_sw": sw, "answer_zh": zh,
            "answer_entities": [{"id": a, "sw": self.kg.sw(a), "zh": self.kg.zh(a), "type": tgt, "prob": round(x["prob"], 4)} for a, x in zip(ans_ids, ranked[:3])],
            "confidence": round(float(best["prob"]), 4),
            "best_path": self._path_json(best["path"][0], best["path"][1], best["score"], best["prob"]),
            "candidates": [
                {"rank": i + 1, "answer": x["answer"], "answer_sw": self.kg.sw(x["answer"]), "answer_zh": self.kg.zh(x["answer"]),
                 "prob": round(x["prob"], 4), "score": round(x["score"], 4), "source": "bm25", "path": self._path_json(x["path"][0], x["path"][1], x["score"], x["prob"])}
                for i, x in enumerate(ranked[:top_k])
            ],
            "retrieval": {"top_docs": evidence},
            "features": {}, "contributions": [],
        })
        return r

    def run_astar(self, query: str, top_k: int = 8, **kw) -> dict:
        t0 = time.perf_counter()
        analysis = self.analyze(query)
        space = analysis["space"]
        if space is None:
            return self._empty_result(query, "astar", analysis, t0, "未链接到知识图谱实体")
        paths = astar_search(space, top_k=self.cfg.astar_top_k, cfg=self.cfg)
        if not paths:
            return self._empty_result(query, "astar", analysis, t0, "未搜索到可行推理路径")
        r = self._base_result(query, "astar", analysis, t0)
        by_ans: Dict[str, dict] = {}
        for p in paths:
            a = p["answer"]
            if a not in by_ans or p["score"] > by_ans[a]["score"]:
                by_ans[a] = p
        ranked = sorted(by_ans.values(), key=lambda p: -p["score"])
        probs = softmax([p["score"] for p in ranked], temp=0.18)
        for p, pr in zip(ranked, probs):
            p["prob"] = pr
        ans_ids = [p["answer"] for p in ranked[:3]]
        sw, zh = self.compose(query, analysis, ans_ids, ranked[0])
        r.update({
            "answer": ranked[0]["answer"], "answer_sw": sw, "answer_zh": zh,
            "answer_entities": [{"id": p["answer"], "sw": self.kg.sw(p["answer"]), "zh": self.kg.zh(p["answer"]), "type": self.kg.entities[p["answer"]]["type"], "prob": round(p["prob"], 4)} for p in ranked[:3]],
            "confidence": round(float(ranked[0]["prob"]), 4),
            "best_path": self._path_json(ranked[0]["nodes"], ranked[0]["preds"], ranked[0]["score"], ranked[0]["prob"]),
            "candidates": [
                {"rank": i + 1, "answer": p["answer"], "answer_sw": self.kg.sw(p["answer"]), "answer_zh": self.kg.zh(p["answer"]),
                 "prob": round(p["prob"], 4), "score": round(p["score"], 4), "source": p["source"], "path": self._path_json(p["nodes"], p["preds"], p["score"], p["prob"])}
                for i, p in enumerate(ranked[:top_k])
            ],
            "search_stats": {"expanded": None, "terminal_paths_found": len(paths)},
            "features": {}, "contributions": [],
        })
        return r

    def run_mcts(self, query: str, top_k: int = 8, **kw) -> dict:
        t0 = time.perf_counter()
        analysis = self.analyze(query)
        space = analysis["space"]
        if space is None:
            return self._empty_result(query, "mcts", analysis, t0, "未链接到知识图谱实体")
        paths = mcts_search(space, cfg=self.cfg)
        if not paths:
            return self._empty_result(query, "mcts", analysis, t0, "MCTS 未找到终止路径")
        r = self._base_result(query, "mcts", analysis, t0)
        by_ans: Dict[str, dict] = {}
        for p in paths:
            a = p["answer"]
            if a not in by_ans or p["visits"] > by_ans[a]["visits"] or (p["visits"] == by_ans[a]["visits"] and p["q"] > by_ans[a]["q"]):
                by_ans[a] = p
        ranked = sorted(by_ans.values(), key=lambda p: (-p["visits"], -p["q"]))
        total_v = sum(p["visits"] for p in paths) or 1
        for p in ranked:
            p["prob"] = max(0.01, min(0.99, 0.75 * (p["visits"] / total_v) + 0.25 * p["q"]))
        ans_ids = [p["answer"] for p in ranked[:3]]
        sw, zh = self.compose(query, analysis, ans_ids, ranked[0])
        r.update({
            "answer": ranked[0]["answer"], "answer_sw": sw, "answer_zh": zh,
            "answer_entities": [{"id": p["answer"], "sw": self.kg.sw(p["answer"]), "zh": self.kg.zh(p["answer"]), "type": self.kg.entities[p["answer"]]["type"], "prob": round(p["prob"], 4)} for p in ranked[:3]],
            "confidence": round(float(ranked[0]["prob"]), 4),
            "best_path": self._path_json(ranked[0]["nodes"], ranked[0]["preds"], ranked[0]["score"], ranked[0]["prob"]),
            "candidates": [
                {"rank": i + 1, "answer": p["answer"], "answer_sw": self.kg.sw(p["answer"]), "answer_zh": self.kg.zh(p["answer"]),
                 "prob": round(p["prob"], 4), "score": round(p["score"], 4), "visits": p["visits"], "q": round(p["q"], 4), "visit_share": round(p["visit_share"], 4),
                 "source": "mcts", "path": self._path_json(p["nodes"], p["preds"], p["score"], p["prob"])}
                for i, p in enumerate(ranked[:top_k])
            ],
            "search_stats": {"simulations": self.cfg.mcts_simulations, "terminal_paths_found": len(paths)},
            "features": {}, "contributions": [],
        })
        return r

    def run_full(self, query: str, top_k: int = 8, **kw) -> dict:
        t0 = time.perf_counter()
        analysis = self.analyze(query)
        space = analysis["space"]
        if space is None:
            return self._empty_result(query, "full", analysis, t0, "未链接到知识图谱实体")
        astar, mcts_all, union, a_map, m_map = self._candidate_union(analysis)
        if not union:
            return self._empty_result(query, "full", analysis, t0, "未搜索到可行推理路径")
        bm25_norm = self.retriever.normalized_bm25(query)
        X = np.vstack([extract_features(space, p, a_map, m_map, bm25_norm, self.doc_index) for p in union])
        if self.calibrator is not None:
            probs = self.calibrator.predict_proba(X)
        else:
            # 未训练校准器时的启发式回退（仅用于冷启动演示）
            probs = 1.0 / (1.0 + np.exp(-(2.5 * X[:, 2] + 1.5 * X[:, 5] + 1.2 * X[:, 7] - 1.2)))
        for p, pr, x in zip(union, probs, X):
            p["prob"] = float(pr)
            p["features"] = x.tolist()
        # 按答案聚合（同一答案取最高概率路径）
        by_ans: Dict[str, dict] = {}
        for p in union:
            a = p["answer"]
            if a not in by_ans or p["prob"] > by_ans[a]["prob"]:
                by_ans[a] = p
        ranked = sorted(by_ans.values(), key=lambda p: -p["prob"])
        ans_ids = [p["answer"] for p in ranked[:3]]
        best = ranked[0]
        sw, zh = self.compose(query, analysis, ans_ids, best)
        r = self._base_result(query, "full", analysis, t0)
        contrib = self.calibrator.contributions(best["features"]) if self.calibrator is not None else []
        r.update({
            "answer": best["answer"], "answer_sw": sw, "answer_zh": zh,
            "answer_entities": [{"id": p["answer"], "sw": self.kg.sw(p["answer"]), "zh": self.kg.zh(p["answer"]), "type": self.kg.entities[p["answer"]]["type"], "prob": round(float(p["prob"]), 4)} for p in ranked[:3]],
            "confidence": round(float(best["prob"]), 4),
            "best_path": self._path_json(best["nodes"], best["preds"], best["score"], best["prob"]),
            "candidates": [
                {"rank": i + 1, "answer": p["answer"], "answer_sw": self.kg.sw(p["answer"]), "answer_zh": self.kg.zh(p["answer"]),
                 "prob": round(float(p["prob"]), 4), "score": round(float(p["score"]), 4), "source": p["source"],
                 "from_astar": path_key(p["nodes"], p["preds"]) in a_map, "from_mcts": path_key(p["nodes"], p["preds"]) in m_map,
                 "path": self._path_json(p["nodes"], p["preds"], p["score"], p["prob"])}
                for i, p in enumerate(ranked[:top_k])
            ],
            "search_stats": {"astar_candidates": len(astar), "mcts_terminals": len(mcts_all), "union_candidates": len(union), "simulations": self.cfg.mcts_simulations},
            "features": {name: round(float(v), 4) for name, v in zip(FEATURE_NAMES, best["features"])},
            "contributions": contrib,
            "retrieval": {"top_docs": [{"id": d["id"], "text": d["text"], "score": round(sc, 4)} for d, sc in [(self.retriever.docs[i], s) for i, s in self.retriever.bm25_docs(query, top_k=3)]]},
        })
        return r

    def run_hybrid(self, query: str, top_k: int = 8, **kw) -> dict:
        """A*+MCTS 候选并集上的启发式重排（不经过校准器），用于消融对比。"""
        t0 = time.perf_counter()
        analysis = self.analyze(query)
        space = analysis["space"]
        if space is None:
            return self._empty_result(query, "hybrid", analysis, t0, "未链接到知识图谱实体")
        astar, mcts_all, union, a_map, m_map = self._candidate_union(analysis)
        if not union:
            return self._empty_result(query, "hybrid", analysis, t0, "未搜索到可行推理路径")
        bm25_norm = self.retriever.normalized_bm25(query)
        X = np.vstack([extract_features(space, p, a_map, m_map, bm25_norm, self.doc_index) for p in union])
        # 未经学习的固定权重：sem_blend(4), astar_score(5), mcts_q(7), coverage(13)
        raw = 0.45 * X[:, 4] + 0.20 * X[:, 5] + 0.25 * X[:, 7] + 0.10 * X[:, 13]
        scores = np.clip(raw, 0.01, 0.99)
        for p, sc in zip(union, scores):
            p["prob"] = float(sc)
            p["features"] = None
        by_ans: Dict[str, dict] = {}
        for p in union:
            a = p["answer"]
            if a not in by_ans or p["prob"] > by_ans[a]["prob"]:
                by_ans[a] = p
        ranked = sorted(by_ans.values(), key=lambda p: -p["prob"])
        ans_ids = [p["answer"] for p in ranked[:3]]
        best = ranked[0]
        sw, zh = self.compose(query, analysis, ans_ids, best)
        r = self._base_result(query, "hybrid", analysis, t0)
        r.update({
            "answer": best["answer"], "answer_sw": sw, "answer_zh": zh,
            "answer_entities": [{"id": p["answer"], "sw": self.kg.sw(p["answer"]), "zh": self.kg.zh(p["answer"]), "type": self.kg.entities[p["answer"]]["type"], "prob": round(float(p["prob"]), 4)} for p in ranked[:3]],
            "confidence": round(float(best["prob"]), 4),
            "best_path": self._path_json(best["nodes"], best["preds"], best["score"], best["prob"]),
            "candidates": [
                {"rank": i + 1, "answer": p["answer"], "answer_sw": self.kg.sw(p["answer"]), "answer_zh": self.kg.zh(p["answer"]),
                 "prob": round(float(p["prob"]), 4), "score": round(float(p["score"]), 4), "source": p["source"],
                 "path": self._path_json(p["nodes"], p["preds"], p["score"], p["prob"])}
                for i, p in enumerate(ranked[:top_k])
            ],
            "search_stats": {"astar_candidates": len(astar), "mcts_terminals": len(mcts_all), "union_candidates": len(union)},
            "features": {}, "contributions": [],
        })
        return r

    def answer(self, query: str, method: str = "full", top_k: int = 8) -> dict:
        if method == "bm25_rag":
            return self.run_bm25_rag(query, top_k=top_k)
        if method == "astar":
            return self.run_astar(query, top_k=top_k)
        if method == "mcts":
            return self.run_mcts(query, top_k=top_k)
        if method == "hybrid":
            return self.run_hybrid(query, top_k=top_k)
        if method == "full":
            return self.run_full(query, top_k=top_k)
        raise ValueError(f"unknown method: {method}")

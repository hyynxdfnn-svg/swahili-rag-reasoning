# -*- coding: utf-8 -*-
"""特征构建与置信度校准（逻辑回归 / Platt Scaling）。"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

FEATURE_NAMES = [
    "bm25_last", "bm25_mean", "sem_word", "sem_char", "sem_blend",
    "astar_score", "astar_present", "mcts_q", "mcts_visit_share", "mcts_present",
    "type_match", "rel_match", "len_norm", "coverage", "starts_primary",
]
FEATURE_ZH = [
    "末跳三元组BM25", "路径平均BM25", "词级语义相似度", "字符n-gram相似度", "融合语义相似度",
    "A*路径得分", "A*候选标记", "MCTS Q值", "MCTS访问占比", "MCTS候选标记",
    "答案类型匹配", "末跳关系匹配", "路径长度", "查询实体覆盖", "主实体起点",
]


def extract_features(space, path: dict, astar_map: Dict, mcts_map: Dict, bm25_norm: Sequence[float], doc_index: Dict[str, int]) -> np.ndarray:
    from .search import path_key

    kg = space.kg
    key = path_key(path["nodes"], path["preds"])
    a = astar_map.get(key)
    m = mcts_map.get(key)
    nodes, preds = path["nodes"], path["preds"]
    ptext = kg.path_text(nodes, preds)
    s_word, s_char = space.retriever.semantic_parts(space.query, ptext)
    doc_ids = []
    for i in range(len(preds)):
        t = kg.triple_by_key[(nodes[i], preds[i], nodes[i + 1])]
        doc_ids.append(doc_index[t["id"]])
    bm_vals = [bm25_norm[i] for i in doc_ids]
    cov = sum(1 for e in space.linked if e in nodes) / max(1, len(space.linked))
    feats = [
        bm_vals[-1], sum(bm_vals) / len(bm_vals),
        s_word, s_char, 0.5 * s_word + 0.5 * s_char,
        math.exp(-a["cost"]) if a else 0.0, 1.0 if a else 0.0,
        m["q"] if m else 0.0, m["visit_share"] if m else 0.0, 1.0 if m else 0.0,
        1.0 if kg.entities[nodes[-1]]["type"] == space.target_type else 0.0,
        1.0 if preds[-1] == space.expected_rel else 0.0,
        len(preds) / 3.0, cov, 1.0 if nodes[0] == space.seed else 0.0,
    ]
    return np.asarray(feats, dtype=float)


class LogisticCalibrator:
    """带 L2 正则的逻辑回归；输出经 Platt 缩放的概率。"""

    def __init__(self, l2: float = 0.05, lr: float = 0.25, iters: int = 3000):
        self.l2 = l2
        self.lr = lr
        self.iters = iters
        self.w = None
        self.b = 0.0
        self.mean = None
        self.std = None
        self.feature_names = FEATURE_NAMES

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std < 1e-8] = 1.0
        Xs = (X - self.mean) / self.std
        n, d = Xs.shape
        w = np.zeros(d)
        b = math.log((y.mean() + 1e-6) / (1 - y.mean() + 1e-6))
        for it in range(self.iters):
            z = Xs @ w + b
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            gw = (Xs.T @ (p - y)) / n + self.l2 * w
            gb = float((p - y).mean())
            w -= self.lr * gw
            b -= self.lr * gb
        self.w, self.b = w, b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        Xs = (X - self.mean) / self.std
        z = Xs @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def contributions(self, x: np.ndarray) -> List[Tuple[str, float]]:
        """返回标准化特征对 logit 的贡献，用于前端解释。"""
        xs = (np.asarray(x, dtype=float) - self.mean) / self.std
        contrib = xs * self.w
        pairs = sorted(zip(FEATURE_ZH, contrib.tolist()), key=lambda kv: -abs(kv[1]))
        return [(k, round(v, 4)) for k, v in pairs]

    def to_dict(self) -> dict:
        return {
            "mean": self.mean.tolist(), "std": self.std.tolist(), "w": self.w.tolist(), "b": float(self.b),
            "feature_names": FEATURE_NAMES, "feature_zh": FEATURE_ZH,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LogisticCalibrator":
        obj = cls()
        obj.mean = np.asarray(d["mean"]); obj.std = np.asarray(d["std"])
        obj.w = np.asarray(d["w"]); obj.b = float(d["b"])
        obj.feature_names = d.get("feature_names", FEATURE_NAMES)
        return obj


def expected_calibration_error(confidences: Sequence[float], corrects: Sequence[int], n_bins: int = 10) -> float:
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(corrects, dtype=float)
    if len(conf) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / len(conf)) * abs(corr[mask].mean() - conf[mask].mean())
    return float(ece)


def softmax(xs: Sequence[float], temp: float = 1.0) -> List[float]:
    arr = np.asarray(xs, dtype=float) / max(1e-6, temp)
    arr = arr - arr.max()
    e = np.exp(arr)
    return (e / e.sum()).tolist()

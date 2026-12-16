# -*- coding: utf-8 -*-
"""文本处理基础组件：分词、BM25、字符 n-gram TF-IDF 与余弦相似度。

为降低部署依赖，仅使用 Python 标准库实现。字符 n-gram 表示用于缓解斯瓦希里语
黏着形态（名词类前缀、动词屈折）造成的词形失配。
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from typing import Dict, Iterable, List, Sequence, Tuple

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)

STOPWORDS = {
    "na", "ya", "wa", "kwa", "ni", "ili", "la", "za", "cha", "katika", "hii", "hiyo",
    "huu", "huo", "hilo", "nini", "gani", "vipi", "ana", "kuna", "yake", "wake", "kama",
    "au", "pia", "baada", "kabla", "zaidi", "sana", "hapa", "kwenye", "kutoka", "hadi",
    "the", "of", "for", "to", "in", "on", "and", "a", "an", "is", "what", "which", "how",
    "does", "do", "with", "by",
}


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[\s\u3000]+", " ", text)
    return text


def raw_tokens(text: str) -> List[str]:
    return _WORD_RE.findall(normalize(text))


def tokenize(text: str, drop_stop: bool = True) -> List[str]:
    toks = raw_tokens(text)
    if drop_stop:
        return [t for t in toks if t not in STOPWORDS]
    return toks


def ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


class BM25Index:
    """Okapi BM25（Robertson & Zaragoza, 2009）。"""

    def __init__(self, docs: Sequence[dict], text_key: str = "text", k1: float = 1.5, b: float = 0.75):
        self.docs = list(docs)
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(d[text_key]) for d in self.docs]
        self.N = len(self.docs)
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        self.tf = [Counter(t) for t in self.doc_tokens]
        self.df: Dict[str, int] = defaultdict(int)
        for tf in self.tf:
            for term in tf:
                self.df[term] += 1
        self.idf = {
            term: math.log(1.0 + (self.N - df + 0.5) / (df + 0.5)) for term, df in self.df.items()
        }

    def score_tokens(self, q_tokens: Sequence[str]) -> List[float]:
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            dl = self.doc_len[i] or 1
            norm = self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
            for term in q_tokens:
                if term not in tf:
                    continue
                f = tf[term]
                s += self.idf.get(term, 0.0) * (f * (self.k1 + 1)) / (f + norm)
            scores.append(s)
        return scores

    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        scores = self.score_tokens(tokenize(query, drop_stop=True))
        order = sorted(range(self.N), key=lambda i: (-scores[i], i))[:top_k]
        return [(i, scores[i]) for i in order]


class NgramTFIDF:
    """字符 n-gram TF-IDF（可配置为词级），使用稀疏字典实现余弦相似度。"""

    def __init__(self, corpus: Iterable[str], ngram_range: Tuple[int, int] = (3, 5), word_level: bool = False):
        self.ngram_range = ngram_range
        self.word_level = word_level
        self.idf: Dict[str, float] = {}
        self.default_idf = 1.0
        docs = [self._features(t) for t in corpus]
        df: Dict[str, int] = defaultdict(int)
        for feats in docs:
            for k in feats:
                df[k] += 1
        n = len(docs) or 1
        self.idf = {k: math.log((n + 1.0) / (v + 1.0)) + 1.0 for k, v in df.items()}
        self.default_idf = math.log(n + 1.0) + 1.0

    def _features(self, text: str) -> Counter:
        norm = normalize(text)
        if self.word_level:
            return Counter(t for t in tokenize(norm, drop_stop=True))
        feats: Counter = Counter()
        for tok in raw_tokens(norm):
            padded = f"<{tok}>"
            for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
                if len(padded) < n:
                    continue
                for i in range(len(padded) - n + 1):
                    feats[padded[i : i + n]] += 1
        return feats

    def vector(self, text: str) -> Dict[str, float]:
        feats = self._features(text)
        vec = {}
        for k, v in feats.items():
            vec[k] = (1.0 + math.log(v)) * self.idf.get(k, self.default_idf)
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}

    def similarity(self, a: str, b: str) -> float:
        va, vb = self.vector(a), self.vector(b)
        if len(va) > len(vb):
            va, vb = vb, va
        return sum(v * vb.get(k, 0.0) for k, v in va.items())

    def vector_similarity(self, va: Dict[str, float], vb: Dict[str, float]) -> float:
        if len(va) > len(vb):
            va, vb = vb, va
        return sum(v * vb.get(k, 0.0) for k, v in va.items())


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)

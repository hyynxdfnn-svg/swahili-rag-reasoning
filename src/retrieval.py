# -*- coding: utf-8 -*-
"""检索模块：BM25 词项检索 + 词级/字符 n-gram 语义相似度。"""
from __future__ import annotations

from typing import Dict, List, Tuple

from .kg import KnowledgeGraph
from .text import BM25Index, NgramTFIDF, tokenize


class Retriever:
    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
        self.docs: List[dict] = []
        for t in kg.triples:
            text = kg.edge_text(t["head"], t["pred"], t["tail"])
            self.docs.append({**t, "text": text})
        self.bm25 = BM25Index(self.docs, text_key="text")
        self.word_model = NgramTFIDF([d["text"] for d in self.docs], word_level=True)
        self.char_model = NgramTFIDF([d["text"] for d in self.docs], ngram_range=(3, 5), word_level=False)
        self.doc_word_vecs = [self.word_model.vector(d["text"]) for d in self.docs]
        self.doc_char_vecs = [self.char_model.vector(d["text"]) for d in self.docs]
        self.max_bm25 = max(self._raw_bm25(" "), default=1.0) or 1.0

    def _raw_bm25(self, query: str) -> List[float]:
        return self.bm25.score_tokens(tokenize(query))

    def bm25_docs(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        idx = self.bm25.search(query, top_k=top_k)
        return idx

    def normalized_bm25(self, query: str) -> List[float]:
        scores = self._raw_bm25(query)
        m = max(scores) if scores else 0.0
        if m <= 0:
            return [0.0] * len(scores)
        return [s / m for s in scores]

    def semantic_parts(self, query: str, text: str):
        """返回 (词级 TF-IDF 余弦, 字符 n-gram 余弦)。"""
        qw = self.word_model.vector(query)
        qc = self.char_model.vector(query)
        tw = self.word_model.vector(text)
        tc = self.char_model.vector(text)
        s_word = sum(v * tw.get(k, 0.0) for k, v in qw.items())
        s_char = sum(v * tc.get(k, 0.0) for k, v in qc.items())
        return s_word, s_char

    def text_similarity(self, query: str, text: str) -> float:
        """词级 TF-IDF 余弦与字符 n-gram 余弦的加权融合，取值 [0,1]。"""
        s_word, s_char = self.semantic_parts(query, text)
        return 0.5 * s_word + 0.5 * s_char

    def doc_semantic(self, query: str, doc_idx: int) -> float:
        qw = self.word_model.vector(query)
        qc = self.char_model.vector(query)
        s_word = sum(v * self.doc_word_vecs[doc_idx].get(k, 0.0) for k, v in qw.items())
        s_char = sum(v * self.doc_char_vecs[doc_idx].get(k, 0.0) for k, v in qc.items())
        return 0.5 * s_word + 0.5 * s_char

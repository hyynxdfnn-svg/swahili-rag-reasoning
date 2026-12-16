# -*- coding: utf-8 -*-
"""实体链接与问句意图识别。

低资源语言缺乏成熟的形态分析器与语义解析器，本模块采用：
1) 最长别名匹配（覆盖标准斯瓦希里语、英文借词与中文别名）；
2) 基于编辑相似度的模糊匹配（容忍拼写变体）；
3) 线索词规则识别问句的目标答案类型。
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .kg import KnowledgeGraph
from .text import normalize, ratio, raw_tokens

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


class EntityLinker:
    def __init__(self, kg: KnowledgeGraph, fuzzy_threshold: float = 0.84):
        self.kg = kg
        self.fuzzy_threshold = fuzzy_threshold
        self.alias_map: Dict[str, str] = {}
        for eid, e in kg.entities.items():
            for a in set([e["sw"], e["zh"], e["en"]] + list(e["aliases"])):
                self.alias_map[normalize(a)] = eid
        # 长别名优先，避免 "dawa" 抢在 "dawa za wadudu" 之前命中
        self.aliases: List[Tuple[str, str]] = sorted(
            self.alias_map.items(), key=lambda kv: (-len(kv[0]), kv[0])
        )
        self._single_word = [(a, e) for a, e in self.aliases if " " not in a and len(a) >= 4]

    def link(self, query: str) -> List[dict]:
        q = normalize(query)
        padded = f" {q} "
        used = [False] * len(padded)
        matches: List[dict] = []
        for alias, eid in self.aliases:
            if not alias:
                continue
            if _CJK_RE.search(alias):
                # 中文无空格分词，直接子串匹配
                start = 0
                while True:
                    idx = q.find(alias, start)
                    if idx < 0:
                        break
                    if not any(used[max(0, idx - 1) : idx + len(alias) + 1]):
                        matches.append({"entity": eid, "start": idx, "end": idx + len(alias), "alias": alias, "method": "alias"})
                        for k in range(idx, idx + len(alias)):
                            used[k] = True
                    start = idx + len(alias)
                continue
            pat = re.compile(r"(?<![^\W_])" + re.escape(alias) + r"(?![^\W_])")
            for m in pat.finditer(q):
                s, e = m.start(), m.end()
                if any(used[max(0, s - 1) : e + 1]):
                    continue
                matches.append({"entity": eid, "start": s, "end": e, "alias": alias, "method": "alias"})
                for k in range(s, e):
                    used[k] = True
        # 模糊匹配：仅对未被任何别名覆盖的、长度>=4 的词
        for m in re.finditer(r"[^\W_]+", q):
            tok = m.group(0)
            if len(tok) < 4 or any(used[max(0, m.start() - 1) : m.end() + 1]):
                continue
            best, best_eid = 0.0, None
            for alias, eid in self._single_word:
                r = ratio(tok, alias)
                if r > best:
                    best, best_eid = r, eid
            if best_eid is not None and best >= self.fuzzy_threshold:
                matches.append({"entity": best_eid, "start": m.start(), "end": m.end(), "alias": tok, "method": "fuzzy", "score": round(best, 3)})
        matches.sort(key=lambda x: (x["start"], -(x["end"] - x["start"])))
        # 去重：同一实体多次出现保留首次
        seen = set()
        out = []
        for mm in matches:
            if mm["entity"] in seen:
                continue
            seen.add(mm["entity"])
            out.append(mm)
        return out


INTENT_CUES: List[Tuple[str, List[str]]] = [
    ("soil", ["udongo upi", "udongo gani", "aina gani ya udongo", "udongo unaofaa", "udongo mzuri", "kwenye udongo gani", "soil gani"]),
    ("outcome", ["huongeza nini", "faida gani", "manufaa gani", "matokeo gani", "kunaleta faida", "yanatarajiwa", "huongeza", "benefit", "benefits", "advantage", "increase", "effect"]),
    ("resource", ["rasilimali", "inahitaji", "zinazohitajika", "inayohitajika", "inayotumia", "hutumia", "resource", "resources", "require", "requires", "need", "needs"]),
    ("practice", ["nifanyeje", "kutatua", "kutatuliwa", "linatatuliwa", "mbinu gani", "mbinu mwafaka", "kudhibiti", "kushughulikia", "kuondoa", "solve", "how to", "what should", "treat", "control", "manage"]),
]

TARGET_TO_REL = {
    "soil": "hupendwa_na_udongo",
    "practice": "hutatuliwa_na",
    "resource": "hutumia",
    "outcome": "huongeza",
}

TARGET_ZH = {"soil": "土壤", "practice": "农艺措施", "resource": "资源", "outcome": "效果"}


class IntentClassifier:
    def classify(self, query: str) -> dict:
        q = normalize(query)
        hits: Dict[str, List[str]] = {}
        for target, cues in INTENT_CUES:
            found = [c for c in cues if c in q]
            if found:
                hits[target] = found
        for target, _ in INTENT_CUES:
            if target in hits:
                return {
                    "target_type": target,
                    "expected_rel": TARGET_TO_REL[target],
                    "cues": hits[target],
                    "scores": {k: len(v) for k, v in hits.items()},
                    "method": "rule",
                }
        return {"target_type": "practice", "expected_rel": "hutatuliwa_na", "cues": [], "scores": {}, "method": "default"}

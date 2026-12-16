# -*- coding: utf-8 -*-
"""图上的路径搜索：A* 启发式搜索与 UCT 蒙特卡洛树搜索（MCTS）。"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .kg import KnowledgeGraph
from .retrieval import Retriever


@dataclass
class SearchConfig:
    max_depth: int = 3
    astar_top_k: int = 12
    astar_heuristic_weight: float = 0.35
    astar_edge_semantic_weight: float = 0.55
    astar_max_expansions: int = 4000
    mcts_simulations: int = 180
    mcts_c: float = 1.0
    mcts_rollout_policy: str = "soft"  # soft: 以 0.7 概率选语义最高动作；random: 纯随机
    seed: int = 7


def path_key(nodes: Sequence[str], preds: Sequence[str]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    return (tuple(nodes), tuple(preds))


class SearchSpace:
    """封装一次查询的搜索约束：起点、目标类型、类型图可达性与动作集合。"""

    def __init__(self, kg: KnowledgeGraph, retriever: Retriever, query: str, seed: str, target_type: str, expected_rel: str, linked: Sequence[str]):
        self.kg = kg
        self.retriever = retriever
        self.query = query
        self.seed = seed
        self.target_type = target_type
        self.expected_rel = expected_rel
        self.linked = list(linked)
        d = kg.type_distance(kg.entities[seed]["type"], target_type)
        self.min_hops = d if d is not None else 3
        self.max_depth = max(1, min(3, self.min_hops))
        self._action_cache: Dict[str, List[Tuple[str, str]]] = {}

    def is_terminal(self, nodes: Sequence[str]) -> bool:
        return self.kg.entities[nodes[-1]]["type"] == self.target_type and len(nodes) > 1

    def actions(self, nodes: Sequence[str]) -> List[Tuple[str, str]]:
        node = nodes[-1]
        if len(nodes) - 1 >= self.max_depth or self.is_terminal(nodes):
            return []
        if node in self._action_cache:
            return [a for a in self._action_cache[node] if a[1] not in nodes]
        acts = []
        for pred, tail in self.kg.out_edges.get(node, []):
            # 必须能够按类型图在剩余步数内到达目标类型
            dist = self.kg.type_distance(self.kg.entities[tail]["type"], self.target_type)
            if dist is None:
                continue
            acts.append((pred, tail))
        self._action_cache[node] = acts
        return [a for a in acts if a[1] not in nodes]

    def edge_sem(self, head: str, pred: str, tail: str) -> float:
        return self.retriever.text_similarity(self.query, self.kg.edge_text(head, pred, tail))

    def terminal_reward(self, nodes: Sequence[str], preds: Sequence[str]) -> float:
        ptext = self.kg.path_text(list(nodes), list(preds))
        sem = self.retriever.text_similarity(self.query, ptext)
        cov = sum(1 for e in self.linked if e in nodes) / max(1, len(self.linked))
        last_doc = self.kg.triple_by_key[(nodes[-2], preds[-1], nodes[-1])]
        bm = self.retriever.normalized_bm25(self.query)[self.retriever.docs.index(next(d for d in self.retriever.docs if d["id"] == last_doc["id"]))]
        type_ok = 1.0 if self.kg.entities[nodes[-1]]["type"] == self.target_type else 0.0
        rel_ok = 1.0 if preds[-1] == self.expected_rel else 0.0
        return max(0.0, min(1.0, 0.42 * sem + 0.18 * cov + 0.18 * bm + 0.14 * type_ok + 0.08 * rel_ok - 0.03 * (len(preds) - 1)))


def _path_record(space: SearchSpace, nodes: Sequence[str], preds: Sequence[str]) -> dict:
    ptext = space.kg.path_text(list(nodes), list(preds))
    return {
        "nodes": list(nodes),
        "preds": list(preds),
        "answer": nodes[-1],
        "answer_sw": space.kg.sw(nodes[-1]),
        "answer_zh": space.kg.zh(nodes[-1]),
        "text": ptext,
        "reward": space.terminal_reward(nodes, preds),
    }


def astar_search(space: SearchSpace, top_k: int = 12, cfg: Optional[SearchConfig] = None) -> List[dict]:
    """A* 搜索：g 为语义边代价累加，h 为按类型图计算的剩余跳数下界。"""
    import heapq

    cfg = cfg or SearchConfig()
    h0 = space.kg.type_distance(space.kg.entities[space.seed]["type"], space.target_type)
    if h0 is None:
        return []
    start_nodes = (space.seed,)
    start_preds: Tuple[str, ...] = ()
    counter = 0
    pq = [(cfg.astar_heuristic_weight * h0, 0.0, counter, start_nodes, start_preds)]
    results: List[dict] = []
    seen_keys = set()
    expansions = 0
    while pq and expansions < cfg.astar_max_expansions:
        f, g, _, nodes, preds = heapq.heappop(pq)
        expansions += 1
        if space.is_terminal(nodes):
            key = path_key(nodes, preds)
            if key not in seen_keys:
                seen_keys.add(key)
                rec = _path_record(space, nodes, preds)
                rec["cost"] = g
                rec["score"] = math.exp(-g)
                rec["source"] = "astar"
                results.append(rec)
                if len(results) >= top_k:
                    break
            continue
        for pred, tail in space.actions(nodes):
            if tail in nodes:
                continue
            sim = space.edge_sem(nodes[-1], pred, tail)
            step = 1.0 - cfg.astar_edge_semantic_weight * sim
            g2 = g + step
            h2 = space.kg.type_distance(space.kg.entities[tail]["type"], space.target_type) or 0
            f2 = g2 + cfg.astar_heuristic_weight * h2
            counter += 1
            heapq.heappush(pq, (f2, g2, counter, nodes + (tail,), preds + (pred,)))
    results.sort(key=lambda r: r["cost"])
    return results


@dataclass
class MCTSNode:
    nodes: Tuple[str, ...]
    preds: Tuple[str, ...]
    parent: Optional["MCTSNode"] = None
    visits: int = 0
    value_sum: float = 0.0
    children: List["MCTSNode"] = field(default_factory=list)
    untried: Optional[List[Tuple[str, str]]] = None
    reward: Optional[float] = None

    @property
    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


def mcts_search(space: SearchSpace, cfg: Optional[SearchConfig] = None) -> List[dict]:
    """UCT 蒙特卡洛树搜索。

    选择: argmax Q(s,a) + c * sqrt(ln N(s) / N(s,a))
    扩展: 每次模拟扩展一个未尝试动作
    模拟: 语义启发式 rollout 至终止或深度上限
    回传: 终止路径的复合奖励（语义对齐、实体覆盖、BM25、类型/关系匹配、长度惩罚）
    """
    cfg = cfg or SearchConfig()
    if space.kg.type_distance(space.kg.entities[space.seed]["type"], space.target_type) is None:
        return []
    rng = random.Random(cfg.seed)
    root = MCTSNode((space.seed,), ())

    def terminal(n: MCTSNode) -> bool:
        return space.is_terminal(n.nodes)

    def expand_actions(n: MCTSNode) -> List[Tuple[str, str]]:
        acts = space.actions(n.nodes)
        acts = sorted(acts, key=lambda a: -space.edge_sem(n.nodes[-1], a[0], a[1]))
        return acts

    def evaluate(n: MCTSNode) -> float:
        return space.terminal_reward(n.nodes, n.preds)

    def best_uct(n: MCTSNode) -> MCTSNode:
        log_n = math.log(max(1, n.visits))
        return max(n.children, key=lambda c: c.q + cfg.mcts_c * math.sqrt(log_n / max(1, c.visits)))

    for _ in range(cfg.mcts_simulations):
        node = root
        # 1. 选择：当前节点已完全展开且有子节点时，按 UCT 下行
        while not terminal(node) and node.untried is not None and len(node.untried) == 0 and node.children:
            node = best_uct(node)
        # 2. 扩展
        if not terminal(node) and len(node.nodes) - 1 < space.max_depth:
            if node.untried is None:
                node.untried = expand_actions(node)
            if node.untried:
                pred, tail = node.untried.pop(0)
                child = MCTSNode(node.nodes + (tail,), node.preds + (pred,), parent=node)
                node.children.append(child)
                node = child
        # 3. 模拟（rollout）
        end = node
        if not terminal(node):
            rnodes, rpreds = list(node.nodes), list(node.preds)
            while len(rpreds) < space.max_depth and not space.is_terminal(rnodes):
                acts = space.actions(rnodes)
                if not acts:
                    break
                acts = sorted(acts, key=lambda a: -space.edge_sem(rnodes[-1], a[0], a[1]))
                if rng.random() < 0.7 and len(acts) >= 1:
                    pick = acts[0] if (len(acts) == 1 or rng.random() < 0.75) else acts[1]
                else:
                    pick = rng.choice(acts)
                rpreds.append(pick[0])
                rnodes.append(pick[1])
            reward = space.terminal_reward(rnodes, rpreds) if space.is_terminal(rnodes) else 0.0
        else:
            reward = evaluate(node)
        # 4. 回传（沿树中节点）
        cur: Optional[MCTSNode] = node
        while cur is not None:
            cur.visits += 1
            cur.value_sum += reward
            cur = cur.parent

    # 收集树中所有终止节点
    terminals: List[MCTSNode] = []
    stack = [root]
    while stack:
        n = stack.pop()
        if terminal(n):
            terminals.append(n)
        stack.extend(n.children)
    if not terminals:
        return []
    total_terminal_visits = sum(n.visits for n in terminals) or 1
    recs = []
    for n in terminals:
        rec = _path_record(space, n.nodes, n.preds)
        rec["q"] = n.q
        rec["visits"] = n.visits
        rec["visit_share"] = n.visits / total_terminal_visits
        rec["score"] = n.q
        rec["source"] = "mcts"
        recs.append(rec)
    recs.sort(key=lambda r: (-r["visits"], -r["q"]))
    return recs

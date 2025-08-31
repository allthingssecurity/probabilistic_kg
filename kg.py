from __future__ import annotations
from collections import defaultdict
from typing import Dict, Set, Tuple, Iterable, List

Triple = Tuple[str, str, str]


class KnowledgeGraph:
    def __init__(self) -> None:
        # relation -> set of (head, tail)
        self.facts: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)

    def add(self, h: str, r: str, t: str) -> None:
        self.facts[r].add((h, t))

    def add_many(self, triples: Iterable[Triple]) -> None:
        for h, r, t in triples:
            self.add(h, r, t)

    def has(self, h: str, r: str, t: str) -> bool:
        return (h, t) in self.facts.get(r, set())

    def all_triples(self) -> Iterable[Triple]:
        for r, pairs in self.facts.items():
            for h, t in pairs:
                yield (h, r, t)

    def entities(self) -> Set[str]:
        ents: Set[str] = set()
        for r, pairs in self.facts.items():
            for h, t in pairs:
                ents.add(h)
                ents.add(t)
        return ents

    def relations(self) -> Set[str]:
        return set(self.facts.keys())

    def neighbors(self, node: str, rel: str | None = None) -> List[Tuple[str, str]]:
        # returns list of (relation, neighbor)
        out: List[Tuple[str, str]] = []
        if rel is None:
            for r, pairs in self.facts.items():
                for h, t in pairs:
                    if h == node:
                        out.append((r, t))
        else:
            for h, t in self.facts.get(rel, set()):
                if h == node:
                    out.append((rel, t))
        return out


def build_toy_family_kg() -> KnowledgeGraph:
    kg = KnowledgeGraph()
    triples: List[Triple] = [
        ("John", "Parent", "Mary"),
        ("Mary", "Parent", "Alice"),
        ("Alice", "Parent", "Bob"),
        ("Tom", "Sibling", "Mary"),
        ("Mary", "Sibling", "Tom"),
        ("John", "Spouse", "Jane"),
        ("Jane", "Parent", "Mary"),
        ("Jane", "Sibling", "Paul"),
        ("Paul", "Parent", "Nina"),
        ("Nina", "Parent", "Ivy"),
        # Seed a few derived relations so rule miner can learn them
        ("John", "Grandparent", "Alice"),
        ("Jane", "Grandparent", "Alice"),
        ("John", "Ancestor", "Mary"),
        ("Mary", "Ancestor", "Alice"),
    ]
    kg.add_many(triples)
    return kg

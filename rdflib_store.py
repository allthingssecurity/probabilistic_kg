from __future__ import annotations
from typing import Iterable, Tuple, List
from rdflib import Graph, URIRef


class RDFStore:
    def __init__(self) -> None:
        self.g = Graph()

    def add_triples(self, triples: Iterable[Tuple[str, str, str]]) -> None:
        for h, r, t in triples:
            self.g.add((URIRef(h), URIRef(r), URIRef(t)))

    def all_triples(self) -> List[Tuple[str, str, str]]:
        out: List[Tuple[str, str, str]] = []
        for s, p, o in self.g:
            out.append((str(s), str(p), str(o)))
        return out


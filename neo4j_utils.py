from __future__ import annotations
import os
from typing import Iterable, Tuple, List

try:
    from neo4j import GraphDatabase
except Exception:  # pragma: no cover - optional dependency
    GraphDatabase = None  # type: ignore


def get_driver():  # pragma: no cover
    if GraphDatabase is None:
        raise RuntimeError("neo4j package not installed. pip install neo4j")
    uri = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
    user = os.environ.get("NEO4J_USER", "neo4j")
    pwd = os.environ.get("NEO4J_PASSWORD", "password")
    return GraphDatabase.driver(uri, auth=(user, pwd))


def load_triples(triples: Iterable[Tuple[str, str, str]]):  # pragma: no cover
    driver = get_driver()
    with driver.session() as session:
        session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (n:Entity) REQUIRE n.name IS UNIQUE")
        for h, r, t in triples:
            session.run(
                "MERGE (h:Entity {name:$h})\n"
                "MERGE (t:Entity {name:$t})\n"
                f"MERGE (h)-[:{r}]->(t)",
                {"h": h, "t": t},
            )


def bulk_load_triples(triples: List[Tuple[str, str, str]], batch_size: int = 5000):  # pragma: no cover
    driver = get_driver()
    with driver.session() as session:
        session.run("CREATE CONSTRAINT IF NOT EXISTS FOR (n:Entity) REQUIRE n.name IS UNIQUE")
        # Group by relation to avoid APOC dependency
        by_rel: dict[str, List[Tuple[str, str]]] = {}
        for h, r, t in triples:
            by_rel.setdefault(r, []).append((h, t))
        for r, pairs in by_rel.items():
            for i in range(0, len(pairs), batch_size):
                chunk = pairs[i:i+batch_size]
                session.run(
                    "UNWIND $rows AS row "
                    "MERGE (h:Entity {name: row.h}) "
                    "MERGE (t:Entity {name: row.t}) "
                    f"MERGE (h)-[:{r}]->(t)",
                    {"rows": [{"h": h, "t": t} for h, t in chunk]},
                )


def fetch_triples() -> List[Tuple[str, str, str]]:  # pragma: no cover
    driver = get_driver()
    triples: List[Tuple[str, str, str]] = []
    with driver.session() as session:
        res = session.run("MATCH (h:Entity)-[r]->(t:Entity) RETURN h.name AS h, type(r) AS r, t.name AS t")
        for rec in res:
            triples.append((rec["h"], rec["r"], rec["t"]))
    return triples

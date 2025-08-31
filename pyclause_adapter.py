from __future__ import annotations
from typing import Iterable, List, Tuple, Dict, FrozenSet

from .kg import KnowledgeGraph
from .rule_mining import Rule, UnaryRule
from .contexts import discover_contexts as fallback_discover


def discover_contexts_pyclause(
    kg: KnowledgeGraph,
    train_triples: Iterable[Tuple[str, str, str]],
    anyburl_rules: Iterable[str] | None,
) -> Tuple[Dict[int, object], Dict[Tuple[str, str, str], int]]:
    """Use PyClause to discover contexts by abducing minimal rule-sets explaining each fact.

    If PyClause is unavailable, raises ImportError. For convenience, callers can
    fall back to `contexts.discover_contexts` with mined rules.
    """
    try:
        import pyclause  # type: ignore
    except Exception as e:  # pragma: no cover
        raise ImportError(
            "PyClause not installed. Install from its source or PyPI if available."
        ) from e

    # NOTE: This is a placeholder interface; actual integration depends on PyClause's API.
    # Here, we assume PyClause can take facts + textual rules and return per-fact rule IDs used.
    # Pseudocode-like integration:
    facts = list(train_triples)
    rules = list(anyburl_rules or [])
    explanations = pyclause.explain(facts=facts, rules=rules)  # returns List[List[int]]

    # Build context clusters by identical explanation sets
    context_index: Dict[FrozenSet[int], int] = {}
    contexts: Dict[int, object] = {}
    triple_to_ctx: Dict[Tuple[str, str, str], int] = {}
    next_id = 0
    for triple, expl in zip(facts, explanations):
        key = frozenset(expl)
        if key not in context_index:
            context_index[key] = next_id
            contexts[next_id] = {"id": next_id, "rule_ids": list(key), "support_facts": 0}
            next_id += 1
        cid = context_index[key]
        contexts[cid]["support_facts"] += 1
        triple_to_ctx[triple] = cid

    return contexts, triple_to_ctx


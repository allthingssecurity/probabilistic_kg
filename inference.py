from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

from .kg import KnowledgeGraph
from .rule_mining import Rule, UnaryRule
from .contexts import Context, rules_that_entail
from .pc import PCParams, combine_noisy_or


@dataclass
class InferenceResult:
    triple: Tuple[str, str, str]
    probability: float
    supporting_rules: List[str]


def infer_probability(
    kg: KnowledgeGraph,
    triple: Tuple[str, str, str],
    contexts: Dict[int, Context],
    params: PCParams,
    binary_rules: Iterable[Rule],
    unary_rules: Iterable[UnaryRule],
) -> InferenceResult:
    h, r, t = triple
    # Find which contexts (as sets of rules) support the triple
    brs, urs = rules_that_entail(kg, h, r, t, binary_rules, unary_rules)
    # If no rules fire, return a small baseline prior
    if not brs and not urs:
        p = 0.1
        rules_str: List[str] = []
        return InferenceResult(triple=triple, probability=p, supporting_rules=rules_str)
    # Identify context IDs that match this exact rule set
    supporting_cids = []
    for cid, ctx in contexts.items():
        if ctx.binary_rules == brs and ctx.unary_rules == urs:
            supporting_cids.append(cid)
    p = combine_noisy_or(supporting_cids, params)
    rules_str = [str(r) for r in sorted(brs, key=lambda x: (x.head, x.r1, x.r2))]
    rules_str += [str(u) for u in sorted(urs, key=lambda x: (x.head, x.body, x.symmetry))]
    return InferenceResult(triple=triple, probability=p, supporting_rules=rules_str)

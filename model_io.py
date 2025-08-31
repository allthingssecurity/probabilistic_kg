from __future__ import annotations
import json
from typing import Dict, List, Tuple

from .rule_mining import Rule, UnaryRule
from .contexts import Context


def rule_to_dict(r: Rule | UnaryRule) -> dict:
    if isinstance(r, Rule):
        return {"type": "binary", "r1": r.r1, "r2": r.r2, "head": r.head}
    else:
        return {"type": "unary", "body": r.body, "head": r.head, "symmetry": r.symmetry}


def dict_to_rule(d: dict) -> Rule | UnaryRule:
    if d["type"] == "binary":
        return Rule(r1=d["r1"], r2=d["r2"], head=d["head"])
    else:
        return UnaryRule(body=d["body"], head=d["head"], symmetry=bool(d.get("symmetry", False)))


def save_model(
    path: str,
    binary_rules: List[Rule],
    unary_rules: List[UnaryRule],
    contexts: Dict[int, Context],
    theta: Dict[int, float],
) -> None:
    # Map rules to indices for compact context storage
    bin_list = [rule_to_dict(r) for r in binary_rules]
    un_list = [rule_to_dict(u) for u in unary_rules]
    bin_index = {tuple(bin_list[i].items()): i for i in range(len(bin_list))}
    un_index = {tuple(un_list[i].items()): i for i in range(len(un_list))}

    def bin_id(r: Rule) -> int:
        return bin_index[tuple(rule_to_dict(r).items())]

    def un_id(u: UnaryRule) -> int:
        return un_index[tuple(rule_to_dict(u).items())]

    ctx_serialized = []
    for cid, ctx in contexts.items():
        ctx_serialized.append(
            {
                "id": cid,
                "binary": sorted([bin_id(r) for r in ctx.binary_rules]),
                "unary": sorted([un_id(u) for u in ctx.unary_rules]),
            }
        )

    data = {
        "binary_rules": bin_list,
        "unary_rules": un_list,
        "contexts": ctx_serialized,
        "theta": theta,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_model(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    binary_rules = [dict_to_rule(d) for d in data["binary_rules"]]
    unary_rules = [dict_to_rule(d) for d in data["unary_rules"]]

    # Rebuild contexts with rule objects
    contexts: Dict[int, Context] = {}
    for c in data["contexts"]:
        cid = int(c["id"])
        brs = frozenset(binary_rules[i] for i in c["binary"])
        urs = frozenset(unary_rules[i] for i in c["unary"])
        contexts[cid] = Context(id=cid, binary_rules=brs, unary_rules=urs, support_facts=0, negative_hits=0)

    theta = {int(k) if not isinstance(k, int) else k: float(v) for k, v in data["theta"].items()}
    return binary_rules, unary_rules, contexts, theta


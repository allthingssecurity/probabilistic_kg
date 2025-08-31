from __future__ import annotations
from typing import List, Tuple

from .kg import build_toy_family_kg
from .rule_mining import mine_binary_path_rules, mine_unary_rules
from .contexts import discover_contexts
from .pc import estimate_with_negatives
from .inference import infer_probability


def run_demo():
    kg = build_toy_family_kg()
    print("Toy KG triples:")
    for h, r, t in sorted(kg.all_triples()):
        print(f"  ({h}, {r}, {t})")

    # Mine rules
    bin_rules = mine_binary_path_rules(kg, min_support=1, min_conf=0.2)
    un_rules = mine_unary_rules(kg, min_support=1, min_conf=0.3)
    binary = list(bin_rules.keys())
    unary = list(un_rules.keys())

    print("\nMined binary path rules (with support/confidence):")
    for r in binary:
        stat = bin_rules[r]
        print(f"  {r}  [support={stat.support}, conf={stat.confidence:.2f}]")

    print("\nMined unary rules (with support/confidence):")
    for r in unary:
        stat = un_rules[r]
        print(f"  {r}  [support={stat.support}, conf={stat.confidence:.2f}]")

    # Use a subset of known facts as training (here we use all as positives)
    train = list(kg.all_triples())
    contexts, triple_to_ctx = discover_contexts(kg, train, binary, unary)
    print(f"\nDiscovered {len(contexts)} contexts from training facts.")

    # For demo simplicity, we leave negative_hits=0; estimator applies smoothing.
    params = estimate_with_negatives(contexts)

    # Inference examples
    queries: List[Tuple[str, str, str]] = [
        ("John", "Grandparent", "Alice"),
        ("Mary", "Ancestor", "Bob"),
        ("Tom", "Sibling", "Mary"),
        ("John", "Parent", "Alice"),  # false in KG, but derivable via rules?
    ]
    print("\nInference:")
    for q in queries:
        res = infer_probability(kg, q, contexts, params, binary, unary)
        print(f"  {q} -> p={res.probability:.2f}")
        if res.supporting_rules:
            for s in res.supporting_rules[:3]:
                print(f"     via {s}")
        else:
            print("     no supporting rules")


if __name__ == "__main__":
    run_demo()


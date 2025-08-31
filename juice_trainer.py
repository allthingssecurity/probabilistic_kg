from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Iterable, Tuple, List, Set


@dataclass
class JuiceModel:
    # Context weights learned via EM or closed-form
    theta: Dict[int, float]
    # Map triple -> supporting context IDs (precomputed)
    triple_to_cids: Dict[Tuple[str, str, str], List[int]]


def train_with_juice(
    triple_to_candidates: Dict[Tuple[str, str, str], List[int]],
    positives: Set[Tuple[str, str, str]],
    max_iter: int = 30,
    alpha: float = 1.0,
) -> JuiceModel:
    """EM training for a mixture over contexts.

    - Each triple has a set of candidate contexts (which can explain it).
    - For positive triples, we treat the latent generator as one of the candidates.
    - EM estimates context weights (theta) with Dirichlet(alpha) prior.
    """
    # Initialize uniform weights over all contexts encountered
    all_cids: Set[int] = set()
    for cids in triple_to_candidates.values():
        all_cids.update(cids)
    if not all_cids:
        return JuiceModel(theta={}, triple_to_cids={})
    theta: Dict[int, float] = {cid: 1.0 / len(all_cids) for cid in all_cids}

    # EM loop
    for _ in range(max_iter):
        # E-step: responsibilities per context
        resp_sum: Dict[int, float] = {cid: 0.0 for cid in all_cids}
        total_resp = 0.0
        for t in positives:
            cids = triple_to_candidates.get(t, [])
            if not cids:
                continue
            denom = sum(theta[c] for c in cids)
            if denom <= 0:
                # Reinitialize small uniform
                for c in cids:
                    theta[c] = max(theta.get(c, 0.0), 1e-6)
                denom = sum(theta[c] for c in cids)
            for c in cids:
                r = theta[c] / denom
                resp_sum[c] += r
                total_resp += r
        # M-step: update theta with smoothing
        total_mass = sum(resp_sum.values()) + alpha * len(all_cids)
        for c in all_cids:
            theta[c] = (resp_sum[c] + alpha) / total_mass

    # Output model
    return JuiceModel(theta=theta, triple_to_cids={t: c for t, c in triple_to_candidates.items()})


def score_query_with_juice(model: JuiceModel, supporting_cids: Iterable[int]) -> float:
    # Combine via Noisy-OR over learned context reliabilities
    prod = 1.0
    for cid in supporting_cids:
        prod *= (1.0 - model.theta.get(cid, 0.2))
    return 1.0 - prod

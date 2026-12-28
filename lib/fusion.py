"""Reciprocal rank fusion over unique messages rather than overlapping chunks."""

from math import isfinite

from lib.timing import log_duration


@log_duration("rank_fusion")
def reciprocal_rank_fusion(rankings: dict[str, list[dict]], *, k: float = 60,
                           weights: dict[str, float] | None = None, limit: int = 10) -> list[dict]:
    if not isfinite(k) or k <= 0:
        raise ValueError("RRF k must be finite and positive")
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    weights = weights if weights is not None else {name: 1.0 for name in rankings}
    if set(weights) != set(rankings) or any(not isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("weights must be finite and nonnegative for every ranking")
    if not any(weights.values()):
        raise ValueError("at least one RRF weight must be positive")
    fused = {}
    for name, hits in rankings.items():
        if weights[name] == 0:
            continue
        seen = set()
        rank = 0
        for hit in hits:
            document_id = hit["id"]
            if document_id in seen:
                continue
            seen.add(document_id)
            rank += 1
            if document_id not in fused:
                fused[document_id] = dict(hit, score=0.0, retrieval={})
            result = fused[document_id]
            result["score"] += weights[name] / (k + rank)
            evidence = {"rank": rank, "score": hit["score"]}
            if "matched_chunk" in hit:
                evidence["chunk"] = hit["matched_chunk"]
            result["retrieval"][name] = evidence
    return sorted(fused.values(), key=lambda hit: (-hit["score"], hit["id"]))[:limit]

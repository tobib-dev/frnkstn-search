"""Local cross-encoder reranking with batched query/passage inference."""

from functools import cached_property
from math import isfinite

from lib.chunking import Chunker
from lib.search_utils import ChunkConfig, RerankConfig, validate_document, validate_search
from lib.timing import log_duration
from lib.phases import check_deadline


class CrossEncoderReranker:
    def __init__(self, config: RerankConfig | None = None, *, encoder=None):
        self.config = config or RerankConfig()
        self.encoder = encoder
        self.chunker = Chunker(ChunkConfig(
            strategy="fixed", max_words=self.config.passage_max_words,
            overlap_words=self.config.passage_overlap_words,
            min_words=min(ChunkConfig().min_words, self.config.passage_max_words),
        ))

    @cached_property
    def model(self):
        if self.encoder is not None:
            return self.encoder
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        return TextCrossEncoder(model_name=self.config.model)

    def _passages(self, hit: dict) -> list[str]:
        evidence = [hit.get("matched_chunk", {})]
        retrieval = hit.get("retrieval", {})
        if isinstance(retrieval, dict):
            evidence.extend(source.get("chunk", {}) for source in retrieval.values() if isinstance(source, dict))
        texts = []
        for chunk in evidence:
            text = chunk.get("text") if isinstance(chunk, dict) else None
            if isinstance(text, str) and text.strip() and text in hit["content"]:
                texts.append(text)
        if not texts:
            texts = [hit["content"]]
        passages = []
        for text in dict.fromkeys(texts):
            for chunk in self.chunker.split(text):
                if chunk.text not in passages:
                    passages.append(chunk.text)
                if len(passages) == self.config.max_passages_per_message:
                    return passages
        return passages

    def _candidates(self, hits: list[dict]) -> list[dict]:
        candidates = []
        seen = set()
        for hit in hits:
            validate_document(hit)
            if hit["id"] not in seen:
                seen.add(hit["id"])
                candidates.append(hit)
        return candidates

    @log_duration("cross_encoder_rerank_batch")
    def rerank_batch(self, batches: list[tuple[str, list[dict]]], *, limit: int) -> list[list[dict]]:
        pairs, owners, candidates = [], [], []
        for batch_index, (query, hits) in enumerate(batches):
            check_deadline()
            validate_search(query, limit)
            group = self._candidates(hits) if limit and query.strip() else []
            candidates.append(group)
            for hit_index, hit in enumerate(group):
                for passage in self._passages(hit):
                    pairs.append((query, passage))
                    owners.append((batch_index, hit_index, passage))
        if not pairs:
            return [[] for _ in batches]

        check_deadline()
        scores = []
        for score in self.model.rerank_pairs(pairs, batch_size=self.config.batch_size):
            check_deadline()
            scores.append(float(score))
        check_deadline()
        if len(scores) != len(pairs) or not all(isfinite(score) for score in scores):
            raise RuntimeError("cross-encoder must return one finite score per query/passage pair")
        best = {}
        for (batch_index, hit_index, passage), score in zip(owners, scores):
            key = (batch_index, hit_index)
            if key not in best or score > best[key][0]:
                best[key] = (score, passage)
        results = []
        for batch_index, group in enumerate(candidates):
            ranked = []
            for hit_index, hit in enumerate(group):
                score, passage = best[(batch_index, hit_index)]
                result = dict(hit, retrieval_score=hit["score"], rerank_score=score, score=score)
                if "retrieval" in hit:
                    result["rrf_score"] = hit["score"]
                result["rerank"] = {
                    "model": self.config.model, "rank_before": hit_index + 1, "passage": passage,
                }
                ranked.append(result)
            ranked.sort(key=lambda hit: (-hit["score"], hit["rerank"]["rank_before"], hit["id"]))
            results.append(ranked[:limit])
        return results

    @log_duration("cross_encoder_rerank")
    def rerank(self, query: str, hits: list[dict], *, limit: int) -> list[dict]:
        return self.rerank_batch([(query, hits)], limit=limit)[0]

"""Service facade for M1 airframe lexical BM25 recall."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from drone_part_recall.airframe_term_fetch.bm25_scorer import (
    AirframeBm25Index,
    sanitize_extreme_score,
    stable_logsumexp_softmax,
    stable_sigmoid,
    tokenize_drone_text,
)
from drone_part_recall.airframe_term_fetch.contracts import (
    AirframePartDocument,
    AirframeTermHit,
    AirframeTermQuery,
    AirframeTermResult,
    Bm25HyperParams,
)


class AirframeTermFetchService:
    """Builds and queries the BM25 index for agricultural drone spare parts."""

    CHANNEL_NAME = "airframe_bm25"

    def __init__(
        self,
        documents: Iterable[AirframePartDocument] = (),
        params: Bm25HyperParams | None = None,
    ) -> None:
        self._params = params or Bm25HyperParams()
        self._params.validate()
        self._documents: list[AirframePartDocument] = list(documents)
        self._index = AirframeBm25Index(self._documents, self._params)

    @property
    def document_count(self) -> int:
        return self._index.doc_count

    def rebuild_index(self, documents: Iterable[AirframePartDocument]) -> int:
        self._documents = list(documents)
        self._index = AirframeBm25Index(self._documents, self._params)
        return self._index.doc_count

    def search(self, query: AirframeTermQuery) -> AirframeTermResult:
        if query.top_k <= 0:
            return AirframeTermResult(
                query_id=query.query_id,
                channel_name=self.CHANNEL_NAME,
                hits=(),
                query_tokens=tuple(tokenize_drone_text(query.query_text)),
                sanitized_extreme_count=0,
                probability_sum=0.0,
            )

        query_tokens = tuple(dict.fromkeys(tokenize_drone_text(query.query_text)))
        scored, sanitized_count = self._index.score_documents(
            query_text=query.query_text,
            airframe_model=query.airframe_model,
            prefer_exact_model=query.prefer_exact_model,
        )
        top_items = scored[: query.top_k]
        if not top_items:
            return AirframeTermResult(
                query_id=query.query_id,
                channel_name=self.CHANNEL_NAME,
                hits=(),
                query_tokens=query_tokens,
                sanitized_extreme_count=sanitized_count,
                probability_sum=0.0,
            )

        raw_scores = [item[1] for item in top_items]
        probs = stable_logsumexp_softmax(
            raw_scores,
            temperature=self._params.softmax_temperature,
        )
        hits: list[AirframeTermHit] = []
        for rank_idx, ((doc, raw_score, matched, model_ok), prob) in enumerate(
            zip(top_items, probs),
            start=1,
        ):
            hits.append(
                AirframeTermHit(
                    sku=doc.sku,
                    part_name=doc.part_name,
                    category=doc.category,
                    raw_bm25=raw_score,
                    stable_prob=prob,
                    stable_sigmoid=stable_sigmoid(raw_score),
                    rank=rank_idx,
                    matched_terms=matched,
                    airframe_matched=model_ok,
                )
            )
        return AirframeTermResult(
            query_id=query.query_id,
            channel_name=self.CHANNEL_NAME,
            hits=tuple(hits),
            query_tokens=query_tokens,
            sanitized_extreme_count=sanitized_count,
            probability_sum=math.fsum(h.stable_prob for h in hits),
        )

    def normalize_external_scores(
        self,
        scores: Sequence[float],
        temperature: float | None = None,
    ) -> tuple[list[float], int]:
        """Public helper to sanitize and normalize extreme lexical score arrays."""
        sanitized: list[float] = []
        changed = 0
        for value in scores:
            safe_val, was_changed = sanitize_extreme_score(
                float(value),
                self._params.max_score_cap,
            )
            sanitized.append(safe_val)
            if was_changed:
                changed += 1
        temp = self._params.softmax_temperature if temperature is None else temperature
        probs = stable_logsumexp_softmax(sanitized, temperature=temp)
        return probs, changed

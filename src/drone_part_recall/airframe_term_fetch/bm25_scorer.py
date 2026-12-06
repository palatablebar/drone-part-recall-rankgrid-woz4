"""BM25 lexical scoring engine with CJK/model tokenizer and log-sum-exp stabilization."""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Iterable, Sequence

from drone_part_recall.airframe_term_fetch.contracts import (
    AirframePartDocument,
    Bm25HyperParams,
)

ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", re.IGNORECASE)
CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_drone_text(text: str) -> list[str]:
    """Tokenize mixed Chinese repair terms and English/numeric drone part codes."""
    if not text:
        return []
    lowered = text.lower()
    tokens: list[str] = []
    for match in ALNUM_TOKEN_RE.finditer(lowered):
        tok = match.group(0)
        tokens.append(tok)
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]", tok):
                if part and part != tok:
                    tokens.append(part)
    for match in CJK_SPAN_RE.finditer(lowered):
        span = match.group(0)
        if len(span) == 1:
            tokens.append(span)
        else:
            for idx in range(len(span) - 1):
                tokens.append(span[idx : idx + 2])
            for ch in span:
                tokens.append(ch)
    return tokens


def sanitize_extreme_score(raw_value: float, max_cap: float) -> tuple[float, bool]:
    """Clamp non-finite or extreme scores before downstream numerical calibration."""
    if math.isnan(raw_value):
        return 0.0, True
    if math.isinf(raw_value):
        return (max_cap if raw_value > 0.0 else -max_cap), True
    if raw_value > max_cap:
        return max_cap, True
    if raw_value < -max_cap:
        return -max_cap, True
    return float(raw_value), False


def stable_sigmoid(score: float) -> float:
    """Overflow-safe logistic transform for arbitrary finite positive/negative scores."""
    if math.isnan(score):
        return 0.5
    if score >= 0.0:
        if score > 700.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-score))
    if score < -700.0:
        return 0.0
    exp_x = math.exp(score)
    return exp_x / (1.0 + exp_x)


def stable_logsumexp_softmax(
    raw_scores: Sequence[float],
    temperature: float = 1.0,
) -> list[float]:
    """Shift-stabilized softmax preventing OverflowError and 0/0 NaN on extreme BM25 scores."""
    if not raw_scores:
        return []
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    scaled = [float(s) / temperature for s in raw_scores]
    max_val = max(scaled)
    shifted_exp = [math.exp(max(s - max_val, -745.0)) for s in scaled]
    denom = math.fsum(shifted_exp)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / float(len(raw_scores))
        return [uniform for _ in raw_scores]
    log_denom = max_val + math.log(denom)
    probs: list[float] = []
    for s in scaled:
        log_p = s - log_denom
        probs.append(0.0 if log_p < -745.0 else math.exp(log_p))
    total = math.fsum(probs)
    if total > 0.0 and math.isfinite(total):
        probs = [p / total for p in probs]
    return probs


class AirframeBm25Index:
    """Weighted-field BM25 inverted index tailored for agricultural drone spare parts."""

    def __init__(
        self,
        documents: Iterable[AirframePartDocument],
        params: Bm25HyperParams | None = None,
    ) -> None:
        self._params = params or Bm25HyperParams()
        self._params.validate()
        self._docs: list[AirframePartDocument] = list(documents)
        self._doc_tf: list[Counter[str]] = []
        self._doc_lengths: list[float] = []
        self._df: Counter[str] = Counter()
        self._avg_dl: float = 1.0
        self._build_index()

    @property
    def doc_count(self) -> int:
        return len(self._docs)

    @property
    def params(self) -> Bm25HyperParams:
        return self._params

    def _extract_weighted_tf(self, doc: AirframePartDocument) -> Counter[str]:
        weighted: Counter[str] = Counter()
        fields = (
            (doc.part_name, self._params.title_weight),
            (" ".join(doc.airframe_models), self._params.model_weight),
            (doc.category, self._params.category_weight),
            (doc.description, self._params.description_weight),
            (doc.sku, self._params.title_weight),
        )
        for text, weight in fields:
            for tok in tokenize_drone_text(text):
                weighted[tok] += weight
        return weighted

    def _build_index(self) -> None:
        total_len = 0.0
        for doc in self._docs:
            tf = self._extract_weighted_tf(doc)
            doc_len = math.fsum(tf.values())
            self._doc_tf.append(tf)
            self._doc_lengths.append(doc_len)
            total_len += doc_len
            for term in tf:
                self._df[term] += 1
        if self._docs and total_len > 0.0:
            self._avg_dl = total_len / float(len(self._docs))
        else:
            self._avg_dl = 1.0

    def _idf(self, term: str) -> float:
        n_docs = len(self._docs)
        df = self._df.get(term, 0)
        if n_docs == 0 or df == 0:
            return 0.0
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def score_documents(
        self,
        query_text: str,
        airframe_model: str,
        prefer_exact_model: bool = True,
    ) -> tuple[list[tuple[AirframePartDocument, float, tuple[str, ...], bool]], int]:
        """Compute BM25 + optional airframe match boost with extreme-score sanitization."""
        if not self._docs:
            return [], 0
        query_tokens = tokenize_drone_text(query_text)
        unique_q = list(dict.fromkeys(query_tokens))
        model_norm = airframe_model.strip().lower()
        k1 = self._params.k1
        b = self._params.b

        scored: list[tuple[AirframePartDocument, float, tuple[str, ...], bool]] = []
        sanitized_count = 0
        for doc, tf, dl in zip(self._docs, self._doc_tf, self._doc_lengths):
            matched: list[str] = []
            bm25_sum = 0.0
            for term in unique_q:
                freq = tf.get(term, 0.0)
                if freq <= 0.0:
                    continue
                matched.append(term)
                idf = self._idf(term)
                denom = freq + k1 * (1.0 - b + b * (dl / self._avg_dl))
                bm25_sum += idf * ((freq * (k1 + 1.0)) / max(denom, 1e-12))

            model_matched = any(m.lower() == model_norm for m in doc.airframe_models) if model_norm else False
            if prefer_exact_model and model_matched and matched:
                bm25_sum += 1.25

            raw_total = bm25_sum + doc.manual_boost
            safe_score, was_sanitized = sanitize_extreme_score(
                raw_total,
                self._params.max_score_cap,
            )
            if was_sanitized:
                sanitized_count += 1

            if matched or (doc.manual_boost != 0.0 and model_matched):
                scored.append((doc, safe_score, tuple(matched), model_matched))

        scored.sort(key=lambda item: (-item[1], item[0].sku))
        return scored, sanitized_count

"""
submission/custom_scorer.py — experimental combined/custom scorers.

Not required, but explicitly called out in the assignment (Section 4.1)
as "where separation in the leaderboard tends to happen." Each function
here is a thin adapter over one of the from-scratch scorers in
submission/cpp/custom_scorer.{h,cpp} — see each function's header
comment there for what it is and why, and scripts/tune_custom_scorer.py's
ablation sweep (runs/tuning_results.json / runs/custom_scorer_ablation.json)
for which ones actually earned a place in submission/retrieve.py's
default vs. which were tried and rejected. bm25.py stays the exact
required vanilla BM25 implementation; nothing here changes it.
"""
from typing import List, Tuple

from submission.indexer import InvertedIndex

_INDEX: InvertedIndex = None


def build(index: InvertedIndex) -> None:
    """Called from retrieve.load_index() with the just-loaded index."""
    global _INDEX
    _INDEX = index


def _require_index():
    if _INDEX is None:
        raise RuntimeError("custom_scorer.build(index) must be called before scoring.")


def coverage_score(query: str, k: int, k1: float = 1.2, b: float = 0.75, lambda_: float = 0.0,
                    multiplicative: bool = True) -> List[Tuple[str, float]]:
    """BM25 with a query-term coverage/coordination bonus: rewards
    documents matching more of the query's distinct terms, not just
    accumulating weight from one or two. lambda_=0 reduces exactly to
    plain BM25."""
    _require_index()
    return _INDEX._cpp.coverage_score(query, k, k1, b, lambda_, multiplicative)


def bm25plus_score(query: str, k: int, k1: float = 1.2, b: float = 0.75, delta: float = 1.0) -> List[Tuple[str, float]]:
    """BM25+ (Lv & Zhai 2011): adds a small idf-scaled constant so long
    documents that genuinely contain a query term aren't pushed toward
    zero contribution by length normalization."""
    _require_index()
    return _INDEX._cpp.bm25plus_score(query, k, k1, b, delta)


def bm25l_score(query: str, k: int, k1: float = 1.2, b: float = 0.75, delta: float = 0.5) -> List[Tuple[str, float]]:
    """BM25L (Lv & Zhai 2011): length-normalizes tf before saturation,
    with a non-negative IDF variant tuned for this exact purpose."""
    _require_index()
    return _INDEX._cpp.bm25l_score(query, k, k1, b, delta)


def fusion_linear_score(query: str, k: int, k1: float = 1.2, b: float = 0.75, alpha: float = 0.8,
                         candidate_pool: int = 200) -> List[Tuple[str, float]]:
    """BM25 + VSM, linearly combined after per-query max-normalization.
    alpha=1.0 is pure BM25, alpha=0.0 is pure VSM."""
    _require_index()
    return _INDEX._cpp.fusion_linear_score(query, k, k1, b, alpha, candidate_pool)


def fusion_rrf_score(query: str, k: int, k1: float = 1.2, b: float = 0.75, lambda_vsm: float = 1.0, c: float = 60.0,
                      candidate_pool: int = 200) -> List[Tuple[str, float]]:
    """BM25 + VSM fused by Reciprocal Rank Fusion (rank-based, sidesteps
    score-scale compatibility issues that fusion_linear_score has to
    normalize around)."""
    _require_index()
    return _INDEX._cpp.fusion_rrf_score(query, k, k1, b, lambda_vsm, c, candidate_pool)


def proximity_score(query: str, k: int, k1: float = 1.2, b: float = 0.75, lambda_: float = 0.0,
                     mode: str = "smooth") -> List[Tuple[str, float]]:
    """BM25 with a query-term proximity bonus, using the positional
    index (requires the index to have been built with
    capture_positions=True and saved/loaded with_positions=True --
    raises otherwise, see InvertedIndex.build_from_path)."""
    _require_index()
    return _INDEX._cpp.proximity_score(query, k, k1, b, lambda_, mode)


def prf2_score(query: str, k: int, k1: float = 1.2, b: float = 0.75, feedback_docs: int = 60,
               expansion_terms: int = 30, expansion_weight: float = 0.2, support_frac: float = 0.2,
               rank_weight: bool = True, rank_c: float = 10.0, tf_in_doc: bool = True,
               weight_mode: int = 0, rescore_pool: int = 0) -> List[Tuple[str, float]]:
    """The heuristic PRF with weighted feedback evidence
    (submission/cpp/custom_scorer.cpp prf2_score): each feedback doc's vote
    for a candidate term is weighted by 1/(rank_c+rank) instead of a flat
    count, and damped by 1+ln tf(w,d). Slightly unstable on its own, but a
    stronger first arm than prf_score for the shipped PRF2 ⊕ RM3 fusion —
    see CODEX_AUDIT_LOG.md D.7 and retrieve.py."""
    _require_index()
    return _INDEX._cpp.prf2_score(query, k, k1, b, feedback_docs, expansion_terms, expansion_weight,
                                  support_frac, rank_weight, rank_c, tf_in_doc, weight_mode, rescore_pool)


def rm3_score(query: str, k: int, k1: float = 1.2, b: float = 0.75, feedback_docs: int = 20,
              feedback_terms: int = 50, lambda_orig: float = 0.6, mu: float = 1000.0, temp: float = 1.0,
              rank_weight: bool = False, rank_c: float = 60.0, idf_weight: float = 0.0,
              min_support: float = 0.0, rescore_pool: int = 0) -> List[Tuple[str, float]]:
    """RM3-style weighted relevance feedback (submission/cpp/custom_scorer.cpp
    rm3_score). Builds an actual P(w|R) term distribution from the pseudo-
    relevant set with a Dirichlet document model (including the smoothed
    background for feedback docs where a candidate term is absent — see the
    Codex audit) and re-scores with weighted BM25. Used by retrieve.py only
    as the second arm of the shipped PRF ⊕ RM3 reciprocal-rank fusion; its
    errors are complementary to the heuristic prf_score."""
    _require_index()
    return _INDEX._cpp.rm3_score(query, k, k1, b, feedback_docs, feedback_terms, lambda_orig, mu, temp,
                                 rank_weight, rank_c, idf_weight, min_support, rescore_pool)


def prf2_rm3_fusion_score(query: str, k: int, k1: float = 2.4, b: float = 0.6,
                          p_feedback_docs: int = 60, p_expansion_terms: int = 30,
                          p_expansion_weight: float = 0.20, p_support_frac: float = 0.20,
                          p_rank_weight: bool = True, p_rank_c: float = 10.0, p_tf_in_doc: bool = True,
                          p_weight_mode: int = 0, r_feedback_docs: int = 50, r_feedback_terms: int = 15,
                          r_lambda_orig: float = 0.5, r_mu: float = 1000.0, r_temp: float = 1.0,
                          r_rank_weight: bool = False, r_rank_c: float = 60.0, r_idf_weight: float = 0.5,
                          r_min_support: float = 0.15, rescore_pool: int = 500, r_adapt_target: int = 0,
                          p_stab_demote: float = 1.0, p_anchor_eta: float = 0.0,
                          p_exp_cap_rho: float = 0.0, p_bm25_reg_beta: float = 0.0, p_cov_gamma: float = 0.0,
                          p_emit_bm25: bool = False,
                          lead_upstream_w: float = 0.0, lead_q_ids=None, lead_q_idf=None,
                          lead_q_mass: float = 0.0, bmp_delta: float = 0.0,
                          r_raw_posterior: bool = False,
                          ):
    """Shared-work combination of prf2_score + rm3_score for the shipped
    PRF2 ⊕ RM3 fusion (submission/retrieve.py). Returns
    ``(prf2_ranking, rm3_ranking)``; with every robustness knob at its
    frozen default each is byte-identical to the separate call, but the
    analyze, first-pass BM25 feedback set, feedback-doc forward scan and
    re-score-pool traversal shared by the two arms are each done once.
    `rescore_pool` is shared and must be > 0.
    ``r_adapt_target`` > 0 shrinks RM3's expansion mass when the feedback
    set yields fewer than that many expansion candidates (cross-dataset
    robustification; 0 = frozen model, see submission/retrieve.py).
    ``p_exp_cap_rho`` / ``p_bm25_reg_beta`` / ``p_cov_gamma`` are the
    FINAL_PRF2_ROBUSTNESS_PASS result-side PRF2 regularizers (P1 per-doc
    expansion cap / P2 BM25-rank prior on the PRF2 arm / P3 result-side
    original-query coverage); all default to exact frozen reproduction.
    ``p_emit_bm25`` returns ``(prf2, rm3, bm25)`` instead of ``(prf2, rm3)``
    -- the first-pass BM25 top-k, for the student-competition 3-arm fusion
    (CROSS_DATASET_SCORE_MAXIMIZATION_LOG.md).
    ``lead_upstream_w`` != 0 (ADITYA_RECONSTRUCTION_FINAL_CAMPAIGN.md
    Phase 1): adds ``lead_upstream_w * Σ_{j: lead_q_ids[j] ∈ lead(d)}
    lead_q_idf[j] / lead_q_mass`` to every first-pass BM25 score, so the
    title/lead signal perturbs feedback-doc selection, the RM3 posterior,
    the BM25 arm and the rescore pool. 0 => bit-identical frozen fusion."""
    _require_index()
    return _INDEX._cpp.prf2_rm3_fusion_score(
        query, k, k1, b, p_feedback_docs, p_expansion_terms, p_expansion_weight, p_support_frac,
        p_rank_weight, p_rank_c, p_tf_in_doc, p_weight_mode, r_feedback_docs, r_feedback_terms,
        r_lambda_orig, r_mu, r_temp, r_rank_weight, r_rank_c, r_idf_weight, r_min_support, rescore_pool,
        r_adapt_target, p_stab_demote, p_anchor_eta, p_exp_cap_rho, p_bm25_reg_beta, p_cov_gamma,
        p_emit_bm25, lead_upstream_w, lead_q_ids or [], lead_q_idf or [], lead_q_mass, bmp_delta,
        r_raw_posterior)


def prf_score(query: str, k: int, k1: float = 1.2, b: float = 0.75, feedback_docs: int = 10,
              expansion_terms: int = 10, expansion_weight: float = 0.5) -> List[Tuple[str, float]]:
    """Pseudo-relevance feedback / query expansion (Rocchio-style):
    re-scores using the original query terms plus expansion terms drawn
    from the top `feedback_docs` initial results, at `expansion_weight`.
    See scripts/error_analysis.py for why (vocabulary mismatch) and
    scripts/tune_prf.py / runs/prf_ablation.json for the fold-validation
    evidence this is a real, not noise-level, improvement -- currently
    the only experimental scorer that cleared that bar (see
    submission/retrieve.py)."""
    _require_index()
    return _INDEX._cpp.prf_score(query, k, k1, b, feedback_docs, expansion_terms, expansion_weight)


def score(query: str, k: int) -> List[Tuple[str, float]]:
    """Return up to k (doc_id, score) pairs for `query`, ranked by
    whichever scorer above scripts/tune_bm25.py's ablation determined is
    actually worth shipping -- see submission/retrieve.py for the wiring
    and the tuned parameters."""
    raise NotImplementedError(
        "Not wired to a single default -- call one of the specific "
        "functions above (coverage_score, bm25plus_score, bm25l_score, "
        "fusion_linear_score, fusion_rrf_score) directly, or see "
        "submission/retrieve.py for whichever one is currently shipped."
    )

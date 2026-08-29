"""
tests/test_retrieve_fusion.py — the shipped retrieve() is now a
reciprocal-rank fusion of the heuristic PRF and an RM3-style relevance
model (see submission/retrieve.py + CODEX_AUDIT_LOG.md D.3). These check
the fusion is well-formed, deterministic, and actually blends both arms.
"""
import os

from submission import custom_scorer
from submission import retrieve as R
from submission.indexer import InvertedIndex

TOY = os.path.join(os.path.dirname(__file__), "..", "data", "toy", "corpus.jsonl")


def _load_toy(tmp_path):
    idx = InvertedIndex()
    idx.build_from_path(TOY, remove_stopwords=True, stem=True)
    d = tmp_path / "idx"
    d.mkdir()
    idx.save(str(d))
    R.load_index(str(d))


def _well_formed(results, k):
    assert isinstance(results, list)
    assert len(results) <= k
    seen = set()
    scores = []
    for doc_id, score in results:
        assert doc_id not in seen
        seen.add(doc_id)
        assert isinstance(score, (int, float))
        scores.append(score)
    assert scores == sorted(scores, reverse=True)


def test_retrieve_fusion_well_formed_and_deterministic(tmp_path):
    _load_toy(tmp_path)
    for q in ["cats", "dogs and coffee", "information retrieval", "python programming language"]:
        a = R.retrieve(q, 10)
        b = R.retrieve(q, 10)
        _well_formed(a, 10)
        assert a == b


def test_retrieve_fusion_respects_k_and_edge_cases(tmp_path):
    _load_toy(tmp_path)
    assert R.retrieve("", 10) == []
    assert R.retrieve("zzxqq wwvv nonexistent", 10) == []
    assert len(R.retrieve("cats dogs", 3)) <= 3


def test_rrf_fuse_blends_both_rankings():
    """A doc only in the RM3 arm still gets fused mass; ordering follows
    the summed reciprocal ranks with the configured weight."""
    prf = [("a", 5.0), ("b", 4.0), ("c", 3.0)]
    rm3 = [("c", 9.0), ("d", 8.0), ("a", 7.0)]
    fused = R._rrf_fuse(prf, rm3, 4)
    ids = [d for d, _ in fused]
    assert set(ids) == {"a", "b", "c", "d"}
    c, w = R._FUSION_C, R._FUSION_W
    # a: 1/(c+1) + w/(c+3); c: 1/(c+3) + w/(c+1); a should lead c iff
    # 1/(c+1)+w/(c+3) > 1/(c+3)+w/(c+1)  <=> (1-w)(1/(c+1)-1/(c+3)) > 0, true for w<1
    assert ids[0] == "a"
    # d appears only in rm3 at rank 2 -> mass w/(c+2), less than b's 1/(c+2)
    assert ids.index("b") < ids.index("d")


def test_combined_fusion_matches_separate_arms_byte_for_byte(tmp_path):
    """prf2_rm3_fusion_score() shares the first-pass BM25 / feedback scan /
    re-score-pool traversal between the two arms; its two returned rankings
    must stay byte-identical to calling prf2_score() and rm3_score()
    separately (submission/retrieve.py depends on this)."""
    _load_toy(tmp_path)
    for q in ["cats", "dogs and coffee", "information retrieval", "python programming language",
              "zzxqq nonexistent", ""]:
        p_sep = custom_scorer.prf2_score(
            q, 100, k1=R._BM25_K1, b=R._BM25_B, feedback_docs=R._PRF2_FEEDBACK_DOCS,
            expansion_terms=R._PRF2_EXPANSION_TERMS, expansion_weight=R._PRF2_EXPANSION_WEIGHT,
            support_frac=R._PRF2_SUPPORT_FRAC, rank_weight=True, rank_c=R._PRF2_RANK_C,
            tf_in_doc=True, weight_mode=0, rescore_pool=R._PRF2_RESCORE_POOL)
        r_sep = custom_scorer.rm3_score(
            q, 100, k1=R._BM25_K1, b=R._BM25_B, feedback_docs=R._RM3_FEEDBACK_DOCS,
            feedback_terms=R._RM3_FEEDBACK_TERMS, lambda_orig=R._RM3_LAMBDA_ORIG, mu=R._RM3_MU,
            idf_weight=R._RM3_IDF_WEIGHT, min_support=R._RM3_MIN_SUPPORT, rescore_pool=R._RM3_RESCORE_POOL)
        p_comb, r_comb = custom_scorer.prf2_rm3_fusion_score(
            q, 100, k1=R._BM25_K1, b=R._BM25_B, p_feedback_docs=R._PRF2_FEEDBACK_DOCS,
            p_expansion_terms=R._PRF2_EXPANSION_TERMS, p_expansion_weight=R._PRF2_EXPANSION_WEIGHT,
            p_support_frac=R._PRF2_SUPPORT_FRAC, p_rank_weight=True, p_rank_c=R._PRF2_RANK_C,
            p_tf_in_doc=True, p_weight_mode=0, r_feedback_docs=R._RM3_FEEDBACK_DOCS,
            r_feedback_terms=R._RM3_FEEDBACK_TERMS, r_lambda_orig=R._RM3_LAMBDA_ORIG, r_mu=R._RM3_MU,
            r_idf_weight=R._RM3_IDF_WEIGHT, r_min_support=R._RM3_MIN_SUPPORT, rescore_pool=R._PRF2_RESCORE_POOL)
        assert p_sep == p_comb
        assert r_sep == r_comb


def test_retrieve_fusion_differs_from_prf_alone_somewhere(tmp_path):
    """Fusion must actually change the ranking vs prf_score alone on at
    least one toy query (otherwise the RM3 arm is inert)."""
    _load_toy(tmp_path)
    changed = False
    for q in ["cats", "dogs", "coffee beans", "programming languages", "information retrieval index"]:
        prf_only = [d for d, _ in custom_scorer.prf_score(
            q, 10, k1=R._BM25_K1, b=R._BM25_B, feedback_docs=R._PRF_FEEDBACK_DOCS,
            expansion_terms=R._PRF_EXPANSION_TERMS, expansion_weight=R._PRF_EXPANSION_WEIGHT)]
        fused = [d for d, _ in R.retrieve(q, 10)]
        if prf_only != fused:
            changed = True
    assert changed

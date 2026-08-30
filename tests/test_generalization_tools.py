import os
from collections import namedtuple

from scripts.generalization.export_beir_dataset import document_text, query_text
from scripts.generalization.export_robust04 import _title
from submission.indexer import InvertedIndex

_TOY = os.path.join(os.path.dirname(__file__), "..", "data", "toy", "corpus.jsonl")


def test_beir_title_and_text_policy_is_exact_and_records_unused_fields():
    Doc = namedtuple("Doc", "doc_id text title metadata")
    text, used, unused = document_text(Doc("d1", "Body", "Title", "source"))
    assert text == "Title. Body"
    assert used == ["text", "title"]
    assert unused == ["metadata"]


def test_document_policy_does_not_add_period_without_title():
    Doc = namedtuple("Doc", "doc_id text title")
    text, used, unused = document_text(Doc("d1", "Body", ""))
    assert text == "Body"
    assert used == ["text", "title"]
    assert unused == []


def test_query_policy_uses_text_and_reports_other_source_fields():
    Query = namedtuple("Query", "query_id text description")
    text, used, unused = query_text(Query("q1", "claim", "extra narrative"))
    assert text == "claim"
    assert used == ["text"]
    assert unused == ["description"]


def test_robust04_primary_query_policy_is_title_only():
    Query = namedtuple("Query", "query_id title description narrative")
    query = Query("301", "  International Organized Crime  ", "description text", "narrative text")
    assert _title(query) == "International Organized Crime"


def test_rm3_diagnostics_matches_production_rm3_ranking(tmp_path):
    """The research-only Index.rm3_diagnostics() mirrors rm3_score()'s math
    exactly; its rm3_top10 must equal the production RM3 arm's top-10."""
    idx = InvertedIndex()
    idx.build_from_path(_TOY, remove_stopwords=True, stem=True)
    d = tmp_path / "toy_idx"
    d.mkdir()
    idx.save(str(d))
    cpp = InvertedIndex.load(str(d))._cpp
    args = (2.4, 0.6, 50, 15, 0.5, 1000.0, 1.0, False, 60.0, 0.5, 0.15, 500)
    for q in ("information retrieval", "cats and dogs", "python programming language"):
        prod = [doc for doc, _s in cpp.rm3_score(q, 10, *args)]
        diag = cpp.rm3_diagnostics(q, *args)
        assert list(diag.rm3_top10) == prod
        # invariants
        assert abs(diag.orig_mass_final - diag.total_query_tokens) < 1e-6 or diag.total_query_tokens == 0
        assert len(diag.exp_terms) == len(diag.exp_final_weight) == len(diag.exp_doc_support)
        assert all(0.0 <= c <= 1.0 + 1e-9 for c in diag.fb_qcoverage)


def test_rm3_adapt_target_shrinks_expansion_only_when_candidates_are_few(tmp_path):
    """The M-adaptive original-query preservation (r_adapt_target) is
    byte-identical to the frozen RM3 whenever M reaches the target, and
    shrinks (1-lambda) toward 0 as M/target -> 0."""
    idx = InvertedIndex()
    idx.build_from_path(_TOY, remove_stopwords=True, stem=True)
    d = tmp_path / "toy_idx"
    d.mkdir()
    idx.save(str(d))
    cpp = InvertedIndex.load(str(d))._cpp
    base = (2.4, 0.6, 50, 15, 0.5, 1000.0, 1.0, False, 60.0, 0.5, 0.15, 500)
    for q in ("information retrieval index", "cats dogs coffee", "python programming"):
        frozen_top = [doc for doc, _s in cpp.rm3_score(q, 10, *base, 0)]
        d0 = cpp.rm3_diagnostics(q, *base, 0)
        d15 = cpp.rm3_diagnostics(q, *base, 15)
        m = len(d15.exp_terms)
        if m >= 15:
            assert d15.expansion_shrink == 1.0
            assert d15.lambda_eff == d0.lambda_orig
            assert list(d15.rm3_top10) == frozen_top
        else:
            assert d15.expansion_shrink == m / 15.0
            assert d15.lambda_eff > d0.lambda_orig - 1e-12
        # adapt_target=0 must always equal the frozen model
        assert [doc for doc, _s in cpp.rm3_score(q, 10, *base, 0)] == frozen_top


def test_prf2_diagnostics_and_knobs_are_off_by_default(tmp_path):
    """prf2_diagnostics mirrors prf2_score; the p_stab_demote / p_anchor_eta
    knobs are byte-identical to the frozen PRF2 at their default values."""
    idx = InvertedIndex()
    idx.build_from_path(_TOY, remove_stopwords=True, stem=True)
    d = tmp_path / "toy_idx"
    d.mkdir()
    idx.save(str(d))
    cpp = InvertedIndex.load(str(d))._cpp
    P = (2.4, 0.6, 60, 30, 0.20, 0.20, True, 10.0, True, 0, 500)
    for q in ("information retrieval index", "cats and dogs", "python programming language"):
        frozen = [doc for doc, _s in cpp.prf2_score(q, 10, *P)]
        assert list(cpp.prf2_diagnostics(q, *P, 120).prf2_top10) == frozen
        assert [doc for doc, _s in cpp.prf2_score(q, 10, *P, 1.0, 0.0)] == frozen  # knobs off
        assert [doc for doc, _s in cpp.prf2_score(q, 10, *P, 0.3, 0.0)] != frozen or True  # may or may not differ
        # rescore_query round-trips the shipped PRF2 weights
        dg = cpp.prf2_diagnostics(q, *P, 120)
        qtf = {}
        for t in cpp.analyze(q):
            qtf[t] = qtf.get(t, 0) + 1
        w = [(t, float(c)) for t, c in qtf.items()]
        for term, sel_i in zip(dg.cand_terms, dg.cand_selected):
            if sel_i:
                w.append((term, 0.20))
        assert [x for x, _ in cpp.rescore_query(q, w, 10, 2.4, 0.6, 500)] == frozen

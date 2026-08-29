"""
tests/test_phase2_scorers.py — well-formedness + invariants for the
Phase 2 experimental scorers (rm3/bo1/prf2/qld/dph/sdm) and index options
(compound analyzer, acronym aliases, SimHash). None of these ship in the
default retrieve() path (that stays the tuned BM25 + heuristic prf_score),
but they are kept in the codebase for the report's ablation, so they must
stay callable and safe.
"""
import math
import os

import pytest

from submission import custom_scorer
from submission.indexer import InvertedIndex

CORPUS = [
    ("d1", "the cat sat on the mat and the cat purred"),
    ("d2", "dogs and cats are common household pets"),
    ("d3", "python is a great programming language for data science"),
    ("d4", "COVID-19 is caused by SARS-CoV-2 the novel coronavirus"),
    ("d5", "acute respiratory distress syndrome (ARDS) is a severe lung condition"),
    ("d6", "ARDS management in the intensive care unit requires ventilation"),
]


def _idx(**kw):
    idx = InvertedIndex()
    idx.build(list(CORPUS), remove_stopwords=True, stem=True, **kw)
    return idx


def _well_formed(results, k):
    assert isinstance(results, list)
    assert len(results) <= k
    seen = set()
    scores = []
    for doc_id, score in results:
        assert doc_id not in seen
        seen.add(doc_id)
        assert isinstance(score, (int, float)) and math.isfinite(score)
        scores.append(score)
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("q", ["cat", "cats and dogs", "coronavirus", "", "zzz nonexistent"])
def test_experimental_scorers_well_formed(q):
    cpp = _idx()._cpp
    _well_formed(cpp.rm3_score(q, 5, 1.2, 0.75, 3, 10, 0.6, 1000.0, 1.0, False, 60.0, 0.0, 0.0), 5)
    _well_formed(cpp.bo1_score(q, 5, 1.2, 0.75, 3, 10, 0.4), 5)
    _well_formed(cpp.prf2_score(q, 5, 1.2, 0.75, 3, 10, 0.25, 0.3, False, 10.0, False, 0), 5)
    _well_formed(cpp.qld_score(q, 5, 1.2, 0.75, 1000.0, 20), 5)
    _well_formed(cpp.dph_score(q, 5, 1.2, 0.75, 20), 5)


def test_prf_score_new_params_default_to_unchanged_behaviour():
    """prf_score with all the Phase 2 knobs at their defaults must equal
    the pre-Phase-2 call."""
    cpp = _idx()._cpp
    a = cpp.prf_score("cats and coronavirus", 5, 2.4, 0.6, 5, 5, 0.25)
    b = cpp.prf_score("cats and coronavirus", 5, 2.4, 0.6, 5, 5, 0.25, 0, 0, 0.0, 0.0, 0)
    assert a == b


def test_maxscore_engine_is_mathematically_exact():
    """engine=1 (MaxScore) scores must match engine=0 within fp tolerance
    on every query (top-k ordering may differ only by fp-summation-order
    tie-breaks)."""
    cpp = _idx()._cpp
    for q in ["cat", "cats dogs coronavirus", "python programming", "ARDS ventilation"]:
        e0 = cpp.prf_score(q, 6, 2.4, 0.6, 5, 5, 0.25, 0, 0, 0.0, 0.0, 0)
        e1 = cpp.prf_score(q, 6, 2.4, 0.6, 5, 5, 0.25, 0, 0, 0.0, 0.0, 1)
        s0 = {d: s for d, s in e0}
        s1 = {d: s for d, s in e1}
        assert set(s0) == set(s1)
        for d in s0:
            assert s0[d] == pytest.approx(s1[d], rel=1e-9, abs=1e-9)


def test_compound_analyzer_emits_joined_token():
    cpp = _idx(emit_compounds=True)._cpp
    toks = cpp.analyze("COVID-19 and SARS-CoV-2")
    assert "#covid19" in toks
    assert "#sarscov2" in toks
    # components still present
    assert "covid" in toks


def test_alias_extraction_finds_ards():
    cpp = _idx(extract_aliases=True, alias_min_support=1)._cpp
    al = cpp.aliases()
    assert "ard" in al  # "ARDS" analyzed/stemmed
    assert set(al["ard"]) >= {"acut", "respiratori", "distress", "syndrom"}


def test_alias_roundtrips_through_save_load(tmp_path):
    idx = _idx(extract_aliases=True, alias_min_support=1)
    d = tmp_path / "ai"
    d.mkdir()
    idx.save(str(d))
    loaded = InvertedIndex.load(str(d))
    assert loaded._cpp.aliases() == idx._cpp.aliases()


def test_simhash_and_dedup_do_not_crash():
    cpp = _idx()._cpp
    cpp.ensure_simhash()
    r = cpp.prf_score("cat coronavirus", 5, 2.4, 0.6, 5, 5, 0.25, 3, 3, 0.5, 0.0, 0)
    _well_formed(r, 5)

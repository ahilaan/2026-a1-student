"""Independent equation checks for Phase-2 experimental scorers.

These tests deliberately compute the reference values from the published
equations and raw toy-document statistics rather than reusing implementation
helpers from ``submission/cpp``.  They are audit oracles, not tuning tests.
"""

import math

from submission.indexer import InvertedIndex


DOCS = [
    ("d1", "alpha beta beta gamma"),
    ("d2", "alpha alpha delta"),
    ("d3", "beta epsilon"),
    ("d4", "alpha beta"),
]


def _index(docs=DOCS):
    index = InvertedIndex()
    index.build(docs, remove_stopwords=False, stem=False)
    return index._cpp


def _qld_oracle(tokens, query_terms, collection_tf, collection_tokens, mu):
    qtf = {term: query_terms.count(term) for term in set(query_terms)}
    tf = {term: tokens.count(term) for term in qtf}
    dl = len(tokens)
    return sum(
        count
        * math.log(
            (tf[term] + mu * collection_tf[term] / collection_tokens)
            / (dl + mu)
        )
        for term, count in qtf.items()
    )


def _dph_oracle(tokens, query_terms, collection_tf, num_docs, avgdl):
    qtf = {term: query_terms.count(term) for term in set(query_terms)}
    dl = float(len(tokens))
    score = 0.0
    for term, query_count in qtf.items():
        f = float(tokens.count(term))
        if f <= 0.0:
            continue
        # The continuous limit of (1-f/dl)^2 * log2(1-f/dl) is zero.
        # Evaluating the expression literally at f==dl produces 0 * -inf.
        if f >= dl:
            continue
        collection_frequency = float(collection_tf[term])
        norm = (1.0 - f / dl) ** 2 / (f + 1.0)
        inner = f * math.log2(
            (f * avgdl / dl) * (num_docs / collection_frequency)
        ) + 0.5 * math.log2(2.0 * math.pi * f * (1.0 - f / dl))
        score += query_count * norm * inner
    return score


def _bm25_term_idf(num_docs, document_frequency):
    return math.log(
        (num_docs - document_frequency + 0.5) / (document_frequency + 0.5)
        + 1.0
    )


def _weighted_bm25_oracle(tokenized, term_weights, k1, b):
    """Independent weighted-BM25 final pass used by the RM3 oracle."""
    num_docs = len(tokenized)
    avgdl = sum(map(len, tokenized.values())) / num_docs
    scores = {}
    for doc_id, tokens in tokenized.items():
        score = 0.0
        matched = False
        for term, weight in term_weights.items():
            tf = tokens.count(term)
            if tf == 0:
                continue
            matched = True
            df = sum(term in other for other in tokenized.values())
            idf = _bm25_term_idf(num_docs, df)
            denom = tf + k1 * (1.0 - b + b * len(tokens) / avgdl)
            score += weight * idf * tf * (k1 + 1.0) / denom
        if matched:
            scores[doc_id] = score
    return scores


def _rm3_oracle(
    docs,
    query_terms,
    k1,
    b,
    feedback_docs,
    feedback_terms,
    lambda_orig,
    mu,
    rank_c,
):
    """Full independent RM3 oracle for the rank-posterior configuration.

    In particular, the nested loop over every candidate and every feedback
    document intentionally evaluates tf==0 cases.  It is deliberately not
    factorized like the implementation under test.
    """
    tokenized = {doc_id: text.split() for doc_id, text in docs}
    num_docs = len(tokenized)
    avgdl = sum(map(len, tokenized.values())) / num_docs
    qtf = {term: query_terms.count(term) for term in set(query_terms)}

    initial = []
    for insertion_order, (doc_id, _text) in enumerate(docs):
        tokens = tokenized[doc_id]
        score = 0.0
        matched = False
        for term, count in qtf.items():
            tf = tokens.count(term)
            if tf == 0:
                continue
            matched = True
            df = sum(term in other for other in tokenized.values())
            idf = _bm25_term_idf(num_docs, df)
            denom = tf + k1 * (1.0 - b + b * len(tokens) / avgdl)
            score += count * idf * tf * (k1 + 1.0) / denom
        if matched:
            initial.append((doc_id, score, insertion_order))
    initial.sort(key=lambda item: (-item[1], item[2]))
    initial = initial[:feedback_docs]

    raw_pdq = [1.0 / (rank_c + rank) for rank in range(1, len(initial) + 1)]
    pdq_sum = sum(raw_pdq)
    pdq = [weight / pdq_sum for weight in raw_pdq]

    collection_tokens = sum(map(len, tokenized.values()))
    candidates = set()
    support = {}
    for doc_id, _score, _order in initial:
        for term in set(tokenized[doc_id]):
            candidates.add(term)
            support[term] = support.get(term, 0) + 1

    pwr = {}
    for term in candidates:
        collection_tf = sum(tokens.count(term) for tokens in tokenized.values())
        pwc = collection_tf / collection_tokens
        pwr[term] = sum(
            doc_weight
            * (tokenized[doc_id].count(term) + mu * pwc)
            / (len(tokenized[doc_id]) + mu)
            for doc_weight, (doc_id, _score, _order) in zip(pdq, initial)
        )

    eligible = [
        (term, probability)
        for term, probability in pwr.items()
        if support[term] >= 1
        and len(term) > 1
        and term not in qtf
        and not term.isdigit()
        and _bm25_term_idf(
            num_docs, sum(term in tokens for tokens in tokenized.values())
        )
        > 0.0
    ]
    eligible.sort(key=lambda item: (-item[1], item[0]))
    selected = eligible[:feedback_terms]
    relevance_mass = sum(probability for _term, probability in selected) or 1.0

    total_query_terms = len(query_terms)
    final_weights = {
        term: lambda_orig * count / total_query_terms for term, count in qtf.items()
    }
    for term, probability in selected:
        final_weights[term] = final_weights.get(term, 0.0) + (
            (1.0 - lambda_orig) * probability / relevance_mass
        )
    original_mass = sum(final_weights[term] for term in qtf)
    scale = total_query_terms / original_mass
    final_weights = {term: weight * scale for term, weight in final_weights.items()}
    return _weighted_bm25_oracle(tokenized, final_weights, k1, b)


def test_qld_matches_independent_dirichlet_oracle_including_absent_terms():
    cpp = _index()
    query = ["alpha", "beta", "beta"]
    tokenized = {doc_id: text.split() for doc_id, text in DOCS}
    collection_tf = {
        term: sum(tokens.count(term) for tokens in tokenized.values())
        for term in set(query)
    }
    collection_tokens = sum(len(tokens) for tokens in tokenized.values())
    mu = 500.0

    actual = dict(cpp.qld_score(" ".join(query), len(DOCS), 1.2, 0.75, mu, len(DOCS)))
    assert set(actual) == set(tokenized)
    for doc_id, tokens in tokenized.items():
        expected = _qld_oracle(tokens, query, collection_tf, collection_tokens, mu)
        assert math.isclose(actual[doc_id], expected, rel_tol=1e-12, abs_tol=1e-12)


def test_qld_repeated_term_adds_the_absent_term_smoothed_log_probability():
    cpp = _index()
    once = dict(cpp.qld_score("alpha beta", len(DOCS), 1.2, 0.75, 500.0, len(DOCS)))
    repeated = dict(cpp.qld_score("alpha beta beta", len(DOCS), 1.2, 0.75, 500.0, len(DOCS)))
    tokenized = {doc_id: text.split() for doc_id, text in DOCS}
    collection_tokens = sum(len(tokens) for tokens in tokenized.values())
    beta_ctf = sum(tokens.count("beta") for tokens in tokenized.values())

    # d2 contains no beta.  Its second beta query occurrence must still add
    # exactly the Dirichlet background log-probability, not zero.
    tokens = tokenized["d2"]
    absent_beta_logp = math.log(
        (500.0 * beta_ctf / collection_tokens) / (len(tokens) + 500.0)
    )
    assert math.isclose(
        repeated["d2"] - once["d2"],
        absent_beta_logp,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_dph_matches_independent_oracle_and_is_finite():
    cpp = _index()
    query = ["alpha", "beta"]
    tokenized = {doc_id: text.split() for doc_id, text in DOCS}
    collection_tf = {
        term: sum(tokens.count(term) for tokens in tokenized.values())
        for term in set(query)
    }
    avgdl = sum(len(tokens) for tokens in tokenized.values()) / len(tokenized)

    actual = dict(cpp.dph_score(" ".join(query), len(DOCS), 1.2, 0.75, len(DOCS)))
    assert set(actual) == set(tokenized)
    for doc_id, tokens in tokenized.items():
        expected = _dph_oracle(tokens, query, collection_tf, len(tokenized), avgdl)
        assert math.isfinite(actual[doc_id])
        assert math.isclose(actual[doc_id], expected, rel_tol=1e-12, abs_tol=1e-12)


def test_dph_single_term_document_uses_finite_boundary_limit():
    cpp = _index([("only", "alpha"), ("other", "alpha beta")])
    result = dict(cpp.dph_score("alpha", 2, 1.2, 0.75, 2))
    assert set(result) == {"only", "other"}
    assert all(math.isfinite(score) for score in result.values())
    assert result["only"] == 0.0


def test_dph_boundary_limit_is_zero_for_repeated_query_term_too():
    cpp = _index([("only", "alpha alpha alpha"), ("other", "alpha beta")])
    result = dict(cpp.dph_score("alpha alpha", 2, 1.2, 0.75, 2))
    assert math.isfinite(result["only"])
    assert result["only"] == 0.0


def test_rm3_matches_full_dirichlet_oracle_with_absent_feedback_terms():
    docs = [
        ("d1", "seed alpha alpha alpha alpha"),
        ("d2", "seed beta"),
        ("d3", "seed seed gamma gamma gamma"),
        ("d4", "alpha beta gamma delta delta delta"),
    ]
    cpp = _index(docs)
    params = dict(
        k1=1.2,
        b=0.75,
        feedback_docs=3,
        feedback_terms=3,
        lambda_orig=0.6,
        mu=4.0,
        rank_c=1.0,
    )
    expected = _rm3_oracle(docs, ["seed"], **params)
    actual = dict(
        cpp.rm3_score(
            "seed",
            len(docs),
            params["k1"],
            params["b"],
            params["feedback_docs"],
            params["feedback_terms"],
            params["lambda_orig"],
            params["mu"],
            1.0,
            True,
            params["rank_c"],
            0.0,
            0.0,
        )
    )
    assert set(actual) == set(expected)
    for doc_id, expected_score in expected.items():
        assert math.isclose(
            actual[doc_id], expected_score, rel_tol=1e-12, abs_tol=1e-12
        )

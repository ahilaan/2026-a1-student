#pragma once
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "index.h"

namespace sparseidx {

// Full internal state of one corrected-RM3 query, for the cross-dataset
// generalization diagnosis (scripts/generalization). Mirrors rm3_score's
// math exactly; NOT on any production path. See rm3_diagnostics().
struct Rm3Diag {
    std::vector<std::string> query_terms;   // distinct analyzed original-query terms
    std::vector<int> query_qtf;
    std::vector<double> query_idf;
    std::vector<uint64_t> query_df;
    double total_query_tokens = 0.0;        // |Q| with repeats

    std::vector<std::string> fb_ext_ids;    // top-F feedback docs (BM25 order)
    std::vector<double> fb_bm25;
    std::vector<double> fb_pdq;             // P(d|q) posterior actually used
    std::vector<uint32_t> fb_doclen;
    std::vector<double> fb_qcoverage;       // IDF-weighted original-query coverage A(d,q) in [0,1]

    double background_mass = 0.0;           // sum_d P(d|q) * mu/(dl+mu)
    double collection_tokens = 0.0;
    double lambda_orig = 0.0;
    double lambda_eff = 0.0;                // lambda after the M-adaptive shrink (== lambda_orig if adapt_target=0)
    double expansion_shrink = 1.0;          // min(1, M/adapt_target)
    int feedback_docs_used = 0;
    int expansion_terms_scanned = 0;        // distinct terms seen in the feedback set
    int candidate_pool_size = 0;            // candidates passing every filter (before top-M cut)

    std::vector<std::string> exp_terms;     // selected expansion terms, selection order
    std::vector<double> exp_sel;            // selection score = pwr * idf^idf_weight
    std::vector<double> exp_pwr;            // relevance-model prob P(w|R) = observed + pwc*bg
    std::vector<double> exp_pwr_observed;   // observed part only
    std::vector<double> exp_pwc;            // collection prob CTF(w)/|C|
    std::vector<double> exp_idf;
    std::vector<uint64_t> exp_df;
    std::vector<uint64_t> exp_ctf;
    std::vector<uint32_t> exp_doc_support;  // # feedback docs containing the term
    std::vector<double> exp_prm;            // normalized selection prob c.second/rsum
    std::vector<double> exp_final_weight;   // final interpolated weight after the |Q| rescale

    double orig_mass_final = 0.0;           // sum of final weights over original-query terms (post-rescale)
    double exp_mass_final = 0.0;            // sum of final weights over expansion terms (post-rescale)

    std::vector<std::string> rm3_top10;
    std::vector<std::string> bm25_top10;
};

// Full internal state of one PRF2 query for the SciFact/FiQA negative-
// transfer diagnosis (scripts/generalization/analyze_prf2_drift.py).
// Mirrors prf2_score's shipped math and additionally records the
// hard-negative region and multi-depth support needed to prototype the
// candidate robustifications (anchored feedback docs, hard-negative
// contrast, weak-support mass limiting, depth stability). Not on any
// production path.
struct Prf2Diag {
    std::vector<std::string> query_terms;
    std::vector<double> query_idf;
    std::vector<uint64_t> query_df;
    double total_query_tokens = 0.0;

    std::vector<std::string> fb_ext_ids;    // top-F feedback docs (BM25 order)
    std::vector<double> fb_bm25;
    std::vector<double> fb_rank_weight;     // dw = 1/(rank_c + i + 1)
    std::vector<double> fb_qcoverage;       // IDF-weighted original-query coverage A(d,q) in [0,1]
    std::vector<uint32_t> fb_doclen;
    int feedback_docs_used = 0;
    int hard_neg_docs_used = 0;             // docs scanned in the near-tail region [F, F+hard_neg)

    // every candidate that passes the shipped base filters (support gate,
    // not-orig, len>1, not all-digits, idf>0), NOT just the shipped top-M
    std::vector<std::string> cand_terms;
    std::vector<double> cand_support;       // shipped support: sum over top-F of dw * (1+ln tf)
    std::vector<uint32_t> cand_doc_count;   // # of top-F docs containing it
    std::vector<double> cand_idf;
    std::vector<uint64_t> cand_df;
    std::vector<uint64_t> cand_ctf;
    std::vector<double> cand_sel;           // support * idf  (shipped selection score)
    std::vector<int> cand_selected;         // 1 if in the shipped top-M

    std::vector<double> cand_anchored_support;    // sum over top-F of dw*(1+ln tf)*A(d,q)
    std::vector<double> cand_hardneg_support;     // same support signal over the [F, F+hard_neg) region
    std::vector<uint32_t> cand_hardneg_doc_count;

    // cumulative support / doc-count at feedback-depth checkpoints
    std::vector<double> cand_support_d10, cand_support_d20, cand_support_d40, cand_support_d60;
    std::vector<uint32_t> cand_dc_d10, cand_dc_d20, cand_dc_d40, cand_dc_d60;

    int shipped_M = 0;
    double expansion_weight = 0.0;
    double orig_mass_final = 0.0;
    double exp_mass_final = 0.0;

    std::vector<std::string> prf2_top10;
    std::vector<std::string> bm25_top10;
};

// submission/cpp/custom_scorer.{h,cpp} — optional, experimental scorers
// (assignment Section 4.1: "any linear or non-linear combination of the
// above signals... this is where separation in the leaderboard tends to
// happen"). bm25.cpp/bm25.h stay the exact required vanilla BM25
// implementation; every idea here is evaluated by scripts/tune_*.py's
// 5-fold held-out validation methodology before anything is wired into
// retrieve.py's default -- see each function's header comment below for
// the rationale behind it.

// Query-term coverage / coordination bonus on top of BM25: rewards a
// document for matching more of the query's DISTINCT terms, not just
// accumulating more weighted contribution from one or two of them.
//   coverage(d) = (# distinct query terms with >=1 posting for d) / |Q|
//   multiplicative: S = BM25 * (1 + lambda * coverage(d))
//   additive:       S = BM25 + lambda * max_j(BM25_j) * coverage(d)
// The additive form is normalized by the query's own max BM25 score
// (over the candidates actually touched) so a fixed lambda means the
// same relative thing across queries with very different BM25 score
// magnitudes -- an unnormalized additive constant would not.
std::vector<std::pair<std::string, double>> coverage_score(const InvertedIndex& index, const std::string& query,
                                                             int k, double k1, double b, double lambda,
                                                             bool multiplicative);

// BM25+ (Lv & Zhai, "Lower-bounding term frequency normalization", CIKM
// 2011): adds a small idf-scaled constant delta to every matched term's
// contribution, so a long document that genuinely contains a query term
// is never pushed arbitrarily close to zero by length normalization the
// way plain BM25 can. Same IDF as bm25.cpp (Robertson-Sparck-Jones,
// smoothed) -- only the added +delta term differs, to isolate that one
// variable rather than changing IDF and TF-normalization at once.
//   contribution = IDF(qi) * [ tf*(k1+1) / (k1*(1-b+b*dl/avgdl) + tf) + delta ]
std::vector<std::pair<std::string, double>> bm25plus_score(const InvertedIndex& index, const std::string& query,
                                                             int k, double k1, double b, double delta);

// BM25L (Lv & Zhai 2011): normalizes tf by document length BEFORE
// applying TF saturation, which reduces how harshly plain BM25 punishes
// long documents. Uses the paper's own non-negative IDF variant
// ln((N+1)/df) -- unlike bm25.cpp's smoothed Robertson-Sparck-Jones IDF,
// this can never go negative for very common terms, which matters here
// because BM25L's fix is specifically about not over-penalizing length.
//   tf_norm      = tf / (1 - b + b*dl/avgdl)
//   contribution = ln((N+1)/df) * (k1+1)*(tf_norm+delta) / (k1 + tf_norm + delta)
std::vector<std::pair<std::string, double>> bm25l_score(const InvertedIndex& index, const std::string& query, int k,
                                                          double k1, double b, double delta);

// BM25 + VSM fusion, linear combination of per-query max-normalized
// scores: S = alpha * (BM25/max BM25) + (1-alpha) * (VSM/max VSM).
// `candidate_pool` controls how many results each signal contributes
// before fusion (must be >= k to give the weaker signal any chance to
// promote a document BM25 alone wouldn't have ranked in the final k).
std::vector<std::pair<std::string, double>> fusion_linear_score(const InvertedIndex& index, const std::string& query,
                                                                  int k, double k1, double b, double alpha,
                                                                  int candidate_pool);

// BM25 + VSM fusion via Reciprocal Rank Fusion (Cormack et al. 2009):
// RRF(d) = 1/(C + rank_BM25(d)) + lambda / (C + rank_VSM(d)), using each
// signal's RANK rather than its raw score, which sidesteps score-scale
// compatibility entirely. C is RRF's standard stabilizing constant
// (60, per the original paper); lambda weights the VSM side, mirroring
// fusion_linear_score's alpha.
std::vector<std::pair<std::string, double>> fusion_rrf_score(const InvertedIndex& index, const std::string& query,
                                                               int k, double k1, double b, double lambda_vsm,
                                                               double c, int candidate_pool);

// Query-term proximity bonus on top of BM25, using the positional index
// (InvertedIndex::has_positions()/positions_at() -- requires the index
// to have been built with capture_positions=true and either kept
// in-process or saved/loaded with_positions=true; throws otherwise).
// For each pair of distinct matched query terms, finds the minimum
// distance between any occurrence of one and any occurrence of the
// other within the same document via a sorted two-pointer merge (a
// "closest distinct-term pair" proxy for phrase tightness, cheaper than
// full k-way window minimization over all matched terms at once); the
// smallest such distance across all term pairs is the document's span.
// Documents matching fewer than 2 distinct query terms get prox=0 (a
// span isn't defined with only one term).
//   mode="smooth":   prox(d,q) = 1 / (1 + span)
//   mode="discrete": span==1 -> 1.0; span<=3 -> 0.5; span<=8 -> 0.2; else 0
//   S(d,q) = BM25(d,q) + lambda * prox(d,q)
std::vector<std::pair<std::string, double>> proximity_score(const InvertedIndex& index, const std::string& query,
                                                              int k, double k1, double b, double lambda,
                                                              const std::string& mode);

// Pseudo-relevance feedback / query expansion -- justified by
// error_analysis.py showing vocabulary mismatch (e.g. "COVID-19" vs "SARS-CoV-2" vs
// "coronavirus" tokenizing to disjoint terms) as a recurring failure
// mode of the tuned BM25 baseline. Rocchio-style, three phases:
//   1. Run the original query, take the top `feedback_docs` results as
//      the pseudo-relevant set (BM25 has no way to know if they're
//      ACTUALLY relevant -- this is the "pseudo" and the whole source of
//      PRF's topic-drift risk).
//   2. Via the lazily-built forward index (InvertedIndex::
//      ensure_forward_index/forward_terms), score each candidate term by
//      (# distinct feedback docs containing it) * IDF -- distinct-doc
//      count rather than summed raw term frequency, so one feedback
//      document repeating a term many times (or, concretely, this
//      corpus's near-duplicate documents doubling a term's count) can't
//      alone manufacture a strong expansion candidate; a term needs to
//      recur across the feedback set to earn weight. Purely-numeric
//      tokens are excluded (never meaningful topical evidence), as are
//      terms already in the query and non-discriminating terms
//      (idf <= 0). Keep the top `expansion_terms` by that score.
//   3. Re-score with the original query terms at full weight plus the
//      expansion terms at `expansion_weight` (< 1: expansion evidence is
//      inherently less certain than the user's own words).
//   dedup_hamming > 0 (PLAN P2 §7.1): before step 2, drop feedback docs
//   whose 64-bit IDF-weighted SimHash is within `dedup_hamming` bits of an
//   already-accepted feedback doc, walking further down the initial
//   ranking to refill -- so a cluster of near-duplicate papers doesn't get
//   its vocabulary counted feedback_docs times.
//   final_dedup_hamming > 0 (PLAN P9): after step 3, walk the top 60 by
//   score and multiply a doc's score by (1 - final_dedup_penalty) once per
//   already-kept doc within that Hamming distance -- extreme-near-duplicate
//   suppression in the final top-k only.
//   alias_weight > 0 (PLAN P10): before step 1, expand the query with
//   corpus-derived acronym aliases (index.aliases()) at that weight --
//   acronym query term -> its phrase terms, and, if every phrase term of
//   an alias is in the query, -> the acronym. Never replaces query terms.
//   engine 1 (PLAN P11): score phases 1 and 3 with exact MaxScore top-k
//   instead of the exhaustive dense accumulator. Returns the identical
//   ranking (verified on the full dev set), just faster.
std::vector<std::pair<std::string, double>> prf_score(const InvertedIndex& index, const std::string& query, int k,
                                                        double k1, double b, int feedback_docs, int expansion_terms,
                                                        double expansion_weight, int dedup_hamming = 0,
                                                        int final_dedup_hamming = 0, double final_dedup_penalty = 0.0,
                                                        double alias_weight = 0.0, int engine = 0);

// RM3-style weighted relevance feedback (PLAN P1 §6.2). Unlike prf_score
// (which counts feedback-doc support * IDF and gives every kept term one
// flat expansion_weight), this builds an actual term probability
// distribution:
//   1. First-pass BM25 with the original query -> top `feedback_docs`
//      internal docs WITH scores.
//   2. Feedback-doc posterior P(d|q): stable softmax over
//      (score_d - max_score)/temp, or -- if rank_weight -- 1/(rank_c+rank).
//   3. Per feedback doc, Dirichlet-smoothed term model
//      P(w|d) = (tf(w,d) + mu*P(w|C)) / (dl(d) + mu),  P(w|C) = CTF(w)/|C|.
//   4. Relevance model P(w|R) = sum_d P(w|d) * P(d|q), normalised over the
//      top `feedback_terms` candidates (query terms, pure-digit tokens and
//      non-discriminating idf<=0 terms excluded from the candidate list).
//   5. RM3 interpolation P(w|Q') = lambda_orig*P(w|Q) + (1-lambda_orig)*P(w|R),
//      P(w|Q) = qtf(w)/|Q|. Weights are then scaled so the original-query
//      mass equals |Q| (keeps the weighted-BM25 score magnitude stable
//      across queries), and the final ranking is weighted BM25 over the
//      interpolated per-term weights.
//   rescore_pool > 0: the final weighted-BM25 pass scores only the
//   first-pass BM25 top-`rescore_pool` documents (via the forward index)
//   instead of every expansion term's whole postings list -- exact BM25
//   for pooled docs, ~4x faster, used by the shipped PRF ⊕ RM3 fusion.
// adapt_target > 0 (generalization endgame): when the feedback set yields
// fewer than adapt_target surviving expansion candidates, shrink the
// expansion mass (1-lambda) toward 0 as M/adapt_target -> 0, so RM3 falls
// back to the original query on thin/terse feedback. adapt_target=0 keeps
// the frozen model; M >= adapt_target is byte-identical to it.
std::vector<std::pair<std::string, double>> rm3_score(const InvertedIndex& index, const std::string& query, int k,
                                                        double k1, double b, int feedback_docs, int feedback_terms,
                                                        double lambda_orig, double mu, double temp,
                                                        bool rank_weight, double rank_c,
                                                        double idf_weight = 0.0, double min_support = 0.0,
                                                        int rescore_pool = 0, int adapt_target = 0);

// Research-only (NO_PRF2_BM25_RM3_OPTIMIZATION): one RM3 with every knob the
// no-PRF2 campaign needs exposed independently. NOT on any production path.
//   * separate first-pass (k1f,bf) and final-pass (k1n,bn) BM25
//   * posterior_mode: 0 = softmax(score/temp), 1 = 1/(rank_c+rank), 2 = uniform
//   * qmass_rescale: the "scale so original mass == |Q|" heuristic (true =
//     current production; false = textbook RM3 -- interpolated probs used
//     directly)
//   * idf_weight / min_support / adapt_target: the historical heuristics,
//     each independently switchable (all 0 = textbook R0)
//   * min_df / max_df_frac: drop expansion candidates rarer than min_df docs
//     or more common than max_df_frac * N (0 = off)
//   * weight_cap: cap each expansion term's post-interpolation weight at
//     weight_cap * (max original-term weight) (0 = off)
//   * first_pass_depth / rescore_pool: retrieval depths (rescore_pool 0 =
//     full-corpus second pass)
std::vector<std::pair<std::string, double>> rm3_lab(
        const InvertedIndex& index, const std::string& query, int k, double k1f, double bf, double k1n, double bn,
        int feedback_docs, int feedback_terms, double lambda_orig, double mu, int posterior_mode, double temp,
        double rank_c, double idf_weight, double min_support, int adapt_target, bool qmass_rescale,
        int min_df, double max_df_frac, double weight_cap, int first_pass_depth, int rescore_pool,
        int fb_terms_per_doc = 0, double bmp_delta = 0.0);

// Research-only: run corrected RM3 with the same math as rm3_score and
// return its full internal state (Rm3Diag). Used by
// scripts/generalization/analyze_rm3_collapse.py to diagnose why RM3
// drifts on terse / sparse-relevance workloads. Not on any production path.
Rm3Diag rm3_diagnostics(const InvertedIndex& index, const std::string& query, double k1, double b, int feedback_docs,
                        int feedback_terms, double lambda_orig, double mu, double temp, bool rank_weight,
                        double rank_c, double idf_weight, double min_support, int rescore_pool, int adapt_target);

// Research-only PRF2 diagnostics (see analyze_prf2_drift.py). `hard_neg`
// is the number of near-tail feedback documents (ranks F .. F+hard_neg)
// whose vocabulary is used as a query-local negative background.
Prf2Diag prf2_diagnostics(const InvertedIndex& index, const std::string& query, double k1, double b,
                          int feedback_docs, int expansion_terms, double expansion_weight, double support_frac,
                          bool rank_weight, double rank_c, bool tf_in_doc, int weight_mode, int rescore_pool,
                          int hard_neg, double stab_demote = 1.0);

// Research-only: weighted-BM25 re-score of `query`'s first-pass BM25
// top-`rescore_pool` with a fully-specified term->weight map (original
// query terms included). Lets analyze_prf2_drift.py evaluate any
// Python-computed expansion set without a bespoke C++ scorer.
std::vector<std::pair<std::string, double>> rescore_query(const InvertedIndex& index, const std::string& query,
                                                          const std::vector<std::pair<std::string, double>>& weights,
                                                          int k, double k1, double b, int rescore_pool);

// prf2_score — the shipped heuristic prf_score with the weighted-evidence
// knobs from PLAN P1 §6 opened up (prf_score itself stays frozen as the
// tested fallback / ensemble member):
//   * support_frac    : fraction of the F feedback docs a term must appear
//                       in to be a candidate (prf_score hard-codes 0.3).
//   * rank_weight      : weight each feedback doc's contribution to a
//                       term's support score by 1/(rank_c+rank) instead of
//                       counting it as 1 (rank #1 should not equal rank #F).
//   * tf_in_doc        : multiply that per-doc contribution by
//                       (1 + ln tf(w,d)) so a term used heavily inside a
//                       feedback doc counts for more than a single mention.
//   * weight_mode 0    : every selected expansion term gets the flat
//                       expansion_weight (prf_score's behaviour).
//   * weight_mode 1    : expansion term weight = expansion_weight *
//                       (informativeness / max informativeness) -- the
//                       stronger candidates get proportionally more.
// Selection score is always (support signal) * IDF(w).
// stab_demote < 1.0 (generalization endgame): depth-stability weighting.
// An expansion term present in < 2 of the top feedback_docs/6 feedback
// documents is a late-emerging (drift-prone) term -- multiply its
// expansion weight by stab_demote. stab_demote = 1.0 keeps the frozen
// model. Reduces SciFact/FiQA negative transfer; TREC-COVID ~unchanged.
std::vector<std::pair<std::string, double>> prf2_score(const InvertedIndex& index, const std::string& query, int k,
                                                        double k1, double b, int feedback_docs, int expansion_terms,
                                                        double expansion_weight, double support_frac,
                                                        bool rank_weight, double rank_c, bool tf_in_doc,
                                                        int weight_mode, int rescore_pool = 0,
                                                        double stab_demote = 1.0, double anchor_eta = 0.0);

// Shared-work combination of prf2_score and rm3_score for the shipped
// PRF2 ⊕ RM3 reciprocal-rank fusion (submission/retrieve.py). Returns the
// two depth-`k` rankings the RRF step consumes; each is bit-identical to
// calling prf2_score()/rm3_score() separately with the same parameters,
// but the analyze, the first-pass BM25 feedback set, the feedback-doc
// forward scan and the re-score-pool forward traversal -- all shared
// between the two arms -- are each done once rather than twice. `p_*`
// parameters feed the heuristic arm, `r_*` the relevance-model arm;
// rescore_pool must be > 0 and is shared by both arms.
//
// The last three parameters are the FINAL_PRF2_ROBUSTNESS_PASS result-side
// PRF2 regularizers (all default to exact frozen reproduction):
//   p_exp_cap_rho > 0  (P1): decompose each pooled doc's PRF2 score into
//     S_orig (original-query terms) + S_exp (expansion terms) and cap the
//     expansion part -- S' = S_orig + min(S_exp, rho*(S_orig + eps_q)),
//     eps_q = 0.01 * (first-pass BM25 top-1 score). Stops a document from
//     being promoted mainly by expansion-term matches when it has weak
//     original-query evidence. rho <= 0 disables (== infinity).
//   p_bm25_reg_beta > 0  (P2): before fusing with the RM3 arm, regularize
//     the PRF2 rank list with a small BM25-rank prior --
//     R*(d) = 1/(60 + r_PRF2(d)) + beta/(60 + r_BM25(d)) -- and re-rank by
//     R*. Only the one unstable arm gets the BM25 prior. beta <= 0 disables.
//   p_cov_gamma > 0  (P3, SHIPPED as retrieve.py _PRF2_COV_GAMMA = 0.25):
//     scale each pooled doc's S_exp by eps_c + (1-eps_c)*C(d,q)^gamma,
//     eps_c = 0.5, where C(d,q) is the IDF-weighted fraction of the
//     original query's IDF mass that d covers. gamma <= 0 disables
//     (C^0 == 1 => multiplier 1). See FINAL_PRF2_ROBUSTNESS_LOG.md.
//
// Returns (prf2_ranking, rm3_ranking, bm25_ranking). The third element is
// the depth-k prefix of the first-pass BM25 feedback ranking the two arms
// already compute internally -- free to expose, and the BM25 arm the
// cross-dataset `student-competition` fusion adds
// (CROSS_DATASET_SCORE_MAXIMIZATION_LOG.md). The pybind wrapper drops it
// unless p_emit_bm25=True so existing 2-tuple callers are unaffected.
// PHASE 1 (ADITYA_RECONSTRUCTION_FINAL_CAMPAIGN.md): optional additive
// lead/title bonus on the FIRST-PASS BM25 score -- applied inside the
// shared feedback_set() BEFORE feedback-doc selection, so it perturbs the
// BM25 arm, the RM3 posterior P(d|q), both arms' feedback docs and the
// shared rescore-pool selection. This is Aditya's title-bonus-in-the-
// first-pass, not our final-stage reranker.
//   bonus(d) = w * ( Σ_{j : q_ids[j] ∈ lead(d)} q_idf[j] ) / q_mass
// w == 0, empty q_ids, q_mass <= 0, or no lead sets loaded => a complete
// no-op: the fusion is bit-identical to the frozen B0 / LEADI3 first pass.
struct LeadUpstream {
    double w = 0.0;
    std::vector<uint32_t> q_ids;   // distinct in-vocab analysed query term ids
    std::vector<double> q_idf;     // parallel IDF (retrieve.py _idf == index.term_idf)
    double q_mass = 0.0;           // Σ IDF over distinct query terms (OOV contributes 0)
};

std::tuple<std::vector<std::pair<std::string, double>>, std::vector<std::pair<std::string, double>>,
           std::vector<std::pair<std::string, double>>>
prf2_rm3_fusion_score(const InvertedIndex& index, const std::string& query, int k, double k1, double b,
                      int p_feedback_docs, int p_expansion_terms, double p_expansion_weight, double p_support_frac,
                      bool p_rank_weight, double p_rank_c, bool p_tf_in_doc, int p_weight_mode,
                      int r_feedback_docs, int r_feedback_terms, double r_lambda_orig, double r_mu, double r_temp,
                      bool r_rank_weight, double r_rank_c, double r_idf_weight, double r_min_support,
                      int rescore_pool, int r_adapt_target = 0, double p_stab_demote = 1.0,
                      double p_anchor_eta = 0.0, double p_exp_cap_rho = 0.0, double p_bm25_reg_beta = 0.0,
                      double p_cov_gamma = 0.0, const LeadUpstream* lead_upstream = nullptr,
                      double bmp_delta = 0.0, bool r_raw_posterior = false);
// bmp_delta > 0 (ADITYA_RECONSTRUCTION Phase 3): BM25+ (Lv&Zhai) flat
// `delta * idf` lower bound on every matched term, applied ONLY to the
// first-pass BM25 that feeds feedback selection (feedback_set) -- the BM25
// arm, RM3 posterior and both feedback sets see it; the final RM3/PRF2
// expansion rescore stays plain BM25. delta == 0 is bit-identical.

// Query Likelihood with Dirichlet smoothing (PLAN P5 §10.1), run as a
// reranker over a BM25 top-`pool` candidate set (absent query terms
// contribute a per-doc constant through smoothing, so QLD only makes
// sense on a pool, not as a whole-corpus accumulator):
//   score(d,q) = sum_t qtf(t) * log( (tf(t,d) + mu*P(t|C)) / (dl(d)+mu) )
std::vector<std::pair<std::string, double>> qld_score(const InvertedIndex& index, const std::string& query, int k,
                                                        double k1, double b, double mu, int pool);

// DPH -- parameter-free DFR model (Amati; hypergeometric DFR with Popper
// normalisation), reranker over the BM25 top-`pool` set. Per query term
// present in d with frequency f, document length dl, collection frequency
// F, N docs, average length avgdl:
//   norm  = (1 - f/dl)^2 / (f + 1)
//   w     = norm * ( f*log2( (f*avgdl/dl) * (N/F) )
//                    + 0.5*log2( 2*pi*f*(1 - f/dl) ) )
// summed (times qtf) over query terms. Implemented from the published
// formula; no Terrier source consulted.
std::vector<std::pair<std::string, double>> dph_score(const InvertedIndex& index, const std::string& query, int k,
                                                        double k1, double b, int pool);

// PLAN P8: sequential dependence model. Reranks the top `pool` of a base
// run (PRF if base_prf, else BM25) by adding, for each adjacent analyzed
// query-term pair, an ordered match count (second term within
// `ordered_window` positions AFTER the first) and an unordered match
// count (either order, within `unordered_window`), each scored BM25-style
// (saturating in the count, weighted by the pair's summed IDF):
//   S(d) = base(d) + lambda_ordered*ordered(d) + lambda_unordered*unordered(d)
// Requires the index to carry positions (build capture_positions=true).
std::vector<std::pair<std::string, double>> sdm_score(const InvertedIndex& index, const std::string& query, int k,
                                                        double k1, double b, double lambda_ordered,
                                                        double lambda_unordered, int ordered_window,
                                                        int unordered_window, int pool, bool base_prf,
                                                        int prf_feedback_docs, int prf_expansion_terms,
                                                        double prf_expansion_weight);

// feedback_lab_score (post-audit endgame, Workstream C) -- experimental
// query-expansion bench, NOT wired into retrieve.py. One entry point for
// four expansion-term-selection methods, each optionally seeded from the
// shipped PRF2 ⊕ RM3 fused ranking instead of first-pass BM25:
//   method 0  RM3 relevance model            (rm3_interp final weights)
//   method 1  prf2 heuristic support*idf
//   method 2  KL-divergence query model: rank by P(w|F)*log(P(w|F)/P(w|C))
//   method 3  Rocchio with pseudo-negative feedback (ranks
//             [neg_start, neg_start+neg_docs) as negatives, weight neg_weight)
//   method 4  PRF2/RM3 consensus: only terms in both arms' top candidates,
//             scored by reciprocal rank product
//   seed_mode 0  feedback = first-pass BM25 top feedback_docs
//   seed_mode 1  feedback = PRF2 ⊕ RM3 fused top feedback_docs (second round)
// Driven by scripts/codex_quality_c.py under repeated nested topic CV.
std::vector<std::pair<std::string, double>> feedback_lab_score(
        const InvertedIndex& index, const std::string& query, int k, double k1, double b, int method, int seed_mode,
        int feedback_docs, int feedback_terms, double expansion_weight, double lambda_orig, double mu,
        double idf_weight, double support_frac, double rank_c, int neg_start, int neg_docs, double neg_weight,
        int rescore_pool);

// DFR Bo1 (Bose-Einstein 1) query expansion (Amati, "Probability models
// for information retrieval based on divergence from randomness", 2003;
// PLAN P1 §6.3). For each candidate term in the pseudo-relevant set:
//   Pn        = CTF(w) / N
//   weight(w) = tf_x(w) * log2((1+Pn)/Pn) + log2(1+Pn)
// where tf_x(w) is w's total frequency across the top `feedback_docs`
// feedback docs. The top `feedback_terms` by weight are kept, weights
// divided by the max, and the final ranking is weighted BM25 with the
// original query terms at qtf and each expansion term at
// expansion_weight * (weight(w)/weight_max). Implemented from the
// published formula; not adapted from Terrier source.
std::vector<std::pair<std::string, double>> bo1_score(const InvertedIndex& index, const std::string& query, int k,
                                                        double k1, double b, int feedback_docs, int feedback_terms,
                                                        double expansion_weight);

} // namespace sparseidx

// submission/cpp/bindings.cpp — the pybind11 boundary between the
// required Python entrypoints (submission/retrieve.py) and the from-
// scratch C++ engine in this directory. This file contains no indexing
// or scoring logic of its own; it only exposes InvertedIndex plus the
// boolean/vsm/bm25 free functions as one Python-importable `Index`
// class (submission._core.Index).
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "bm25.h"
#include "boolean.h"
#include "custom_scorer.h"
#include "index.h"
#include "vsm.h"

namespace py = pybind11;
using namespace sparseidx;

PYBIND11_MODULE(_core, m) {
    m.doc() = "Compiled C++ core for the COL7364/764 A1 sparse-retrieval submission: analyzer, "
              "inverted index, disk persistence, and Boolean/VSM/BM25 scoring. All indexing and "
              "ranking logic lives in submission/cpp/*.{h,cpp}; this module is only the pybind11 "
              "call boundary Python uses to reach it.";

    // Research-only: full internal RM3 state (see Index.rm3_diagnostics).
    py::class_<Rm3Diag>(m, "Rm3Diag")
        .def_readonly("query_terms", &Rm3Diag::query_terms)
        .def_readonly("query_qtf", &Rm3Diag::query_qtf)
        .def_readonly("query_idf", &Rm3Diag::query_idf)
        .def_readonly("query_df", &Rm3Diag::query_df)
        .def_readonly("total_query_tokens", &Rm3Diag::total_query_tokens)
        .def_readonly("fb_ext_ids", &Rm3Diag::fb_ext_ids)
        .def_readonly("fb_bm25", &Rm3Diag::fb_bm25)
        .def_readonly("fb_pdq", &Rm3Diag::fb_pdq)
        .def_readonly("fb_doclen", &Rm3Diag::fb_doclen)
        .def_readonly("fb_qcoverage", &Rm3Diag::fb_qcoverage)
        .def_readonly("background_mass", &Rm3Diag::background_mass)
        .def_readonly("collection_tokens", &Rm3Diag::collection_tokens)
        .def_readonly("lambda_orig", &Rm3Diag::lambda_orig)
        .def_readonly("lambda_eff", &Rm3Diag::lambda_eff)
        .def_readonly("expansion_shrink", &Rm3Diag::expansion_shrink)
        .def_readonly("feedback_docs_used", &Rm3Diag::feedback_docs_used)
        .def_readonly("expansion_terms_scanned", &Rm3Diag::expansion_terms_scanned)
        .def_readonly("candidate_pool_size", &Rm3Diag::candidate_pool_size)
        .def_readonly("exp_terms", &Rm3Diag::exp_terms)
        .def_readonly("exp_sel", &Rm3Diag::exp_sel)
        .def_readonly("exp_pwr", &Rm3Diag::exp_pwr)
        .def_readonly("exp_pwr_observed", &Rm3Diag::exp_pwr_observed)
        .def_readonly("exp_pwc", &Rm3Diag::exp_pwc)
        .def_readonly("exp_idf", &Rm3Diag::exp_idf)
        .def_readonly("exp_df", &Rm3Diag::exp_df)
        .def_readonly("exp_ctf", &Rm3Diag::exp_ctf)
        .def_readonly("exp_doc_support", &Rm3Diag::exp_doc_support)
        .def_readonly("exp_prm", &Rm3Diag::exp_prm)
        .def_readonly("exp_final_weight", &Rm3Diag::exp_final_weight)
        .def_readonly("orig_mass_final", &Rm3Diag::orig_mass_final)
        .def_readonly("exp_mass_final", &Rm3Diag::exp_mass_final)
        .def_readonly("rm3_top10", &Rm3Diag::rm3_top10)
        .def_readonly("bm25_top10", &Rm3Diag::bm25_top10);

    py::class_<Prf2Diag>(m, "Prf2Diag")
        .def_readonly("query_terms", &Prf2Diag::query_terms)
        .def_readonly("query_idf", &Prf2Diag::query_idf)
        .def_readonly("query_df", &Prf2Diag::query_df)
        .def_readonly("total_query_tokens", &Prf2Diag::total_query_tokens)
        .def_readonly("fb_ext_ids", &Prf2Diag::fb_ext_ids)
        .def_readonly("fb_bm25", &Prf2Diag::fb_bm25)
        .def_readonly("fb_rank_weight", &Prf2Diag::fb_rank_weight)
        .def_readonly("fb_qcoverage", &Prf2Diag::fb_qcoverage)
        .def_readonly("fb_doclen", &Prf2Diag::fb_doclen)
        .def_readonly("feedback_docs_used", &Prf2Diag::feedback_docs_used)
        .def_readonly("hard_neg_docs_used", &Prf2Diag::hard_neg_docs_used)
        .def_readonly("cand_terms", &Prf2Diag::cand_terms)
        .def_readonly("cand_support", &Prf2Diag::cand_support)
        .def_readonly("cand_doc_count", &Prf2Diag::cand_doc_count)
        .def_readonly("cand_idf", &Prf2Diag::cand_idf)
        .def_readonly("cand_df", &Prf2Diag::cand_df)
        .def_readonly("cand_ctf", &Prf2Diag::cand_ctf)
        .def_readonly("cand_sel", &Prf2Diag::cand_sel)
        .def_readonly("cand_selected", &Prf2Diag::cand_selected)
        .def_readonly("cand_anchored_support", &Prf2Diag::cand_anchored_support)
        .def_readonly("cand_hardneg_support", &Prf2Diag::cand_hardneg_support)
        .def_readonly("cand_hardneg_doc_count", &Prf2Diag::cand_hardneg_doc_count)
        .def_readonly("cand_support_d10", &Prf2Diag::cand_support_d10)
        .def_readonly("cand_support_d20", &Prf2Diag::cand_support_d20)
        .def_readonly("cand_support_d40", &Prf2Diag::cand_support_d40)
        .def_readonly("cand_support_d60", &Prf2Diag::cand_support_d60)
        .def_readonly("cand_dc_d10", &Prf2Diag::cand_dc_d10)
        .def_readonly("cand_dc_d20", &Prf2Diag::cand_dc_d20)
        .def_readonly("cand_dc_d40", &Prf2Diag::cand_dc_d40)
        .def_readonly("cand_dc_d60", &Prf2Diag::cand_dc_d60)
        .def_readonly("shipped_M", &Prf2Diag::shipped_M)
        .def_readonly("expansion_weight", &Prf2Diag::expansion_weight)
        .def_readonly("orig_mass_final", &Prf2Diag::orig_mass_final)
        .def_readonly("exp_mass_final", &Prf2Diag::exp_mass_final)
        .def_readonly("prf2_top10", &Prf2Diag::prf2_top10)
        .def_readonly("bm25_top10", &Prf2Diag::bm25_top10);

    py::class_<InvertedIndex>(m, "Index")
        .def(py::init<>())
        .def("build", &InvertedIndex::build, py::arg("doc_ids"), py::arg("texts"),
             py::arg("remove_stopwords") = false, py::arg("stem") = false, py::arg("capture_positions") = false,
             py::arg("emit_compounds") = false, py::arg("drop_compound_digits") = false,
             py::arg("extract_aliases") = false, py::arg("alias_min_support") = 5,
             py::arg("capture_lead_window") = 0,
             "Build the index in memory from parallel doc_id/text lists.")
        .def("build_from_path", &InvertedIndex::build_from_path, py::arg("corpus_path"),
             py::arg("remove_stopwords") = false, py::arg("stem") = false, py::arg("capture_positions") = false,
             py::arg("emit_compounds") = false, py::arg("drop_compound_digits") = false,
             py::arg("extract_aliases") = false, py::arg("alias_min_support") = 5,
             py::arg("capture_lead_window") = 0,
             "Stream corpus_path directly in C++ and build the index -- Python never "
             "materializes the corpus or copies it across the pybind11 boundary. "
             "capture_lead_window>0 also collects each doc's first N analysed lead tokens "
             "from the same pass (see build_lead_blob).")
        .def("aliases", &InvertedIndex::aliases, "Corpus-derived acronym alias map (analyzed acronym -> phrase terms).")
        .def("save", &InvertedIndex::save, py::arg("index_dir"), py::arg("with_positions") = false,
             "Persist the index to index_dir (see index.h for the on-disk layout).")
        .def_static("load", &InvertedIndex::load, py::arg("index_dir"),
                    "Reconstruct an Index purely from what save() wrote to index_dir.")
        .def("document_frequency", &InvertedIndex::document_frequency, py::arg("term"))
        .def("num_docs", &InvertedIndex::num_docs)
        .def("avgdl", &InvertedIndex::avgdl)
        .def("has_positions", &InvertedIndex::has_positions)
        .def("ensure_forward_index", &InvertedIndex::ensure_forward_index,
             "Force the (otherwise lazy, built-on-first-use) forward index prf_score() needs to build "
             "now. retrieve.py's load_index() calls this eagerly so the one-time cost lands during "
             "load (unscored) rather than smeared into the first retrieve() call's latency (which IS "
             "scored, as part of mean query latency).")
        .def("analyze", &InvertedIndex::analyze, py::arg("text"),
             "Tokenize text with the same AnalyzerConfig this index was built with -- "
             "for debugging/error-analysis tooling (scripts/error_analysis.py), not the query hot path.")
        .def("capture_lead_tokens",
             [](const InvertedIndex& idx, const std::string& corpus_path, uint32_t window) {
                 return idx.capture_lead_tokens(corpus_path, window);
             },
             py::arg("corpus_path"), py::arg("window"),
             "First `window` analysed tokens of each document's first 512 codepoints, in "
             "internal-id (corpus) order -- the lead/title window (submission/lead_index.py), "
             "captured in C++ instead of a Python json.loads + re-tokenise pass.")
        .def("forward_term_ids", &InvertedIndex::forward_term_ids, py::arg("internal_id"),
             "A document's distinct term ids, ascending. Needs ensure_forward_index().")
        .def("build_lead_blob",
             [](InvertedIndex& idx, uint32_t window, uint32_t top_k, int tf_bits) {
                 return py::bytes(idx.build_lead_blob(window, top_k, tf_bits));
             },
             py::arg("window"), py::arg("top_k"), py::arg("tf_bits"),
             "LEADI3/5/4 lead.bin blob (tf_bits 0/1/2), built entirely in C++ from the lead "
             "tokens captured during build (capture_lead_window). Byte-identical to "
             "lead_index.encode(); releases the captured tokens.")
        .def("load_lead_repeat",
             [](InvertedIndex& idx, const py::bytes& blob) { idx.load_lead_repeat(std::string(blob)); },
             py::arg("blob"),
             "systems Phase 4: parse a LEADI3/4/5 lead.bin into the C++ query-time lead "
             "structure so the final bonus runs in C++ (lead_bonuses).")
        .def("lead_scoring_ready", &InvertedIndex::lead_scoring_ready)
        .def("lead_bonuses", &InvertedIndex::lead_bonuses, py::arg("ext_ids"), py::arg("q_ids"),
             py::arg("q_idf"), py::arg("scale"), py::arg("rep_mult"),
             "systems Phase 4: the final IDF lead-coverage bonus per ext_id, entirely in C++.")
        .def("external_id", &InvertedIndex::external_id, py::arg("internal_id"),
             "External (corpus) doc id string for an internal doc id.")
        .def("set_lead_terms", &InvertedIndex::set_lead_terms, py::arg("sets"),
             "PHASE 1: push the LEADI3 per-doc lead term-id sets (internal-id order) into "
             "the index so the C++ first pass can add an upstream title/lead bonus.")
        .def("boolean_search",
             [](const InvertedIndex& idx, const std::string& query, const std::string& mode) {
                 return boolean_search(idx, query, mode);
             },
             py::arg("query"), py::arg("mode") = "and")
        .def("vsm_score",
             [](const InvertedIndex& idx, const std::string& query, int k) {
                 return vsm_score(idx, query, k);
             },
             py::arg("query"), py::arg("k"))
        .def("bm25_score",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1, double b) {
                 return bm25_score(idx, query, k, k1, b);
             },
             py::arg("query"), py::arg("k"), py::arg("k1") = 1.2, py::arg("b") = 0.75)
        // --- experimental scorers (submission/cpp/custom_scorer.{h,cpp}); ---
        // --- see that file's header comments for what each one is. ---------
        .def("coverage_score",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1, double b, double lambda,
                bool multiplicative) { return coverage_score(idx, query, k, k1, b, lambda, multiplicative); },
             py::arg("query"), py::arg("k"), py::arg("k1") = 1.2, py::arg("b") = 0.75, py::arg("lambda_") = 0.0,
             py::arg("multiplicative") = true)
        .def("bm25plus_score",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1, double b, double delta) {
                 return bm25plus_score(idx, query, k, k1, b, delta);
             },
             py::arg("query"), py::arg("k"), py::arg("k1") = 1.2, py::arg("b") = 0.75, py::arg("delta") = 1.0)
        .def("bm25l_score",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1, double b, double delta) {
                 return bm25l_score(idx, query, k, k1, b, delta);
             },
             py::arg("query"), py::arg("k"), py::arg("k1") = 1.2, py::arg("b") = 0.75, py::arg("delta") = 0.5)
        .def("fusion_linear_score",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1, double b, double alpha,
                int candidate_pool) { return fusion_linear_score(idx, query, k, k1, b, alpha, candidate_pool); },
             py::arg("query"), py::arg("k"), py::arg("k1") = 1.2, py::arg("b") = 0.75, py::arg("alpha") = 0.8,
             py::arg("candidate_pool") = 200)
        .def("fusion_rrf_score",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1, double b, double lambda_vsm,
                double c, int candidate_pool) {
                 return fusion_rrf_score(idx, query, k, k1, b, lambda_vsm, c, candidate_pool);
             },
             py::arg("query"), py::arg("k"), py::arg("k1") = 1.2, py::arg("b") = 0.75, py::arg("lambda_vsm") = 1.0,
             py::arg("c") = 60.0, py::arg("candidate_pool") = 200)
        .def("proximity_score",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1, double b, double lambda,
                const std::string& mode) { return proximity_score(idx, query, k, k1, b, lambda, mode); },
             py::arg("query"), py::arg("k"), py::arg("k1") = 1.2, py::arg("b") = 0.75, py::arg("lambda_") = 0.0,
             py::arg("mode") = "smooth")
        .def("prf_score",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1, double b, int feedback_docs,
                int expansion_terms, double expansion_weight, int dedup_hamming, int final_dedup_hamming,
                double final_dedup_penalty, double alias_weight, int engine) {
                 return prf_score(idx, query, k, k1, b, feedback_docs, expansion_terms, expansion_weight,
                                  dedup_hamming, final_dedup_hamming, final_dedup_penalty, alias_weight, engine);
             },
             py::arg("query"), py::arg("k"), py::arg("k1") = 1.2, py::arg("b") = 0.75, py::arg("feedback_docs") = 10,
             py::arg("expansion_terms") = 10, py::arg("expansion_weight") = 0.5, py::arg("dedup_hamming") = 0,
             py::arg("final_dedup_hamming") = 0, py::arg("final_dedup_penalty") = 0.0, py::arg("alias_weight") = 0.0,
             py::arg("engine") = 0)
        .def("ensure_simhash", &InvertedIndex::ensure_simhash,
             "Force construction of the per-doc 64-bit SimHash (otherwise lazy on first dedup use).")
        .def("rm3_score",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1, double b, int feedback_docs,
                int feedback_terms, double lambda_orig, double mu, double temp, bool rank_weight, double rank_c,
                double idf_weight, double min_support, int rescore_pool, int adapt_target) {
                 return rm3_score(idx, query, k, k1, b, feedback_docs, feedback_terms, lambda_orig, mu, temp,
                                  rank_weight, rank_c, idf_weight, min_support, rescore_pool, adapt_target);
             },
             py::arg("query"), py::arg("k"), py::arg("k1") = 1.2, py::arg("b") = 0.75, py::arg("feedback_docs") = 20,
             py::arg("feedback_terms") = 50, py::arg("lambda_orig") = 0.6, py::arg("mu") = 1000.0,
             py::arg("temp") = 1.0, py::arg("rank_weight") = false, py::arg("rank_c") = 60.0,
             py::arg("idf_weight") = 0.0, py::arg("min_support") = 0.0, py::arg("rescore_pool") = 0,
             py::arg("adapt_target") = 0)
        .def("rm3_lab",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1f, double bf, double k1n,
                double bn, int fd, int ft, double lam, double mu, int pmode, double temp, double rank_c,
                double idf_weight, double min_support, int adapt_target, bool qmass_rescale, int min_df,
                double max_df_frac, double weight_cap, int first_pass_depth, int rescore_pool,
                int fb_terms_per_doc, double bmp_delta) {
                 return rm3_lab(idx, query, k, k1f, bf, k1n, bn, fd, ft, lam, mu, pmode, temp, rank_c,
                                idf_weight, min_support, adapt_target, qmass_rescale, min_df, max_df_frac,
                                weight_cap, first_pass_depth, rescore_pool, fb_terms_per_doc, bmp_delta);
             },
             py::arg("query"), py::arg("k"), py::arg("k1f") = 1.8, py::arg("bf") = 0.6, py::arg("k1n") = 1.8,
             py::arg("bn") = 0.6, py::arg("feedback_docs") = 5, py::arg("feedback_terms") = 10,
             py::arg("lambda_orig") = 0.7, py::arg("mu") = 1000.0, py::arg("posterior_mode") = 0,
             py::arg("temp") = 1.0, py::arg("rank_c") = 60.0, py::arg("idf_weight") = 0.0,
             py::arg("min_support") = 0.0, py::arg("adapt_target") = 0, py::arg("qmass_rescale") = true,
             py::arg("min_df") = 0, py::arg("max_df_frac") = 0.0, py::arg("weight_cap") = 0.0,
             py::arg("first_pass_depth") = 0, py::arg("rescore_pool") = 0, py::arg("fb_terms_per_doc") = 0,
             py::arg("bmp_delta") = 0.0)
        .def("rm3_diagnostics",
             [](const InvertedIndex& idx, const std::string& query, double k1, double b, int feedback_docs,
                int feedback_terms, double lambda_orig, double mu, double temp, bool rank_weight, double rank_c,
                double idf_weight, double min_support, int rescore_pool, int adapt_target) {
                 return rm3_diagnostics(idx, query, k1, b, feedback_docs, feedback_terms, lambda_orig, mu, temp,
                                        rank_weight, rank_c, idf_weight, min_support, rescore_pool, adapt_target);
             },
             py::arg("query"), py::arg("k1") = 2.4, py::arg("b") = 0.6, py::arg("feedback_docs") = 50,
             py::arg("feedback_terms") = 15, py::arg("lambda_orig") = 0.5, py::arg("mu") = 1000.0,
             py::arg("temp") = 1.0, py::arg("rank_weight") = false, py::arg("rank_c") = 60.0,
             py::arg("idf_weight") = 0.5, py::arg("min_support") = 0.15, py::arg("rescore_pool") = 500,
             py::arg("adapt_target") = 0,
             "Research-only: full internal corrected-RM3 state for one query (Rm3Diag).")
        .def("prf2_score",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1, double b, int feedback_docs,
                int expansion_terms, double expansion_weight, double support_frac, bool rank_weight, double rank_c,
                bool tf_in_doc, int weight_mode, int rescore_pool, double stab_demote, double anchor_eta) {
                 return prf2_score(idx, query, k, k1, b, feedback_docs, expansion_terms, expansion_weight,
                                   support_frac, rank_weight, rank_c, tf_in_doc, weight_mode, rescore_pool,
                                   stab_demote, anchor_eta);
             },
             py::arg("query"), py::arg("k"), py::arg("k1") = 1.2, py::arg("b") = 0.75, py::arg("feedback_docs") = 60,
             py::arg("expansion_terms") = 20, py::arg("expansion_weight") = 0.25, py::arg("support_frac") = 0.3,
             py::arg("rank_weight") = false, py::arg("rank_c") = 10.0, py::arg("tf_in_doc") = false,
             py::arg("weight_mode") = 0, py::arg("rescore_pool") = 0, py::arg("stab_demote") = 1.0,
             py::arg("anchor_eta") = 0.0)
        .def("prf2_diagnostics",
             [](const InvertedIndex& idx, const std::string& query, double k1, double b, int feedback_docs,
                int expansion_terms, double expansion_weight, double support_frac, bool rank_weight, double rank_c,
                bool tf_in_doc, int weight_mode, int rescore_pool, int hard_neg, double stab_demote) {
                 return prf2_diagnostics(idx, query, k1, b, feedback_docs, expansion_terms, expansion_weight,
                                         support_frac, rank_weight, rank_c, tf_in_doc, weight_mode, rescore_pool,
                                         hard_neg, stab_demote);
             },
             py::arg("query"), py::arg("k1") = 2.4, py::arg("b") = 0.6, py::arg("feedback_docs") = 60,
             py::arg("expansion_terms") = 30, py::arg("expansion_weight") = 0.20, py::arg("support_frac") = 0.20,
             py::arg("rank_weight") = true, py::arg("rank_c") = 10.0, py::arg("tf_in_doc") = true,
             py::arg("weight_mode") = 0, py::arg("rescore_pool") = 500, py::arg("hard_neg") = 120,
             py::arg("stab_demote") = 1.0,
             "Research-only: full internal PRF2 state for one query (Prf2Diag).")
        .def("rescore_query",
             [](const InvertedIndex& idx, const std::string& query,
                const std::vector<std::pair<std::string, double>>& weights, int k, double k1, double b,
                int rescore_pool) { return rescore_query(idx, query, weights, k, k1, b, rescore_pool); },
             py::arg("query"), py::arg("weights"), py::arg("k") = 10, py::arg("k1") = 2.4, py::arg("b") = 0.6,
             py::arg("rescore_pool") = 500,
             "Research-only: weighted-BM25 re-score of the first-pass BM25 pool with an explicit term->weight map.")
        .def("prf2_rm3_fusion_score",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1, double b, int p_fd, int p_et,
                double p_ew, double p_sf, bool p_rw, double p_rc, bool p_tid, int p_wm, int r_fd, int r_ft,
                double r_lo, double r_mu, double r_temp, bool r_rw, double r_rc, double r_iw, double r_ms,
                int rescore_pool, int r_adapt_target, double p_stab_demote, double p_anchor_eta,
                double p_exp_cap_rho, double p_bm25_reg_beta, double p_cov_gamma, bool p_emit_bm25,
                double lead_upstream_w, std::vector<uint32_t> lead_q_ids, std::vector<double> lead_q_idf,
                double lead_q_mass, double bmp_delta, bool r_raw_posterior) -> py::object {
                 LeadUpstream lu;
                 lu.w = lead_upstream_w;
                 lu.q_ids = std::move(lead_q_ids);
                 lu.q_idf = std::move(lead_q_idf);
                 lu.q_mass = lead_q_mass;
                 const LeadUpstream* lp = (lead_upstream_w != 0.0 && !lu.q_ids.empty()) ? &lu : nullptr;
                 auto res = prf2_rm3_fusion_score(idx, query, k, k1, b, p_fd, p_et, p_ew, p_sf, p_rw, p_rc, p_tid,
                                                  p_wm, r_fd, r_ft, r_lo, r_mu, r_temp, r_rw, r_rc, r_iw, r_ms,
                                                  rescore_pool, r_adapt_target, p_stab_demote, p_anchor_eta,
                                                  p_exp_cap_rho, p_bm25_reg_beta, p_cov_gamma, lp, bmp_delta,
                                                  r_raw_posterior);
                 if (p_emit_bm25)
                     return py::make_tuple(std::get<0>(res), std::get<1>(res), std::get<2>(res));
                 return py::make_tuple(std::get<0>(res), std::get<1>(res));
             },
             py::arg("query"), py::arg("k"), py::arg("k1") = 2.4, py::arg("b") = 0.6, py::arg("p_feedback_docs") = 60,
             py::arg("p_expansion_terms") = 30, py::arg("p_expansion_weight") = 0.20, py::arg("p_support_frac") = 0.20,
             py::arg("p_rank_weight") = true, py::arg("p_rank_c") = 10.0, py::arg("p_tf_in_doc") = true,
             py::arg("p_weight_mode") = 0, py::arg("r_feedback_docs") = 50, py::arg("r_feedback_terms") = 15,
             py::arg("r_lambda_orig") = 0.5, py::arg("r_mu") = 1000.0, py::arg("r_temp") = 1.0,
             py::arg("r_rank_weight") = false, py::arg("r_rank_c") = 60.0, py::arg("r_idf_weight") = 0.5,
             py::arg("r_min_support") = 0.15, py::arg("rescore_pool") = 500, py::arg("r_adapt_target") = 0,
             py::arg("p_stab_demote") = 1.0, py::arg("p_anchor_eta") = 0.0, py::arg("p_exp_cap_rho") = 0.0,
             py::arg("p_bm25_reg_beta") = 0.0, py::arg("p_cov_gamma") = 0.0, py::arg("p_emit_bm25") = false,
             py::arg("lead_upstream_w") = 0.0, py::arg("lead_q_ids") = std::vector<uint32_t>{},
             py::arg("lead_q_idf") = std::vector<double>{}, py::arg("lead_q_mass") = 0.0,
             py::arg("bmp_delta") = 0.0, py::arg("r_raw_posterior") = false)
        .def("bo1_score",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1, double b, int feedback_docs,
                int feedback_terms, double expansion_weight) {
                 return bo1_score(idx, query, k, k1, b, feedback_docs, feedback_terms, expansion_weight);
             },
             py::arg("query"), py::arg("k"), py::arg("k1") = 1.2, py::arg("b") = 0.75, py::arg("feedback_docs") = 10,
             py::arg("feedback_terms") = 20, py::arg("expansion_weight") = 0.4)
        .def("feedback_lab_score",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1, double b, int method,
                int seed_mode, int feedback_docs, int feedback_terms, double expansion_weight, double lambda_orig,
                double mu, double idf_weight, double support_frac, double rank_c, int neg_start, int neg_docs,
                double neg_weight, int rescore_pool) {
                 return feedback_lab_score(idx, query, k, k1, b, method, seed_mode, feedback_docs, feedback_terms,
                                           expansion_weight, lambda_orig, mu, idf_weight, support_frac, rank_c,
                                           neg_start, neg_docs, neg_weight, rescore_pool);
             },
             py::arg("query"), py::arg("k"), py::arg("k1") = 2.4, py::arg("b") = 0.6, py::arg("method") = 0,
             py::arg("seed_mode") = 0, py::arg("feedback_docs") = 50, py::arg("feedback_terms") = 15,
             py::arg("expansion_weight") = 0.2, py::arg("lambda_orig") = 0.5, py::arg("mu") = 1000.0,
             py::arg("idf_weight") = 0.5, py::arg("support_frac") = 0.15, py::arg("rank_c") = 10.0,
             py::arg("neg_start") = 400, py::arg("neg_docs") = 100, py::arg("neg_weight") = 0.25,
             py::arg("rescore_pool") = 500)
        .def("qld_score",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1, double b, double mu, int pool) {
                 return qld_score(idx, query, k, k1, b, mu, pool);
             },
             py::arg("query"), py::arg("k"), py::arg("k1") = 2.4, py::arg("b") = 0.6, py::arg("mu") = 1500.0,
             py::arg("pool") = 300)
        .def("dph_score",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1, double b, int pool) {
                 return dph_score(idx, query, k, k1, b, pool);
             },
             py::arg("query"), py::arg("k"), py::arg("k1") = 2.4, py::arg("b") = 0.6, py::arg("pool") = 300)
        .def("sdm_score",
             [](const InvertedIndex& idx, const std::string& query, int k, double k1, double b, double lo, double lu,
                int ow, int uw, int pool, bool base_prf, int fF, int fM, double fw) {
                 return sdm_score(idx, query, k, k1, b, lo, lu, ow, uw, pool, base_prf, fF, fM, fw);
             },
             py::arg("query"), py::arg("k"), py::arg("k1") = 2.4, py::arg("b") = 0.6, py::arg("lambda_ordered") = 0.1,
             py::arg("lambda_unordered") = 0.05, py::arg("ordered_window") = 1, py::arg("unordered_window") = 8,
             py::arg("pool") = 100, py::arg("base_prf") = true, py::arg("prf_feedback_docs") = 60,
             py::arg("prf_expansion_terms") = 20, py::arg("prf_expansion_weight") = 0.25)
        .def("ensure_term_ids", &InvertedIndex::ensure_term_ids,
             "Force construction of the numeric term-id + CTF/IDF arrays the weighted feedback "
             "models need (otherwise lazy on first rm3_score/bo1_score call).")
        .def("vocab_size", &InvertedIndex::vocab_size)
        .def("term_id_for", &InvertedIndex::term_id_for, py::arg("term"),
             "Numeric id of an analysed term, or -1 if out of vocabulary. Needs ensure_term_ids().")
        .def("term_idf", &InvertedIndex::term_idf, py::arg("term_id"),
             "BM25-smoothed IDF for a numeric term id. Needs ensure_term_ids().")
        .def("total_tokens", &InvertedIndex::total_tokens);
}

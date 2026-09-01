# LEAD selective-gating follow-up

Optional quality follow-up, run **after** the systems pass froze the
optimized LEADI5 candidate (`leadi5-systems-frozen` = `af4effd`, ranking
hash `9cf557b7`). Diagnostic-first. Constraints honoured: no dataset-name
rules; no direct SciFact-specific tuning; leave-one-dataset-out (LODO)
validation for every tuned threshold; low-capacity gate only; the hidden
leaderboard probe is **not** spent here.

Question: LEADI5's largest quality blemish is **SciFact ≈ −0.0129 nDCG@10
vs B0**. Can a query-local / result-local gate keep the Touché / Cranfield
/ FiQA / SCIDOCS gains while cutting the SciFact loss — without touching
the ranking hash unless a candidate proves out?

Harnesses: `scripts/quality/lead_oracle.py` (Phase A/B),
`scripts/quality/lead_gate.py` (Phases C–F, cached fusion → pure re-rank).
Both drive the **real** production `retrieve()` / `prf2_rm3_fusion_score`;
the re-rank replica was verified top-10-identical to `retrieve()` on a
sample every dataset (0 mismatches) and reproduces all 9 canonical LEADI5
nDCG@10 numbers exactly.

---

## PHASE A — oracle headroom (the go/no-go gate)

**HYPOTHESIS:** a perfect per-query "lead-bonus on / off" switch recovers
measurable nDCG@10 over always-on LEADI5.
**METHOD:** one production fusion pass per query; the lead bonus is purely
additive at the final RRF step, so B0 (lead off) and LEADI5 (lead on) come
from the *same* arms. `oracle(q) = max(nDCG_B0(q), nDCG_LEADI5(q))`;
`headroom = mean oracle − mean LEADI5`. 9 collections, 4053 queries.

| collection | nq | B0 | LEADI5 | oracle | **headroom** | q improved / worsened |
|---|---:|---:|---:|---:|---:|---:|
| TREC-COVID (dev) | 50 | 0.7409 | 0.7431 | 0.7536 | +0.0105 | 17 / 13 |
| Touché-2020 | 49 | 0.4509 | 0.4628 | 0.4815 | +0.0187 | 22 / 19 |
| SciFact | 300 | 0.6775 | 0.6646 | 0.6897 | **+0.0251** | 21 / 32 |
| FiQA | 648 | 0.2301 | 0.2359 | 0.2474 | +0.0115 | 98 / 65 |
| NFCorpus | 323 | 0.3310 | 0.3322 | 0.3394 | +0.0072 | 56 / 69 |
| ArguAna | 1406 | 0.3496 | 0.3499 | 0.3509 | +0.0010 | 29 / 25 |
| SCIDOCS | 1000 | 0.1535 | 0.1590 | 0.1623 | +0.0033 | 164 / 84 |
| Cranfield | 225 | 0.3012 | 0.3108 | 0.3171 | +0.0062 | 76 / 35 |
| CACM | 52 | 0.4796 | 0.4780 | 0.4904 | +0.0124 | 16 / 12 |

**BEIR-7 eqavg headroom +0.0110** (B0 0.4190 → LEADI5 0.4211 → oracle
0.4321). all-9 eqavg +0.0106. BEIR proxy (PW) +0.0130.

**MEASURED FACT:** the headroom is ~5× the user's "+0.003–0.006 = worth
pursuing" bar. Gate **PASSES**. It is concentrated in SciFact, Touché,
CACM, FiQA; ArguAna has essentially none.
**MEASURED FACT:** on SciFact and CACM, LEADI5 is *below* B0, yet a
per-query switch would put both *above* B0 — the loss there is entirely
"wrong queries got the bonus", not "the bonus is bad".

---

## PHASE B — promotion forensics

Every top-10 change between B0 and LEADI5 recorded: doc, B0 final-fusion
rank, IDF-weighted lead coverage `Σ_{t∈q∩lead(d)} idf(t) / Σ_{t∈q} idf(t)`,
whether a matched lead term repeats, qrel grade. **2526 swap events.**

| entered-doc bucket | n | B0 rank min/p50/p90/max | cov median | repeat rate | relevant |
|---|---:|---:|---:|---:|---:|
| all entered | 1263 | 11 / 11 / 13 / 20 | 0.332 | 49% | 121 (9.6%) |
| query IMPROVED | 257 | 11 / 11 / 13 / 18 | 0.393 | 48% | 86 |
| query WORSENED | 178 | 11 / 11 / 13 / 18 | 0.393 | 48% | 20 |
| doc RELEVANT | 121 | 11 / 12 / 13 / 18 | **0.498** | 47% | 121 |
| doc NON-relevant | 1142 | 11 / 11 / 13 / 20 | **0.321** | 49% | 0 |

Left-doc (knocked out of top-10): relevant docs that were displaced (n=82)
had lead coverage **median 0.0** — fusion/BM25-carried, no lead evidence.

**MEASURED FACT:** every promoted doc comes from B0 rank 11–20 (p90 = 13).
The `_LEAD_BONUS = 0.003` magnitude is *already* an implicit ≈rank-20 trust
region — the bonus is physically too small to lift anything deeper.
**MEASURED FACT:** the B0-rank distribution of query-IMPROVED and
query-WORSENED promotions is identical (11/11/11/12/13). **Rank has zero
discriminative power.**
**MEASURED FACT:** lead coverage separates relevant (0.50) from
non-relevant (0.32) promoted docs, but the query-outcome buckets have the
*same* coverage (0.393 / 0.393) — coverage predicts doc relevance weakly
and query outcome not at all.
**MEASURED FACT:** the repeat bit does not discriminate anything (47–49%
everywhere).
**INFERENCE:** the trust-region / rank-cap hypothesis is disproven for
this engine. Any recoverable signal is in pool-level structure, not rank.

---

## PHASE C — trust-region rank cap (bonus only if B0 fused rank ≤ R)

`rankcap:R`, R ∈ {10, 15, 20, 30, 50, 100}.

| R | 100 | 50 | 30 | 20 | 15 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| ΔL5 eq7 | 0 | 0 | 0 | 0 | −0.0001 | −0.0014 |

LODO selects R = 20 on 6/7 folds (R = 15 on Touché) → **held-out ΔL5
−0.0002**. **REJECTED — inert, exactly as Phase B predicted.**

## PHASE D — smooth rank decay (`bonus · exp(−(r−1)/τ)`)

τ ∈ {5, 10, 20, 40}: ΔL5 eq7 −0.0018 / −0.0025 / −0.0015 / −0.0008. LODO
picks τ = 40 (weakest decay) → held-out ΔL5 −0.0008. **REJECTED** — the
promoted band (rank 11–20) is too narrow for a decay envelope to shape.

## PHASE E — per-doc coverage / repeat gates

| policy | best in-fold ΔL5 eq7 | **LODO held-out ΔL5** |
|---|---:|---:|
| `cov:T` (hard threshold) | +0.0004 (T=0.20) | **−0.0008** |
| `covramp:T` (linear ramp) | −0.0003 | −0.0012 |
| `covpow:γ` (`bonus·cov^γ`) | −0.0004 | −0.0018 |
| `covrep:T` (cov ∧ repeat) | −0.0030 | −0.0030 |
| `repeat` (repeat bit only) | −0.0060 | — |

**MEASURED FACT:** every per-doc gate is net-negative out-of-fold. The
coverage signal is real at the population level (Phase B) but too noisy to
gate individual promotions — it discards good promotions with the bad.

---

## PHASE F — low-capacity query-level gate (user step E)

One feature, one threshold, applied to the **whole query** (all lead
bonuses on or off). Features from the pre-bonus fused pool: max coverage;
best−2nd coverage separation; fraction of the fused top-10 / top-20 with
any lead-window match; count of pool docs with coverage ≥ 0.5.

**LODO** (pick threshold on BEIR-6 by eq-avg, score the held-out 7th):

| gate | held-out eq7 | **ΔL5** | ΔB0 | chosen threshold |
|---|---:|---:|---:|---|
| `qhit10` — top-10 lead-match fraction ≥ T | 0.4216 | **+0.0006** | +0.0026 | **0.4 — all 7 folds** |
| `qnstrong` — ≥ T pool docs with cov ≥ 0.5 | 0.4216 | +0.0005 | +0.0025 | 1 — all 7 folds |
| `qhit20` — top-20 lead-match fraction ≥ T | 0.4215 | +0.0004 | +0.0024 | 0.35 (6/7), 0.25 (SciFact) |
| `qmaxcov` — max pool coverage ≥ T | 0.4212 | +0.0001 | +0.0021 | 0.4 (6/7) |
| `qsep` — best−2nd coverage ≥ T | 0.4210 | −0.0001 | +0.0019 | 0.05 |

**MEASURED FACT:** `qhit10 ≥ 0.4` — *"apply the lead bonuses only if ≥ 40%
of the pre-bonus fused top-10 already have a lead-window match"* — is the
only gate that is LODO-positive **and** has a fold-invariant threshold. It
is not a one-dataset overfit (the SciFact fold, held out, still selects
0.4 and still gains).
**INFERENCE:** a diffuse or absent lead signal in the candidate pool means
the bonus is only perturbing fusion noise; require the pool head to be
lead-rich before trusting lead-position evidence.

---

## THE GATE CANDIDATE — `_LEAD_GATE_MODE = "hit10"`, `_LEAD_GATE_T = 0.4`

`submission/retrieve.py`: `_lead_gate()` — a default-**off** Python knob
(no C++ change, no index change, no persisted bytes, +~0.08 ms/query for
one extra pre-bonus fuse pass). `_LEAD_GATE_MODE = None` reproduces
`9cf557b7` byte-for-byte (**VERIFIED:** dev ranking hash, dev nDCG 0.7431
/ MAP 0.01969, 95 repo tests pass).

Full 9-collection real-`retrieve()` table (`tmp/gate_full9.py`):

| collection | B0 nDCG / MAP | LEADI5 nDCG / MAP | **GATE nDCG / MAP** | Δ GATE−L5 (nDCG) |
|---|---:|---:|---:|---:|
| TREC-COVID (dev) | 0.7409 / 0.01952 | 0.7431 / 0.01969 | **0.7439 / 0.01969** | **+0.0008** |
| Touché-2020 | 0.4509 / 0.18338 | 0.4628 / 0.19012 | 0.4638 / 0.18982 | +0.0009 |
| SciFact | 0.6775 / 0.62599 | 0.6646 / 0.60794 | 0.6672 / 0.61144 | **+0.0026** (MAP +0.0035) |
| FiQA | 0.2301 / 0.17142 | 0.2359 / 0.17756 | 0.2353 / 0.17690 | −0.0006 |
| NFCorpus | 0.3310 / 0.12217 | 0.3322 / 0.12335 | 0.3325 / 0.12336 | +0.0003 |
| ArguAna | 0.3496 / 0.22744 | 0.3499 / 0.22771 | 0.3499 / 0.22771 | ±0.0000 |
| SCIDOCS | 0.1535 / 0.08975 | 0.1590 / 0.09359 | 0.1589 / 0.09353 | −0.0001 |
| Cranfield | 0.3012 / 0.24234 | 0.3108 / 0.25271 | 0.3109 / 0.25270 | +0.0001 |
| CACM | 0.4796 / 0.23540 | 0.4780 / 0.23467 | 0.4780 / 0.23467 | ±0.0000 |
| **BEIR-7 eqavg** | 0.4191 / 0.20567 | 0.4211 / 0.20571 | **0.4216 / 0.20606** | **+0.0005 / +0.00035** |
| all-9 eqavg | 0.4127 / 0.21305 | 0.4152 / 0.21415 | **0.4156 / 0.21442** | +0.0004 / +0.00027 |
| BEIR proxy (PW) | 0.4317 | 0.4346 | **0.4352** | +0.0006 |
| catastrophic (Δ≤−0.20 vs B0) | — | 33 | **30** | −3 |

The real-pipeline BEIR-7 eqavg (0.4216) equals the LODO held-out figure
(0.4216) exactly — the gain is not fold-dependent.

**MEASURED FACT (dev guardrail):** nDCG@10 0.7431 → **0.7439** (+0.0008),
MAP@10 unchanged; only **2 / 50** dev queries change.
**MEASURED FACT (SciFact, the target blemish):** vs B0, nDCG −0.0129 →
**−0.0103** (+0.0026); MAP −0.0180 → −0.0146 (+0.0035).
**MEASURED FACT:** Touché +0.0009, NFCorpus +0.0003, Cranfield +0.0001,
CACM ±0, ArguAna ±0, SCIDOCS −0.0001, FiQA −0.0006 — every prior LEADI5
gain kept.
**MEASURED FACT:** catastrophic-query count (Δ ≤ −0.20 vs B0, 9
collections) 33 → **30**.
**MEASURED FACT:** BEIR-7 eqavg +0.0005 nDCG / +0.00035 MAP (identical
in-fold and LODO) — ~5% of the +0.0110 oracle headroom.

---

## VERDICT

1. **The oracle headroom is real (+0.0110 eqavg) but ~95% unrecoverable
   qrel-free.** No feature tested (rank, coverage, repeat bit, separation,
   max coverage, hit fraction) predicts *query outcome*; coverage predicts
   *doc relevance* only weakly.
2. **Rank-cap, rank-decay, and per-doc coverage gating are disproven** —
   all net-negative or inert out-of-fold.
3. **The query-level lead-density gate `qhit10 ≥ 0.4` is a legitimate
   weak-positive:** LODO-clean with a fold-invariant threshold, improves
   the one verifiable public number (dev +0.0008), softens the worst
   blemish (SciFact +0.0026 nDCG / +0.0035 MAP), keeps every other LEADI5
   gain, costs nothing (Python-only, no bytes, ~0.08 ms).
4. It is **within cross-dataset noise (±0.001)** on the aggregate. The
   case for it is the *direction* (dev nDCG up, SciFact up, catastrophic
   count down, every other gain kept) and the *cost* (zero — Python-only,
   no persisted bytes, ~0.08 ms/query), not the magnitude.

### Probe recommendation

Three probe-able candidates now exist:

| candidate | ranking hash | dev nDCG@10 | BEIR-7 eqavg | index vs B0 | notes |
|---|---|---:|---:|---:|---|
| LEADI5 (frozen) | `9cf557b7` | 0.7431 | 0.4211 | +5.21% | systems-optimised, battle-tested |
| **gated-LEADI5** | `68ad319a` | **0.7439** | **0.4216** | +5.21% | LEADI5 + `qhit10≥0.4`; dev + SciFact + catastrophic all better; free |
| LEADI3 | `9a9e872` | 0.7422 | ~0.4197 | +4.74% | smaller; MAP regression vs LEADI5 |

**Lean: probe `gated-LEADI5`.** It is LEADI5 with one conservative,
LODO-validated, zero-cost modification that moves *every verifiable
signal* the right way — the public dev number (+0.0008), the worst
blemish (SciFact +0.0026 nDCG / +0.0035 MAP), and the 9-collection
catastrophic count (33 → 30) — while changing only ~4% of queries and
keeping every prior LEADI5 gain. On a sparse private regime the gate
fires *off* more often, biasing those queries back toward B0 (the safer
side of an unknown), and keeps the full LEADI5 bonus only where the pool
head is demonstrably lead-rich.

**Caveat (honest):** the cross-dataset aggregate gain (+0.0005 eqavg) is
inside measurement noise. If the operating principle is "do not perturb a
known-good ranking for a sub-noise aggregate gain", plain **LEADI5**
remains fully defensible and is the lower-variance choice. The gate does
not rescue a large amount of the oracle headroom — most of it is simply
not reachable without per-query relevance labels.

Build artifact for the gate: set `_LEAD_GATE_MODE = "hit10"` in
`submission/retrieve.py` (one line) before `git archive`. The frozen
`leadi5-systems-frozen` tag is **untouched**; no tag moved; the hidden
probe is **not** spent.

# LEADI5 gate — final pre-probe calibration

**Question:** is the validated `qhit10` gate robust enough to enable for the
one remaining hidden probe?

Not a feature search. The prior selective-gating campaign
(`LEAD_SELECTIVE_GATING_LOG.md`) already established: oracle headroom
+0.0110 eqavg but ~95% qrel-locked; rank-cap / rank-decay / per-doc
coverage gates all disproven; the **only** LODO-surviving qrel-free signal
is `qhitK` = *fraction of the pre-bonus fused top-K that has ≥ 1
lead-window query-term hit*. This pass validates that one signal and
freezes one gate — or keeps plain LEADI5.

**Frozen, immutable:** `leadi5-systems-frozen` (`af4effd`),
`ranking_sha256 = 9cf557b7…`, dev nDCG@10 0.74310 / MAP@10 0.019685,
index 16,471,422 B. Not touched by this pass.

Harness: `scripts/quality/lead_gate_cal.py` (Phases 0–3) over the cached
production fusion pass (`scripts/quality/lead_gate.py --stage cache`;
`lead_gate_cal.py --stage cache-quora`). The re-rank replica is verified
top-10-identical to the real `retrieve()` and reproduces every canonical
LEADI5 number exactly (Phase 0). 10 collections, 14 053 queries.

---

## PHASE 0 — exact reproduction

Real `retrieve()` pipeline, `submission/retrieve.py` `_lead_gate()`:

| | ranking hash | dev nDCG@10 | dev MAP@10 | dev queries changed |
|---|---|---:|---:|---:|
| **`_LEAD_GATE_MODE=None` (ungated)** | **`9cf557b7…` ✓** | 0.743100 | 0.019685 | — |
| `_LEAD_GATE_MODE="hit10"`, T=0.4 | `68ad319a…` | 0.743868 | 0.019687 | 2 / 50 |

Gated 9-collection metrics reproduce `LEAD_SELECTIVE_GATING_LOG.md` to the
last digit (SciFact 0.6672, Touché 0.4638, Cranfield 0.3109, …). Per-query
records: `runs/quality/lead_gate_cal_perq.json`
(`qhit10`, gate decision, qlen, B0↔LEADI5 top-10 change count, nDCG under
B0 / LEADI5 / gate).

**MEASURED FACT:** ungated `_lead_gate()` is byte-inert — the frozen
ranking hash and dev metrics are reproduced exactly.

---

## PHASE 1 — `qhit10` threshold neighborhood {0.3, 0.4, 0.5}

nDCG@10 per collection, and BEIR-7 equal-domain aggregates:

| policy | TREC | Touché | SciFact | FiQA | NFCorpus | ArguAna | SCIDOCS | Cranfield | CACM | Quora | **eq7 nDCG (ΔL5)** | eq7 MAP | catastrophic | BEIR-7 gate-on |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 (ungated, no lead) | 0.7409 | 0.4509 | 0.6775 | 0.2301 | 0.3310 | 0.3496 | 0.1535 | 0.3012 | 0.4796 | 0.7801 | 0.4191 | 0.20567 | 0 | — |
| **LEADI5 (ungated gate)** | 0.7431 | 0.4628 | 0.6646 | 0.2359 | 0.3322 | 0.3499 | 0.1590 | 0.3108 | 0.4780 | 0.7779 | 0.4211 | 0.20571 | 109 | 100% |
| `qhit10 ≥ 0.3` | 0.7431 | 0.4628 | 0.6650 | 0.2359 | 0.3324 | 0.3499 | 0.1590 | 0.3108 | 0.4780 | 0.7779 | 0.4212 (+0.0001) | 0.20579 | 109 | 96% |
| **`qhit10 ≥ 0.4`** | **0.7439** | **0.4638** | **0.6672** | 0.2353 | 0.3325 | 0.3499 | 0.1589 | 0.3109 | 0.4780 | 0.7779 | **0.4216 (+0.0006)** | **0.20606** | **106** | **95%** |
| `qhit10 ≥ 0.5` | 0.7439 | 0.4638 | 0.6718 | 0.2348 | 0.3325 | 0.3499 | 0.1589 | 0.3110 | 0.4780 | 0.7779 | 0.4222 (+0.0011) | 0.20691 | 102 | 92% |

*(catastrophic = queries with nDCG@10 drop ≥ 0.20 vs B0, over all 10
collections; the 76-query Quora contribution is constant across all rows.
9-collection count: LEADI5 33 → gate 30.)*

**LODO** (select T on BEIR-6 by equal-domain nDCG per fold, score the
held-out 7th): held-out eq7 **0.4216**, **ΔL5 +0.0005**, ΔB0 +0.0025.
Per-fold T: 6/7 folds pick 0.5, SciFact fold picks 0.4.

**MEASURED FACT:** {0.3, 0.4, 0.5} is a **monotone positive plateau**.
Across the neighbourhood: eq7 nDCG +0.0001 → +0.0006 → +0.0011, eq7 MAP
0.20579 → 0.20606 → 0.20691, catastrophic 109 → 106 → 102 — all strictly
in the right direction; TREC, Touché, Cranfield, CACM never regress at any
threshold. No neighbour collapses. This is the "strong evidence" case: 0.4
is interior to a broad plateau, not a lucky point.
**MEASURED FACT:** LODO with the widened grid leans to T = 0.5 (better on
eq7, MAP, catastrophic, same on every guardrail). The pre-registered,
already-validated T = 0.4 is kept — re-selecting 0.5 post-hoc is exactly
the "pick the numerically best" move this pass is instructed not to make;
the plateau is what matters, and it is established.

---

## PHASE 2 — one soft-gate family

`m(q) = min(1, qhit10 / 0.4)`; `effective_lead_bonus = 0.003 · m(q)`.
Denominator fixed at 0.4 (not tuned).

| policy | TREC | Touché | SciFact | Cranfield | CACM | eq7 nDCG (ΔL5) | eq7 MAP | catastrophic | gate-on |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LEADI5 (ungated) | 0.7431 | 0.4628 | 0.6646 | 0.3108 | 0.4780 | 0.4211 | 0.20571 | 109 | 100% |
| **hard `qhit10 ≥ 0.4`** | 0.7439 | 0.4638 | **0.6672** | 0.3109 | 0.4780 | **0.4216 (+0.0006)** | **0.20606** | **106** | 95% |
| **soft ramp / 0.4** | 0.7431 | 0.4626 | 0.6660 | 0.3108 | 0.4780 | 0.4212 (+0.0001) | 0.20592 | 108 | 98% |

Per-BEIR-7 soft ΔL5: TREC ±0, Touché −0.0002, SciFact +0.0014, FiQA
−0.0001, NFCorpus −0.0003, ArguAna ±0, SCIDOCS ±0.

**MEASURED FACT:** the soft ramp is nearly inert. BEIR-7 gate-on is 95–98%
— `qhit10 ≥ 0.4` for the large majority of queries, so `m = 1` (identical
to LEADI5); the ramp only softens the ~5% with `0 < qhit10 < 0.4`, giving
them a *partial* bonus where the hard gate reverts them fully.
**DECISION — soft REJECTED.** Acceptance rule required soft to *dominate*
hard on robustness. It does not: catastrophic 108 > 106, SciFact recovers
less (0.6660 < 0.6672), eq7 +0.0001 < +0.0006, small Touché/NFCorpus
nicks. Keep the simpler hard gate.

---

## PHASE 3 — `qhit` depth ablation (`qhit5` / `qhit10` / `qhit20`)

`qhitK` = fraction of the pre-bonus fused **top-K** with ≥ 1 lead-window
hit. Coarse threshold grid {0.2, 0.3, 0.4, 0.5}, LODO. Not combined.

| depth | best in-fold eq7 | **LODO held-out eq7** | **LODO ΔL5** | per-fold T stability |
|---|---:|---:|---:|---|
| `qhit5` | 0.4217 (T=0.5) | 0.4211 | **+0.0001** | unstable (Touché 0.3, rest 0.5) |
| **`qhit10`** | 0.4222 (T=0.5) | **0.4216** | **+0.0005** | consistent (6/7 at 0.5, SciFact 0.4) |
| `qhit20` | 0.4223 (T=0.5) | 0.4208 | **−0.0003** | **unstable** (SciFact 0.2, rest 0.5) |

**MEASURED FACT:** `qhit10` is the only depth that is LODO-positive *and*
has a stable per-fold threshold. `qhit5` is too shallow (only the top-5 —
noisy, LODO ≈ 0). `qhit20` looks best in-fold (cat 99) but its LODO is
negative: the SciFact fold wants T = 0.2 while every other fold wants 0.5,
so it does not generalise. `qhit10` is genuinely the useful scale, not an
arbitrary choice.

---

## Selection-criteria checklist — `hard qhit10 ≥ 0.4`

| # | criterion | verdict |
|---|---|---|
| 1 | positive/neutral LODO across datasets | ✅ ΔL5 +0.0005, ΔB0 +0.0025; no dataset regresses |
| 2 | threshold neighbourhood not brittle | ✅ {0.3,0.4,0.5} monotone positive, no collapse |
| 3 | TREC does not regress materially | ✅ 0.74310 → 0.7439 (**+0.0008**) |
| 4 | Touché / Cranfield / CACM gains largely retained | ✅ Touché +0.0010, Cranfield +0.0001, CACM ±0 |
| 5 | SciFact loss reduced | ✅ −0.0129 → −0.0103 vs B0 (nDCG); MAP +0.0035 |
| 6 | catastrophic count reduced | ✅ 109 → 106 (10-coll); 33 → 30 (9-coll) |
| 7 | zero index-byte cost | ✅ Python-only, no persisted bytes |
| 8 | small query-cost increase | ✅ ~0.08 ms/query (one extra pre-bonus fuse) |
| 9 | deterministic | ✅ pure arithmetic, no RNG, no dict-order dependence |
| 10 | `_LEAD_GATE_MODE=None` reproduces `9cf557b7…` | ✅ verified (dev hash + 95 tests) |

**All ten hold.**

---

## FINAL SELECTED GATE

**`_LEAD_GATE_MODE = "hit10"`, `_LEAD_GATE_T = 0.4`** — hard.

- Apply the LEADI5 lead bonuses to a query **iff ≥ 40 % of the pre-bonus
  fused top-10 already contains a lead-window query-term hit**; otherwise
  drop every lead bonus for that query (revert to B0 fusion).
- BEIR-7 gate-on 95 % (reverts ~5 % of queries — median length 3, median
  `qhit10` 0.20); leaves LEADI5 untouched on 96–100 % of queries in every
  collection where LEADI5 already wins.
- ~26 of the reverted queries materially change their top-10 (SciFact 7,
  NFCorpus 9, FiQA 4, TREC 2, Cranfield 2, …) — net +0.0006 eq7 nDCG,
  +0.00035 eq7 MAP, −3 catastrophic.

Soft ramp and `qhit5` / `qhit20` rejected as above.

## RECOMMENDATION

**Probe gated-LEADI5.**

The gate satisfies every selection criterion. It moves the one verifiable
public number the right way (dev nDCG +0.0008, MAP unchanged), reduces the
worst blemish (SciFact) and the catastrophic-query count, keeps every
prior LEADI5 gain, costs no index bytes and ~0.08 ms/query, is
deterministic, and its threshold sits mid-plateau with positive LODO.

The BEIR-7 aggregate gain (+0.0005 eqavg) is inside cross-dataset
measurement noise — so the case rests on *direction and cost*, not
magnitude. On a sparse private regime the gate simply reverts more
low-`qhit10` queries toward B0 (the safer side of an unknown) and keeps
the full LEADI5 bonus only where the pool head is demonstrably lead-rich.
If the operating preference is strict minimum-variance — never perturb a
probed-quality-known ranking for a sub-noise aggregate gain — plain
**LEADI5** (`leadi5-systems-frozen`) remains fully defensible.

---

## Clean-room artifact

Branch **`student-aditya-gated`**, tag **`leadi5-gated-frozen`**. The only
functional change vs `leadi5-systems-frozen`: `_LEAD_GATE_MODE = None →
"hit10"` in `submission/retrieve.py` (plus the two campaign logs +
harness). No C++, no index format, no PRF2/RM3/BM25/analyzer/lead-storage
/build-pipeline change. The commit SHA is not pinned here (it moves when
this file is re-committed); the tag, the ranking hash `68ad319a`, and the
probe-zip sha256 recorded alongside the tag are the stable identifiers.

Artifacts — `git archive --prefix=2023CS10076/ leadi5-gated-frozen`
(Windows git, reproducible byte-for-byte; the two campaign logs and every
other working-repo-only path are `export-ignore`d, so the archive is the
clean assignment tree):
- **final submission:** `col764_a1/tmp3/2023CS10076.zip`
- probe copy (same bytes): `col764_a1/tmp2/2023CS10076_leadi5_gated_probe.zip`

Their sha256 is recorded in the tag annotation and the project memory.

Clean-room (canonical zip → fresh extract → clean compile from source →
graded benchmark, `tmp/cleanroom_gated2.sh`):

| check | result |
|---|---|
| gate config in the archived tree | `_LEAD_GATE_MODE="hit10"`, `_LEAD_GATE_T=0.4`, `_LEAD_BONUS=0.003`, `_LEAD_TF_MODE="repeat_sqrt2"`, all research knobs 0/None/False |
| clean C++ build from source | OK |
| in-zip pytest | **87 passed**, 1 skipped |
| repo pytest (gated working tree) | **95 passed**, 1 skipped |
| index.pack | **16,471,422 B** — bit-identical to `leadi5-systems-frozen` (Δ 0; the gate adds no persisted bytes) |
| build | 7.7 s (== LEADI5) |
| load | 0.74 s |
| dev nDCG@10 | **0.743868** (LEADI5 0.74310 → **+0.00077**) |
| dev MAP@10 | **0.019687** (LEADI5 0.019685 → +0.000002, unchanged) |
| ranking_sha256 | **`68ad319a288dcbe9b00f12989b50bdfc2106d99edb0b5a279efb5b0eed45515b`** |
| deterministic across repetitions | ✅ True |
| deterministic across independent builds | ✅ True (build #1 hash == build #2 hash) |
| query latency (settled box) | median **2.51 ms**, mean 2.57, p95 3.25 — ≈ LEADI5; the ~0.08 ms gate cost is inside run-to-run variance |

10-collection real-`retrieve()` verification (`tmp/gated_verify10.py`) —
the frozen gated config reproduces the calibration `hard 0.4` table on
every collection **to ±0.00000** (0 mismatches > 5e-4 vs the cache replica):

| | TREC | Touché | SciFact | FiQA | NFCorpus | ArguAna | SCIDOCS | Cranfield | CACM | Quora |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| nDCG@10 | 0.7439 | 0.4638 | 0.6672 | 0.2353 | 0.3325 | 0.3499 | 0.1589 | 0.3109 | 0.4780 | 0.7779 |
| MAP@10 | 0.01969 | 0.18982 | 0.61144 | 0.17690 | 0.12336 | 0.22771 | 0.09353 | 0.25270 | 0.23467 | 0.72815 |

BEIR-7 eqavg nDCG **0.4216** / MAP **0.20606**; all-10 eqavg 0.4518; BEIR
proxy 0.4352. (Quora — its `lead.bin` was built for this pass,
`tmp/build_quora_lead.py`; the gate is 100 % on there and lead is ~inert,
so gated == ungated LEADI5 == 0.7779.)

**Frozen references NOT touched:** `leadi5-systems-frozen` (`af4effd`,
`9cf557b7`), `2023CS10076_leadi5_probe.zip` (`f54411f1…`),
`student-competition` (`9638d66`), `leadi3-frozen` (`4acbf9e`),
`leadi4-frozen` (`ff6b4b7`).

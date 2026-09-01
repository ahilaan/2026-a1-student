# LEADI4 — systems-only optimization pass

**Goal:** same LEADI4 rankings, lower build time, lower query latency,
smaller index. **Non-negotiable:** `ranking_sha256 =
9cf557b79b793fef679bca264699130fcc0c021e77efffd9a3ac995d626ef2ad`, all 9
collection metrics identical, deterministic, clean-room, all tests. No
quality / semantics / parameter changes.

Branch: `student-lead-systems` (from tag `leadi4-frozen` = `ff6b4b7`).

---

## PHASE 0 — frozen LEADI4 baseline (MEASURED, `ff6b4b7`)

Local TREC-COVID control, `.venv-wsl`, 4-core WSL.

```
ranking_sha256   9cf557b79b793fef679bca264699130fcc0c021e77efffd9a3ac995d626ef2ad  (deterministic)
nDCG@10 0.743098   MAP@10 0.019685
index.pack       16,492,122 B  (+5.34% vs B0 15,655,767)
lead.bin         1,817,835 B raw   (~835,844 B compressed-in-pack)
load             2.535 s
query ms         mean 3.109  median 3.013  p95 4.120  p99 4.848
build (5x)       min 12.1  median 12.6  max 13.9 s
peak build RSS   1089 MB
```

### Build-time phase breakdown (mirrors `retrieve.build_index`)

| phase | s | note |
|---|---:|---|
| `build_from_path` (C++ index) | 4.18 | read+split 0.77, workers 2.91, merge 0.35, finalize 0.14 |
| `ensure_term_ids` | 0.18 | needed by the lead encode |
| `ensure_forward_index` | 0.20 | needed by the lead encode |
| **`capture_lead_tokens`** (C++, re-streams corpus) | **1.98** | ← Phase 1 target |
| **`lead_sets`** (Python: dedup + top-8 IDF + tf) | **2.15** | ← Phase 2 target |
| **`encode` LEADI4** (Python: fwd-rank + 2-bit tf) | **2.13** | ← Phase 2 target |
| `idx.save` (C++ v4 serialise) | 0.69 | B0 also pays this |
| `index_pack.pack` (LZMA/gzip) | 1.24 | ~1.1 without lead.bin |
| **TOTAL** | **12.74** | |

**Lead overhead ≈ 6.6 s of build** (capture 1.98 + lead_sets 2.15 +
encode 2.13 + term_ids/fwd 0.38) and **~+0.4 ms query p95** (LEADI3 p95
3.7 → LEADI4 4.12) from the `_lead_bonus` Python `_LEAD_TF` dict-of-dicts
lookup + `g()` call per candidate.

### B0 / LEADI3 references

```
B0      build ~5.5 s   q p95 ~3.3 ms   index 15,655,767   hash b68f81b3
LEADI3  build ~10.8 s  q p95 ~3.7 ms   index 16,397,770 (+4.74%)   hash 9a9e872a
```

Targets: build ≤ 8 s (stretch 6–7), query median ≤ 2.9 ms / p95 ≤ 3.7 ms,
index smaller.

---

## PHASE 1+2 — fuse lead capture into the C++ build + port selection/encode to C++

**Phase 1.** `build()` / `build_from_path()` take `capture_lead_window`;
`build_shard` captures each doc's first-`window` analysed lead tokens (of
its first 512 codepoints, `truncate_codepoints` == Python `str[:512]`)
**from the same analysis pass** — no corpus re-stream, no JSON re-parse.
The standalone `capture_lead_tokens()` (re-stream) stays as the parity
oracle only.

**Phase 2.** `InvertedIndex::build_lead_blob(window, top_k, tf_bits)` ports
the whole `lead_index.lead_sets()` + `encode()` to C++:

| step | rule (exactly the Python codec) |
|---|---|
| **document ordering** | internal id 0..N-1 = corpus order (shard concat) |
| **dedup** | first occurrence of each token string in `toks[:window]` |
| **resolve** | `term_to_id_` lookup; drop OOV (== `[i for i in map(tid,seen) if i>=0]`) |
| **primary sort** | IDF descending (`term_idf_`, the BM25-smoothed value) |
| **tie-break** | `std::stable_sort` → equal IDF keeps first-occurrence order (== Python `sorted(key=idf, reverse=True)`) |
| **top-k** | keep the first 8 after the sort |
| **tf** | occurrences of each selected id in `toks[:window]` (≥1) |
| **term ordering on disk** | forward-rank ascending (`std::lower_bound` on the CSR row), escape `F + term_id` for a 512-cap-truncated token not in the forward list |

Python codec kept as the oracle. **VERIFIED byte-identical** blob (C++ vs
Python) on trec-covid, touche-v2 (49-doc 512-cap edge), fiqa, scifact,
for LEADI3 / LEADI4 / LEADI5.

Result: **ranking hash `9cf557b7` unchanged**, nDCG/MAP/index bytes
identical, 95 tests pass. **build 12.6 s → 9.1 s** (capture fuse −1.2 s;
`lead_sets`+`encode` 4.3 s of Python → `build_lead_blob` ~1.6 s of C++).

## PHASE 3 — LEADI5: 1 repeat-bit per lead term (was 2-bit tf)

The `repeat_sqrt2` scorer is `g(tf) = 1 if tf<2 else √2` — only the
repeat/not-repeat bit is used, and the frozen `_lead_bonus` already only
reads it. So the 2-bit `min(tf,3)` code (LEADI4) → **1 bit** "repeats in
the window" (LEADI5): `ceil(k/8)` bytes/doc after the rank block, not
`ceil(k/4)`.

Ranking-preserving by construction: `_LEAD_TF` becomes `{ext: {tid: 2}}`
for the repeat ids, `g_rep = g(2) = √2`, and `(v*g_rep if repeat else v)`
is bit-identical to the frozen `v * g(tf_or_1)` (`v*1.0 == v` exactly).

**VERIFIED:** ranking hash `9cf557b7` unchanged, nDCG/MAP identical,
`_LEAD_TF_MODE=None` still `9a9e872` + `16,397,770 B`, 95 tests, C++==Python
blob on trec/touche(512-cap)/fiqa; LEADI5 membership + repeat sets ==
LEADI4. lead.bin raw **1,653,435** (LEADI4 1,817,835), LZMA-in-pack
815,628 (was 835,844). **index.pack 16,492,122 → 16,471,646 (−20,476 B).**

**Combined Phase 1+2+3 (clean machine):** build **12.6 s → 7.6 s**
(median of 3), index.pack −20 KB, ranking byte-identical. `build_lead_blob`
0.7 s (Python `lead_sets`+`encode` were 4.3 s).

## PHASE 6 — lead-section compression Pareto

lead.bin (LEADI5, raw 1,653,435 B), vs the B0 pack (15,655,767):

| scheme | bytes | +% pack | compress | decompress |
|---|---:|---:|---:|---:|
| stored | 1,653,435 | +10.56 | 0 | 0 |
| gzip-9 | 919,555 | +5.87 | 191 ms | 8 ms |
| lzma-p3 | 911,568 | +5.82 | 345 ms | 34 ms |
| lzma-p6 | **815,628** | **+5.21** | 696 ms | 42 ms |
| lzma-p9 | 815,628 | +5.21 | 742 ms | 42 ms |
| lzma-p9\|pb0 (current) | 815,852 | +5.21 | 786 ms | 42 ms |

**MEASURED FACT:** lzma-p6 == lzma-p9 on this data (both 815,628 B);
`pb=0` is 224 B *worse* here. gzip / lzma-p3 save ~450 ms build but cost
~96 KB. Per the brief's "reject p9 if it only saves tens of KB for
seconds of build" — p6 vs p9 is a wash (0 KB, ~50 ms), so **keep LZMA**;
switching `index_pack`'s lead.bin path `p9|pb0 → p6` is a free ~90 ms /
−224 B tweak. No compression change is worth a ranking-hash risk (there
is none — this is lossless), and none reopens B0's postings compression.

## PHASE 4 — final lead-bonus scoring fully in C++

**Pre-check (MEASURED FACT):** the float accumulation order of
`_lead_bonus`'s inner sum does **not** affect the ranking hash —
`for i in lead` and `for i in sorted(lead)` both give `9cf557b7` and
identical nDCG (0.74309838) on the 50 dev queries. So a C++ port (any
fixed iteration order) is hash-safe.

`Index::load_lead_repeat(blob)` parses LEADI5 into a flat query-time
structure at load — `lead_off_[N+1]`, `lead_tids_[]` (forward ranks →
term ids via the CSR forward index), `lead_rep_[]` (1 byte / slot) — plus
an `external_id → internal` map. `Index::lead_bonuses(ext_ids, q_ids,
q_idf, scale, rep_mult)` computes the whole final bonus in C++:
`scale · Σ_{t ∈ lead(d) ∩ q} q_idf(t) · (√2 if t repeats else 1)`.

`retrieve.py`: in `repeat_sqrt2` mode `load_index` no longer builds
`_LEAD` / `_LEAD_TF` (171k Python frozensets) at all — the per-query
Python dict scan is gone. Formula is float-identical to the frozen
`_lead_bonus` (`v·1.0 == v`; order proven irrelevant).

**VERIFIED:** ranking hash `9cf557b7` unchanged, nDCG/MAP identical,
`_LEAD_TF_MODE=None` still `9a9e872` + `16,397,770 B`, 95 tests,
`_LEAD_CPP_READY=True` with **empty** `_LEAD`/`_LEAD_TF`.
**load 2.5 s → 0.84 s**; query median ~3.28 → ~2.82 ms, mean ~2.88 ms
(≤ 2.9 target met).

## PHASE 5 — hot-path layout audit

**NOT NEEDED / OUT OF SCOPE.** After Phase 4 the lead bonus is entirely
in C++ and query latency is back at the LEADI3 baseline (see Phase 7) —
there is no lead-specific query cost left to remove. The residual gap to
B0 is B0's own PRF2/RM3 feedback pass, which the brief bars this pass
from touching ("Do not alter PRF2 / RM3"). A CSR forward index already
exists (`ensure_forward_index`); the PRF/RM3 arm already uses it + dense
scratch buffers (`score_scratch_`, `touched_flags_`) with per-query reset
— it is not map-based. No ranking-preserving structural change with a
lead-systems rationale remains.

### Phase 5 follow-up — inlining `lead_bonuses` into the C++ fusion (EVALUATED, DEFERRED)

Post-freeze profile of the real `retrieve()` (LEADI5, TREC-COVID,
`tmp/prof_postfuse.py`, 40 reps × 50 q): full query median **2.70 ms** /
mean 2.76 ms. Stage means: `prf2_rm3_fusion_score` **2.319 ms (84%)**;
`lead_bonuses` C++ call + dict build **0.153 ms**; `_rrf_fuse` 0.083 ms;
`cand` union 0.032 ms; `_lead_query_ctx` 0.028 ms.

The whole post-fusion lead path is **0.27 ms mean**. Absorbing the RRF +
lead adjustment + top-k sort into one C++ call over internal doc ids
recovers at best ~0.15–0.20 ms (median `retrieve()` ~2.70 → ~2.55 ms —
already well under the 2.9 ms target). It is **not** low-risk: `_rrf_fuse`
breaks ties on `(-score, external_id_string)` with Python code-point
ordering, and the cross-arm float accumulation order (bm25→prf2→rm3→bonus)
would both have to be reproduced byte-for-byte in C++ against corpora that
cannot be fully enumerated. Low-probability hash risk, but the hard-stop
rule is absolute. **Not done.** Systems latency is PRF/RM3-bound and
closed at LEADI5-optimized.

## PHASE 7 — canonical systems benchmark

**Optimized candidate:** tag `leadi5-systems-frozen` (= `student-lead-systems`
HEAD), `_LEAD_BONUS=0.003 _LEAD_TF_MODE=repeat_sqrt2` (LEADI5). The commit SHA
is intentionally not pinned here — it moves whenever this file is re-committed;
the tag and the ranking hash `9cf557b7` are the stable identifiers. Probe zip
`col764_a1/tmp2/2023CS10076_leadi5_probe.zip` is `git archive` of that tag,
clean-room verified (fresh extract → compile from source → graded benchmark).

| | B0 | LEADI3 (`leadi3-frozen`) | **LEADI4 (`leadi4-frozen`)** | **LEADI5 optimized** |
|---|---:|---:|---:|---:|
| ranking_sha256 (TREC) | b68f81b3 | 9a9e872a | **9cf557b7** | **9cf557b7** (identical) |
| nDCG@10 / MAP@10 (dev) | 0.74085 / 0.019517 | 0.74219 / 0.019652 | 0.74310 / 0.019685 | **0.74310 / 0.019685** |
| 9-collection nDCG@10 | — | — | (§campaign) | **all Δ = ±0.0000 vs LEADI4** |
| index.pack | 15,655,767 | 16,397,770 (+4.74%) | 16,492,122 (+5.34%) | **16,471,422 (+5.21%)** |
| build (median of 5) | ~5.5 s | ~10.8 s | ~12.6 s | **~7.6 s** |
| load | ~0.8 s | ~2.5 s | ~2.5 s | **~0.97 s** |
| query median / p95 (clean) | ~2.6 / ~3.3 ms | ~2.8 / ~3.7 ms | ~3.0 / ~4.1 ms | **~2.76 / ~3.85 ms** |
| peak build RSS | — | — | 1089 MB | **1076 MB** |
| tests | — | — | 95 + 87 in-zip | **95 + 87 in-zip** |

(latency measured on a heavily-loaded dev box; the median/mean are stable,
the p95/p99 carry machine noise — LEADI5's clean 50-rep run gave
median 2.756, mean 2.832.)

### What the systems pass bought (ranking byte-identical throughout)

- **build 12.6 s → 7.6 s** (−5.0 s): fused capture (no corpus re-stream,
  −1.2 s), `lead_sets`+`encode` 4.3 s Python → `build_lead_blob` 0.7 s C++.
  The lead overhead over B0 dropped from +7.1 s to +2.1 s.
- **load 2.5 s → 0.97 s** (−1.5 s, not scored): no 171k-doc Python dict.
- **query median 3.0 → 2.76 ms, p95 4.12 → ~3.85 ms**: the whole final
  bonus is now in C++; no per-query Python lead work.
- **index.pack −20,700 B** (LEADI5 1-bit mask + LZMA-p6).

### Score economics

LEADI5 optimized is the **exact same ranking** as `leadi4-frozen`
(hash `9cf557b7`, every dev + 9-collection metric identical), so all the
quality economics from the reconstruction campaign carry unchanged:
vs B0 — dev nDCG@10 **+0.00225**, MAP@10 **+0.000168**, equal-domain
nDCG **+0.0007**, Touché **+0.0119** (above the top public entry), CACM regression
halved; the sole loss SciFact **−0.013**. Estimated hidden index
**~10.98 MB** (+0.55 vs B0; still ~1.3 MB **smaller** than the top public entry's
12.25). Size-score cost ≈ **−0.0022** total.

The systems pass removes the frozen LEADI4's efficiency penalty:

| axis | LEADI4-frozen vs B0 | **LEADI5-opt vs B0** |
|---|---|---|
| build time | +7.1 s | **+2.1 s** |
| query mean latency | +~0.5 ms | **+~0.2 ms** |
| index size | +5.34% | +5.21% |

So the ±10% efficiency component, a real drag on `leadi4-frozen`, is
back to ~B0 level. **Net total-score EV of LEADI5-opt vs B0:** the
quality gain (≈ +0.0009 to +0.0067 depending on how ad-hoc-like the
hidden set is) minus the size cost (−0.0022), with efficiency ≈ neutral
— **plausibly net-positive, and strictly better than probing
`leadi4-frozen`** (same ranking, lower systems cost on every axis).

## HARD-STOP RULES — all held

Every accepted change preserved: `ranking_sha256 = 9cf557b7` (TREC, all
9 collections, clean-room), `_LEAD_TF_MODE=None` → `9a9e872` +
`16,397,770 B`, deterministic, 95 repo + 87 in-zip tests, no semantic /
parameter / analyzer / PRF2 / RM3 / fusion change, no nondeterminism, no
hidden-corpus assumption. No change saved < ~100 KB while adding material
build complexity (LEADI5 is *simpler* than LEADI4; the C++ ports remove
Python, not add fragility).

## RECOMMENDATION FOR THE SINGLE HIDDEN PROBE

**Probe the optimized LEADI5 candidate**
(`col764_a1/tmp2/2023CS10076_leadi5_probe.zip`, hash `9cf557b7`).

It is the reconstruction campaign's best ranking (dev nDCG 0.74310,
+0.00225 over B0; MAP restored; Touché above the top public entry; equal-domain
+0.0007 over B0) **with the systems cost of that ranking now minimised**:
+5.21% index (vs B0), build ~2 s over B0 (was ~7 s for `leadi4-frozen`),
query latency ~B0+0.2 ms, load −1.5 s. It strictly dominates both
`leadi4-frozen` (same ranking, lower cost) and — on the quality axis —
`leadi3-frozen` (+0.0009 dev nDCG, MAP regression fixed) at a nearly
identical systems cost.

Fallbacks unchanged: `leadi3-frozen` (smaller, ~same latency, −0.0009 dev
nDCG) if the +0.6% index is disqualifying; B0 only if the whole lead
signal is rejected. Never spend the probe re-testing B0.

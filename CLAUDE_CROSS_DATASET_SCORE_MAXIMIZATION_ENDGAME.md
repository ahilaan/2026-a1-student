# COL 7364/764 Assignment 1 — Cross-Dataset Score Maximization Endgame

> **Audience:** Claude Code working on the current `student` branch.
>
> **Primary objective:** maximize expected assignment ranking quality on the unknown/private evaluation distribution while preserving the current production-grade index size, build time, and query latency.
>
> **Important strategic change:** we are no longer optimizing for "never lose anything on TREC-COVID." TREC-COVID remains important, but it is only one development distribution. If a globally stronger sparse ranker moves TREC-COVID from roughly `0.750` to `0.730–0.740` while materially improving Robust04-like / sparse-ad-hoc behavior, that can be a better final submission.
>
> The desired engine is the one with the **best expected performance across heterogeneous English sparse-retrieval workloads**, with **extra emphasis on Robust04-like / sparse ad-hoc collections** because the current held-out leaderboard behavior suggests that regime may be closer to the final evaluator than released TREC-COVID.

---

# 0. Do not restart the project

Before doing anything:

```bash
git status
git log --oneline -15
git diff
```

Read:

```text
GENERALIZATION_AUDIT_LOG.md
ROBUST_PRF_GENERALIZATION_LOG.md
FINAL_PRF2_ROBUSTNESS_LOG.md        # if present
CODEX_CROSS_DATASET_GENERALIZATION_AUDIT.md
CODEX_ROBUST04_PRF_GENERALIZATION_PLAN.md
```

Preserve all existing research artifacts and cached indexes.

Do **not** repeat experiments already classified as genuine negatives unless:

```text
1. there is a concrete implementation bug, or
2. the candidate is being tested in a genuinely different combination.
```

Tag the current production state:

```bash
git tag crossdataset-score-baseline
```

---

# 1. Current production state

The current shipped ranker is approximately:

```text
BM25
  -> PRF2
  -> corrected RM3 with M-adaptive original-query preservation
  -> 2-arm RRF
  -> top 10
```

Core settings:

```text
BM25:
    k1 = 2.4
    b  = 0.6

fusion:
    PRF2 weight = 1.0
    RM3 weight  = 0.4
    RRF c       = 60
    depth       = 100

RM3 robustness:
    adapt_target = feedback_terms = 15
```

TREC-COVID:

```text
nDCG@10 ≈ 0.75013
MAP@10  ≈ 0.01947
```

Systems:

```text
persisted index ≈ 16.89 MB
query mean ≈ 2.2–2.7 ms
build ≈ 5–6 s
```

These systems numbers are major competitive assets.

Any new ranking strategy should preferably reuse the same index and query-time machinery.

---

# 2. What the cross-dataset work has established

Frozen / shipped behavior:

| Dataset | BM25 | PRF2 | RM3 | Current adaptive fusion | Fusion − BM25 |
|---|---:|---:|---:|---:|---:|
| TREC-COVID | 0.66851 | 0.73954 | 0.73088 | **0.75013** | **+0.08162** |
| Touché v2 | 0.37540 | 0.40822 | 0.41116 | **0.41780** | **+0.04241** |
| ArguAna | 0.34990 | 0.34920 | 0.30626 | 0.35490 | +0.00500 |
| NFCorpus | 0.33070 | 0.32834 | 0.33036 | 0.33021 | -0.00049 |
| SCIDOCS | 0.15804 | 0.15321 | 0.15252 | 0.15332 | -0.00472 |
| SciFact | 0.68378 | 0.65847 | 0.67167 | 0.66088 | -0.02290 |
| FiQA | 0.24213 | 0.21047 | 0.21595 | 0.21900 | -0.02313 |
| Quora | 0.77919 | 0.77559 | old RM3 catastrophic | **0.77573 after adaptation** | -0.00346 |

Key conclusions:

1. TREC-COVID strongly rewards pseudo-relevance feedback.
2. Touché also rewards feedback.
3. FiQA and SciFact reward conservative lexical retrieval more than the current PRF2-heavy fusion.
4. Quora exposed a specific RM3 term-mass bug/pathology which is now fixed without collateral damage.
5. Remaining negative transfer is primarily **PRF2 drift**, not RM3 collapse.
6. Existing index/build/query engineering transfers extremely well.

Therefore the remaining problem is primarily:

> **model selection / model weighting**, not indexing.

---

# 3. Strategic objective: assignment score, not ideological robustness

The goal is not:

```text
maximize TREC-COVID nDCG
```

and not:

```text
maximize average BEIR nDCG
```

The goal is:

> **maximize expected nDCG/MAP on the final private evaluator while preserving the systems components that currently give a major leaderboard advantage.**

This means a tradeoff such as:

```text
TREC-COVID:
    0.750 -> 0.735

but Robust04-like / sparse-ad-hoc:
    0.199 -> 0.215–0.225
```

may be a favorable assignment trade.

Do not reject a candidate solely because TREC loses `0.010–0.020`.

Instead quantify the cross-domain benefit.

---

# 4. But do not blindly overfit the current hidden leaderboard

We do not know whether:

```text
1. the current hidden leaderboard distribution is the final distribution,
2. the hidden topics/corpus will change,
3. the current scores are from a temporary/private-dev set.
```

Therefore keep **two branches**:

```text
student-generalized
student-competition
```

## `student-generalized`

Conservative, broadly transferable candidate.

## `student-competition`

Optimized toward the sparse-ad-hoc / Robust04-like regime suggested by the private leaderboard.

Do not destroy the generalized branch.

---

# 5. Dataset weighting philosophy

Absolute nDCG values across datasets are not directly comparable.

Use **candidate minus current-production delta** and **candidate minus BM25 delta**.

For dataset `D`:

\[
\Delta_D^{prod}
=
nDCG(candidate,D)-nDCG(current,D)
\]

\[
\Delta_D^{bm25}
=
nDCG(candidate,D)-nDCG(BM25,D)
\]

The candidate selection should emphasize the **shape of generalization**, not raw nDCG magnitudes.

---

# 6. Robust04-like proxy basket

Robust04 itself is unavailable because the licensed TREC disks are not installed.

Until authorized access exists, use the following as the "sparse / ad-hoc / private-like" proxy basket:

```text
FiQA
SciFact
SCIDOCS
Touché v2
NFCorpus
```

Rationale:

```text
FiQA:
    sparse relevance, ordinary lexical QA, current PRF hurt

SciFact:
    sparse relevance, short evidence targets, current PRF hurt

SCIDOCS:
    scientific but non-TREC-COVID relevance relation

Touché:
    large corpus, short ad-hoc queries, ~50 topics, feedback-positive control

NFCorpus:
    medium relevance density, biomedical but much less feedback-friendly than TREC-COVID
```

Quora remains a pathology/regression guard because its RM3 collapse is now fixed.

ArguAna remains an out-of-domain long-query guard.

TREC-COVID remains the dense-feedback control.

---

# 7. Suggested competition selection weights

For **candidate comparison only**, use a weighted delta objective such as:

```text
TREC-COVID   0.20
Touché       0.20
FiQA         0.20
SciFact      0.15
SCIDOCS      0.10
NFCorpus     0.05
ArguAna      0.05
Quora        0.05
```

These are not "truth."

They encode the strategic belief:

> the final private evaluator is more likely to resemble sparse/ad-hoc retrieval than the unusually dense TREC-COVID development set.

If authorized Robust04 becomes available later, replace part of the proxy weight with real Robust04.

For example:

```text
Robust04     0.30
TREC-COVID   0.15
Touché       0.15
FiQA         0.15
SciFact      0.10
SCIDOCS      0.05
NFCorpus     0.04
ArguAna      0.03
Quora        0.03
```

Do not claim these weights are statistically derived.

They are an engineering decision reflecting assignment risk.

---

# 8. New acceptance philosophy

Previous guardrail:

```text
TREC loss <= 0.003
```

That was appropriate during the "generalize without losing TREC" phase.

For this competition branch, relax it.

### Preferred

```text
TREC nDCG >= 0.740
```

### Still acceptable if sparse-domain gains are strong

```text
TREC nDCG >= 0.730
```

### Review carefully

```text
TREC nDCG < 0.730
```

A drop from `0.750` to `0.735` is acceptable if it buys material gains in multiple proxy datasets.

Do not accept a TREC drop for one-dataset noise.

---

# 9. Systems hard constraints remain strict

Ranking may trade TREC quality.

Systems should **not** regress materially.

Target:

```text
persisted index:
    unchanged around 16.9 MB

TREC query mean:
    ideally <= 2.7 ms

query regression:
    review if > +0.3 ms

build:
    approximately unchanged

peak RSS:
    comfortably < 8 GB

deterministic:
    required
```

Prefer ranking strategies that reuse already-computed:

```text
BM25 first pass
PRF2 ranking
adaptive RM3 ranking
```

This allows many experiments at almost zero systems cost.

---

# 10. PHASE A — establish a complete ranker portfolio

Before inventing more retrieval algorithms, evaluate the combinations already available.

The portfolio must include:

```text
A0 = BM25 only

A1 = PRF2 only

A2 = adaptive RM3 only

A3 = PRF2 ⊕ adaptive RM3              # current

A4 = BM25 ⊕ PRF2

A5 = BM25 ⊕ adaptive RM3

A6 = BM25 ⊕ PRF2 ⊕ adaptive RM3
```

For all fusion variants use rank-level fusion first.

No new index data.

---

# 11. Why BM25-only must be treated seriously

Do not assume sophisticated = better.

BM25 is:

```text
fast
stable
no query drift
no pseudo-feedback assumption
```

Known evidence:

```text
FiQA:
    BM25 > PRF2
    BM25 > RM3
    BM25 > fusion

SciFact:
    BM25 > PRF2
    BM25 > RM3
    BM25 > fusion
```

If the final private dataset resembles these regimes, BM25 may outperform the current production ranker.

Therefore BM25 is a legitimate competition candidate, not merely a baseline.

---

# 12. PHASE B — retune BM25 cross-domain

Current:

```text
k1 = 2.4
b  = 0.6
```

These values were selected on TREC-COVID.

They may be part of the hidden-domain quality gap.

Changing BM25 parameters costs:

```text
0 persisted bytes
approximately 0 latency
```

Run a cross-domain sweep.

Initial grid:

```text
k1 ∈ {0.8, 1.0, 1.2, 1.5, 1.8, 2.1, 2.4}
b  ∈ {0.3, 0.45, 0.6, 0.75, 0.9}
```

Do not run a finer grid initially.

For every `(k1,b)` report all datasets.

---

# 13. BM25 selection rule

Do not select:

```text
best TREC
```

Do not select:

```text
best FiQA
```

Select using the cross-domain competition objective.

For each configuration report:

```text
TREC nDCG
proxy-basket weighted delta
mean dataset delta
median dataset delta
worst dataset delta
```

Keep:

```text
current TREC-optimal BM25
cross-domain BM25
sparse-proxy BM25
```

as three finalists if they differ.

---

# 14. Important implementation note for BM25 retuning

If `K_d` is precomputed at load using fixed `k1,b`, changing parameters requires rebuilding/recomputing in-memory derived values.

Do not persist a second index.

Research harness may reconstruct per-doc normalization for each tested configuration.

For the final selected config, preserve current optimized query path.

---

# 15. PHASE C — fusion weight search with all three useful arms

Current fusion:

```text
PRF2 = 1.0
RM3  = 0.4
BM25 = 0
```

That weighting is TREC-COVID-specific.

Run a small, structured rank-fusion search.

Candidate weights:

```text
BM25:
    {0, 0.25, 0.5, 0.75, 1.0}

PRF2:
    {0, 0.25, 0.5, 0.75, 1.0}

RM3:
    {0, 0.2, 0.4, 0.6}
```

Normalize one arm to 1 where useful to remove scale redundancy.

Do not blindly run every mathematically equivalent combination.

---

# 16. Candidate fusion families

Explicitly include:

### BM25-dominant

```text
BM25 1.0
PRF2 0.25
RM3  0.20
```

### balanced

```text
BM25 0.5
PRF2 0.5
RM3  0.4
```

### PRF2 + BM25

```text
BM25 0.5
PRF2 1.0
RM3  0
```

### BM25 + RM3

```text
BM25 1.0
PRF2 0
RM3  0.4
```

### current

```text
BM25 0
PRF2 1.0
RM3  0.4
```

Cache ranked lists so the fusion search is essentially free.

---

# 17. RRF constant and depth

Current:

```text
c = 60
depth = 100
```

These were not necessarily selected for the hidden distribution.

After identifying 2–3 promising arm-weight regions, test a **very small** grid:

```text
c ∈ {20, 40, 60, 100}
depth ∈ {50, 100, 200}
```

Do not jointly grid everything from scratch.

First choose arm weights.

Then tune `c/depth`.

---

# 18. Why RRF depth matters

A deep rank fusion can allow a weak feedback arm to influence many candidates.

A shallower fusion may protect sparse-relevance datasets.

TREC may benefit from deeper fusion because many relevant docs exist.

This is exactly the kind of tradeoff we want to quantify.

---

# 19. PHASE D — PRF2-arm BM25 regularization

If PRF2 remains useful but too aggressive, regularize the PRF2 arm rather than adding BM25 as a naive third final arm.

Construct:

\[
R_{PRF2^*}(d)
=
\frac{1}{c+r_{PRF2}(d)}
+
\frac{\beta}{c+r_{BM25}(d)}
\]

Then final:

\[
RRF(PRF2^*, RM3_{adaptive})
\]

Initial:

```text
beta ∈ {0.05, 0.10, 0.20, 0.40}
```

This is cheap and may preserve TREC while shrinking PRF2 drift.

---

# 20. PHASE E — per-document PRF2 expansion cap

Only if not already conclusively tested by `FINAL_PRF2_ROBUSTNESS_LOG.md`.

Decompose:

\[
S_{PRF2}(d)
=
S_{orig}(d)
+
S_{exp}(d)
\]

Test:

\[
S'(d)
=
S_{orig}(d)
+
\min(
S_{exp}(d),
\rho [S_{orig}(d)+\epsilon_q]
)
\]

Use:

```text
rho ∈ {0.5,1,2,4}
```

Evaluate final fusion, not PRF2 alone.

If the final PRF2 pass already classified this as a genuine negative, do not rerun it.

---

# 21. PHASE F — cross-domain linear ranker (new experiment)

The old LTR result does **not** fully settle this problem.

Old LTR was effectively:

```text
50 TREC-COVID topics
+
BM25 / PRF / QLD / DPH scores
```

and learned:

```text
PRF = 1
```

That is unsurprising.

We now have thousands of queries from multiple domains and better signals.

Build a **tiny linear ranker** over existing lexical features.

No neural network.
No embeddings.
No external ranking package.
No new persisted index.

---

# 22. Candidate LTR features

Start with at most 8–10:

```text
1. normalized BM25 score / reciprocal rank
2. normalized PRF2 score / reciprocal rank
3. normalized adaptive-RM3 score / reciprocal rank
4. PRF2-BM25 rank displacement
5. RM3-BM25 rank displacement
6. original-query coverage
7. matched-IDF sum / fraction
8. document length ratio
9. RM3 candidate count M / 15
10. optional PRF2 expansion/original contribution ratio
```

Do not include dataset identity.

Do not include qrel-derived runtime features.

---

# 23. LTR training protocol

The unit of held-out validation is **dataset/domain**.

Use leave-one-dataset-out:

```text
train on 7 domains
test on 1 unseen domain
rotate
```

Do not randomly pool all queries and split them.

That leaks domain structure.

Use a low-capacity optimizer:

```text
coordinate ascent
or
small regularized linear weight search
```

No hundreds of features.

---

# 24. LTR objective

Do not simply maximize pooled nDCG across all queries because Quora has 10k queries and would dominate.

Optimize a **dataset-balanced** objective.

For example:

\[
J
=
\sum_D w_D \cdot meanQueryNDCG_D
\]

or use dataset-level normalized deltas.

Each dataset should contribute according to the strategic weights, not query count.

---

# 25. LTR acceptance

A useful LTR candidate should:

```text
materially improve FiQA/SciFact/SCIDOCS
preserve Touché
keep Quora near BM25
keep TREC >= ~0.73
```

Systems:

```text
zero new persisted bytes
< +0.2 ms preferred
```

If the selected LTR weights are unstable across LODO folds, reject it.

---

# 26. PHASE G — regime-aware but dataset-agnostic mixture

Only after the fixed-weight portfolio is understood.

We already know hard one-threshold gates over cheap query features were unstable.

Do not retry:

```text
if mean_idf > X -> BM25
```

Instead consider **smooth weighting** using very low-capacity signals.

Example:

\[
w_{PRF}(q)
=
sigmoid(a + b \cdot x(q))
\]

where `x(q)` is one validated query-local trust feature.

Candidate trust features:

```text
RM3 M / feedback_terms
PRF2 expansion/original ratio
BM25 vs PRF2 rank divergence
result-side original-query coverage
feedback stability
```

Do not combine many features unless cross-domain validation demands it.

---

# 27. Why smooth weighting is preferable to hard gating

Hard gating has a discontinuity:

```text
tiny feature change -> completely different ranker
```

Smooth shrinkage lets the system interpolate:

```text
BM25-heavy
balanced
feedback-heavy
```

without deciding "this is a FiQA query."

This is more likely to survive hidden domains.

---

# 28. PHASE H — query-type / document-type analyzer audit

This is lower priority.

If ranking portfolio/LTR still cannot close the gap, inspect whether the current analyzer itself causes hidden-domain weaknesses.

Possible stress patterns:

```text
short identifiers
hyphenated entities
numbers
version strings
acronyms
technical terms
```

But do **not** reopen the compound-analyzer experiment unless the cross-domain diagnostics show actual failures attributable to tokenization.

Analyzer changes affect the entire index and are higher risk.

---

# 29. Competition target: 0.22-like hidden nDCG

Current private/held-out leaderboard:

```text
current nDCG ≈ 0.199
leading visible nDCG ≈ 0.22–0.23
```

A gain of:

```text
+0.010
```

is meaningful.

A gain of:

```text
+0.020
```

is major.

Because nDCG contributes heavily to the leaderboard score, this is worth pursuing even if TREC-COVID falls modestly.

Do not assume public proxy gains translate one-for-one to hidden.

---

# 30. Recommended candidate ladder

Do not jump directly to LTR.

Evaluate in this exact order:

```text
C0 current production

C1 BM25-only, current k1/b

C2 cross-domain tuned BM25

C3 BM25 + adaptive RM3

C4 BM25 + PRF2

C5 3-arm BM25 + PRF2 + adaptive RM3

C6 PRF2-arm BM25 regularization + adaptive RM3

C7 best fixed mixture with tuned BM25

C8 tiny cross-domain linear ranker
```

Stop as soon as a clearly strong/simple candidate emerges.

---

# 31. Required master table

For every candidate:

| Candidate | TREC | Touché | FiQA | SciFact | SCIDOCS | NFCorpus | ArguAna | Quora | Weighted proxy score | query ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

Also report MAP@10 separately for finalists.

---

# 32. Report deltas, not only absolutes

For every dataset report:

```text
candidate - BM25
candidate - current production
```

This prevents datasets with naturally high or low nDCG from distorting interpretation.

---

# 33. Catastrophic failure table

For each finalist:

```text
# queries Δ <= -0.05 vs BM25
# queries Δ <= -0.10
# queries Δ <= -0.20
worst query delta
10th percentile
```

The competition branch can tolerate some TREC loss.

It should not reintroduce Quora-like catastrophes.

---

# 34. Hidden leaderboard probe policy

If course rules allow resubmission and leaderboard feedback:

Use **very few, hypothesis-driven probes**.

Recommended maximum sequence:

```text
Probe 1:
    BM25-only
    purpose: determine whether feedback is hurting private evaluation

Probe 2:
    best cross-domain fixed mixture
    purpose: test whether BM25-heavy portfolio transfers

Probe 3:
    only if clearly justified
```

Do not submit 20 configurations and fit directly to hidden scores.

Record before each submission:

```text
hypothesis
expected direction
candidate branch / commit
```

This makes the process auditable and avoids accidental leaderboard overfitting.

---

# 35. Interpreting the BM25-only hidden probe

If:

```text
BM25 hidden >= current hidden + 0.01
```

then feedback is materially hurting the private distribution.

Prioritize:

```text
BM25-heavy mixture
cross-domain BM25 tuning
```

If:

```text
BM25 hidden ≈ current
```

then the ranker problem is subtler.

If:

```text
BM25 hidden < current
```

then PRF is contributing useful hidden signal and should not be removed globally.

This single probe is extremely informative.

---

# 36. Competition score, not only raw nDCG

For final candidates estimate the full course score:

\[
Score
=
0.70 nDCG
+
0.10 MAP
+
SizeScore
+
Efficiency
\]

Systems should remain almost unchanged across ranking candidates.

Therefore quality deltas can be translated approximately:

```text
+0.010 nDCG
≈ +0.007 leaderboard score
```

before MAP changes.

This is worth much more than tiny remaining compression gains.

---

# 37. Avoid sacrificing the systems lead

Do not add:

```text
large positional indexes
new persisted fields
neural rerankers
heavy query-time passes
```

for small quality gains.

The current first-place standing exists partly because:

```text
index is tiny
build is fast
query latency is excellent
```

The ranking endgame should mostly manipulate scores/ranks already computed.

---

# 38. Possible "best across all datasets" target

A plausible strong target would be:

```text
TREC-COVID:
    0.730–0.745

Touché:
    >= current or near-current

FiQA:
    move closer to BM25

SciFact:
    move closer to BM25

SCIDOCS:
    move closer to BM25

Quora:
    remain near BM25

NFCorpus / ArguAna:
    no major regression
```

This is preferable for the competition branch to:

```text
TREC 0.750
but several sparse domains consistently below BM25
```

---

# 39. What not to do

Do not:

1. tune specifically to one public proxy dataset;
2. hard-code dataset names;
3. undo the shipped M-adaptive RM3 fix;
4. add external search libraries;
5. add embeddings/pretrained models;
6. reopen QLD/DPH/SDM without a concrete reason;
7. restart broad PRF hyperparameter sweeps;
8. spend time on another 0.3 MB of compression before ranking is settled;
9. accept a model solely because it wins pooled average dominated by Quora query count;
10. destroy the generalized branch.

---

# 40. Systems benchmark for finalists

For each finalist:

```text
30× TREC query benchmark
mean
median
p95
build time
index bytes
ranking determinism
clean-room compile
```

For the chosen competition candidate also run:

```text
Quora full query set
Touché full query set
```

to ensure no large-scale latency regression.

---

# 41. Final branch decision

At the end produce:

```text
student-generalized
student-competition
```

with a comparison:

| Metric | generalized | competition |
|---|---:|---:|
| TREC nDCG | | |
| proxy weighted score | | |
| worst domain delta vs BM25 | | |
| hidden leaderboard nDCG if probed | | |
| index bytes | | |
| query ms | | |
| build s | | |

Then recommend one for final submission based on:

```text
1. whether private leaderboard distribution appears stable;
2. whether competition candidate remains broadly good;
3. whether final evaluation is stated to use another unseen dataset.
```

---

# 42. If Robust04 becomes available later

Do not redesign the protocol.

Add Robust04 as another domain.

Use:

```text
full 528,155-document corpus
title queries
all evaluable topics
```

Then re-run the finalist portfolio.

Robust04 should receive high weight in the competition objective because it is a classic sparse ad-hoc newswire benchmark and is closer to the suspected private regime than TREC-COVID.

Do not tune Robust04-specific parameters.

---

# 43. Required artifact

Create:

```text
CROSS_DATASET_SCORE_MAXIMIZATION_LOG.md
```

Sections:

```text
A. frozen baseline
B. BM25-only portfolio
C. cross-domain BM25 sweep
D. fixed fusion portfolio
E. RRF c/depth sweep
F. PRF2-arm regularization
G. cross-domain LTR
H. optional smooth regime mixture
I. master cross-domain table
J. systems benchmark
K. private leaderboard probes
L. generalized-vs-competition final decision
```

---

# 44. Experiment classifications

Every experiment:

```text
GENUINE IMPROVEMENT
GENUINE NEGATIVE
INCONCLUSIVE
OVERFIT RISK
SHIP-GENERALIZED
SHIP-COMPETITION
```

Do not simply say "best score."

---

# 45. First concrete execution sequence

Start here.

## Step 1

Inspect current production and logs.

## Step 2

Using cached runs where possible, generate the portfolio:

```text
BM25
PRF2
adaptive RM3
current fusion
BM25+PRF2
BM25+adaptive RM3
BM25+PRF2+adaptive RM3
```

with no new retrieval calls if cached ranked lists exist.

## Step 3

Produce the 8-dataset master table.

## Step 4

Run cross-domain BM25 `k1/b` sweep.

## Step 5

Keep top 3 BM25 configurations by:

```text
TREC
proxy basket
overall robustness
```

## Step 6

Run a small rank-fusion weight search using the strongest BM25 config(s).

## Step 7

Only after fixed mixtures are understood, evaluate:

```text
PRF2-arm BM25 regularization
```

## Step 8

If fixed mixtures still leave a clear FiQA/SciFact gap, build the tiny cross-domain LTR.

## Step 9

Benchmark finalists.

## Step 10

If leaderboard probing is allowed, run the minimum informative probe(s), beginning with BM25-only.

---

# 46. Stop rule

Stop the ranking search when one of these happens:

### Case A

A simple fixed portfolio achieves substantially better proxy performance than current production while keeping:

```text
TREC >= ~0.73
systems unchanged
```

Ship it to `student-competition`.

### Case B

Cross-domain LTR gives a stable held-out-domain improvement.

Ship it only if systems remain nearly free.

### Case C

Nothing reliably beats the current generalized system.

Keep the generalized candidate.

Do not keep adding heuristics.

---

# 47. Final directive to Claude

The key strategic question is no longer:

> "How do we preserve 0.7501 TREC-COVID at all costs?"

It is:

> **"Which sparse lexical ranking policy gives the highest expected score on an unknown private dataset, when TREC-COVID is only one of several plausible distributions?"**

The current systems engine is already excellent.

Treat ranking as a low-cost portfolio-selection problem.

Be willing to accept:

```text
TREC 0.73–0.74
```

if that buys:

```text
materially better sparse/ad-hoc performance
```

across several independent datasets.

But do not replace TREC overfitting with FiQA/Touché overfitting.

The winning candidate should be:

```text
compact
fast
deterministic
dataset-agnostic
BM25-safe
feedback-capable when useful
and much less dependent on TREC-COVID's unusually dense relevance structure
```

That is the final endgame.

# COL 7364/764 Assignment 1 — Final PRF2 Robustness Pass

> **Audience:** Claude Code working directly on the current `student` branch.
>
> **Primary objective:** perform one final, tightly bounded robustness pass on the **PRF2 arm only**, targeting the remaining SciFact/FiQA negative transfer while preserving the already-validated TREC-COVID peak, the shipped M-adaptive RM3 fix, and the current size/latency/build-time advantages.
>
> **This is the final quality pass.** Do not reopen already-audited retrieval families unless a concrete implementation bug is discovered.

---

# 0. Current frozen production system

The current production ranker is:

```text
BM25
  -> PRF2
  -> M-adaptive corrected RM3
  -> 2-arm RRF
  -> top 10
```

Current important constants / behavior:

```text
BM25:
    k1 = 2.4
    b  = 0.6

PRF2:
    shipped tuned heuristic
    rank-weighted / tf-damped formulation
    unchanged in production

RM3:
    corrected smoothing implementation
    M-adaptive original-query preservation
    adapt_target = feedback_terms = 15

fusion:
    PRF2 weight = 1.0
    RM3 weight  = 0.4
    RRF c       = 60
    depth       = 100
```

Current TREC-COVID:

```text
nDCG@10 ≈ 0.75013
MAP@10  ≈ 0.019473
ranking_sha256 = e10e36ef...
```

Current systems envelope:

```text
persisted index ≈ 16,887,659 bytes
TREC query mean ≈ 2.2–2.7 ms depending benchmark harness/run
build ≈ 5–6 s
```

Current shipped RM3 generalization fix:

```text
lambda_eff = 1 - (1 - lambda_base) * min(1, M / feedback_terms)
```

This fix:

- leaves TREC-COVID byte-identical;
- leaves Touché, SciFact, FiQA, NFCorpus, ArguAna, SCIDOCS byte-identical;
- fixes Quora fusion from roughly BM25−0.0995 to BM25−0.0035;
- adds no persisted bytes;
- adds no measurable latency.

**Do not touch this RM3 fix unless a correctness bug is discovered.**

Before changing anything:

```bash
git status
git log --oneline -10
git diff
```

Tag the exact starting point, e.g.:

```bash
git tag final-prf2-robustness-baseline
```

Record:

```text
git commit
ranking SHA256
TREC run SHA256
TREC nDCG@10
TREC MAP@10
index bytes
build time
query mean / median / p95
test count
```

---

# 1. Why this final pass exists

Cross-dataset generalization work has already isolated two distinct failure mechanisms.

## 1.1 RM3 catastrophic term-mass pathology — SOLVED

On Quora:

```text
BM25             0.77919
PRF2             0.77559
old RM3          0.48631
old fusion       0.67968
```

The M-adaptive RM3 rule fixes the catastrophic RM3 collapse while preserving all other known datasets.

This mechanism is closed.

---

## 1.2 Remaining PRF2 drift — NOT SOLVED

The residual worst-domain losses are now approximately:

```text
SciFact:
    current fusion - BM25 ≈ -0.02290

FiQA:
    current fusion - BM25 ≈ -0.02313

SCIDOCS:
    current fusion - BM25 ≈ -0.00472

NFCorpus:
    current fusion - BM25 ≈ -0.00049
```

The important observation is:

> On SciFact and FiQA, **PRF2 itself is the weaker arm**.

The previous PRF2 robustness experiments tested:

```text
1. IDF-anchored feedback documents
2. hard-negative contrastive term trust
3. feedback-depth stability
4. weak-support expansion mass cap
```

Results:

```text
IDF anchor:
    too weak to fix SciFact/FiQA

hard-negative contrast:
    helps sparse datasets strongly
    but destroys dense-relevance TREC because ranks 60–180 contain many true relevant docs

depth stability:
    tiny sparse-domain gain
    costs too much TREC after final fusion

weak-support query-level mass cap:
    no effect because PRF2 already scales expansion mass with M
```

Best stacked old attempt:

```text
anchor + stability:
    TREC ≈ -0.0024
    SciFact gain only ≈ +0.0007
```

That is not worth the complexity / TREC budget.

Therefore:

> **Do not revisit feedback-set conservatism as the primary direction.**

The final pass should instead constrain **how much expansion may move individual documents**.

---

# 2. Core hypothesis for this pass

Current PRF2 score can be conceptually decomposed as:

\[
S_{PRF2}(d)
=
S_{orig}(d)
+
S_{exp}(d)
\]

where:

```text
S_orig = weighted BM25 contribution from original query terms
S_exp  = weighted BM25 contribution from expansion terms
```

The remaining drift hypothesis is:

> A candidate document can receive a large promotion from expansion terms even when it has weak evidence for the original information need.

This is different from:

```text
bad feedback docs
bad feedback depth
too much total query expansion mass
```

The new experiments should operate at the **candidate-document scoring / PRF2-arm regularization level**.

---

# 3. Non-negotiable rules

1. **No dataset-name conditionals.**

Never:

```python
if dataset == "fiqa":
    ...
```

2. **No qrels at runtime.**

Qrels may be used only for offline diagnosis/evaluation.

3. **One global parameter set across all datasets.**

4. **Do not modify the persisted index format.**

The proposed mechanisms should require zero new persisted bytes.

5. **Do not add an external retrieval library.**

6. **Do not introduce embeddings / pretrained models.**

7. **Do not reopen RM3, QLD, DPH, SDM, compound analysis, acronym expansion, MaxScore, etc.**

8. **Do not accept standalone PRF2 gains without evaluating the final fusion.**

The production metric is:

```text
modified PRF2 arm
⊕
shipped M-adaptive RM3 arm
```

9. **Do not spend the entire TREC guardrail.**

Preferred:

```text
TREC nDCG loss = 0
```

Absolute maximum:

```text
TREC nDCG loss <= 0.003
TREC MAP loss  <= 0.0005
```

10. **Do not accept complexity for tiny gains.**

A new feature should materially improve cross-domain robustness.

---

# 4. Mandatory dataset suite

Use the already-exported / already-supported generalization suite:

```text
TREC-COVID
Quora
Touché v2
SciFact
FiQA
NFCorpus
ArguAna
SCIDOCS
```

Do not re-download or re-export datasets unnecessarily.

Use existing cached indexes/results wherever valid.

The current shipped M-adaptive RM3 candidate is the baseline for every comparison.

---

# 5. Primary metric

For dataset D:

\[
g_D
=
nDCG@10(candidate,D)
-
nDCG@10(BM25,D)
\]

Also report:

\[
h_D
=
nDCG@10(candidate,D)
-
nDCG@10(currentShippedFusion,D)
\]

Track:

```text
mean domain gain
median domain gain
worst domain gain
# positive domains
# negative domains
```

Also report MAP@10.

---

# 6. Catastrophic-query metrics

The remaining problem is not only mean nDCG.

For every candidate, across all datasets report:

```text
# queries with Δ <= -0.05 vs BM25
# queries with Δ <= -0.10
# queries with Δ <= -0.20
10th percentile delta
worst-query delta
```

A robust candidate may be worthwhile even with only a moderate mean gain if it removes many large failures without hurting TREC.

---

# 7. EXPERIMENT P1 — per-document expansion-contribution cap

This is the highest-priority experiment.

## 7.1 Required scorer decomposition

Expose, for each candidate document:

```text
S_orig(d)
S_exp(d)
```

where:

```text
S_orig = score from original query terms only
S_exp  = score from PRF2 expansion terms only
```

The sum must reproduce the current PRF2 arm exactly when the cap is disabled:

```text
S_orig + S_exp == current PRF2 weighted BM25 score
```

within tight numerical tolerance.

Add a unit test on a tiny hand-computable index.

---

## 7.2 Cap formula

Test:

\[
S'(d)
=
S_{orig}(d)
+
\min
\left(
S_{exp}(d),
\rho [S_{orig}(d)+\epsilon_q]
\right)
\]

where:

- \(\rho\) controls how much expansion may dominate original evidence;
- \(\epsilon_q\) is a small query-relative floor.

Do not use an arbitrary global constant for \(\epsilon\).

Suggested query-relative floor:

\[
\epsilon_q
=
\delta \cdot S^{BM25}_{top1}
\]

with small:

```text
delta = 0.01
```

Start with a fixed delta. Do not tune it initially.

Initial rho grid only:

```text
rho ∈ {0.5, 1.0, 2.0, 4.0}
```

Also include:

```text
rho = infinity
```

as exact frozen reproduction.

---

## 7.3 Why this is different from the rejected query-level mass cap

Rejected earlier:

```text
limit total expansion mass in query model
```

New experiment:

```text
limit expansion influence per returned document
```

A query may still contain strong expansion terms.

But a document cannot jump above original-query-supported documents solely because it matches those expansion terms extremely well.

This directly attacks result-level drift.

---

## 7.4 Diagnostics

For each query record:

```text
fraction of top-500 docs whose expansion was capped
fraction of final top-10 docs whose expansion was capped
mean S_exp / (S_orig + eps)
max S_exp / (S_orig + eps)
```

Compare helped vs hurt queries.

Specifically inspect worst:

```text
SciFact
FiQA
TREC
Touché
```

queries.

---

## 7.5 Acceptance

A promising result should:

```text
materially improve both SciFact and FiQA
NOT materially hurt Touché
NOT materially hurt Quora
TREC loss <= 0.003
```

Do not accept if the only gain is on one sparse dataset.

---

# 8. EXPERIMENT P2 — BM25-regularized PRF2 arm

This is the second-highest-priority experiment.

The previously tested BM25 safety arm was added at the **outer final fusion**:

```text
RRF(PRF2, RM3, BM25)
```

That hurt Touché / altered TREC and did not solve the correct failure mechanism.

Instead regularize **only the PRF2 arm** before fusing it with RM3.

---

## 8.1 Rank-level regularized PRF2

Construct:

\[
R_{PRF2^*}(d)
=
\frac{1}{c+r_{PRF2}(d)}
+
\frac{\beta}{c+r_{BM25}(d)}
\]

Then convert this to a ranked PRF2* list.

Final production candidate remains:

\[
RRF(PRF2^*, RM3_{adaptive})
\]

This is **not equivalent** to:

```text
RRF(PRF2, RM3, BM25)
```

because BM25 only regularizes one unstable arm.

---

## 8.2 Initial beta grid

Use only:

```text
beta ∈ {0.05, 0.10, 0.20}
```

and:

```text
beta = 0
```

as exact baseline.

Do not sweep broadly.

---

## 8.3 Implementation efficiency

The first-pass BM25 ranking already exists inside the shared scorer.

Do not recompute BM25.

Prefer:

```text
shared scorer returns / retains:
    BM25 top depth
    PRF2 top depth
    adaptive RM3 top depth
```

Then regularize/fuse with tiny rank-list operations.

No new posting traversal.

No persisted bytes.

---

## 8.4 Acceptance

The key question:

> Can a small BM25 prior prevent PRF2 drift on SciFact/FiQA while preserving the TREC/Touché gains of PRF2?

If beta simply reproduces the failure mode of the old outer safety arm, reject it.

---

# 9. EXPERIMENT P3 — result-side original-query coverage modulation

The prior anchor experiment modified **feedback-document weights**.

This experiment modifies **final candidate-document expansion benefit**.

For candidate doc d:

\[
C(d,q)
=
\frac{
\sum_{t\in q \cap d} IDF(t)
}{
\sum_{t\in q} IDF(t)
}
\]

Range:

```text
0 .. 1
```

Then:

\[
S'(d)
=
S_{orig}(d)
+
S_{exp}(d)
\cdot
\left[
\epsilon_c
+
(1-\epsilon_c)C(d,q)^\gamma
\right]
\]

Use a nonzero floor so expansion can still retrieve vocabulary-mismatch documents.

Start with:

```text
epsilon_c = 0.5
gamma ∈ {0.25, 0.5}
```

and exact baseline:

```text
gamma = 0
```

Do not tune epsilon_c initially.

---

# 10. Why result-side coverage may work when feedback anchoring failed

Feedback anchoring asks:

> Is this pseudo-relevant document a safe source of expansion terms?

Result-side coverage asks:

> Is the document being promoted by those expansion terms still connected to the original information need?

These are different questions.

A perfectly legitimate feedback document can generate an expansion term that later over-promotes an unrelated candidate.

Result-side regularization addresses the final ranking directly.

---

# 11. EXPERIMENT P4 — support-confidence weighting

This experiment is **conditional**.

Do not implement immediately.

First use `Index.prf2_diagnostics()` to inspect harmful SciFact/FiQA expansion terms.

For each selected expansion term record:

```text
feedback support count
support fraction
distance above min_support threshold
IDF
PRF2 selected rank
weight
```

Compare:

```text
terms on helped queries
terms on hurt queries
```

If harmful terms cluster close to the support threshold, replace raw support with a conservative confidence estimate.

---

# 12. Possible support-confidence formulas

If diagnostics justify the experiment:

### Beta-smoothed support

\[
\hat p
=
\frac{r+\alpha}{F+\alpha+\beta}
\]

with a fixed weak prior such as:

```text
alpha = 0.5
beta  = 0.5
```

### Wilson lower bound

Use the lower bound of a binomial confidence interval as the effective support score.

Do **not** use the exact statistical confidence interpretation as gospel; the feedback documents are not IID.

The value here is conservative ranking of barely-supported terms.

Use this only if the data supports the hypothesis.

---

# 13. EXPERIMENT P5 — only if P1/P2/P3 show complementary gains

Do **not** stack features early.

Only after evaluating P1/P2/P3 separately:

- identify the strongest one;
- identify whether another produces independent per-query improvements;
- stack at most **two** mechanisms.

Example:

```text
P1 cap
+
very small P2 PRF2 regularization
```

Do not stack:

```text
cap
+ regularization
+ coverage
+ confidence
+ old anchor
+ stability
```

The final system must remain explainable.

---

# 14. Required frozen reference comparisons

For every P1/P2/P3 candidate report:

| Dataset | BM25 | Current shipped | Candidate | Candidate−BM25 | Candidate−Current |
|---|---:|---:|---:|---:|---:|
| TREC-COVID | | | | | |
| Touché v2 | | | | | |
| Quora | | | | | |
| SciFact | | | | | |
| FiQA | | | | | |
| NFCorpus | | | | | |
| ArguAna | | | | | |
| SCIDOCS | | | | | |

Also report MAP@10 separately.

---

# 15. Required PRF2-arm-only table

Because the final RRF can hide mechanism behavior, also report:

| Dataset | BM25 | current PRF2 | modified PRF2 | Δ modified PRF2 vs current |
|---|---:|---:|---:|---:|
| TREC-COVID | | | | |
| Touché | | | | |
| Quora | | | | |
| SciFact | | | | |
| FiQA | | | | |
| NFCorpus | | | | |
| ArguAna | | | | |
| SCIDOCS | | | | |

But:

> production decisions are based on the **final fusion**, not standalone PRF2.

---

# 16. Per-query correlation analysis

For each candidate compute per-query deltas:

```text
modified PRF2 - current PRF2
candidate fusion - current fusion
```

Across TREC, SciFact, FiQA, Touché:

- are the same queries being helped?
- are TREC losses concentrated in a few catastrophic topics?
- does P1 specifically correct candidate docs with high expansion/original ratio?
- does P2 only change cases where PRF2 and BM25 strongly disagree?
- does P3 help documents with low original-query coverage?

This should determine whether the mechanism behaves as intended.

---

# 17. Do not optimize to absolute hidden leaderboard metrics

The hidden/private leaderboard currently reports approximately:

```text
submitted hidden nDCG ≈ 0.199
```

Do not try to fit public datasets until they numerically resemble `0.199`.

We do not know the hidden dataset.

The objective is:

> reduce general negative transfer on multiple independently chosen sparse / hard datasets.

A hidden-score gain would be a consequence, not a fitting target.

---

# 18. Dataset-level validation

Do not choose parameters solely on:

```text
SciFact + FiQA
```

Use both:

## 18.1 TREC guardrail

Mandatory.

## 18.2 Domain-level robustness

Evaluate all 8 datasets.

For parameterized mechanisms, prefer the smallest stable region.

If one parameter is:

```text
great on SciFact/FiQA
bad on Touché/TREC
```

reject it.

---

# 19. Leave-one-domain-out sanity check

For any mechanism with a chosen parameter:

1. rank candidate parameter choices using 7 datasets;
2. evaluate the choice on the held-out 8th;
3. rotate.

Do not over-interpret LODO with only 8 domains.

Use it as a sanity check:

> Does the selected parameter region remain roughly stable when the target domain is absent?

If parameter selection flips wildly, the mechanism is too fragile.

---

# 20. Robust selection objective

For dataset D:

\[
g_D
=
candidate_D - BM25_D
\]

Record:

```text
mean g
median g
worst g
positive domains
negative domains
```

Prefer candidates that improve:

```text
worst domain
catastrophic-query count
```

even if mean only changes modestly.

Do not hide TREC loss inside an average.

---

# 21. TREC protection

Hard guardrails:

```text
preferred:
    ΔnDCG = 0 or positive
    ΔMAP  = 0 or positive

maximum tolerable:
    ΔnDCG >= -0.003
    ΔMAP  >= -0.0005
```

Use the preferred bar whenever possible.

---

# 22. Touché protection

Touché is important because:

```text
feedback is genuinely useful there
RM3 is strong there
large corpus
short queries
lower relevance density than TREC
```

A generic "feedback is dangerous" mechanism will often hurt Touché.

Therefore:

```text
Touché regression > ~0.003 nDCG
```

should be treated as a warning.

---

# 23. Quora protection

The shipped M-adaptive RM3 already solved the Quora catastrophe.

Do not reintroduce it.

Target:

```text
Quora candidate fusion should remain near BM25
```

Prefer:

```text
within ~0.005 of BM25
```

---

# 24. Systems guardrails

No proposed mechanism should require new persisted data.

## Index bytes

Expected:

```text
exactly unchanged
```

## Build time

Expected:

```text
unchanged
```

## Query latency

Potential extra costs:

```text
P1: negligible if S_orig/S_exp accumulated in same loop
P2: tiny rank-list merge
P3: tiny coverage bookkeeping
P4: feedback-term statistics already available
```

Canonical TREC benchmark:

```text
30 repetitions
mean
median
p95
```

Preferred:

```text
no measurable regression
```

Review threshold:

```text
> +0.2 ms/query
```

Reject unless quality gain is clearly material.

---

# 25. Implementation guidance for P1/P3

Do not create two independent rescoring passes.

During existing weighted-BM25 re-score:

```cpp
score_orig[d]
score_exp[d]
```

can be accumulated in the same posting traversal.

If term is original:

```text
score_orig += contribution
```

If term is expansion:

```text
score_exp += contribution
```

If a term appears in both sets, preserve the exact semantics of current weighted query construction.

Be careful not to double-count.

Add tiny hand-computable tests.

---

# 26. Exact reproduction mode

Every new feature must have a disabled setting that reproduces current production exactly.

Examples:

```text
P1:
    rho = inf

P2:
    beta = 0

P3:
    gamma = 0

P4:
    confidence mode off
```

Required:

```text
top-10 doc IDs identical
scores equal within tolerance
TREC run byte-identical if possible
ranking SHA unchanged
```

---

# 27. Fail-fast rules

Stop a mechanism early if:

### P1

No parameter improves both SciFact and FiQA.

### P2

Every beta that helps SciFact/FiQA materially hurts Touché or TREC.

### P3

Coverage modulation only reproduces the old feedback-anchor failure.

### P4

Harmful terms are not concentrated near the support threshold.

Do not continue because "maybe a finer grid will work."

---

# 28. Definition of material improvement

For this final pass, avoid shipping something for noise.

A useful candidate should ideally achieve at least one of:

```text
SciFact gain >= +0.005 nDCG
FiQA gain    >= +0.005 nDCG
```

while helping the other by at least:

```text
+0.002
```

or reduce worst-domain regret / catastrophic-query counts substantially.

A:

```text
+0.0007 SciFact
+0.0010 FiQA
```

result is not worth production complexity.

---

# 29. Expected plausible outcomes

## Outcome A — P1 works

Example:

```text
TREC      -0.001
Touché    -0.001
SciFact   +0.010
FiQA      +0.012
Quora      0
```

This is promising.

## Outcome B — P2 works

Example:

```text
TREC        0
Touché     -0.001
SciFact    +0.007
FiQA       +0.009
```

This may be even better because implementation is tiny.

## Outcome C — nothing works

If all mechanisms show:

```text
sparse-domain gain
⇔
meaningful TREC/Touché loss
```

then stop.

Conclusion:

> PRF2's remaining negative transfer is an unavoidable tradeoff under the allowed lexical feature set.

Do not keep adding heuristics.

---

# 30. Hidden-leaderboard interpretation

The current hidden/private nDCG is around:

```text
0.199
```

The shipped M-adaptive RM3 fix may or may not change it.

Why:

- the adaptive rule activates only when RM3's candidate count `M` collapses;
- Quora triggers that condition;
- all seven other known datasets did not.

Therefore hidden improvement from the RM3 fix could be:

```text
~0 if hidden looks FiQA/Robust04/news-like
large if hidden has a Quora-like M-collapse pathology
```

The PRF2 final pass is more likely to matter on a generic sparse ad-hoc hidden dataset.

Do not claim a predicted hidden gain as evidence during candidate selection.

---

# 31. Reasonable hidden-score upside target

If a PRF2 robustification genuinely removes roughly half of the SciFact/FiQA-style loss while preserving TREC:

```text
possible hidden gain:
    perhaps +0.005 to +0.02 nDCG
```

This is only a planning heuristic.

Do not tune toward it.

---

# 32. Required artifact

Create:

```text
FINAL_PRF2_ROBUSTNESS_LOG.md
```

Sections:

```text
A. frozen baseline
B. P1 per-document expansion cap
C. P2 BM25-regularized PRF2 arm
D. P3 result-side coverage
E. P4 support-confidence diagnostic
F. best candidate ablation
G. cross-domain table
H. catastrophic-query table
I. TREC systems benchmark
J. production decision
```

Update existing:

```text
GENERALIZATION_AUDIT_LOG.md
ROBUST_PRF_GENERALIZATION_LOG.md
```

only with concise references to this final pass.

---

# 33. Required decision classification

Every experiment:

```text
GENUINE IMPROVEMENT
GENUINE NEGATIVE
INCONCLUSIVE
IMPLEMENTATION BUG
SHIP
```

For the final production decision choose one:

```text
1. SHIP P1
2. SHIP P2
3. SHIP P3
4. SHIP small P1/P2 or P1/P3 stack
5. KEEP current M-adaptive-RM3 fusion unchanged
```

No other answer unless a concrete bug is discovered.

---

# 34. Recommended exact execution order

### Checkpoint A — freeze

1. inspect current branch;
2. run tests;
3. record exact TREC ranking hash;
4. tag baseline.

### Checkpoint B — P1

5. implement original/expansion score decomposition;
6. verify exact disabled reproduction;
7. run rho grid;
8. evaluate final fusion on all 8 datasets;
9. classify.

### Checkpoint C — P2

10. implement PRF2-arm-only BM25 rank regularization;
11. verify beta=0 reproduction;
12. run tiny beta grid;
13. evaluate all 8 datasets;
14. classify.

### Checkpoint D — P3

15. implement result-side query coverage;
16. run tiny gamma grid;
17. evaluate all 8 datasets;
18. classify.

### Checkpoint E — P4 diagnostic

19. inspect support-distance distributions;
20. implement confidence weighting only if evidence supports it.

### Checkpoint F — stacking

21. only if two mechanisms are independently useful;
22. test one tiny stack.

### Checkpoint G — systems

23. 30× TREC timing;
24. fresh build/load/retrieve;
25. clean-room GCC13/Python3.12 test;
26. deterministic ranking/index verification.

### Checkpoint H — freeze

27. update logs;
28. regenerate submission ZIP only if production changed.

---

# 35. First concrete instruction to Claude

Start with:

```text
1. Inspect current `student` branch and confirm the shipped M-adaptive RM3 state.
2. Read the latest `GENERALIZATION_AUDIT_LOG.md` and `ROBUST_PRF_GENERALIZATION_LOG.md`.
3. Do NOT rerun old PRF2 anchor/contrast/depth experiments.
4. Implement only the score decomposition needed for P1.
5. Prove disabled P1 reproduces current PRF2 and final fusion exactly.
6. Run the tiny rho grid on SciFact, FiQA, TREC, Touché first.
7. Only if at least one rho is promising, expand evaluation to all 8 datasets.
```

This prevents wasting time on full-corpus runs for a dead mechanism.

---

# 36. Final directive

The goal of this pass is **not** to make PRF universally superior to BM25.

The goal is much narrower:

> prevent PRF2 expansion from strongly over-promoting documents that lack sufficient original-query evidence, while preserving the cases where aggressive feedback is genuinely valuable.

The current ranker already has:

```text
excellent TREC quality
Quora RM3 catastrophe fixed
excellent index size
excellent query latency
excellent build time
```

Do not destabilize that foundation.

If no simple result-side PRF2 regularizer materially improves both SciFact and FiQA under the guardrails:

> **stop and keep the current system.**

That is the intended end condition of this final pass.

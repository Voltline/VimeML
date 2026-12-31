# Vime Input Trust Model

[简体中文](../../zh-CN/zh/benchmarks/input-trust.md) · [Documentation index](../../index.md)

When users notice a typo, is it faster to stop and fix it or keep typing? Will they still keep typing after the keyboard has repeatedly changed correct input?

The Vime Input Trust Model measures efficiency by the time required to complete the intended text. It separates what the keyboard can get right, what users see by the time they act and how past experience shapes their choices. Together these determine time spent inspecting, selecting and repairing text.

## 1. Evaluation scope

The evaluation unit can be a word, a pair of consecutive words or a complete typing session. Each comparison holds the intended text fixed. Users choose a spelling mode based on current trust, see candidates and decide whether to confirm, select, repair or continue. Each observed outcome can influence the next decision.

| Evaluation | Controlled conditions | Question |
| --- | --- | --- |
| Fixed spelling mode | Use full, mixed or initials on matched words | Do key savings offset selection and retyping costs? |
| Timed replay | Align keys, displayed candidates and decision times | How often can users act on a correct final result? |
| Sequential behavior simulation | Carry trust forward and allow changes in spelling and repair strategy | What limits long-run typing efficiency? |

Section 6 reports a fixed-mode offline baseline and partial two-word replay. Timed replay, dynamic trust and long-run scoring with free mode choice await device traces and human validation.

## 2. Decisions and completion costs

Each word incurs base keystroke time followed by confirmation, selection or repair. Let $p_0$ be clean top-1 accuracy, $t_{ok}$ the time to inspect and confirm the first candidate, and $T_{miss}$ the mean cost of finding or retyping a missed candidate, including interruption. Expected completion cost after clean keys is

$$
T_{ok}=p_0t_{ok}+(1-p_0)T_{miss}.
$$

**Unnoticed errors.** Estimate $a_U$ (top-1 accuracy) and $q$ (conditional probability of selecting the target after a miss) separately for motor and pronunciation errors. With five visible choices, $q=(p_5-a_U)/(1-a_U)$. Omit the failure term at perfect top-1. Selection and retyping times exclude the separately charged interruption.

$$
T_U=a_Ut_{ok}+(1-a_U)[t_{brk}+q\,t_{sel}+(1-q)t_{retype}].
$$

**Noticed motor errors.** Let $j$ distinguish final from earlier syllables and $d$ be the distance from the error at detection. Stopping incurs repair and interruption. Continuing succeeds with probability $a_A(j)$ and incurs recovery cost $T_{rec}$ including interruption on failure. Remaining keystrokes common to both paths cancel in the comparison.

$$
\begin{aligned}
C_{stop}(j)&=t_{fix}(d)+t_{brk}+T_{ok},\\
C_{go}(j)&=a_A(j)t_{ok}+[1-a_A(j)]T_{rec},\\
a^*(j)&=\frac{T_{rec}-C_{stop}(j)}{T_{rec}-t_{ok}}.
\end{aligned}
$$

For $T_{rec}>t_{ok}$ the user continues when subjective success $\hat a_A>a^*$ and stops otherwise. A negative threshold always favors continuing, one above unity always favors stopping. Compare costs directly for nonpositive denominators. $C_{\hat a}$ is the true expected cost of the chosen path averaged over position and distance.

$$
\hat a_A=\frac{\alpha+S}{\alpha+\beta+S+\lambda(F+F_{clean})}.
$$

This cumulative trust estimate assumes no decay and equal weights for both failure types. $\alpha,\beta$ encode prior experience. $S,F$ count observed successes and ordinary failures. $F_{clean}$ counts observed false corrections here, while tables report a rate over clean inputs. With negligible prior, no additional false corrections and no decay, long-run belief approaches $a/[a+\lambda(1-a)]$. Measure top-1 directly. Correction flag frequency $c$ and accuracy among flagged outputs $r$ are diagnostic because a dropped key can succeed as an abbreviation.

$$
\begin{aligned}
E[T]&=n_{key}t_{key}+(1-\varepsilon_m-\varepsilon_p)T_{ok}\\
&\quad+\varepsilon_pT_{U,p}+\varepsilon_m[(1-w)T_{U,m}+wC_{\hat a}],\\
S_{fixed}&=100\frac{n_{key}t_{key}+t_{ok}}{E[T]}.
\end{aligned}
$$

$\varepsilon_m,\varepsilon_p$ are mutually exclusive motor and pronunciation error rates. $w$ is the share of noticed motor errors. The fixed-mode ideal requires base keys and one confirmation for the same spelling mode. Score each mode separately. When only top-1 and key count differ, initials break even with full pinyin at

$$
p_0^*=\frac{n_{initials}t_{key}+T_{miss}-E[T_{full}]}{T_{miss}-t_{ok}}.
$$

For the full comparison recompute error and recovery costs by mode. Section 6 reports observed accuracy and simulated thresholds by syllable count.

## 3. Dynamic trust and user choices

Users may rely on full pinyin while remaining cautious about initials or autocorrection. Maintain separate states for full, mixed, initials, motor errors, pronunciation, context recovery, candidate stability and timing. Track clean top-1 by mode, error recovery by type, earlier-word recovery after continuation, disruptive target movement and arrival by decision time respectively. Update independently first. Split by error position and word length once sample counts permit.

For the $t$-th relevant observable experience in dimension $k$, let $s,f,c$ denote mutually exclusive success, ordinary failure and clean false correction. Lowercase $c$ here denotes an event, distinct from coverage in section 2. Unseen results and unchosen paths do not update memory. Decide with the previous state and update after observing the outcome.

$$
\begin{aligned}
\rho_k&=2^{-1/H_k},\\
(S,F,C)_{k,t}&=\rho_k(S,F,C)_{k,t-1}+(s,f,c)_{k,t},\\
\hat a_{k,t}&=\frac{\alpha_k+S_{k,t}}
{\alpha_k+\beta_k+S_{k,t}+\lambda_fF_{k,t}+\lambda_cC_{k,t}}.
\end{aligned}
$$

Initialize memory to zero and leave priors undecayed. $H_k$ counts relevant experiences. With 50, an event loses half its weight after 50 further experiences. Infinite half-life and both failure weights at 2 recover the cumulative estimate in section 2. Use the weighted belief to choose actions and replay to measure actual accuracy.

With prior (1,1), 40 successes, 5 ordinary failures, no false corrections and weights 2 and 4, ignoring one step of decay, belief drops from 78.8% to 75.9% after an ordinary failure or 73.2% after a false correction. Measure successes needed to restore prior belief and report the fraction still below it at trajectory end.

### 3.1 From belief to action

For a noticed typo use the threshold in section 2. Estimate success from the relevant state and charge the realized path. The logistic function $\sigma$ and temperature $\tau_a$ model decision noise. The hard-threshold control continues only when perceived success exceeds the threshold.

$$
P_{go}=\sigma((\hat a_A-a^*)/\tau_a),\qquad
E[C]=P_{go}C_{go}+(1-P_{go})C_{stop}.
$$

Choose among legal modes $\mathcal P$ for the same intent using perceived cost. $b_p$ represents habit and planning preference, and $\tau_p$ is in milliseconds. The expression below approximates perceived cost. Charge actual time using the branches in section 2, counting planning only when it consumes time. Track attempts in rare modes to distinguish limited exposure from low trust.

$$
\hat T_p=n_pt_{key}+\hat p_pt_{ok}+(1-\hat p_p)T_{miss,p}+b_p,\qquad
P(p)=\frac{\exp(-\hat T_p/\tau_p)}{\sum_{q\in\mathcal P}\exp(-\hat T_q/\tau_p)}.
$$

## 4. Timely results and candidate stability

For key $i$, measure wall time $L_i$ from key arrival through queue, engine, model and actual display. Count overlapping stages once. $D_i$ is the time to confirmation, selection or a superseding key, and $W_i$ is the freeze window. Record initial Rime and reranked top-1 hits $Y_i^0,Y_i^1$.

$$
\begin{aligned}
D_i^{eff}&=\min(D_i,W_i),\qquad z_i=\mathbf{1}[L_i\le D_i^{eff}],\\
Y_i^{eff}&=z_iY_i^1+(1-z_i)Y_i^0,\\
p_{on}&=\frac1N\sum_i z_i,\qquad p_0^{eff}=\frac1N\sum_iY_i^{eff}.
\end{aligned}
$$

The two-stage equation assumes a visible initial list. For multiple refreshes use the last valid visible list by the deadline and drop stale requests. Log empty displays and waiting separately when no list is available, then charge the actual action. Apply the same deadline to top-5, correction and recovery per input. Preserve latency and outcome pairs because difficult cases may be slower. Charge only blocking time outside ordinary typing, confirmation and repair.

Retain Flip ≥1c and A→B→A. Compare the same target prefix for wrong-to-right, right-to-wrong, wrong-to-wrong and target movement. Appending text alone does not count as a flip. Let $v_{ij}$ be visibility probability for change $j$ and $\tau_{k_{ij}}$ its additional inspection or relocation time.

$$
C_{UI,i}=\sum_j v_{ij}\tau_{k_{ij}}+P_{mistap,i}T_{mistap,i}.
$$

Add extra blocking and $C_{UI,i}$ to the path. Omit mistap recovery already charged as retyping. Effective accuracy already includes timing. Preserve beneficial repairs and separately report harmful flips and late corrections.

## 5. Time decomposition and long-run scores

Replay four conditions with identical intents, legal modes, base key speed and paired random perturbations. Generate errors for each mode's actual key count. An optimal policy knows conditional probabilities given observable information without seeing the answer in advance. Complete the same target text in each condition and time repairs through completion.

| Time | Capability | Display | Decision |
| --- | --- | --- | --- |
| $T_P$ | Ideal | Instant | Minimum expected cost |
| $T_C$ | Actual engine and model | Instant | Minimum expected cost |
| $T_R$ | Actual engine and model | Actual timing | Minimum expected cost |
| $T_B$ | Actual engine and model | Actual timing | Dynamic trust, habits and decision noise |

$$
\begin{aligned}
\Delta T_{cap}&=T_C-T_P,\quad \Delta T_{lat}=T_R-T_C,\\
\Delta T_{behavior}&=T_B-T_R,\\
T_B-T_P&=\Delta T_{cap}+\Delta T_{lat}+\Delta T_{behavior}.
\end{aligned}
$$

The final term includes habits and decision noise. To isolate belief calibration add $T_K$ with the same habits and noise, replacing only subjective beliefs with true conditional probabilities. The belief gap is $T_B-T_K$ and the remaining behavioral gap is $T_K-T_R$. The 7 ms in the full-pinyin baseline in section 6 covers only decisions after noticed typos. Fix the decomposition order, report interactions and retain negative differences, for example when a late harmful rerank is suppressed.

$$
S_{cap}=100\frac{T_P}{T_C},\qquad
S_{real}=100\frac{T_P}{T_R},\qquad
S_{behavior}=100\frac{T_P}{T_B}.
$$

$$
S_{long}=100\frac{\sum_{i=1}^{N}T_{P,i}}{\sum_{i=1}^{N}T_{B,i}}.
$$

The long-run score is a ratio of trajectory totals. All conditions can choose from the same legal modes. If the component times above are means over that same trajectory, behavioral and long-run scores coincide. Keep fixed-mode scores separate. Keep scores for different intents, deadlines and error models distinct.

## 6. Offline replay and simulated results

The December 24–25, 2026 replay fixed the spelling mode and assumed on-time display. Candidate hits come from engine replay. Times, efficiency scores and continuation rates come from simulation. A full-pinyin score of 86.6 means ideal time was 86.6% of simulated time for that mode. Section 3 defines the separate subjective probability of success.

- **Sample** 18 sentences each from 12 Zhihu authors, 2,225 words and 13,407 inputs. Replays used genuine preceding text in the same sentence, clean keys and variants with one motor or pronunciation error. Mixed and initials results cover 2–4 syllables only.
- **Engine** Cloud-built librime with Vime patches, Vime's RimeData.bundle and vime_pinyin. The model was vimeml-zh-v2 20M. Reranking, word spelling correction and sentence correction were Python ports of the Swift logic.
- **Coverage** Sentence generation, learning, personalization and nine-key input were omitted. All corrections arrived on time. Word-end observations miss intermediate movement and device queues. The 12 authors supplied text. Their typing behavior was not recorded.
- **Defaults** 270 ms per key, 1,000 ms interruption, 5% motor errors per word, 60% noticed, 1% pronunciation errors per word and a failure weight of 2. The 95% intervals use 200 author-level resamples and exclude behavioral parameter uncertainty.

| Mode | Score (95% interval) | Simulated time per word | Ideal time | Mean keys |
| --- | --- | ---: | ---: | ---: |
| Full | 86.6 (83.1–90.4) | 2,272 ms | 1,967 ms | 5.5 |
| Mixed | 70.3 (67.5–73.4) | 2,388 ms | 1,678 ms | 4.5 |
| Initials | 46.4 (44.3–49.3) | 2,460 ms | 1,141 ms | 2.5 |

Full pinyin cost an extra 305 ms per word. Clean first-choice misses cost 209 ms (68%), noticed typos even with optimal decisions 40 ms (13%), unnoticed typos 26 ms (9%), unnoticed pronunciation errors 23 ms (8%) and extra stops from miscalibrated trust 7 ms (2%). Single characters accounted for 180 / 265 clean misses. Increasing interruption from 0 to 2,000 ms moved full from 93 → 82, mixed 82 → 61 and initials 60 → 38. Raising motor error incidence from 2% to 10% per word moved full from 89 → 83.

### 6.1 Correction and continuation

| Replay metric | Full | Mixed | Initials |
| --- | ---: | ---: | ---: |
| Clean top-1 | 88.1% | 69.2% | 48.5% |
| Clean false corrections | 0.6% | 8.1% | 0.3% |
| Pronunciation top-1 / top-5 | 24.4% / 49.6% | — | — |
| Typo top-1 flagged $c$ | 61.2% | 51.7% | 3.8% |
| Correct given flag $r$ | 74.9% | 41.9% | 10.2% |
| Typo top-1 / top-5 | 48.0% / 66.2% | 22.9% / 33.3% | 0.5% / 1.7% |

The final syllable accounted for 3,001 / 4,447 full-pinyin typos. Earlier typos had 67.8% top-1 against a continuation threshold near 31%. Final-syllable accuracy of 38.5% implied belief near 23.8%, close to the 23.9% threshold. Mixed reached 22.9% against 28%. Initials had a negative threshold with similar costs for both actions in the simulation. Adding 0.1 observed false corrections per noticed typo reduced simulated continuation from 96% to 46% for earlier errors and from 18% to 2% for final ones.

Full-pinyin top-1 was 41%, 41%, 58% and 61% for adjacent keys, omissions, insertions and swaps. Top-1 / top-5 for dental vs retroflex initials, nasal finals, n–l and f–h was 29% / 65%, 34% / 62%, 0% / 1% and 1% / 2%. Fuzzy pinyin was off.

### 6.2 Matched words

Recomputed at 1% motor errors per key. Cells show top-1 / milliseconds. Use these matched groups to evaluate key savings because the headline modes cover different word sets.

| Syllables (words) | Full | Mixed | Initials | Initials break-even |
| --- | ---: | ---: | ---: | ---: |
| 2 (843) | 91.5% / 2,305 | 64.8% / 2,349 | 41.0% / 2,510 | 48.5% |
| 3 (310) | 96.1% / 2,952 | 71.3% / 2,424 | 51.0% / 2,454 | 27.7% |
| 4 (164) | 99.4% / 3,710 | 87.8% / 2,354 | 82.3% / 1,966 | 0% |

Two-syllable initials fell 7.5 percentage points short of break-even. Mixed was fastest for three syllables and initials for four. Longitudinal simulation and human studies can test whether these gains change spelling habits.

### 6.3 Held-out evaluation of correction policies

Six authors were used to minimize simulated time subject to no increase in false corrections in any mode. The other six supplied the held-out results below.

| Change | Result |
| --- | --- |
| Penalize Rime correction candidates by 8 for incomplete syllables, including its first choice | Mixed false corrections 7.8% → 1.4%, top-1 71.4% → 75.7%, score 71.5 → 73.8. Full score 86.7 → 86.6 |
| Lower minimum sentence-correction length from 4 to 2, require a margin of 12 to lead on short inputs | Short typo top-5 26.1% → 66.0%, clean top-1 held at 82.0%. Full score 87.3 |
| Add n–l, f–h, r–l and similar rewrites with penalty 0.5 and promotion margin 6 | n–l top-1 0% → 47.5%, f–h 2.6% → 39.5%. Full score 86.9 |
| All three | Full 86.7 → 87.4, mixed 71.5 → 73.8, initials held at 47.6. Full typo top-1 47.8% → 46.8%, top-5 66.8% → 79.2% |

Dropped keys in full pinyin can incur the mixed penalty. A new second candidate on short inputs requires per-key movement checks. Allowing final-character-only overrides gained about 0.3 points before false corrections erased the gain. Retuning penalties saved only 4–8 ms per word. Even perfect awareness detection from cadence was estimated to raise final-syllable hits from 38% to 43%. Native replay remains pending.

### 6.4 Engine comparison across all authors

| Engine | Full | Mixed | Initials | Full typo top-1 |
| --- | ---: | ---: | ---: | ---: |
| Vime baseline | 86.6 | 70.3 | 46.4 | 48.0% |
| Vime with all three | 87.3 | 72.8 | 46.4 | — |
| Vime Rime only | 81.2 | 62.7 | 38.9 | 23.3% |
| fcitx5 libime 1.1.18 mobile | 79.3 | 57.8 | 38.9 | 19.9% |
| fcitx5 libime desktop | 79.0 | 57.7 | 39.0 | 6.8% |
| Rime Ice | 79.6 | 57.8 | 37.4 | 6.5% |
| Luna Pinyin | 75.5 | 54.0 | 37.4 | 3.9% |

Comparison engines supplied raw candidate lists with no false-correction charge. fcitx5 received context while Rime comparators did not. Word-level replay misses libime sentence decoding. Rime Ice used Vime librime without Lua or a language model. Results apply to these configurations.

### 6.5 Can later context rescue earlier input?

420 / 800 cases completed. Single-word top-1 was 48.3%, and both words were correct after continuing in 54.0%. Restricting to pairs already correct on clean input gave 66.8% after continuation. Single-character words moved from 31.4% → 49.2%, final typos in longer words from 66.7% → 57.9% and omissions reached only 32.8% after continuation. The endpoints differ. Report first-word recovery and second-word damage separately on rerun.

Of 111 classified failures, 55 skipped correction, 46 placed the target at ranks 2–5 and 10 chose another correction. Check search coverage before changing ranking. Complete the remaining 380 and measure new false corrections on clean pairs.

## 7. Validation and parameter calibration

| Parameter | Starting value | Suggested sweep |
| --- | --- | --- |
| Key / interruption (ms) | 270 / 1,000 | 150, 200, 270, 350 / 0–2,000 |
| Motor / pronunciation errors per word / awareness | 5% / 1% / 60% | 2–10% / 0–5% / 30–90% |
| Ordinary / false-correction weights | 2 / 4 | 1, 2, 4 / 2, 4, 8 |
| Half-life / prior | 50 / (1,1) | 10, 50, 200, infinite / pessimistic, neutral, optimistic |
| Decision / mode temperature | 0.05 / 200 ms | 0.01–0.15 / 50–500 ms |
| Freeze window | 100 ms | 50–150 ms, paired by device, temperature and load |

1. **Verify the baseline.** Before replication, pin the evaluation code revision, model hash, author split, confirmation and retyping costs, pronunciation sampling and interval procedure. Reconcile section 6 first, then run native Vime replay for the three policies and remaining continuation samples.
2. **Record timing.** Keep anonymous trajectory and intent IDs, mode, error type and position, target rank, key and display timestamps, freeze events, confirmation, repair and outcome offline. Record device, model, search policy and memory. Publish aggregates only.
3. **Replay consecutive events.** Share sample order, initial trust and seeds across policies. Update chronologically and separate cold start from steady use. Resample paired complete trajectories by author or user, reporting intervals and ranking reversals across parameter sweeps. Check that zero delay recovers final accuracy, the three time gaps add up and the infinite-memory control reproduces the cumulative estimate in section 2.
4. **Calibrate with people.** With consent, measure awareness, continuation, backspacing, inspection and selection. Split fit and validation by user. Compare predicted and observed continuation frequencies, mode shares and completion times. Prioritize interruption, failure weights, half-life, visibility and movement costs. Report assumption ranges and corresponding scores until calibration.
5. **Evaluate deployment.** Within keyboard extension budgets for peak and retained memory, p95 latency, false corrections and system termination risk, compare completion time and keys per character, voluntary backspacing, timely arrival, effective top-1, top-5, recovery, harmful flips and long-run scores. Register device budgets first, check constraints and then compare completion time.

## 8. References

- [Mobile typing speed and posture](https://userinterfaces.aalto.fi/how-we-type-mobile/resources/how_we_type_mobile.pdf)
- [Trust after algorithm errors](https://faculty.wharton.upenn.edu/wp-content/uploads/2016/11/20-Dietvorst-Simmons-Massey-2015.pdf)
- [KNPTC Chinese pinyin typo correction](https://arxiv.org/abs/1805.00741)
- [Post-error slowing in typing](https://eprints.whiterose.ac.uk/85855/1/Kalfaoglu_Stafford_postprint.pdf)
- [Mobile keyboard finite-state decoding](https://arxiv.org/abs/1704.03987)

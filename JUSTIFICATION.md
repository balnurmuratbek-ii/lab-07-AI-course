# JUSTIFICATION — Three Routes to a Better Shop

## 1. What was held identical

In the notebook (`lab07_three_routes.ipynb`), the shop environment (`ShopParams`), the exact policy evaluator (`score_policy`), the three drivers (`run_order_up_to_sweep`, `run_value_iteration`, `run_q_learning`), and the comparison harness (`compare_strategies`) were supplied. I implemented the three core algorithmic components:

* `bellman_backup` (Part 2a): computes the one-step Bellman lookahead `Q[s, a] = R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]`.
* `epsilon_greedy` (Part 2b): selects a uniformly random legal action with probability `epsilon`, and the greedy legal action otherwise, masking illegal orders with `-inf`.
* `q_update` (Part 2b): performs the in-place temporal-difference update using the decaying step size `alpha` provided by the driver and treating the 100-day episode cutoff as truncation rather than termination.

Both supplied unit tests passed (`check_bellman_backup: all three tests passed` and `check_q_learning: all tests passed`). These checks verify the local mechanics—correct array shapes, legal-action masking, expected-value backup arithmetic, and single-step TD updates—but they do **not** guarantee global convergence speed, hyperparameter quality, or good performance under a tight day budget.

Across all three routes, the following were held strictly identical (visible in Parts 1, 3, and 4b):

* **Shop:** The Lecture 11.1 shop (`capacity=10`, `price=500`, `unit_cost=300`, `holding_cost=40`, `shortage_cost=100`, `start_stock=5`, mean demand `2.48` units/day), tested first at `order_fixed_cost=0` and then at `order_fixed_cost=100`.
* **Discount factor:** `gamma = 0.95`.
* **Scoring rule:** `score_policy`, which computes the exact expected discounted return from `start_stock = 5` in an endless shop (`horizon = None`), removing simulation noise from the final score.
* **Random seeds:** `SEEDS = tuple(range(10))` (ten identical seeds for every stochastic route).

What was **not** identical in Parts 3 and 4b was the **information and experience budget**: Value Iteration used `0` environment steps (`25,476` backups at `K = 0`; `25,146` backups at `K = 100`), the order-up-to sweep used `33,000` simulated days (`0` backups), and Q-learning used `100,000` experience days (`100,000` backups). Part 4c explicitly equalized the day budget between the sweep and Q-learning across `1,000`, `3,000`, `10,000`, `30,000`, and `100,000` days (with the sweep using a minimum of 2 episodes, or `2,200` days, at the smallest budget).

---

## 2. Why each route behaves as it does

* **Order-Up-To Sweep (Simulation Optimization over a Restricted Policy Class):**
  * *Principle:* Instead of searching over all possible state-to-action mappings, the sweep restricts attention to 11 single-parameter threshold rules ("always order up to level L") and evaluates them by Monte Carlo rollout.
  * *What the run confirmed:* At `K = 0`, an order-up-to rule is structurally optimal, so the sweep hits the exact optimum (`8,460.2` tenge, `0.0` regret across all 10 seeds) by picking level `4`. At `K = 100`, however, the fixed delivery fee makes frequent small orders expensive; the true optimum becomes an `(s, S)` policy ("order up to 5 when stock <= 2"). Because no single order-up-to rule can express a reorder trigger separate from the target level, the sweep is trapped at level `4` with a permanent structural regret of `352.1` tenge—even when given `99,000` days in Part 4c.
  * *Where it stops applying:* Whenever fixed ordering costs, bulk discounts, or multi-item constraints make the optimal policy non-threshold, the sweep suffers irreducible approximation error regardless of how many simulated days it receives.

* **Value Iteration (Model-Based Dynamic Programming & Bellman Optimality):**
  * *Principle:* Using the exact transition table `P(s' | s, a)` and expected rewards `R(s, a)`, Value Iteration repeatedly applies the Bellman optimality operator, which is a `gamma`-contraction (`gamma = 0.95 < 1`) guaranteed to converge to the unique optimal value function `V*` and optimal policy.
  * *What the run confirmed:* Value Iteration found the exact optimum in `0.03` seconds and `0` environment steps in both shops: `8,460.2` tenge (`386` sweeps, `25,476` backups) at `K = 0`, and `7,123.3` tenge (`25,146` backups) at `K = 100`. It effortlessly adapted to the delivery fee by switching to "order up to 5 when stock <= 2".
  * *Where it stops applying:* If the shop's demand distribution is unknown, non-stationary, or too large to represent as an explicit transition table (curse of dimensionality), Value Iteration cannot be run directly without first estimating or approximating the model.

* **Q-Learning (Model-Free Temporal-Difference Control):**
  * *Principle:* Q-learning estimates `Q*(s, a)` directly from sampled transitions `(s, a, r, s')` via off-policy TD backups, converging to the optimal policy without knowing `P` or `R` provided all state-action pairs are visited sufficiently often under a decaying step size.
  * *What the run confirmed:* Because Q-learning is not restricted to order-up-to rules, it learned the `(s, S)` structure at `K = 100` purely from experience, achieving a mean score of `7,041.5` tenge (mean regret `81.8`, with its best seed reaching the exact optimum `7,123.3` and even its worst seed `6,827.3` beating the sweep's `6,771.2`). However, because it learns from noisy single-day samples rather than expected backups, it required far more days (`100,000` steps) and showed seed-to-seed variance (`sd = 41.5` at `K = 0`; `sd = 86.7` at `K = 100`).
  * *Where it stops applying:* When experience is scarce or expensive (such as live days in a real shop), Q-learning's sample inefficiency dominates: at `1,000` days (`K = 100`), its mean regret was `844.1` tenge (worst seed `1,330.3`), far worse than the sweep's `370.9`.

---

## 3. What was measured

All measurements below use `gamma = 0.95`, exact endless-shop `score_policy` from `start_stock = 5`, and `SEEDS = 0..9`, with the driver's built-in `epsilon`-greedy exploration and decaying per-`(s, a)` step size `alpha`. Everything is reproducible by running `lab07_three_routes.ipynb` top to bottom.

### Baseline shop (`K = 0`, 10 seeds, Part 3)

* **Value Iteration:** mean `8,460.2`, sd `0.0`, regret `0.0` (`0` env steps, `25,476` backups, `0.03` s).
* **Order-up-to sweep:** mean `8,460.2`, sd `0.0`, min `8,460.2`, max `8,460.2`, regret `0.0` (`33,000` env steps, `0.58` s, picked level `4`).
* **Q-learning (`100,000` days):** mean `8,421.0`, sd `41.5`, min `8,341.5`, max `8,460.2`, regret `39.2` (`100,000` env steps, `3.93` s).

### Altered shop (`K = 100` tenge per delivery, 10 seeds, Part 4b)

I chose `FIXED_COST = 100` tenge from the Part 4a sweep because it is a realistic delivery fee—half of a single unit's `200`-tenge margin—yet already large enough to break the optimality of order-up-to rules cleanly: the optimal policy shifts to "order up to 5 when stock <= 2", creating a `352.1`-tenge regret gap (nearly 5% of the `7,123.3` optimum) without collapsing the shop's profitability the way `K = 400` does (where order-up-to drops to `1,704.2`).

* **Value Iteration:** mean `7,123.3`, sd `0.0`, regret `0.0` (`0` env steps, `25,146` backups, `0.03` s).
* **Order-up-to sweep:** mean `6,771.2`, sd `0.0`, min `6,771.2`, max `6,771.2`, regret `352.1` (`33,000` env steps, `0.66` s, picked level `4`).
* **Q-learning (`100,000` days):** mean `7,041.5`, sd `86.7`, min `6,827.3`, max `7,123.3`, regret `81.8` (`100,000` env steps, `3.68` s).

### Equal-days comparison at `K = 100` (10 seeds, Part 4c)

| Days budget | Q-learning regret mean (sd / max) | Sweep regret mean (max) | Sweep days used |
| :--- | :--- | :--- | :--- |
| `1,000` | `844.1` (`339.8` / `1,330.3`) | `370.9` (`540.3`) | `2,200` (2 ep) |
| `3,000` | `330.4` (`286.2` / `905.5`) | `370.9` (`540.3`) | `2,200` (2 ep) |
| `10,000` | `136.0` (`152.5` / `490.8`) | `370.9` (`540.3`) | `9,900` (9 ep) |
| `30,000` | `81.1` (`64.5` / `233.2`) | `352.1` (`352.1`) | `29,700` (27 ep) |
| `100,000` | `81.8` (`86.7` / `296.0`) | `352.1` (`352.1`) | `99,000` (90 ep) |

**Why regret and why the same seeds?** With fixed ordering costs, total discounted scores can become negative (as level `0` already is at `-2,221.6` even when `K = 0`), making percentage comparisons meaningless; regret (`optimum - score`, in tenge) measures exact economic loss relative to the best possible policy. Using the same ten seeds (`0..9`) ensures that differences between routes reflect the algorithms rather than lucky or unlucky random demand sequences.

---

## 4. The choice, and what would reverse it

**Recommendation:** I recommend **Value Iteration** for a **shop manager who has (or can estimate from sales records) the daily demand distribution and cost parameters**, and for whom **live trial-and-error days are expensive**.

**Why it wins:**
* Against **Order-up-to sweep**, Value Iteration eliminates the `352.1`-tenge structural regret at `K = 100` (and up to `2,864.5` tenge at `K = 400`), uses `0` simulated days instead of `33,000`, and runs in `0.03` seconds instead of `0.66` seconds.
* Against **Q-learning**, Value Iteration achieves `0.0` regret with `0.0` variance instead of `81.8` mean regret (`sd = 86.7`) at `K = 100`, and avoids needing `10,000` to `100,000` days of experience—`10,000` days is over 27 years of real shop operation, making live Q-learning completely impractical when one day of experience costs a real calendar day.

**Conditions that would reverse the recommendation:**
* **No transition table, but a fast simulator is available (days are cheap):** If the manager cannot write down `P(s' | s, a)` explicitly (e.g., complex supply-chain logic inside a black-box simulator) and faces a delivery fee (`K = 100`), choose **Q-learning** with at least `10,000–30,000` simulated days. At `10,000` days, Q-learning's mean regret (`136.0`) and worst-case regret (`490.8`) both beat the sweep (`370.9` mean, `540.3` max); at `30,000` days, Q-learning reaches `81.1` mean regret vs. the sweep's `352.1`.
* **No transition table, very small day budget (`<= 1,000` days) or no delivery fee (`K = 0`):** Choose **Order-up-to sweep**. At `K = 0`, it matches Value Iteration (`0.0` regret) and beats Q-learning (`39.2` regret). At `K = 100` with only `1,000` days, it beats Q-learning by `473.2` tenge on average (`370.9` vs. `844.1`) and avoids Q-learning's `1,330.3`-tenge worst-case loss.

---

## 5. What this comparison cannot settle

This experiment only tests **one synthetic shop** (`capacity = 10`, stationary demand) across **two fee levels** (`K = 0` and `K = 100`), **ten random seeds**, and **one fixed set of Q-learning hyperparameters** (the driver's `alpha` decay and `epsilon` schedule). Several important things remain unsettled:

* **Noise at the crossover point:** At `3,000` days (`K = 100`), Q-learning's mean regret (`330.4`) is lower than the sweep's (`370.9`), but the difference (`40.5` tenge) is much smaller than Q-learning's standard deviation (`286.2`), and Q-learning's worst seed (`905.5`) is far worse than the sweep's (`540.3`). Similarly, the difference between `30,000` and `100,000` days for Q-learning (`81.1` vs. `81.8`) is well within seed noise (`sd = 64.5` and `86.7`).
* **Model error in real shops:** Here Value Iteration was given the **exact** true transition table. In a real shop, the transition table must be estimated from finite historical data; if demand estimates are biased or non-stationary, Value Iteration's advantage would shrink.
* **Untested alternatives:** We did not test a two-parameter `(s, S)` sweep (which would likely close the `352.1`-tenge gap at `K = 100` with far fewer days than Q-learning) or tuned Q-learning schedules.

To make the ranking more reliable, the next step would be to run 50+ seeds around the `3,000–10,000` day crossover, test Value Iteration with an *estimated* transition table learned from limited historical days, and compare against a two-parameter `(s, S)` sweep. This tempers Section 4's claim: Value Iteration is clearly best when the model is accurate, and Q-learning clearly beats the single-parameter sweep at `10,000+` simulated days, but the exact crossover near `3,000` days is too noisy to treat as a sharp threshold.

---

## 6. AI-use declaration

I used Gemini as a writing and translation assistant during this assignment. Specifically, I used it to translate the assignment instructions and template prompts between Russian, Kazakh, and English to make sure I understood every rubric requirement, to help structure and format `DECOMPOSITION.md` in clean Markdown before touching the notebook, and to help organize my `JUSTIFICATION.md` write-up based strictly on the outputs printed by my own notebook.

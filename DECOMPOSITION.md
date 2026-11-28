# DECOMPOSITION — Three Routes to a Better Shop

## 1. The subproblems

The task is divided into six distinct, non-overlapping subproblems:

1. **Shop Model & Configuration:** Defines the synthetic shop environment, including the inventory states, legal ordering actions, demand distribution, costs, delivery fee, and discount factor.
2. **Route 1 — Order-Up-To Sweep:** Evaluates a range of order-up-to target levels by running shop simulations and selects the target level with the highest simulated score.
3. **Route 2 — Value Iteration:** Uses the shop's exact transition probabilities and rewards to iteratively compute state values via Bellman optimality backups and extract the optimal ordering policy.
4. **Route 3 — Q-Learning:** Learns action values and derives an ordering policy solely from sequential daily experience with the shop, without reading the transition table.
5. **Shared Scoring & Controlled Experiments:** Scores all three policies under one identical evaluation rule (same shop, discount factor, and ten fixed seeds), then repeats the full comparison under two controlled changes: a modified delivery fee and an equal budget of experience days.
6. **Written Justification (`JUSTIFICATION.md`):** Combines the recorded experimental numbers with the underlying computational principles of each route to recommend a method for a specific shop manager, including reversal conditions, limits, and the AI-use declaration.

**Completeness and non-overlap:** A reader can verify completeness by tracing every phrase of the task directly to one subproblem: defining the shop (1), obtaining three policies (2–4), scoring by one rule and testing condition/budget changes (5), and recommending one route in writing (6). No two subproblems overlap: each route produces only a policy, while scoring and experimental variations are isolated in subproblem 5.

**Why not a smaller set?** Merging Routes 1–3 into a single "Policy Generator" subproblem would obscure the core point of the assignment—that each route relies on a different level of knowledge about the shop (simulator, transition table, or raw experience). Separating policy generation (2–4) from evaluation (5) guarantees that all three routes are judged by the exact same yardstick.

---

## 2. Inputs, outputs and data flow

| Subproblem | Inputs (name, type/shape) | Outputs (name, type/shape) |
| :--- | :--- | :--- |
| **1. Shop Model** | `shop_config` (`dict`: `S`, `A`, prices, `delivery_fee`, `gamma`) | `shop_sim`, `transition_table` `(S, A, S)`, `reward_table` `(S, A)`, `legal_actions` |
| **2. Order-Up-To Sweep** | `shop_sim`, `candidate_targets` (`list[int]`), `gamma`, `train_seeds`, `day_budget` | `policy_sweep` `(S,)`, `best_target` (`int`) |
| **3. Value Iteration** | `transition_table`, `reward_table`, `gamma`, `tolerance`, `max_iterations` | `policy_vi` `(S,)`, `value_function` `(S,)`, `converged` (`bool`) |
| **4. Q-Learning** | `shop_sim` (step only), `gamma`, `alpha`, `epsilon_schedule`, `num_days`, `train_seeds` | `policy_ql` `(S,)`, `q_table` `(S, A)` |
| **5. Scoring & Experiments** | `policy_sweep`, `policy_vi`, `policy_ql`, `shop_sim`, `gamma`, `eval_seeds` (len 10), `alt_delivery_fee`, `equal_day_budget` | `results.json` (mean and per-seed scores across all conditions) |
| **6. Written Justification** | `results.json`, algorithmic principles of Routes 1–3 | `JUSTIFICATION.md` (recommendation + AI-use declaration) |

### Invalid input and failure handling

* **Shop Model (1):** Raise `ValueError` for negative prices/fees, `gamma` outside `[0, 1)`, or transition rows that do not sum to `1.0`.
* **Order-Up-To Sweep (2):** Raise `ValueError` if `candidate_targets` is empty; clip any order outside `legal_actions[s]` to the nearest legal action.
* **Value Iteration (3):** If the maximum Bellman update stays above `tolerance` after `max_iterations`, set `converged = False`, log a warning, and return the greedy policy from the final `value_function`.
* **Q-Learning (4):** Restrict action selection and `argmax` strictly to `legal_actions[s]`. Raise `RuntimeError` immediately if `q_table` contains `NaN` or `Inf`.
* **Scoring & Experiments (5):** Verify every policy has shape `(S,)` and only legal actions before scoring; if a route fails or returns an illegal policy, record the failure explicitly rather than reusing baseline results.
* **Written Justification (6):** Cross-check every reported number against `results.json`; if seed variance makes two routes indistinguishable, state that the result is inconclusive.

### Data flow

1. **Shop Model (1)** builds `shop_sim`, `transition_table`, `reward_table`, and `legal_actions`.
2. **Routes 1, 2, and 3 (2, 3, 4)** run independently using only their allowed outputs from (1), producing `policy_sweep`, `policy_vi`, and `policy_ql`.
3. **Scoring & Experiments (5)** scores all three policies on `shop_sim` using the ten fixed `eval_seeds`, then repeats steps 1–2 under `alt_delivery_fee` and under `equal_day_budget`, writing all outputs to `results.json`.
4. **Written Justification (6)** reads `results.json` to produce `JUSTIFICATION.md`.

Because every subproblem has explicit typed inputs, outputs, and error checks, any single subproblem can be implemented and tested in isolation without inspecting the code of the others.

---

## 3. Constraints, assumptions and the reason for the split

### Constraints

* **Strict information isolation:**
  * Route 1 (Sweep) may call `shop_sim` only; it must not read `transition_table`.
  * Route 2 (Value Iteration) uses `transition_table` and `reward_table` directly.
  * Route 3 (Q-Learning) may observe only daily transitions `(state, action, reward, next_state)` from `shop_sim`; it must not access `transition_table` or demand probabilities.
* **Shared evaluation invariants:** All three routes must be compared on the same shop, with the same `gamma`, the same scoring rule, and the same ten `eval_seeds`.
* **Reporting constraint:** Every number cited in `JUSTIFICATION.md` must come directly from the notebook's own outputs (`results.json`).

### Assumptions

* **Stationary Markov dynamics (Subproblems 1, 3, 4):** Daily demand follows a fixed probability distribution that does not change over time, so current inventory alone captures the state.
* **Small discrete state-action space (Subproblems 1, 3, 4):** Inventory and order sizes are finite integers small enough for exact tabular Value Iteration and tabular Q-Learning.
* **Order-up-to structure (Subproblem 2):** A single threshold policy is assumed to be competitive for inventory control (which is strong without fixed ordering fees, but weakens when a delivery fee rewards infrequent bulk orders).
* **Sufficient evaluation sample (Subproblem 5):** Ten fixed seeds provide a reliable estimate of relative policy quality.
* **Sufficient exploration (Subproblem 4):** Q-learning's exploration schedule and learning rate allow it to visit relevant state-action pairs within the available days.

### Reason for this split & rejected alternative

**Rejected alternative:** Splitting the task **by experiment**—creating three subproblems: *Baseline Run*, *Delivery-Fee Run*, and *Equal-Days Run*, where each subproblem runs all three routes and scores them.

**Why it was rejected:** Splitting by experiment duplicates the code and logic of all three routes and the scorer three times. That increases the risk of accidental mismatches (such as different seeds or slightly altered update rules between runs) and hides the conceptual distinction between simulation search, model-based planning, and model-free learning. Splitting by **functional role** keeps one single scoring rule and cleanly enforces each route's information constraints.

### Most damaging assumption if wrong

If the **stationary Markov assumption** were wrong (for example, if real demand had strong trends, seasonality, or day-of-week cycles not captured in the state), **Value Iteration** would suffer most in a real shop because its fixed transition table would become outdated and systematically wrong, invalidating the comparison's practical recommendation. Within the synthetic benchmark itself, if the **adequate exploration assumption for Q-learning** fails under the equal-days budget, Q-learning will underperform due to poor tuning rather than an inherent weakness of model-free learning.

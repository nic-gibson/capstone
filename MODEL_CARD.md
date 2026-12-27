## Model card: Bayesian optimisation of eight black-box functions

This card describes the optimisation approach used in my capstone project for the Imperial College Business School Machine Learning & AI programme. It covers the ten rounds submitted up to 21 December 2026. The results of round ten had not been received at the time of writing. The data is described separately in [DATASHEET.md](DATASHEET.md).

### Overview

- **Name:** Per-function Gaussian process Bayesian optimiser
- **Version:** Round 10 (December 2026)
- **Type:** Sequential optimisation, using a Gaussian process (GP) model and an acquisition function that chooses the next query
- **Developer:** [Nic Gibson](mailto:nic.gibson@redis.com)
- **Code:** <https://github.com/nic-gibson/capstone> (BSD 3-Clause License)
- **Input:** previous results for one function with 2 to 8 inputs, each between 0 and 1
- **Output:** the next point to evaluate, with the GP's predicted value and uncertainty

This is a decision-support tool, not a fully automatic optimiser. I review each proposal and sometimes replace it with a controlled test.

### Intended use

#### Suitable for

- Maximising a function that is expensive to evaluate, has no known formula, and has a few continuous inputs with known limits.
- Choosing one query at a time from a small dataset (19 to 49 results per function here).
- Teaching, and reviewing how optimisation decisions were made.

#### Not suitable for

- Proving that a global maximum has been found.
- Predicting a function's value far from the sampled points.
- Unattended use, or safety-critical decisions.
- Functions with sudden jumps, categorical inputs or many more dimensions, none of which I have tested.
- Direct reuse of the settings on another problem. They were tuned to each function.

### Details

#### The model

- One separate GP is fitted per function, using BoTorch and GPyTorch.
- It uses a Matérn 5/2 kernel with a separate length-scale for each input, plus a fitted noise term.
- Inputs are normalised and outputs standardised within the model.
- **Function 1** is modelled as `log10|y|`, because its raw outputs are too extreme. This ignores the sign of `y`.

#### How the next query is chosen

1. Refit th e GP with the latest result and check it.
2. Compare the proposals from different acquisition functions and exploration settings (`kappa`).
3. As a rule, use the largest `kappa` whose predicted value still beats the current best.
4. If none does, use the setting that loses least, or run a one-axis test. This changes one input and holds the others at the best point.
5. Check that the proposal is within range, and whether it relies on extrapolation.

#### How the strategy developed across rounds

| Rounds | Approach |
|---|---|
| 1 to 3 | A mix of acquisition functions, with a search area that wrongly extended beyond 1 |
| 4 to 6 | Search limited to 0 to 1. Mostly upper confidence bound (UCB), with settings chosen per function |
| 7 to 10 | Mostly local refinement, with more one-axis tests as predicted gains shrank |

### Round ten

| Function | Approach | Reason |
|---:|---|---|
| 1 | UCB, `kappa` = 1.0 | Reduced from 2.0 to stay clear of a sudden jump in proposals |
| 2 | UCB, `kappa` = 0 | No setting predicted a gain |
| 3 | UCB, `kappa` = 0.25, `x1` held | The extra gain predicted at 0.5 was smaller than the noise |
| 4 | One-axis test of `x0` | The model predicted a loss, and `x1` had proved roughly flat |
| 5 | One-axis test of `x2` | To confirm that the best point is at the corner |
| 6 | UCB, `kappa` = 0 | No setting predicted a gain |
| 7 | UCB, `kappa` = 1.0, `x2` held | Three new bests in a row, and a gain was still predicted |
| 8 | One-axis test of `x7` | To check the peak the model now predicts at 0.459 |

With `kappa` = 0, UCB follows the predicted value alone and does no deliberate exploration.

### Performance

#### Optimisation results

These are the best valid results after nine evaluated rounds. "Valid" means that every input is between 0 and 1.

| Function | Inputs | Best initial `y` | Best `y` so far | Round found |
|---:|---:|---:|---:|---:|
| 1 | 2 | 7.7e-16 | 1.825 | 7 |
| 2 | 2 | 0.611 | 0.723 | 8 |
| 3 | 3 | -0.0348 | -0.0060 | 8 |
| 4 | 4 | -4.026 | 0.564 | 8 |
| 5 | 4 | 1,088.9 | 8,662.5 | 8 |
| 6 | 5 | -0.714 | -0.195 | 7 |
| 7 | 6 | 1.365 | 2.463 | 9 |
| 8 | 8 | 9.598 | 9.998 | 8 |

- Every function has improved on its initial best.
- In round nine, only function 7 set a new best.
- The true maxima are unknown, so I can't say how close these are to the best possible values.
- I had no baseline, such as random search, so I can't show how much of the improvement is due to the method.

#### Model accuracy

I used two checks:

- **Leave-one-out:** predict each result from all the others. R² of 1 is perfect, and 0 is no better than predicting the average.
- **Predicting ahead:** predict each of the last six queries using only the results available before it, with the round ten model setup.

"Within 2 SD" counts the results that fell within two of the model's standard deviations of its prediction. For a well-calibrated model, this would be about 95%.

| Function | Leave-one-out R² | Pairs ranked correctly | Leave-one-out within 2 SD | Predicting ahead within 2 SD |
|---:|---:|---:|---:|---:|
| 1 (`log10\|y\|`) | 0.86 | 95% | 17 of 19 | 6 of 6 |
| 2 | 0.64 | 74% | 13 of 19 | 2 of 6 |
| 3 | 0.06 | 72% | 20 of 24 | 4 of 6 |
| 4 | 0.99 | 96% | 34 of 38 | 3 of 6 |
| 5 | 0.93 | 76% | 20 of 26 | 1 of 6 |
| 6 | 0.81 | 90% | 24 of 29 | 4 of 6 |
| 7 | 0.94 | 85% | 38 of 39 | 2 of 6 |
| 8 | >0.99 | 99% | 49 of 49 | 5 of 6 |
| **Total** | | | **215 of 243 (88%)** | **27 of 48 (56%)** |

- **The model is overconfident about new points.** Only 56% of the recent queries fell within 2 SD, so its stated uncertainty should not be taken at face value.
- **A high R² can mislead.** It mostly reflects large differences between distant points. Function 4 scores 0.99, yet its model underestimates the area around the best point.
- **Function 3's model is weak.** It ranks points better than chance but predicts their values poorly.

### Assumptions and limitations

#### Assumptions

- Each function is smooth enough for a GP to predict between sampled points.
- Inputs that the model calls irrelevant can be held fixed. This was wrong for function 5, where moving `x1` changed the result by 44%.
- The functions do not change between rounds.

#### Limitations

- **Local or global maximum:** with one query per round, I can't tell them apart. "Converged" only means that the model sees no further gain nearby.
- **Narrow peaks can be missed.** Function 1's peak is about 0.018 wide, while its model's length-scales are about 0.68.
- **Clustered data:** the model chooses the points it then learns from, so early beliefs can reinforce themselves.
- **Sparse coverage:** this is worst in high dimensions. Function 8 has 49 results across eight inputs.
- **Untested inputs:** function 7's `x2` has been 0.247 in every query since the first.
- **Noise:** some improvements may not be real. Function 2's new best beat the old one by 0.025, but near-identical points vary by about 0.05.
- **Human judgement:** I chose when to test and when to follow the model, so another person might have made different choices.

#### Ethical considerations and transparency

- The data contains no personal or sensitive information, and the functions' real meaning, if any, is unknown. The direct risk of harm is low.
- The main risk is overclaiming: presenting the best result found as the true maximum, or trusting the model's uncertainty too much.
- In a real setting, such as drug testing or engineering, proposals would need expert review and safety limits. In this project, early queries went outside the valid range and still returned plausible-looking numbers.
- **Reproducibility:** the data, code, fixed random seeds, locked dependencies and reasoning for each round are in the repository. Reproducing the decisions also requires the manual choices, which are recorded in the notebooks and the README.
- **AI assistance:** I used Claude, an AI assistant, to help build the testing tools, suggest test approaches and draft this documentation.

### Maintenance

- I maintain the project and update it each round while it is running. There is no commitment to maintain it afterwards.
- Questions and corrections can be raised as issues on the GitHub repository.
- This card should be updated when the round ten results arrive.

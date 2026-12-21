# Capstone Project - Imperial College Business School Machine Learning & AI

## Overview



This is a black box optimisation project using Bayesian Optimisation.  There are eight functions to be processed with increasing dimensionality  (running from two to 8). The purpose is to optimise a Gaussian Processor in order to emulate the behaviour of the hidden function as closely as possible. 

Bayesian Optimisation is useful in both the machine learning and physical worlds. It is useful when it is expensive to carry out the real operation (a function call or a real world activity such as biological testing). In a SAAS environment this can be useful when identifying optimal configurations for cloud infrastructure/software as measuring the effectiveness of infrastructure would normally require creation and configuration of that infrastructure which is a costly process.

## Inputs & Outputs

At the starting point, we received a certain number of inputs to and outputs from the hidden functions (see below). Every output is a single scalar. Inputs are constrained to be in the range [0, 1]. The initial datasets contained between ten and forty input and output points

| Function No | Degree | Initial Points |
| ----------: | -----: | -------------: |
| 1 | 2 | 10 |
| 2 | 2 | 10 | 
| 3 | 3 | 15 | 
| 4 | 4 | 30 | 
| 5 | 4 | 20 |
| 6 | 5 | 20 |
| 7 |	6 |	30 |
| 8 |	8 |	40 |

## Challenge Objectives

This is a maximisation problem so the objective is to maximise each of the 8 hidden functions. The task is constrained by the lack of information on the nature of the functions. The task starts with a certain number of initial points supplied and, each week, the y value from a proposed Xn values can be requested - once per week. Each function may have entirely different features and some may be much more noisy than others. In the higher order functions (6, 7 and 8) the provided set of initial values provides a very small proportion of the total volume of the problem space. The only known constraint on the Xn values is that they are all between 0.0 and 1.0

## Technical Approach 

Rather than choosing a single approach, I built multiple acquisition functions and set of tools designed to test those. I built the following acquisition functions

* UCB 
* maximum variance
* pure exploit using just the mean 
* probability of improvement
* expected improvement

I use the initial data to experiment and identify potentially useful acquisition functions. I built tools to use the initial data as training and validation sets and compared each functions performance. I followed a similar approach with the values of hyperparameters (_xi_ and _kappa_). Each week I review the acquisition functions and their hyperparameters to determine if either needs to be changed. At each stage I've used some visulation tools and leave one out evalution to test if I'm still following the right approach to whether exploitation or exploration is required. 




## Week 1 Summary (see notebook for more detail)

* Function 1: ucb with kappa=5.0 and padded bounds. result was y = -3.77e-115.
* Function 2: ucb, kappa=5.0. proposal had x1=1.0505, outside the unit cube.
* Function 3: pi with xi=0.01. proposal returned y = -0.0564, worse than initial best
* Function 4: pi. proposal sat on a bound in every coordinate, including two negative ones.
* Function 5: pi. proposal was outside the cube on x2 and x3.
* Function 6: pi. result of -0.512 was the best so far.
* Function 7: pi. proposal had a negative x4 and returned y = 0.000309, the worst of 31 points.
* Function 8: pi. result was 9.928, 

## Week 2 Summary

Split codebase into multiple modules. Added some visualisation. Worked on
building a testing framework that functioned better. 

* Week 1: ucb with kappa=5.0 and padded bounds. First result was y = -3.77e-115.
* Week 2: Own notebook with KAPPA=3.0 on a linearly rescaled y. Added the backtest, LOO and kappa comparison.
* Week 3: Target changed to log10|y|, floored at -130. LOO R² went from -0.56 to +0.68. Bounds moved to the observed box. Added the hull check.
* Week 4: Added upper_limit=1.0. The mode switch moved from kappa 8→10 to 3→4, and KAPPA=3.0 was kept as the last usable step. Moved to the CSV store.
* Week 5: KAPPA dropped to 2.0 because kappa=3 hit the box corner. The proposal gave y = +0.031, the new incumbent.
* Week 6: The mode switch moved to 2.6→2.7, so KAPPA is 2.5. Added theAdded `grid_search.py`, an exhaustive grid search of the surrogate with a 3D surface plot, for the 2D functions. `bayes_tools` now runs GP fitting on the GPU when one is available.

* Function 1: Week 9 returned +0.116, below the 1.82 incumbent. The data near the incumbent fits a single narrow bump (σ ≈ 0.018) almost exactly, and a grid search of the surrogate finds one maximum. The mode switch moved out to kappa 3→4, so KAPPA stays at 2.0. The proposal is [0.621380, 0.639546].
* Function 2: The x1 probe returned 0.7227, a new incumbent, but only 0.025 above the old one. Near-identical points at the old x1 varied by about 0.05, so this may not be a real improvement. x1's length-scale came off the pin (3.69), so it is no longer held. The probe value had been left set and re-proposed last week's point, so this week is a second x1 probe at [0.705426, 0], where the GP predicts 0.682 ± 0.049.
* Function 3: Week 9 returned -0.00598, a new incumbent, and x1's length-scale pinned at 10.0. The search was putting x1 on the box edge outside the hull, so pinned axes are now held at the incumbent. The proposal is [0.525058, 0.748332, 0.432094]. The predicted gain of +0.0013 is smaller than the GP's estimate of measurement noise( `gp.noise_level`). This region looks close to converged.
  ACKNOWLEDGE_SIGN_RISK gate.

## Week 3 Summary

* Function 1: Target changed to log10|y|, floored at -130. LOO R² went from -0.56 to +0.68. Bounds moved to the observed box. Added the hull check.
* Function 2: Switched to ucb with KAPPA=1.0. Added the paired-regret verdict and a sweep showing a mode switch between kappa 2 and 3.
* Function 3: Refactor only. Added fitting(). Acquisition unchanged.
* Function 4: Same approach. The result was +0.157, the first positive y.
* Function 5: Same approach. The proposal landed exactly on the padded bound at x2 = 1.670022.
* Function 6: Code unchanged. The result of -0.386 was a new best.
* Function 7: Code changes only. Result 1.3271.
* Function 8: No change to approach. The proposal had three coordinates on the 0.0 floor.

## Week 4 Summary

* Function 1: Added upper_limit=1.0. The mode switch moved from kappa 8→10 to 3→4, and KAPPA=3.0 was kept as the last usable step. Moved to the CSV store.
* Function 2: Added upper_limit=1.0. x1's length-scale pinned, so kappa 0 to 2 hit the x1=0 floor. KAPPA=3.0 was tried then reverted. The fix was to hold x1 and scan x0.
* Function 3: Gap-to-length-scale ratio fell from 1.35 to 0.90, so switched to ucb with kappa=1.0. Added upper_limit=1.0.
* Function 4: Added EXCLUDE_FROM_FIT = [0] to drop the -215 point from the fit. Length-scales halved, and the UCB mode switch moved to kappa 1.5 to 2. Moved to the CSV store.
* Function 5: The 6-dp rounding tripped the bounds check, which exposed the [0,1] domain. Bounds rebuilt and the three out-of-domain points excluded from the fit. x0 and x1 held, x2 and x3 searched. Moved to the CSV store.
* Function 6: Added upper_limit=1.0 and the predicted-gain rule, giving KAPPA=0.25. x4 is monotone, so floor contact is expected.
* Function 7: Switched to exploit over the same four axes, because no kappa predicted a gain. Bounds became the true domain. Result 1.4341, a new best.
* Function 8: Bounds became [0,1]. The x4 confound was identified (all three collected points share x4 = 0.586936), so the proposal moves x4 alone to 1.0. Moved to the CSV store.

## Week 5 Summary

Modified my approach to storing weekly data and added the weekly_data directory. All functions now write their proposals to `weekly_data/functionX/input.csv`. On receipt of evaluation this must be saved to output.txt and the `record_results.py` function run. That will write the Y data received to `weekly_data/functionX/output.csv`. Functions now read both the provided data from `initial_data` and the weekly data from `weekly_data`.

* Function 1: KAPPA dropped to 2.0 because kappa=3 hit the box corner. The proposal gave y = +0.031, the new incumbent.
* Function 2: Moved to the CSV store. No change to approach.
* Function 3: KAPPA dropped to 0.5 because 1.0 now performed worse. Added the pairwise scatter plot.
* Function 4: Documentation edits only.
* Function 5: The in-domain result of 2917.48 became the incumbent. A frozen-axis confound was flagged, so the proposal is a test with x0 set to 0.
* Function 6: Switched to max_variance because no kappa above 0 beat the incumbent. The corner proposal [0,0,0,0,0] returned -2.308.
* Function 7: Back to ucb with KAPPA=0.5, as the predicted-gain rule had changed. Result 1.4353.
* Function 8: The x4 test resolved the confound as an artefact. x4 came off the held list and kappa rose to 0.5. The first acquisition-driven proposal in three weeks gave 9.996, a new incumbent.

## Week 6 Summary

** Accidentally committed the code for this week on the week 5 branch already **

* Function 1: The mode switch moved to 2.6→2.7, so KAPPA is 2.5. Added the ACKNOWLEDGE_SIGN_RISK gate.
* Function 2: x1's length-scale came off the pin (about 7.8), but x1 stays held. The proposal is [0.705426, 0.926564].
* Function 3: KAPPA set to 0.35, a deliberate bet against the backtest favouring exploit. Freeing x1 was tested and failed the hull check, so x1 stays held.
* Function 4: Added the pairwise scatter plot. exploit unchanged.
* Function 5: No notebook change. The x0 = 0 test returned 2908.35, which suggests x0 is flat (inferred).
* Function 6: max_variance kept. The proposal is [1, 0, 1, 0, 1]. The notebook's header text is stale.
* Function 7: x1 released, with its length-scale at 2.14. Only x2 stays held. The proposal sits on the x0 lower bound, which is expected for a monotone axis.
* Function 8: Notebook code unchanged. kappa stays at 0.5 with a thin predicted gain. x7 is still held and flagged as confounded.

## Week 7 Summary

Migrated codebase to BoTorch - allowed me to remove a lot of custom code. 

* Function 1: Unclear if the acquisition function has locked onto a local maximum. Exploring further into the volume.
* Function 2: Switched from ucb with KAPPA=1.0 to exploit (KAPPA=0.0). Every kappa up to 1 proposes the same x0 (within 0.0003) and none predicts a gain, so 0 loses least. Exploit also beats kappa=1 in the backtest.
* Function 3: KAPPA set to 0.25, since only kappa ≤ 0.5 predicts a gain and 0.25 has the wider margin; EI and PI were tried and no better. All three length-scales are now live, so the x2-only search is stale but not yet removed.
* Function 4: exploit unchanged, as only kappa <= 0.25 predicts a gain. The last result (0.440) fell below the 0.549 incumbent and the GP is overconfident near the peak, so it looks converged.
* Function 5: The week-7 probe (x1 = 0) returned 1623 against the 2917 incumbent, so x1 matters while x0 is flat. Held axes are now chosen by GP mean-variation rather than length-scale, so only x0 is held, and every kappa proposes [0.224189, 1, 1, 1].
* Function 6: Switched from max_variance back to ucb with KAPPA=0.25. The two corner probes returned -2.308 and -2.883, the worst values on record, so there is no second peak there. With them in the fit every kappa up to 0.75 predicts a gain again. 0.25 was chosen over 0.75 because week 5 missed its prediction by about the size of the smaller gains.
* Function 7: Week 7 returned 1.829, a new incumbent and a 14 sigma surprise. x1's length-scale came off the pin (10.0 to 0.61), so my earlier decision verdict on x1 was wrong. Only x2 is held now, and KAPPA rose to 1.0, the largest kappa with a predicted gain.
* Function 8: KAPPA lowered from 0.5 to 0.25. Predicted gains have shrunk each week and week 7 came in 0.017 below the incumbent, and the backtest puts kappa=0.5 2.8 s.e. behind exploit. x4's length-scale is pinned again, so x4 is held alongside x7.

## Week 8 Summary

* Function 1: Week 8 returned y = +1.82, about 60x the previous best, and the new incumbent. The mode switch is still at 2.6→2.7, so KAPPA dropped from 2.5 to 2.0 for margin. The proposal is [0.632158, 0.596840]. The planned ring probe was never submitted and needs re-centring on the new incumbent.
* Function 2: The exploit proposal repeated last week's point exactly, and the five best points all share x1 = 0.926564, a frozen-axis confound. Replaced it with a one-axis x1 probe: x0 held at 0.705426, x1 moved to 0.337. The GP is flat along x1 and predicts 0.619 ± 0.028.
* Function 3: Week 8 returned -0.0185, below the incumbent. No axis is pinned, so the one-axis search was dropped and the proposal is the unconstrained ucb point at KAPPA=0.25, [0.492075, 0.748332, 0.453624]. It predicts a gain of +0.024, where the restricted search predicted a loss.
* Function 4: Week 8 returned 0.290, the second exploit step in a row below the 0.549 incumbent. Replaced exploit with a one-axis x2 probe: x2 moves from 0.354 to 0.358, the peak of a parabola through weeks 4-6. The GP predicts 0.454 there and the parabola 0.555, so the result separates them.
* Function 5: Moving x1 to 1 returned 4451.7, a new incumbent. Every kappa then proposes the incumbent itself, so this week is a one-axis x0 probe at [1, 1, 1, 1]. x0 = 1 has never been tested, and the GP predicts 4457.6 ± 88.
* Function 6: Week 8 returned -0.195, a new best. No change. The proposal moves x2 to the 1.0 edge, but holding x2 at the incumbent turns the predicted gain of +0.067 into a loss of -0.018, so the edge proposal stands.
* Function 7: Week 8 returned 1.266, below the 1.829 incumbent. KAPPA dropped from 1.0 to 0.5, the largest kappa that still predicts a gain (+0.012).
* Function 8: No change needed. Week 8 returned 9.9966, a new best by 0.001, and kappa=0.25 is still the largest with a predicted gain. x7 is still frozen, but freeing it adds only +0.001 of predicted gain, so it is not tested yet.

## Week 9 Summary

Added `grid_search.py`, an exhaustive grid search of the surrogate with a 3D surface plot, for the 2D functions. `bayes_tools` now runs GP fitting on the GPU when one is available.

* Function 1: Week 9 returned +0.116, below the 1.82 incumbent. The data near the incumbent fits a single narrow bump (σ ≈ 0.018) almost exactly, and a grid search of the surrogate finds one maximum. The mode switch moved out to kappa 3→4, so KAPPA stays at 2.0. The proposal is [0.621380, 0.639546].
* Function 2: The x1 probe returned 0.7227, a new incumbent, but only 0.025 above the old one. Near-identical points at the old x1 varied by about 0.05, so this may not be a real improvement. x1's length-scale came off the pin (3.69), so it is no longer held. The probe value had been left set and re-proposed last week's point, so this week is a second x1 probe at [0.705426, 0], where the GP predicts 0.682 ± 0.049.
* Function 3: Week 9 returned -0.00598, a new incumbent, and x1's length-scale pinned at 10.0. The search was putting x1 on the box edge outside the hull, so pinned axes are now held at the incumbent. The proposal is [0.525058, 0.748332, 0.432094]. The predicted gain of +0.0013 is smaller than the GP's estimate of measurement noise: from how well a smooth curve fits the data, it expects repeat evaluations of the same point to differ by about 0.004. (This is the GP's fitted noise variance, `gp.noise_level`, which is in standardised units; its square root times the standard deviation of y gives it in y units.) So this region looks close to converged.
* Function 4: The probe returned 0.5637, the best so far. The GP predicted 0.454 and still predicts only 0.477 at the incumbent. Every acquisition now predicts a loss. Two nearly identical points that differ mainly in x1 returned 0.476 (x1 = 0.405) and 0.290 (x1 = 0.431), and the GP also rises most when x1 is lowered, so this week is a one-axis x1 probe at [0.406305, 0.404, 0.358, 0.434193].
* Function 6: The x2 edge proposal returned -0.561, against a prediction of -0.129, so the best is still -0.195. No kappa now predicts beating it, and the GP rates the best point at only -0.338. Doing a single axis test on  x4 at [0.483543, 0.307954, 0.718393, 0.802526, 0], where the GP predicts -0.325 ± 0.050. Fixed a bug in the data cell: it reported the best before the latest result as the best of the initial batch and the first collected point only (-0.512, not -0.195).
* Function 7: Week 9 returned 2.151, a new best (+0.32), against a prediction of 1.841. No kappa now predicts beating it, because the GP rates the best point at only 2.049. Measured from that value, the proposals still rise by about 0.07, roughly continuing the step from week 7 to week 9. With no kappa predicting a gain, kappa moves 0.5 → 0, the one that loses least. Other acquisitions were checked and would change little: PI and EI with a small xi propose within 0.04 of this point, max_variance goes to a corner predicted at 0.18, and the backtest has exploit within noise of the leader. The proposal is [0.041253, 0.167213, 0.247422, 0.206520, 0.347268, 0.695365], where the GP predicts 2.123 ± 0.099. x2 is still held at 0.247422, the value it has in every collected point; it should be tested on its own if gains stall. Fixed a labelling bug in the proposal cell: it called the latest proposal "the week-3 proposal" whatever week it was.
* Function 8: Week 9 returned 9.998180, a new best, but only +0.0015; week 8 had added +0.0009. The GP predicted 9.9983 so the function has converged locally. Only kappa=0 still predicts a gain (+0.0003), so KAPPA moves 0.25 → 0. There's not much left to gain so this week I'm testing x7, which has been 0.603135 in all eight collected points. x7 alone moves to 0: [0.114140, 0.154760, 0.147855, 0.158417, 0.811786, 0.486858, 0.207959, 0]. A grid search was considered and rejected: a regular grid is too coarse or too large in 8D. A random sample of 262,000 points on the surrogate instead found a single maximum, 0.06 from the incumbent at x7 ≈ 0.66, which this week's test addresses. Most of the cube lies far from any observation (median distance 0.60), so a narrow second peak would not show in the surrogate however finely it was searched.

## Week 10 Summary

* Function 1: Week 9 returned +1.317, below the 1.82 incumbent, and the mode switch moved down to kappa 2.7→3.0, so KAPPA drops from 2.0 to 1.0 for margin; at 2.0 no gain was predicted, while 1.0 predicts a small one.
* Function 2: The x1 = 0 probe returned 0.494, well below the 0.723 incumbent, and x1 is no longer pinned, so the x1 hold is removed (it was re-proposing the incumbent) and the proposal is the unconstrained kappa=0 argmax [0.705188, 0.683012]. The function looks converged.
* Function 3: Week 9 returned −0.0171, below the −0.00598 incumbent and a below its prediction; x1 is still pinned and held, and KAPPA stays at 0.25 even though 0.5 now also predicts a gain, because that gain is only +0.0011 and its step is the same size as week 9's miss. The proposal is [0.467404, 0.748332, 0.435843]. This region looks converged.
* Function 4: The week-9 x1 probe returned 0.5152, below the 0.5637 incumbent but above 0.50, so x1 is fairly flat here, and plain exploit now predicts a loss. This week is a one-axis x0 probe at [0.4174, 0.421036, 0.358, 0.434193].
* Function 5: The x3 probe at [1, 1, 1, 0.9] returned 7073.4, against a prediction of 8239, so x3 also rises to 1 and the corner [1, 1, 1, 1] (8662.5) looks like the answer; every kappa now proposes the corner. This week moves x2, the last axis never varied in the collected points, alone to 0.9 ([1, 1, 0.9, 1], predicted 8130 ± 191) to confirm the corner rather to gain anything.
* Function 6: The x4 probe returned −0.269, about one noise std below the −0.195 incumbent, so x4 is roughly flat here, and no kappa now predicts beating the incumbent, so KAPPA drops from 0.25 to 0, the value that loses least. The proposal is [0.450475, 0.327000, 0.671824, 0.807228, 0]; the GP sees this region as flat, so the function looks converged.
* Function 7: Week 9 returned 2.463, a third new best in a row and 0.34 above the GP's prediction, and every kappa now predicts beating it again, so KAPPA goes back up from 0 to 1.0, the largest that predicts a gain without putting x1 on its lower bound. 
* Function 8: The x7 probe (x7 → 0) returned 9.962, 0.036 below the 9.998 incumbent but well above the predicted 9.885 - x7 has a real but limited effect, and with that point in the fit the GP's x7 profile peaks at 0.459 while UCB with x7 held predicts only +0.0005. This week we're moving just x7 to that peak.

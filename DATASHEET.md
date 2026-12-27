## Datasheet: Black-box optimisation query dataset

This datasheet describes the data behind my capstone project for the Imperial College Business School Machine Learning & AI programme. It covers the data up to the tenth round of submissions.

### Motivation

The dataset records every known input and output for eight black-box functions. The goal is to find the input that gives the highest output for each function. Each function can be evaluated only once per round, so every result has to be kept and reused to choose the next query.

**What task does it support?**

It supports Bayesian optimisation,  fitting a surrogate model to a small number of observations and using it to choose the next point to evaluate. It also supports checking those choices afterwards, because the queries are stored in the order they were made.

The initial observations were supplied by the course.  I chose the queries and maintain the combined record.

### Composition

Each record is an evaluation of a function: an input vector `x` with 2 to 8 values, and a single output `y`. The valid range for every input is 0 to 1.
There are eight distinct sets of data - one per function.

| Function | Inputs | Initial points | Evaluated queries | Total results | Best initial `y` | Best valid `y` so far |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 10 | 9 | 19 | 7.7e-16 | 1.825 |
| 2 | 2 | 10 | 9 | 19 | 0.611 | 0.723 |
| 3 | 3 | 15 | 9 | 24 | -0.0348 | -0s.0060 |
| 4 | 4 | 30 | 9 | 39 | -4.026 | 0.564 |
| 5 | 4 | 20 | 9 | 29 | 1,088.9 | 8,662.5 |
| 6 | 5 | 20 | 9 | 29 | -0.714 | -0.195 |
| 7 | 6 | 30 | 9 | 39 | 1.365 | 2.463 |
| 8 | 8 | 40 | 9 | 49 | 9.598 | 9.998 |


| Location | Format | Contents |
|---|---|---|
| `initial_data/function_N/initial_inputs.npy` | NumPy, `float64` | Initial inputs, one row per point |
| `initial_data/function_N/initial_outputs.npy` | NumPy, `float64` | Initial outputs |
| `weekly_data/function_N/inputs.csv` | CSV with header `x0, x1, …` | Queries, one row per round |
| `weekly_data/function_N/outputs.csv` | CSV with header `y` | Results, one row per round |

- Rows in `inputs.csv` and `outputs.csv` are matched by position, and their order is chronological. There is no date column or turn column.

There are known issues with the dataset. 8 of the 72 evaluated queries have at least one input above 1. All were made in rounds 1 to 3: function 2 (rounds 1 and 3), function 4 (round 1), function 5 (rounds 1 to 3), function 6 (round 2) and function 7 (round 1). The higher-dimensional functions are barely sampled. Function 8 has 49 points in eight dimensions. Function 1's outputs span more than 100 orders of magnitude.


### Collection process

The initial points were supplied by the course. I don't know how they were sampled. I submitted one query per function per round, and the course returned the output.

For each function I fitted a Gaussian process (GP) model to the results so far, then used an acquisition function to propose the next point. The strategy differed by function and changed as results arrived:

 - *Rounds 1 to 3:* a mix of upper confidence bound (UCB), probability of improvement, expected improvement and maximum variance, with a search area that wrongly extended beyond 1.
  - *From round 4:* all queries were kept between 0 and 1. Most functions used UCB, with the exploration setting (kappa) reviewed every round. Function 4 used pure exploitation.
  - *Later rounds:* I also used single-axis tests, which change a single input and hold the others at the best known point. In round 10 these were used for functions 4, 5 and 8.

Therefore, the queries are **not a random sample**. They reflect  my own judgement based on the model at the time. 

There have been ten rounds, planned as one per week starting from 3 October. The exact submission dates were not recorded. 

### Preprocessing and uses


The stored outputs are as received. These steps are applied only when fitting the models:

- **Function 1** is modelled as `log10|y|` because its raw values are too extreme for the GP. This discards the sign of `y`, which I check separately.
- **Function 4** excludes the round 1 result (-215), which distorted the model.
- **Function 5** excludes the three out-of-range results from rounds 1 to 3.
- The GP standardises `y` internally for every function.

The excluded points stay in the dataset. The out-of-range points for functions 2, 6 and 7 are still used in their models.

The purpose of the dataset is to support choosing further queries for these eight functions and reproducing or reviewing the decisions made in this project.

The following uses of this data are not appropriate: 

- **Claiming a global maximum.** The best values are only the best found so far.
- **Training a general model of the functions.** Coverage is too sparse and too concentrated around the best points.
- **Comparing optimisation methods using the queries alone.** They came from a changing mix of methods and manual decisions.
- **Drawing real-world conclusions or making real-world decisions.** We do not know the real meaning (if any) of the functions. 

Anyone reusing the data must remove or flag rows with any input above 1.

### Distribution and maintenance


The dataset is available in the project's GitHub repository, with the code and notebooks: <https://github.com/nic-gibson/capstone>. This repository is released under the BSD 3-Clause License, which allows reuse and modification if the copyright notice is kept. It comes with no warranty.The initial data and the function evaluations came from the course. The course's terms also apply.
- 
The data is maintained by myself [Nic Gibson](mailto:nic.gibson@noslogan.org) Questions and corrections can be raised as issues on the GitHub repository.

One query and one result are added per function each round while the project is running. There is no commitment to maintain it afterwards. `record_results.py` copies results from `outputs.txt` into the CSV files, and `record_results.py --check` confirms that the queries and results line up. Earlier versions are available through the Git history. There are no numbered releases.

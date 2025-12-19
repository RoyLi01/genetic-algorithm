# Genetic Algorithm for Feature Selection


- [Genetic Algorithm for Feature Selection](#genetic-algorithm-for-feature-selection)
  - [Introduction](#introduction)
  - [Installation](#installation)
    - [Requirements](#requirements)
    - [Standard Installation (from source)](#standard-installation-from-source)
  - [Quickstart](#quickstart)
  - [Key Features](#key-features)
    - [Example: Parallel Computation](#example-parallel-computation)
    - [Example: Using Different Models](#example-using-different-models)
  - [Running Tests](#running-tests)
  - [Contribution](#contribution)

This is the repository for stats-243/fall 2025 final project.

Genetic algorithm utilities for feature selection with multiple
settings. The main entry point is `GA.select`.

## Introduction

This package implements a configurable genetic algorithm (GA) for
feature selection. A population of binary chromosomes encodes which
features are included; each generation evaluates fitness, selects
parents, recombines, mutates, and optionally carries elite individuals
forward. Early stopping halts when fitness stalls, and parallel workers
can speed up per-generation evaluation.

The final output is the best feature subset encountered across all
generations, along with its corresponding fitness values.

**Core loop (per generation)**

At each generation, the GA performs the following steps:

- Initialize or carry over the population, optionally preserving elite
  individuals.
- Evaluate fitness using a user-specified criterion (penalized
  cross-validated $R^2$, AIC, or BIC).
- Select parent chromosomes using tournament, proportional, or hybrid
  selection strategies.
- Recombine parents using single-point, two-point, uniform, or
  correlated crossover.
- Apply mutation (bit-flip or swap), with intensity controlled by
  mutation_rate.
- Apply a generation gap to mix survivors and offspring.
- Iterate until the maximum number of generations is reached or early
  stopping is triggered.

Within each generation, several strategies are employed to improve
convergence, stability, and computational efficiency.

**Population Size**

In practice, the population size is often specified explicitly to
balance search quality and computational efficiency. When not provided
by the user, the population size is set by default to twice the number
of candidate features. This heuristic follows common guidance in the
literature(Givens & Hoeting, Computational Statistics, p. 79).

**Rank-based Fitness Evaluation**

Rather than relying solely on raw fitness values, chromosomes can be
ranked according to fitness and selected based on their relative
ordering. This reduces sensitivity to scale differences in fitness
scores and helps prevent premature domination by a few high-scoring
individuals, leading to more stable evolutionary dynamics.

**Elitism**

Elitism ensures that the best-performing chromosomes are preserved
across generations without modification. By carrying elite individuals
forward, the algorithm prevents the loss of high-quality solutions due
to stochastic crossover or mutation, improving convergence reliability.

**Patience-based Early Stopping**

The algorithm monitors improvements in the best fitness value across
generations. If no improvement is observed for a user-defined number of
generations (patience), the search terminates early. This prevents
unnecessary computation once the algorithm has effectively converged.

Additional configuration options—including **selection strategies,
crossover operators, mutation schemes, and parallelization**—are
described in detail in the [Key Features](#key-features) section.

## Installation

### Requirements

- Python ≥ 3.13
- numpy
- pandas
- scikit-learn

### Standard Installation (from source)

To install the package from source, run the following commands from the
project root:

``` {bash}
pip install numpy pandas scikit-learn 
pip install .
```

After installation, verify that the package is available:

``` python
from GA import GA
```

If the import succeeds, the installation was successful.

## Quickstart

TODO: make consistent with help message

``` python
from sklearn.datasets import load_diabetes
from GA import select

# Load example data
X_diab, y_diab = load_diabetes(return_X_y=True, as_frame=True)

# Run GA to select features
result = select(
    X_diab, y_diab,
    mutation_method="swap",
    mutation_rate=0.05,
    n_gen=80,
    seed=0
)

print(f"Selected features: {result['selected']}")
print(f"R² score: {result['R2']:.4f}")
print(f"Penalized R²: {result['R2pen']:.4f}")
```

    Gen 0: Best Fitness (CV R2) = 0.4654, Best Fitness (Penalized): 0.4474
    Gen 10: Best Fitness (CV R2) = 0.4724, Best Fitness (Penalized): 0.4604
    Gen 20: Best Fitness (CV R2) = 0.4724, Best Fitness (Penalized): 0.4604
    Gen 30: Best Fitness (CV R2) = 0.4724, Best Fitness (Penalized): 0.4604
    Early stopping at generation 37 due to no improvement in 30 generations.
    Selected features: [1 2 3 4 5 8]
    R² score: 0.4724
    Penalized R²: 0.4604

The `select()` function returns a dictionary with: - `selected`: Boolean
array indicating which features were selected - `R2`: Cross-validated
$R^2$ score on the selected features - `R2pen`: Penalized $R^2$ (fitness
metric used during optimization) - `fitness`: Final fitness value

## Key Features

The package supports a range of configurable options for feature
selection:

- **Multiple Selection Strategies**: Tournament, proportional, and
  hybrid selection
- **Flexible Crossover Operators**: Single-point, two-point, uniform,
  and correlated crossover
- **Mutation Methods**: Bit-flip or swap with tunable mutation rates
- **Elitism**: Preserve best solutions across generations
- **Early Stopping**: Automatic termination when fitness plateaus
- **Parallel Evaluation**: Distributed fitness computation across CPU
  cores
- **Multiple Prediction Models**: Compatible with any scikit-learn
  estimator
- **Flexible Fitness Metrics**: Cross-validated $R^2$, AIC, or BIC

### Example: Parallel Computation

Use the `n_jobs` parameter to parallelize fitness evaluation across
multiple CPU cores. This parallelizes the fitness computation for each
individual in the population, while each cross-validation fold remains
single-threaded to avoid nested parallelism.

``` python
import time
import numpy as np
# TODO: in this version, the parameter is named `n_jobs`, later it will become `n_workers` as required

# Run with serial evaluation
t0 = time.time()
serial = select(
    X_diab, y_diab,
    penalty=0.02, verbose=False, n_gen=60,
    elitism=True, pop_size=40, seed=42
)
time_serial = time.time() - t0

# Run with parallel evaluation (4 cores)
t0 = time.time()
parallel = select(
    X_diab, y_diab,
    penalty=0.02, verbose=False, n_gen=60,
    elitism=True, pop_size=40, seed=42,
    n_workers=4
)
time_parallel = time.time() - t0

# Verify results are identical
assert np.array_equal(serial["selected"], parallel["selected"])
assert abs(serial["R2"] - parallel["R2"]) < 1e-6

print(f"Serial:   {time_serial:.2f}s")
print(f"Parallel: {time_parallel:.2f}s")
print(f"Speedup:  {time_serial/time_parallel:.2f}x")
```

    Serial:   6.07s
    Parallel: 4.85s
    Speedup:  1.25x

### Example: Using Different Models

The GA is compatible with any scikit-learn estimator. Use the `model`
parameter to test different prediction algorithms:

``` python
from sklearn.linear_model import LinearRegression, Ridge
from GA import select

models = {
    "LinearRegression": LinearRegression(),
    "Ridge(alpha=1.0)": Ridge(alpha=1.0),
}

for name, mdl in models.items():
    res = select(
        X_diab,
        y_diab,
        model=mdl,
        penalty=0.02,
        n_gen=60,
        verbose=False,
        elitism=True,
        seed=42,
        n_workers=2,
    )
    print(f"\n{name}")
    print(f"Selected: {res['selected']}")
    print(f"R2: {res['R2']:.4f} | R2pen: {res['R2pen']:.4f}")
```


    LinearRegression
    Selected: [1 2 3 4 5 8]
    R2: 0.4724 | R2pen: 0.4604

    Ridge(alpha=1.0)
    Selected: [1 2 3 6 8 9]
    R2: 0.4074 | R2pen: 0.3954

## Running Tests

``` bash
# Run all tests
cd GA/tests
pytest
python assess.py
```

## Contribution

The following summarizes individual contributions to the development of
this project:

**Yijiao Zhou**

- Designed and implemented the baseline version of core evolutionary
  loop of the Genetic Algorithm, from population initialization to
  generation updates.
- Implemented and refined elitism and early stopping mechanisms,
  ensuring stable convergence and preventing loss of high-quality
  feature subsets.
- Explored and integrated parallelization strategies to accelerate
  fitness evaluation, improving computational efficiency on multi-core
  systems.
- Extended the algorithm to support multiple prediction models, enabling
  compatibility with a wide range of scikit-learn estimators and
  allowing feature selection behavior to adapt to different modeling
  assumptions.

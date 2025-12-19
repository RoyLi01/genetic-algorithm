import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score 
from binascii import Error
from joblib import Parallel, delayed



def generate_init_population(pop_size, num_features, min_features = 2,max_features = None):
    '''
    Generate initial population for genetic algorithm.

    Parameters
    ----------
        pop_size: int
            Number of individuals in the population.
        num_features: int
            Total number of features.
        min_features: int
            Minimum number of features to select. By default 2.
            For feature selection, we want at least 2 features to avoid empty models.
        max_features: int
            Maximum number of features to select. By default None, meaning all features.
    Returns
    -------
        population: np.ndarray
            Initial population of shape (pop_size, num_features), where each row is a binary chromosome
    '''
        
    if max_features is None:
        max_features = num_features
        
    population = []
    for _ in range(pop_size):
        num_selected_features = np.random.randint(min_features, max_features + 1)
        individual = np.zeros(num_features, dtype=int)
        selected_indices = np.random.choice(num_features, num_selected_features, replace=False)
        individual[selected_indices] = 1
        population.append(individual)
        
    return np.array(population)

"""
This module implements genetic algorithm-based feature selection with multiple fitness criteria:
    - R²: Cross-validated R² with penalty term (default)
    - AIC: Akaike Information Criterion 
    - BIC: Bayesian Information Criterion

Note: Due to template restrictions with statsmodels, AIC/BIC are calculated manually
      using sklearn's LinearRegression and computing information criteria from RSS.
"""

def cal_fitness(X, y, model, chromosome, k, penalty, n_jobs=1):

    ''' 
    Calculate fitness of a chromosome.

    Parameters
    ----------
        X: np.ndarray or pd.DataFrame
            Feature matrix.
        y: np.ndarray or pd.Series
            Target vector.
        model: sklearn-like model
            Model to evaluate fitness.
        chromosome: np.ndarray
            Binary array indicating selected features.
        k: int
            Number of folds for cross-validation.
        penalty: float
            Penalty term for number of selected features.
        n_jobs: int
            Number of parallel jobs.
    Returns
    -------
        fitness: List[float]
            List containing [mean CV R2, penalized mean CV R2]
    '''

    selected_features = np.where(chromosome == 1)[0]
    # if no features, the fitness is extremely slow
    if len(selected_features) <= 0:
        return [-np.inf, -np.inf]
    if hasattr(X, 'iloc'):
        X_subset = X.iloc[:, selected_features]
    else:
        X_subset = X[:, selected_features]

    try:
        scores = cross_val_score(model, X_subset, y, cv=k, scoring='r2', n_jobs=n_jobs)
        mean_cv_r2 = np.mean(scores)
    except ValueError:
        return [-np.inf, -np.inf]
    mean_cv_r2_pen = mean_cv_r2 - penalty * len(selected_features)/len(chromosome)
    
    return [mean_cv_r2, mean_cv_r2_pen]


def cal_fitness_aic(X, y, model, chromosome):
    '''
    Calculate fitness using AIC (Akaike Information Criterion).
    
    For linear regression: AIC = n*ln(RSS/n) + 2*k
    where n = number of samples, k = number of parameters (features + 1 for intercept),
    RSS = residual sum of squares.
    
    Since GA maximizes fitness, we return -AIC (higher is better).
    
    Parameters
    ----------
        X: np.ndarray or pd.DataFrame
            Feature matrix.
        y: np.ndarray or pd.Series
            Target vector.
        model: sklearn-like model
            Model to evaluate fitness (typically LinearRegression).
        chromosome: np.ndarray
            Binary array indicating selected features.
    
    Returns
    -------
        fitness: float
            Negative AIC (higher values indicate better fit).
    
    Notes
    -----
        AIC already includes a penalty for model complexity (2*k term),
        so no additional penalty parameter is needed.
        Due to template restrictions with statsmodels, this implementation
        uses sklearn and manually calculates AIC.
    '''
    
    selected_features = np.where(chromosome == 1)[0]
    
    # If no features selected, return very poor fitness
    if len(selected_features) <= 0:
        return -np.inf
    
    # Extract selected features
    if hasattr(X, 'iloc'):
        X_subset = X.iloc[:, selected_features]
    else:
        X_subset = X[:, selected_features]
    
    # Fit model and calculate RSS
    try:
        model.fit(X_subset, y)
        y_pred = model.predict(X_subset)
        residuals = y - y_pred
        rss = np.sum(residuals ** 2)
        
        n = len(y)  # number of observations
        k = len(selected_features) + 1  # number of parameters (features + intercept)
        
        # Calculate AIC: n*ln(RSS/n) + 2*k
        # Adding small epsilon to avoid log(0)
        aic = n * np.log((rss + 1e-10) / n) + 2 * k
        
        # Return negative AIC since GA maximizes fitness
        return -aic
        
    except (ValueError, np.linalg.LinAlgError):
        # Return very poor fitness if model fitting fails
        return -np.inf


def cal_fitness_bic(X, y, model, chromosome):
    '''
    Calculate fitness using BIC (Bayesian Information Criterion).
    
    For linear regression: BIC = n*ln(RSS/n) + k*ln(n)
    where n = number of samples, k = number of parameters (features + 1 for intercept),
    RSS = residual sum of squares.
    
    Since GA maximizes fitness, we return -BIC (higher is better).
    
    Parameters
    ----------
        X: np.ndarray or pd.DataFrame
            Feature matrix.
        y: np.ndarray or pd.Series
            Target vector.
        model: sklearn-like model
            Model to evaluate fitness (typically LinearRegression).
        chromosome: np.ndarray
            Binary array indicating selected features.
    
    Returns
    -------
        fitness: float
            Negative BIC (higher values indicate better fit).
    
    Notes
    -----
        BIC penalizes model complexity more heavily than AIC (k*ln(n) vs 2*k),
        leading to more parsimonious models especially with large sample sizes.
        Due to template restrictions with statsmodels, this implementation
        uses sklearn and manually calculates BIC.
    '''
    
    selected_features = np.where(chromosome == 1)[0]
    
    # If no features selected, return very poor fitness
    if len(selected_features) <= 0:
        return -np.inf
    
    # Extract selected features
    if hasattr(X, 'iloc'):
        X_subset = X.iloc[:, selected_features]
    else:
        X_subset = X[:, selected_features]
    
    # Fit model and calculate RSS
    try:
        model.fit(X_subset, y)
        y_pred = model.predict(X_subset)
        residuals = y - y_pred
        rss = np.sum(residuals ** 2)
        
        n = len(y)  # number of observations
        k = len(selected_features) + 1  # number of parameters (features + intercept)
        
        # Calculate BIC: n*ln(RSS/n) + k*ln(n)
        # Adding small epsilon to avoid log(0)
        bic = n * np.log((rss + 1e-10) / n) + k * np.log(n)
        
        # Return negative BIC since GA maximizes fitness
        return -bic
        
    except (ValueError, np.linalg.LinAlgError):
        # Return very poor fitness if model fitting fails
        return -np.inf


def rank_fitness(fitness_values):
    '''
    Rank fitness values for selection.

    We apply the ranking method described in Givens and Hoeting book on Computational Statistics ,
    where the ranked fitness is calculated as: 2*rank/(P*(P+1)), with P being the population size.

    Parameters
    ----------
        fitness_values: List[float]
            List of fitness values.
    Returns
    -------
        newFitness: np.ndarray
            Ranked fitness values.
    '''
    # Rank based on the fitness values
    P = len(fitness_values)
    sorted_indices = np.argsort(fitness_values)
    ranks = np.empty_like(sorted_indices)
    ranks[sorted_indices] = np.arange(len(fitness_values))

    new_ranks = ranks + 1

    newFitness = 2*new_ranks/(P*(P+1))
    return newFitness

def selection(population, fitness_scores):

    """
    Select two parents from the population using a hybrid of fitness-proportionate selection
    and random selection.
    Parameters
    ----------
    population: np.ndarray
        Current population of chromosomes.
    fitness_scores: np.ndarray
        Fitness scores corresponding to each chromosome.
    Returns
    -------
    parent1: np.ndarray
        First selected parent chromosome.
    parent2: np.ndarray
        Second selected parent chromosome.
    """
    fitness_prob = fitness_scores / np.sum(fitness_scores)

    # pick first parent based on fitness scores
    parent1_idx = np.random.choice(len(population), p=fitness_prob)
    parent1 = population[parent1_idx]
    # pick second parent randomly from rest of population
    remaining_indices = list(set(range(len(population))) - {parent1_idx})
    parent2_idx = np.random.choice(remaining_indices)
    parent2 = population[parent2_idx]
    return parent1, parent2


def selection_proportional(population, fitness_scores):
    """
    Select two parents from the population using independent
    fitness-proportionate selection.
    Parameters
    ----------
    population: np.ndarray
        Current population of chromosomes.
    fitness_scores: np.ndarray
        Fitness scores corresponding to each chromosome.
    Returns
    -------
    parent1: np.ndarray
        First selected parent chromosome.
    parent2: np.ndarray
        Second selected parent chromosome. Selected independently of parent1.
    """
    fitness_prob = fitness_scores / np.sum(fitness_scores)

    # pick first parent based on fitness scores
    parent1_idx = np.random.choice(len(population), p=fitness_prob)
    parent1 = population[parent1_idx]
    # pick second parent independently based on fitness scores
    parent2_idx = np.random.choice(len(population), p=fitness_prob)
    parent2 = population[parent2_idx]
    return parent1, parent2


def tournament_selection(population, fitness, k=2):
    """
    Select two parents from the population using k-way tournament selection.

    Parameters
    ----------
    population : np.ndarray
        Current population of chromosomes.
    fitness : np.ndarray
        Fitness scores corresponding to each chromosome.
    k : int
        Tournament size. The number of individuals competing in each tournament.
    Returns
    -------
    parent1 : np.ndarray
        First selected parent chromosome.
    parent2 : np.ndarray
        Second selected parent chromosome.
    """

    pop_size = len(population)

    def select_one_parent():
        """
        Run one k-way tournament to select a single parent.
        
        Procedure: Randomly sample k individuals from the population (without replacement), 
        then pick the one with the highest fitness.
        """
        idx = np.random.choice(pop_size, size=k, replace=False)
        winner_idx = idx[np.argmax(fitness[idx])]

        return winner_idx

    # Select two parents
    p1_idx = select_one_parent()
    p2_idx = select_one_parent()

    parent1 = population[p1_idx]
    parent2 = population[p2_idx]

    return parent1, parent2


def crossover(parent1, parent2):

    """
    Perform single-point crossover between two parents to produce two children.
    Parameters
    ----------
    parent1: np.ndarray
        First parent chromosome.
    parent2: np.ndarray
        Second parent chromosome.
    Returns
    -------
    child1: np.ndarray
        First child chromosome.
    child2: np.ndarray
        Second child chromosome.
    """
    if len(parent1) > 2:
        crossover_point = np.random.randint(1, len(parent1) - 1)
    else:
        crossover_point = 1 # Default for very short chromosomes
        
    child1 = np.concatenate((parent1[:crossover_point], parent2[crossover_point:]))
    child2 = np.concatenate((parent2[:crossover_point], parent1[crossover_point:]))

    return child1, child2

def two_point_crossover(parent1, parent2):
    """
    Perform two-point crossover between two parents to produce two children.
    Parameters
    ----------
    parent1: np.ndarray
        First parent chromosome.
    parent2: np.ndarray
        Second parent chromosome.
    Returns
    -------
    child1: np.ndarray
        First child chromosome.
    child2: np.ndarray
        Second child chromosome.
    """
    n = len(parent1)
    if n > 3:
        points = sorted(np.random.choice(range(1, n), size=2, replace=False))
        point1, point2 = points[0], points[1]
    else:
        point1, point2 = 1, max(2, n - 1) # Default for very short chromosomes
    
    child1 = np.concatenate((parent1[:point1], parent2[point1:point2], parent1[point2:]))
    child2 = np.concatenate((parent2[:point1], parent1[point1:point2], parent2[point2:]))

    return child1, child2


def uniform_crossover(parent1, parent2, p=0.5):
    """
    Perform uniform crossover between two parents to produce two children.
    Each gene position is independently filled with an allele randomly selected
    from the corresponding position in either parent.
    Parameters
    ----------
    parent1: np.ndarray
        First parent chromosome.
    parent2: np.ndarray
        Second parent chromosome.
    p: float
        Probability of inheriting from parent1 at each position. Default is 0.5.
    Returns
    -------
    child1: np.ndarray
        First child chromosome.
    child2: np.ndarray
        Second child chromosome.
    """
    n = len(parent1)
    # generate random mask
    mask = np.random.rand(n) < p
    
    child1 = np.where(mask, parent1, parent2)
    child2 = np.where(mask, parent2, parent1)
    
    return child1, child2


def correlated_crossover(parent1, parent2, switch_prob=0.2):
    """
    Perform correlated crossover between two parents to produce two children. 
    The switch_prob controls how often the source parent changes.
    Parameters
    ----------
    parent1: np.ndarray
        First parent chromosome.
    parent2: np.ndarray
        Second parent chromosome.
    switch_prob: float
        Probability of switching to the other parent at each position. Default is 0.2.
    Returns
    -------
    child1: np.ndarray
        First child chromosome.
    child2: np.ndarray
        Second child chromosome.
    """
    n = len(parent1)
    source = np.zeros(n, dtype=int)
    
    # First position: random parent
    source[0] = np.random.randint(2)
    
    for i in range(1, n):
        if np.random.rand() < switch_prob:
            source[i] = 1 - source[i-1]  # Switch
        else:
            source[i] = source[i-1]       # Stay
    
    child1 = np.where(source == 0, parent1, parent2)
    child2 = np.where(source == 0, parent2, parent1)
    
    return child1, child2


def mutate_flip(chromosome, mutation_rate):
    """
    Perform bit-flip mutation on a chromosome.
    
    Each bit is flipped with probability mutation_rate.
    
    Parameters
    ----------
    chromosome: np.ndarray
        Chromosome to mutate.
    mutation_rate: float
        Probability of mutating each bit.
    Returns
    -------
    mutated_chromosome: np.ndarray
        Mutated chromosome.
    """
    for i in range(len(chromosome)):
        # use uniform random samples in [0,1) so the mutation probability behaves as expected
        if np.random.rand() < mutation_rate:
            chromosome[i] = 1 - chromosome[i]  # flip the bit
    return chromosome


def mutate_swap(chromosome, mutation_rate):
    """
    Perform swap mutation on a chromosome.
    
    Randomly swaps a 1 with a 0, maintaining the number of selected features.
    The mutation_rate controls how many swaps occur (expected number of swaps = mutation_rate * len(chromosome)).
    
    Parameters
    ----------
    chromosome: np.ndarray
        Chromosome to mutate.
    mutation_rate: float
        Controls the number of swaps. Higher rate = more swaps.
    Returns
    -------
    mutated_chromosome: np.ndarray
        Mutated chromosome.
    """
    # Find indices of 0s and 1s
    ones_indices = np.where(chromosome == 1)[0]
    zeros_indices = np.where(chromosome == 0)[0]
    
    # If all bits are the same, cannot swap
    if len(ones_indices) == 0 or len(zeros_indices) == 0:
        return chromosome
    
    # Expected number of swaps based on mutation_rate
    # Use mutation_rate * length to get expected number of swaps
    n_swaps = np.random.binomial(len(chromosome), mutation_rate)
    
    # Perform swaps
    for _ in range(n_swaps):
        if len(ones_indices) > 0 and len(zeros_indices) > 0:
            # Randomly select one 1 and one 0 to swap
            one_idx = np.random.choice(ones_indices)
            zero_idx = np.random.choice(zeros_indices)
            
            # Perform swap
            chromosome[one_idx] = 0
            chromosome[zero_idx] = 1
            
            # Update indices for next iteration
            ones_indices = np.where(chromosome == 1)[0]
            zeros_indices = np.where(chromosome == 0)[0]
    
    return chromosome


def mutate(chromosome, mutation_rate, method='flip'):
    """
    Perform mutation on a chromosome using the specified method.
    
    Parameters
    ----------
    chromosome: np.ndarray
        Chromosome to mutate.
    mutation_rate: float
        Probability of mutation (interpretation depends on method).
    method: str
        Mutation method to use. Options: 'flip', 'swap'. Default is 'flip'.
    Returns
    -------
    mutated_chromosome: np.ndarray
        Mutated chromosome.
    """
    if method == 'flip':
        return mutate_flip(chromosome, mutation_rate)
    elif method == 'swap':
        return mutate_swap(chromosome, mutation_rate)
    else:
        raise ValueError(f"Unknown mutation method: {method}. Choose from 'flip' or 'swap'.")


def select(X, y, 
           model = LinearRegression(), # by default use linear regression
           penalty=0.02, 
           pop_size = None, 
           n_gen= 100, # number of generations
           mutation_rate = 0.01, 
           mutation_method = 'flip', # mutation method: 'flip' or 'swap'
           elitism=True, 
           ranked = True,
           selection_method = "tournament", # "tournament", "hybrid", or "proportional"
           tournament_size = 2, # tournament size (only for tournament selection)
           crossover_method = "two_point", # "single", "two_point", "uniform", or "correlated"
           uniform_rate = 0.5, # probability of inheriting from parent1 (only for uniform)
           switch_prob = 0.1, # probability of switching parent (only for correlated)
           generation_gap = 1.0, 
           k = 10, # k-fold CV
           verbose = True, # print progress
           n_workers =1, # number of parallel workers
           seed = 42,
           patience = 30, # early stopping patience
           fitness_function = 'r2' # fitness criterion: 'r2', 'aic', or 'bic'
           ):
    """

    Perform feature selection using a genetic algorithm.  
    Parameters
    ----------
        X: np.ndarray or pd.DataFrame
            Feature matrix.
        y: np.ndarray or pd.Series
            Target vector.
        model: sklearn-like model     
            Model to evaluate fitness. Default is LinearRegression.
        penalty: float
            Penalty term for number of selected features. Default is 0.02.
            Only used when fitness_function='r2'.
        pop_size: int
            Number of individuals in the population. Default is 2 * number of features.
        n_gen: int
            Number of generations to run the genetic algorithm. Default is 100.
        mutation_rate: float
            Probability of mutating each bit in a chromosome. Default is 0.01.
            For 'flip': probability each bit flips.
            For 'swap': controls expected number of swaps (n_swaps ~ mutation_rate * n_features).
        mutation_method: str
            Method for mutation. Options:
                - 'flip': Standard bit-flip mutation (default)
                - 'swap': Swap mutation (maintains number of selected features)
            Default is 'flip'.
        elitism: bool
            Whether to use elitism (carry the best individual to the next generation). Default is True.
        ranked: bool
            Whether to use ranked selection. Default is True.
        selection_method: str
            Selection method to use. Options: 
            - "tournament": Both parents by k-way tournament selection (default)
            - "hybrid": Parent1 by fitness-proportionate, Parent2 randomly
            - "proportional": Both parents by fitness-proportionate
        tournament_size: int
            Number of individuals competing in each tournament (only used if selection_method="tournament"). Default is 2.
        crossover_method: str
            Crossover method to use. Options: 
            - "single": single-point crossover
            - "two_point": two-point crossover (default)
            - "uniform": uniform crossover 
            - "correlated": correlated crossover 
        uniform_rate: float
            Probability of inheriting from parent1 at each position (only used if crossover_method="uniform"). Default is 0.5.
        switch_prob: float
            Probability of switching to other parent at each position (only used if crossover_method="correlated"). Default is 0.2.
        generation_gap: float
            Proportion of population to replace each generation (0.0 to 1.0).
            1.0 = replace all (traditional GA), 0.5 = replace half and keep best half. Default is 1.0.
        k: int
            Number of folds for cross-validation. Default is 10.
            Only used when fitness_function='r2'.
        verbose: bool
            Whether to print progress. Default is True.
        n_workers: int
            Number of parallel workers during fitness calculation across individuals in the same generation. Default is 1.
        seed: int
            Random seed for reproducibility. Default is 42.
        patience: int
            Number of generations with no improvement to wait before early stopping. Default is 30.
        fitness_function: str
            Fitness criterion to use. Options: 'r2', 'aic', 'bic'. Default is 'r2'.
            - 'r2': Cross-validated R² with penalty term
            - 'aic': Akaike Information Criterion (lower is better, returned as negative)
            - 'bic': Bayesian Information Criterion (lower is better, returned as negative)
    Returns
    -------
        result: dict
            Dictionary containing:
                'selected': indices of selected features (0-based),
                'fitness': best fitness value (interpretation depends on fitness_function),
                Additional keys depend on fitness_function:
                    - For 'r2': 'R2' and 'R2pen'
                    - For 'aic': 'AIC' 
                    - For 'bic': 'BIC'

    Example
    -------
        >>> from sklearn.datasets import load_diabetes
        >>> X_diab, y_diab = load_diabetes(return_X_y=True, as_frame=True)
        >>> from GA import GA
        >>> # Using R² (default)
        >>> results = GA.select(X_diab, y_diab, mutation_method='swap', mutation_rate=0.05)
        >>> print(results)
        {'selected': array([...]), 'R2': 0.45, 'R2pen': 0.42}
        >>> # Using AIC
        >>> results_aic = GA.select(X_diab, y_diab, fitness_function='aic')
        >>> print(results_aic)
        {'selected': array([...]), 'AIC': -234.5}
        >>> # Using BIC
        >>> results_bic = GA.select(X_diab, y_diab, fitness_function='bic')
        >>> print(results_bic)
        {'selected': array([...]), 'BIC': -245.3}

    """
    # Type checks for X, y
    if not isinstance(X, (np.ndarray, pd.DataFrame)):
        raise TypeError(f"X must be a numpy array or pandas DataFrame, got {type(X)}")
    if not isinstance(y, (np.ndarray, pd.Series)):
        raise TypeError(f"y must be a numpy array or pandas Series, got {type(y)}")

    # Convert to numpy arrays
    if isinstance(X, pd.DataFrame):
        X_arr = X.to_numpy()
    else:
        X_arr = np.asarray(X)
    
    if isinstance(y, pd.Series):
        y_arr = y.to_numpy()
    else:
        y_arr = np.asarray(y)

    # Dimension checks
    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2D with shape (n_samples, n_features), got ndim={X_arr.ndim}")
    if y_arr.ndim != 1:
        raise ValueError(f"y must be 1D with shape (n_samples,), got ndim={y_arr.ndim}")

    n_samples, n_features = X_arr.shape
    if n_samples == 0 or n_features == 0:
        raise ValueError(f"X must have positive shape, got {X_arr.shape}")

    # Sample size consistency
    if y_arr.shape[0] != n_samples:
        raise ValueError(f"X and y must have same number of samples: X has {n_samples}, y has {y_arr.shape[0]}")

    # Numeric + finite checks
    if not np.issubdtype(X_arr.dtype, np.number):
        raise TypeError("X must be numeric")
    if not np.issubdtype(y_arr.dtype, np.number):
        raise TypeError("y must be numeric")

    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X contains NaN or inf")
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("y contains NaN or inf")

    # Parameter checks
    if fitness_function not in {"r2", "aic", "bic"}:
        raise ValueError("fitness_function must be one of {'r2','aic','bic'}")

    if not isinstance(n_gen, int) or n_gen <= 0:
        raise ValueError("n_gen must be a positive integer")

    if pop_size is not None and (not isinstance(pop_size, int) or pop_size < 2):
        raise ValueError("pop_size must be an int >= 2 (or None)")

    if not (0.0 <= mutation_rate <= 1.0):
        raise ValueError("mutation_rate must be in [0, 1]")

    if mutation_method not in {"flip", "swap"}:
        raise ValueError("mutation_method must be 'flip' or 'swap'")

    if not isinstance(elitism, bool):
        raise TypeError("elitism must be boolean")
    if not isinstance(ranked, bool):
        raise TypeError("ranked must be boolean")
    if not isinstance(verbose, bool):
        raise TypeError("verbose must be boolean")

    if selection_method not in {"tournament", "hybrid", "proportional"}:
        raise ValueError("selection_method must be one of {'tournament','hybrid','proportional'}")

    if selection_method == "tournament":
        if not isinstance(tournament_size, int) or tournament_size < 2:
            raise ValueError("tournament_size must be an int >= 2")

    if crossover_method not in {"single", "two_point", "uniform", "correlated"}:
        raise ValueError("crossover_method must be one of {'single','two_point','uniform','correlated'}")

    if crossover_method == "uniform" and not (0.0 <= uniform_rate <= 1.0):
        raise ValueError("uniform_rate must be in [0, 1]")

    if crossover_method == "correlated" and not (0.0 <= switch_prob <= 1.0):
        raise ValueError("switch_prob must be in [0, 1]")

    if not (0.0 < generation_gap <= 1.0):
        raise ValueError("generation_gap must be in (0, 1]")

    if fitness_function == "r2":
        if not isinstance(k, int) or k < 2:
            raise ValueError("k must be an int >= 2 when fitness_function='r2'")
        if k > n_samples:
            raise ValueError(f"k cannot exceed n_samples: k={k}, n_samples={n_samples}")
        if penalty < 0:
            raise ValueError("penalty must be >= 0 when fitness_function='r2'")

    if not isinstance(n_workers, int) or n_workers == 0 or n_workers < -1:
        raise ValueError("n_workers must be a positive int or -1")

    if not isinstance(patience, int) or patience < 0:
        raise ValueError("patience must be an int >= 0")

    if not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")

    if not hasattr(model, "fit"):
        raise TypeError("model must have a .fit method")
    
    X = X_arr
    y = y_arr
    # initialize
    np.random.seed(seed)

    if pop_size is None:
        pop_size = n_features * 2  # default number of population, the suggested population size is between n_features and 2*n_features

    # Cross-parameter check: tournament_size vs pop_size
    if selection_method == "tournament" and tournament_size > pop_size:
        raise ValueError(f"tournament_size ({tournament_size}) cannot exceed pop_size ({pop_size})")

    population = generate_init_population(pop_size=pop_size,num_features=n_features)
    best_chromosome = None 
    best_fitness_value = -np.inf 
    best_r2 = -np.inf  # only used for R² fitness
    best_r2_pen = -np.inf  # only used for R² fitness


    early_stop_count = 0


    # evolution loop (sequential)
    for gen in range(n_gen):
        # calculate fitness score for each population based on selected fitness function
        # choose evaluator by fitness_function (keep cal_fitness internal n_jobs=1 to avoid nested parallelism)
        if fitness_function == "r2":
            _eval = lambda chrom: cal_fitness(X, y, model, chrom, k, penalty, n_jobs=1)  # returns (cv_r2, penalized_r2)
            _returns_two_cols = True
        elif fitness_function == "aic":
            _eval = lambda chrom: cal_fitness_aic(X, y, model, chrom)                    # returns scalar
            _returns_two_cols = False
        elif fitness_function == "bic":
            _eval = lambda chrom: cal_fitness_bic(X, y, model, chrom)                    # returns scalar
            _returns_two_cols = False
        else:
            raise ValueError(f"Unknown fitness_function: {fitness_function}")
        # evaluate fitness for the whole population (parallel)
        if n_workers == 1:
            fitness_scores = [_eval(chromosome) for chromosome in population]
        else:
            fitness_scores = Parallel(n_jobs=n_workers)(
                delayed(_eval)(chromosome) for chromosome in population
            )

        fitness_scores = np.asarray(fitness_scores)

        # unify outputs
        if _returns_two_cols:
            # fitness_scores is p x 2: col0 = CV R2, col1 = penalized R2
            fitness = fitness_scores[:, 1]
        else:
            # fitness_scores is p: scalar fitness
            fitness = fitness_scores

        # rank fitness if specified
        if ranked:
            fitness = rank_fitness(fitness)

        # current best individual 
        current_best_idx = np.argmax(fitness)
        
        # Get actual fitness value (not ranked) for comparison
        if fitness_function == 'r2':
            current_best_fitness_value = fitness_scores[current_best_idx][1]  # penalized R²
            current_best_r2 = fitness_scores[current_best_idx][0]  # CV R²
        else:
            current_best_fitness_value = fitness_scores[current_best_idx]

        # Update best chromosome if current is better
        if current_best_fitness_value > best_fitness_value:
            best_fitness_value = current_best_fitness_value
            if fitness_function == 'r2':
                best_r2 = current_best_r2
                best_r2_pen = current_best_fitness_value
            best_chromosome = population[current_best_idx]
            early_stop_count = 0  # reset early stopping counter
        else:
            early_stop_count += 1

        if verbose and (gen % 10 == 0 or gen == n_gen - 1):
            # print progress based on fitness function
            if fitness_function == 'r2':
                print(f"Gen {gen}: Best Fitness (CV R2) = {best_r2:.4f}, Best Fitness (Penalized): {best_r2_pen:.4f}")
            elif fitness_function == 'aic':
                print(f"Gen {gen}: Best Fitness (AIC) = {-best_fitness_value:.4f}")
            elif fitness_function == 'bic':
                print(f"Gen {gen}: Best Fitness (BIC) = {-best_fitness_value:.4f}")
        
        # check early stopping
        if early_stop_count >= patience:
            if verbose:
                print(f"Early stopping at generation {gen} due to no improvement in {patience} generations.")
            break
        # create new population
        new_population = []
        
        # Generation gap: keep best (1 - generation_gap) proportion of population
        n_keep = int(pop_size * (1 - generation_gap))
        if n_keep > 0:
            # Sort by fitness (descending) and keep the best n_keep individuals
            sorted_indices = np.argsort(fitness)[::-1]
            for i in range(n_keep):
                new_population.append(population[sorted_indices[i]].copy())

        # elitist strategy: keep the best individual (ensure it's defined)
        # Only apply if generation_gap == 1.0 (otherwise already keeping best individuals)
        if elitism and generation_gap == 1.0:
            if best_chromosome is not None:
                # append a copy to avoid accidental in-place changes
                new_population.append(best_chromosome.copy())
            else:
                # fallback: use the current generation's best individual
                new_population.append(population[current_best_idx].copy())

        # build new population until we reach pop_size
        while len(new_population) < pop_size:

            # selection 
            if selection_method == "tournament":
                parent1, parent2 = tournament_selection(population, fitness, tournament_size)
            elif selection_method == "proportional":
                parent1, parent2 = selection_proportional(population, fitness)
            else:  # hybrid
                parent1, parent2 = selection(population, fitness)

            # crossover
            if crossover_method == "two_point":
                child1, child2 = two_point_crossover(parent1, parent2)
            elif crossover_method == "uniform":
                child1, child2 = uniform_crossover(parent1, parent2, uniform_rate)
            elif crossover_method == "correlated":
                child1, child2 = correlated_crossover(parent1, parent2, switch_prob)
            else:  # default: single-point
                child1, child2 = crossover(parent1, parent2)

            # mutation
            child1 = mutate(child1, mutation_rate, mutation_method)
            child2 = mutate(child2, mutation_rate, mutation_method) 


            new_population.append(child1)
            if len(new_population) < pop_size:
                new_population.append(child2)

        # replace the population for the next generation
        population = np.array(new_population)

    # we return the best individual found throughout the generations instead of the last one, many implementations on the Internet return the last one
    selected_feature_ind = np.where(best_chromosome == 1)[0]
    
    # Prepare return dictionary based on fitness function
    if fitness_function == 'r2':
        return {
            "selected": selected_feature_ind, 
            "R2": best_r2, 
            "R2pen": best_r2_pen,
            "fitness": best_r2_pen
        }
    elif fitness_function == 'aic':
        return {
            "selected": selected_feature_ind,
            "AIC": -best_fitness_value,  # return actual AIC (positive)
            "fitness": best_fitness_value  # negative AIC used internally
        }
    elif fitness_function == 'bic':
        return {
            "selected": selected_feature_ind,
            "BIC": -best_fitness_value,  # return actual BIC (positive)
            "fitness": best_fitness_value  # negative BIC used internally
        }
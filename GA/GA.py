import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score 
from binascii import Error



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


def cal_fitness(X, y, model, chromosome, k, penalty):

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
        scores = cross_val_score(model, X_subset, y, cv=k, scoring='r2')
        mean_cv_r2 = np.mean(scores)
    except ValueError:
        return [-np.inf, -np.inf]
    mean_cv_r2_pen = mean_cv_r2 - penalty * len(selected_features)/len(chromosome)
    
    return [mean_cv_r2, mean_cv_r2_pen]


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
           k = 10, # k-fold CV
           verbose = True, # print progress
           n_jobs =1, # placeholder for  parallel jobs
           seed = 42,
           patience = 30 # early stopping patience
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
        k: int
            Number of folds for cross-validation. Default is 10.
        verbose: bool
            Whether to print progress. Default is True.
        n_jobs: int
            Number of parallel jobs (not implemented in this version). Default is 1.
        seed: int
            Random seed for reproducibility. Default is 42.
        patience: int
            Number of generations with no improvement to wait before early stopping. Default is 30.
    Returns
    -------
        result: dict
            Dictionary containing:
                'selected': indices of selected features (0-based),
                'R2': best cross-validated R2,
                'R2pen': best penalized R2.

    Example
    -------
        >>> from sklearn.datasets import load_diabetes
        >>> X_diab, y_diab = load_diabetes(return_X_y=True, as_frame=True)
        >>> from GA import GA
        >>> results = GA.select(X_diab, y_diab, mutation_method='swap', mutation_rate=0.05)
        >>> print(results)
        {'selected': array([...]), 'R2': 0.45, 'R2pen': 0.42}

    """
    # Check that X is 2-dimensional and y is 1-dimensional
    if (isinstance(X, (np.ndarray, pd.DataFrame)) and 
        isinstance(y, (np.ndarray, pd.Series))):
        
        # X must have shape (n_samples, n_features)
        if np.ndim(X) != 2:
            raise Error("X must be a 2D array or DataFrame.")
        
        # y must have shape (n_samples,)
        if np.ndim(y) != 1:
            raise Error("y must be a 1D array or Series.")
    else:
        raise Error("Unsupported data types for X and y.")

    # initialize
    n_features = X.shape[1]
    np.random.seed(seed)

    if pop_size is None:
        pop_size = n_features * 2  # default number of population, the suggested population size is between n_features and 2*n_features

    population = generate_init_population(pop_size=pop_size,num_features=n_features)
    best_chromosome = None 
    best_r2_pen = -np.inf 
    best_r2 = -np.inf


    early_stop_count = 0


    # evolution loop (sequential)
    for gen in range(n_gen):
        # calculate fitness score for each population
        fitness_scores = [cal_fitness(X, y, model, chromosome, k, penalty) for chromosome in population]
        fitness_scores = np.array(fitness_scores) # p x 2 matrix 1st col: CV R2, 2nd col: penalized R2
        # use penalized R2 for selection
        fitness = fitness_scores[:,1]  
        # rank fitness if specified
        if ranked:
            fitness = rank_fitness(fitness)

        # current best individual 
        current_best_idx = np.argmax(fitness) # order by penalized Rsquared
        current_best_fitness = fitness_scores[current_best_idx]

        if current_best_fitness[1] > best_r2_pen:
            best_r2_pen = current_best_fitness[1]
            best_r2 = current_best_fitness[0]
            best_chromosome = population[current_best_idx]
            early_stop_count = 0  # reset early stopping counter
        else:
            early_stop_count += 1

        if verbose and (gen % 10 == 0 or gen == n_gen - 1):
            # print progress
            print(f"Gen {gen}: Best Fitness (CV R2) = {best_r2:.4f}, Best Fitness (Penalized): {best_r2_pen:.4f}")
        # check early stopping
        if early_stop_count >= patience:
            if verbose:
                print(f"Early stopping at generation {gen} due to no improvement in {patience} generations.")
            break
        # create new population
        new_population = []

        # elitist strategy: keep the best individual (ensure it's defined)
        if elitism:
            if best_chromosome is not None:
                # append a copy to avoid accidental in-place changes
                new_population.append(best_chromosome.copy())
            else:
                # fallback: use the current generation's best individual
                new_population.append(population[current_best_idx].copy())

        # build new population until we reach pop_size
        while len(new_population) < pop_size:
            # selection (use current generation's population and fitness)
            parent1, parent2 = selection(population, fitness)

            # crossover and mutation
            child1, child2 = crossover(parent1, parent2)
            child1 = mutate(child1, mutation_rate, method=mutation_method)
            child2 = mutate(child2, mutation_rate, method=mutation_method)

            new_population.append(child1)
            if len(new_population) < pop_size:
                new_population.append(child2)

        # replace the population for the next generation
        population = np.array(new_population)

    # we return the best individual found troughout the generations instead of the last one, many implementations on the Internet return the last one
    selected_feature_ind = np.where(best_chromosome == 1)[0] 
    return {"selected": selected_feature_ind, "R2": best_r2, "R2pen": best_r2_pen}
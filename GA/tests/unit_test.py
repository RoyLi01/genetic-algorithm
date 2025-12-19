import pytest
import numpy as np
from sklearn.linear_model import LinearRegression
import GA.GA as GA


@pytest.fixture
def simple_data():
    """Create simple synthetic data for testing."""
    np.random.seed(243)
    n = 100
    X = np.random.randn(n, 10)
    y = 2*X[:, 0] + 4*X[:, 1] - 3*X[:, 2] + np.random.randn(n) * 0.1
    return X, y

# Test: generate_init_population
def test_population_output_shape():
    """Test that output has correct shape."""
    pop = GA.generate_init_population(pop_size=20, num_features=10)
    assert pop.shape == (20, 10)

def test_population_binary_values():
    """Test that all values are binary (0 or 1)."""
    pop = GA.generate_init_population(pop_size=50, num_features=15)
    assert np.all((pop == 0) | (pop == 1))

def test_population_min_features():
    """Test that each individual has at least min_features selected."""
    pop = GA.generate_init_population(pop_size=100, num_features=20, min_features=5)
    feature_counts = np.sum(pop, axis=1)
    assert np.all(feature_counts >= 5)

def test_population_max_features():
    """Test that each individual has at most max_features selected."""
    pop = GA.generate_init_population(pop_size=100, num_features=20, 
                                      min_features=2, max_features=8)
    feature_counts = np.sum(pop, axis=1)
    assert np.all(feature_counts <= 8)

# Test: cal_fitness, cal_fitness_aic, cal_fitness_bic
def test_fitness_returns_list(simple_data):
    """Test that cal_fitness returns a list of two values."""
    X, y = simple_data
    model = LinearRegression()
    chromosome = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    result = GA.cal_fitness(X, y, model, chromosome, k=5, penalty=0.02)
    assert isinstance(result, list)
    assert len(result) == 2

def test_fitness_empty_chromosome(simple_data):
    """Test that empty chromosome returns -inf."""
    X, y = simple_data
    model = LinearRegression()
    chromosome = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    result = GA.cal_fitness(X, y, model, chromosome, k=5, penalty=0.02)
    assert result[0] == -np.inf
    assert result[1] == -np.inf

def test_fitness_dimension_mismatch():
    """When X and y have mismatched dimensions, cross_val_score raises ValueError, function should return -inf."""
    np.random.seed(42)
    X = np.random.randn(100, 10)  
    y = np.random.randn(50)        
    model = LinearRegression()
    chromosome = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    result = GA.cal_fitness(X, y, model, chromosome, k=5, penalty=0.02)
    assert result[0] == -np.inf
    assert result[1] == -np.inf

def test_fitness_aic_returns_scalar(simple_data):
    """Test that cal_fitness_aic returns a scalar."""
    X, y = simple_data
    model = LinearRegression()
    chromosome = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    result = GA.cal_fitness_aic(X, y, model, chromosome)
    assert isinstance(result, (int, float))

def test_fitness_bic_returns_scalar(simple_data):
    """Test that cal_fitness_bic returns a scalar."""
    X, y = simple_data
    model = LinearRegression()
    chromosome = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    result = GA.cal_fitness_bic(X, y, model, chromosome)
    assert isinstance(result, (int, float))

# Test: rank_fitness
def test_rank_fitness_ordering():
    """Higher fitness should get higher rank."""
    fitness = [10, 20, 30]
    ranked = GA.rank_fitness(fitness)
    assert ranked[2] > ranked[1] > ranked[0]

def test_rank_output_length():
    """Test that output has same length as input."""
    fitness = [10, 20, 30]
    ranked = GA.rank_fitness(fitness)
    assert len(ranked) == len(fitness)

def test_rank_sums_to_one():
    """Test that ranked fitness sums to 1."""
    fitness = [10, 20, 30]
    ranked = GA.rank_fitness(fitness)
    assert abs(np.sum(ranked) - 1.0) < 1e-10

# Test: crossover functions
def check_children_basic(parent1, parent2, child1, child2):
    """Helper: check length, type, and gene source are valid."""
    assert isinstance(child1, np.ndarray)
    assert isinstance(child2, np.ndarray)
    assert len(child1) == len(parent1) == len(parent2)
    assert len(child2) == len(parent1) == len(parent2)
    # Each gene must come from corresponding parent1 or parent2
    for i in range(len(parent1)):
        assert child1[i] in (parent1[i], parent2[i])
        assert child2[i] in (parent1[i], parent2[i])

def test_crossover_single_point():
    """Test single-point crossover."""
    parent1 = np.array([1, 1, 1, 0, 0, 0])
    parent2 = np.array([0, 0, 0, 1, 1, 1])
    child1, child2 = GA.crossover(parent1, parent2)
    check_children_basic(parent1, parent2, child1, child2)

def test_crossover_two_point():
    """Test two-point crossover."""
    parent1 = np.array([1, 1, 1, 0, 0, 0, 1, 1])
    parent2 = np.array([0, 0, 0, 1, 1, 1, 0, 0])
    child1, child2 = GA.two_point_crossover(parent1, parent2)
    check_children_basic(parent1, parent2, child1, child2)

def test_crossover_uniform():
    """Test uniform crossover."""
    np.random.seed(42)
    parent1 = np.array([1, 1, 1, 0, 0, 0])
    parent2 = np.array([0, 0, 0, 1, 1, 1])
    child1, child2 = GA.uniform_crossover(parent1, parent2)
    check_children_basic(parent1, parent2, child1, child2)
    # Uniform crossover children are complementary
    assert np.all(child1 + child2 == parent1 + parent2)

def test_crossover_correlated():
    """Test correlated crossover."""
    np.random.seed(42)
    parent1 = np.array([1, 1, 1, 0, 0, 0])
    parent2 = np.array([0, 0, 0, 1, 1, 1])
    child1, child2 = GA.correlated_crossover(parent1, parent2)
    check_children_basic(parent1, parent2, child1, child2)

def test_crossover_short_chromosome_len2():
    """Test crossover with very short chromosome (len=2)."""
    parent1 = np.array([1, 1])
    parent2 = np.array([0, 0])
    np.random.seed(243)
    child1, child2 = GA.crossover(parent1, parent2)
    check_children_basic(parent1, parent2, child1, child2)
    # With len=2, child1 should be [1,0], child2 should be [0,1]
    assert np.array_equal(child1, np.array([1, 0]))
    assert np.array_equal(child2, np.array([0, 1]))

def test_crossover_short_chromosome_len1():
    """Test crossover with single-gene chromosome (len=1)."""
    parent1 = np.array([1])
    parent2 = np.array([0])
    child1, child2 = GA.crossover(parent1, parent2)
    check_children_basic(parent1, parent2, child1, child2)
    # With len=1 and crossover_point=1, no actual crossover happens
    assert np.array_equal(child1, parent1)
    assert np.array_equal(child2, parent2)

def test_uniform_crossover_p_extremes():
    """Test uniform crossover with p=1.0 and p=0.0."""
    parent1 = np.array([1, 1, 1, 1])
    parent2 = np.array([0, 0, 0, 0])

    # p = 1.0: always take from parent1
    c11, c12 = GA.uniform_crossover(parent1, parent2, p=1.0)
    assert np.array_equal(c11, parent1)
    assert np.array_equal(c12, parent2)

    # p = 0.0: always take from parent2
    c21, c22 = GA.uniform_crossover(parent1, parent2, p=0.0)
    assert np.array_equal(c21, parent2)
    assert np.array_equal(c22, parent1)

def test_correlated_crossover_switch_prob_zero():
    """switch_prob = 0: source never switches, use same parent throughout."""
    parent1 = np.array([1, 1, 1, 1])
    parent2 = np.array([0, 0, 0, 0])

    child1, child2 = GA.correlated_crossover(parent1, parent2, switch_prob=0.0)

    # Either child1 = parent1 and child2 = parent2, or vice versa
    cond1 = np.array_equal(child1, parent1) and np.array_equal(child2, parent2)
    cond2 = np.array_equal(child1, parent2) and np.array_equal(child2, parent1)
    assert cond1 or cond2

# Test: mutation functions
def test_mutate_flip_length():
    """Test flip mutation preserves length."""
    chromosome = np.array([1, 1, 1, 0, 0, 0])
    mutated = GA.mutate_flip(chromosome.copy(), mutation_rate=0.5)
    assert len(mutated) == len(chromosome)

def test_mutate_flip_binary():
    """Test flip mutation produces binary output."""
    np.random.seed(42)
    chromosome = np.array([1, 1, 1, 0, 0, 0])
    mutated = GA.mutate_flip(chromosome.copy(), mutation_rate=0.5)
    assert np.all((mutated == 0) | (mutated == 1))

def test_mutate_flip_zero_rate():
    """Test zero mutation rate produces no changes."""
    chromosome = np.array([1, 1, 1, 0, 0, 0])
    mutated = GA.mutate_flip(chromosome.copy(), mutation_rate=0.0)
    assert np.array_equal(mutated, chromosome)

def test_mutate_flip_full_rate():
    """Test mutation_rate=1.0 flips all bits."""
    chromosome = np.array([1, 1, 1, 0, 0, 0])
    expected = np.array([0, 0, 0, 1, 1, 1])
    mutated = GA.mutate_flip(chromosome.copy(), mutation_rate=1.0)
    assert np.array_equal(mutated, expected)

def test_mutate_flip_statistical_behavior():
    """Test flip mutation produces expected number of flips statistically."""
    np.random.seed(123)
    chromosome = np.array([1] * 50 + [0] * 50)
    mutation_rate = 0.1
    n_trials = 1000
    
    flip_counts = []
    for _ in range(n_trials):
        mutated = GA.mutate_flip(chromosome.copy(), mutation_rate)
        n_flips = np.sum(mutated != chromosome)
        flip_counts.append(n_flips)
    
    # Expected: mutation_rate * len(chromosome) = 0.1 * 100 = 10
    mean_flips = np.mean(flip_counts)
    # Allow some variance: should be roughly between 7 and 13
    assert 7 <= mean_flips <= 13, f"Expected ~10 flips, got {mean_flips}"

def test_mutate_flip_no_inplace_modification():
    """Test that mutate_flip doesn't modify original without copy."""
    original = np.array([1, 1, 0, 0])
    chromosome = original.copy()
    GA.mutate_flip(chromosome, mutation_rate=1.0)
    # chromosome should be modified but original should not
    assert not np.array_equal(original, chromosome)

def test_mutate_swap_preserves_count():
    """Test swap mutation preserves number of 1s."""
    np.random.seed(42)
    chromosome = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    mutated = GA.mutate_swap(chromosome.copy(), mutation_rate=0.5)
    assert np.sum(mutated) == np.sum(chromosome)

def test_mutate_swap_binary():
    """Test swap mutation produces binary output."""
    np.random.seed(42)
    chromosome = np.array([1, 1, 1, 0, 0, 0])
    mutated = GA.mutate_swap(chromosome.copy(), mutation_rate=0.5)
    assert np.all((mutated == 0) | (mutated == 1))

def test_mutate_swap_zero_rate():
    """Test zero mutation rate produces no changes for swap mutation."""
    chromosome = np.array([1, 1, 1, 0, 0, 0])
    mutated = GA.mutate_swap(chromosome.copy(), mutation_rate=0.0)
    assert np.array_equal(mutated, chromosome)

def test_mutate_swap_all_ones():
    """Test swap mutation with all-ones chromosome (no zeros to swap)."""
    chromosome = np.array([1, 1, 1, 1, 1])
    mutated = GA.mutate_swap(chromosome.copy(), mutation_rate=0.5)
    assert np.array_equal(mutated, chromosome)

def test_mutate_swap_all_zeros():
    """Test swap mutation with all-zeros chromosome (no ones to swap)."""
    chromosome = np.array([0, 0, 0, 0, 0])
    mutated = GA.mutate_swap(chromosome.copy(), mutation_rate=0.5)
    assert np.array_equal(mutated, chromosome)

def test_mutate_swap_single_one():
    """Test swap mutation with only one '1' and multiple '0's."""
    np.random.seed(42)
    chromosome = np.array([1, 0, 0, 0, 0, 0])
    mutated = GA.mutate_swap(chromosome.copy(), mutation_rate=0.3)
    # Should still have exactly one '1'
    assert np.sum(mutated) == 1
    assert len(mutated) == len(chromosome)

def test_mutate_swap_statistical_behavior():
    """Test swap mutation produces expected number of swaps statistically."""
    np.random.seed(456)
    chromosome = np.array([1] * 25 + [0] * 25)
    mutation_rate = 0.1
    n_trials = 1000
    
    swap_counts = []
    for _ in range(n_trials):
        mutated = GA.mutate_swap(chromosome.copy(), mutation_rate)
        # Count positions that changed
        n_changes = np.sum(mutated != chromosome)
        # Each swap changes 2 positions
        n_swaps = n_changes // 2
        swap_counts.append(n_swaps)
    
    # Expected swaps ≈ mutation_rate * len = 0.1 * 50 = 5
    mean_swaps = np.mean(swap_counts)
    # Allow variance: should be roughly 3 to 7
    assert 3 <= mean_swaps <= 7, f"Expected ~5 swaps, got {mean_swaps}"

def test_mutate_generic_flip():
    """Test generic mutate() function with flip method."""
    chromosome = np.array([1, 1, 1, 0, 0, 0])
    mutated = GA.mutate(chromosome.copy(), mutation_rate=0.0, method='flip')
    assert np.array_equal(mutated, chromosome)

def test_mutate_generic_swap():
    """Test generic mutate() function with swap method."""
    np.random.seed(42)
    chromosome = np.array([1, 1, 1, 0, 0, 0])
    mutated = GA.mutate(chromosome.copy(), mutation_rate=0.3, method='swap')
    assert np.sum(mutated) == np.sum(chromosome)

def test_mutate_invalid_method():
    """Test that invalid mutation method raises ValueError."""
    chromosome = np.array([1, 1, 0, 0])
    with pytest.raises(ValueError, match="Unknown mutation method"):
        GA.mutate(chromosome, mutation_rate=0.1, method='invalid_method')

def test_mutate_flip_edge_cases():
    """Test flip mutation with edge cases: very short and very long chromosomes."""
    # Single bit
    chrom1 = np.array([1])
    mutated1 = GA.mutate_flip(chrom1.copy(), mutation_rate=1.0)
    assert mutated1[0] == 0
    
    # Two bits
    chrom2 = np.array([1, 0])
    mutated2 = GA.mutate_flip(chrom2.copy(), mutation_rate=1.0)
    assert np.array_equal(mutated2, np.array([0, 1]))

def test_mutate_swap_different_proportions():
    """Test swap mutation preserves count with different proportions of 1s and 0s."""
    test_cases = [
        np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]),  # 10% ones
        np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0]),  # 50% ones
        np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0]),  # 90% ones
    ]
    
    np.random.seed(789)
    for chromosome in test_cases:
        original_count = np.sum(chromosome)
        mutated = GA.mutate_swap(chromosome.copy(), mutation_rate=0.2)
        assert np.sum(mutated) == original_count

def test_mutation_rate_boundaries():
    """Test mutation functions with boundary values for mutation_rate."""
    chromosome = np.array([1, 1, 0, 0, 1, 0])
    
    # Test flip with very small rate
    mutated_flip_small = GA.mutate_flip(chromosome.copy(), mutation_rate=0.001)
    assert len(mutated_flip_small) == len(chromosome)
    
    # Test flip with rate close to 1
    mutated_flip_large = GA.mutate_flip(chromosome.copy(), mutation_rate=0.999)
    assert len(mutated_flip_large) == len(chromosome)
    
    # Test swap with very small rate
    mutated_swap_small = GA.mutate_swap(chromosome.copy(), mutation_rate=0.001)
    assert np.sum(mutated_swap_small) == np.sum(chromosome)
    
    # Test swap with rate close to 1
    mutated_swap_large = GA.mutate_swap(chromosome.copy(), mutation_rate=0.999)
    assert np.sum(mutated_swap_large) == np.sum(chromosome)

# Test: selection functions
def check_parent_shape(pop, p1, p2):
    """Helper: parents' shape must match population's chromosome shape."""
    assert p1.shape == pop[0].shape
    assert p2.shape == pop[0].shape

def test_selection_hybrid():
    """Test hybrid selection (fitness-proportional + random)."""
    population = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])
    fitness = np.array([0.1, 0.2, 0.3, 0.4])
    parent1, parent2 = GA.selection(population, fitness)
    check_parent_shape(population, parent1, parent2)
    # Selected parents must be from population
    assert any(np.array_equal(parent1, pop) for pop in population)
    assert any(np.array_equal(parent2, pop) for pop in population)

def test_selection_high_fitness_more_likely():
    """Individual with highest fitness should be selected more frequently."""
    pop = np.array([[1, 0], [0, 1], [1, 1]])
    fitness = np.array([1, 1, 100])  
    np.random.seed(243)
    counts = {0: 0, 1: 0, 2: 0}
    for _ in range(500):
        p1, _ = GA.selection(pop, fitness)
        idx = np.where((pop == p1).all(axis=1))[0][0]
        counts[idx] += 1
    # Individual 2 (highest fitness) should be selected most often
    assert counts[2] > max(counts[0], counts[1])

def test_selection_tournament():
    """Test tournament selection."""
    population = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])
    fitness = np.array([0.1, 0.2, 0.3, 0.4])
    parent1, parent2 = GA.tournament_selection(population, fitness, k=2)
    check_parent_shape(population, parent1, parent2)
    # Selected parents must be from population
    assert any(np.array_equal(parent1, pop) for pop in population)
    assert any(np.array_equal(parent2, pop) for pop in population)

def test_selection_proportional():
    """Test proportional selection."""
    population = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]])
    fitness = np.array([0.1, 0.2, 0.3, 0.4])
    parent1, parent2 = GA.selection_proportional(population, fitness)
    check_parent_shape(population, parent1, parent2)
    # Selected parents must be from population
    assert any(np.array_equal(parent1, pop) for pop in population)
    assert any(np.array_equal(parent2, pop) for pop in population)

def test_selection_proportional_high_fitness_more_likely():
    """Proportional selection: highest fitness should be selected more frequently."""
    pop = np.array([[1, 0], [0, 1], [1, 1]])
    fitness = np.array([1, 1, 100])
    np.random.seed(243)
    counts = {0: 0, 1: 0, 2: 0}
    for _ in range(500):
        p1, _ = GA.selection_proportional(pop, fitness)
        idx = np.where((pop == p1).all(axis=1))[0][0]
        counts[idx] += 1
    # Individual 2 (highest fitness) should be selected most often
    assert counts[2] > max(counts[0], counts[1])

def test_tournament_selection_picks_best_from_group():
    """Tournament selection must pick the best individual from sampled group."""
    pop = np.array([
        [1, 0],  
        [0, 1],  
        [1, 1],  # fitness highest
        [0, 0]   
    ])
    fitness = np.array([1, 5, 100, 0.1])

    for _ in range(20):
        p1, _ = GA.tournament_selection(pop, fitness, k=4)
        # When k=4, must select pop[2] (highest fitness=100)
        assert np.array_equal(p1, pop[2])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

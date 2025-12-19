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


# Valid checks for the package

def test_select_invalid_X_type(simple_data):
    X, y = simple_data
    with pytest.raises(TypeError, match="X must be"):
        GA.select(list(X), y, verbose=False)   # list -> invalid

def test_select_invalid_y_type(simple_data):
    X, y = simple_data
    with pytest.raises(TypeError, match="y must be"):
        GA.select(X, list(y), verbose=False)   # list -> invalid

def test_select_X_not_2d(simple_data):
    X, y = simple_data
    with pytest.raises(ValueError, match="X must be 2D"):
        GA.select(X[:, 0], y, verbose=False)   # 1D X

def test_select_y_not_1d(simple_data):
    X, y = simple_data
    y2d = y.reshape(-1, 1)
    with pytest.raises(ValueError, match="y must be 1D"):
        GA.select(X, y2d, verbose=False)

def test_select_X_y_mismatched_n(simple_data):
    X, y = simple_data
    with pytest.raises(ValueError, match="same number of samples"):
        GA.select(X, y[:-1], verbose=False)

def test_select_nan_in_X(simple_data):
    X, y = simple_data
    X = X.copy()
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="X contains NaN or inf"):
        GA.select(X, y, verbose=False)

def test_select_invalid_fitness_function(simple_data):
    X, y = simple_data
    with pytest.raises(ValueError, match="fitness_function must be"):
        GA.select(X, y, fitness_function="rmse", verbose=False)

def test_select_invalid_mutation_rate(simple_data):
    X, y = simple_data
    with pytest.raises(ValueError, match="mutation_rate must be"):
        GA.select(X, y, mutation_rate=1.5, verbose=False)

def test_select_invalid_mutation_method(simple_data):
    X, y = simple_data
    with pytest.raises(ValueError, match="mutation_method must be"):
        GA.select(X, y, mutation_method="gaussian", verbose=False)

def test_select_invalid_generation_gap(simple_data):
    X, y = simple_data
    with pytest.raises(ValueError, match="generation_gap must be"):
        GA.select(X, y, generation_gap=0.0, verbose=False)

def test_select_k_too_large(simple_data):
    X, y = simple_data
    with pytest.raises(ValueError, match="k cannot exceed"):
        GA.select(X, y, fitness_function="r2", k=X.shape[0] + 1, verbose=False)

def test_select_penalty_negative(simple_data):
    X, y = simple_data
    with pytest.raises(ValueError, match="penalty must be"):
        GA.select(X, y, fitness_function="r2", penalty=-0.1, verbose=False)

def test_select_invalid_n_workers(simple_data):
    X, y = simple_data
    with pytest.raises(ValueError, match="n_workers must be"):
        GA.select(X, y, n_workers=0, verbose=False)

def test_select_seed_not_int(simple_data):
    X, y = simple_data
    with pytest.raises(TypeError, match="seed must be"):
        GA.select(X, y, seed="42", verbose=False)

def test_select_tournament_size_exceeds_pop_size(simple_data):
    X, y = simple_data
    with pytest.raises(ValueError, match="cannot exceed pop_size"):
        GA.select(
            X, y,
            selection_method="tournament",
            pop_size=5,
            tournament_size=6,
            verbose=False
        )

def test_select_model_missing_fit(simple_data):
    X, y = simple_data

    class BadModel:
        pass

    with pytest.raises(TypeError, match="model must have a .fit"):
        GA.select(X, y, model=BadModel(), verbose=False)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


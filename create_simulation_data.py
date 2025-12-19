"""
Create simulation dataset with known ground truth for testing feature selection.
"""
import numpy as np
import pandas as pd

def create_simulation_data(n_samples=300, n_true_features=5, n_noise_features=20, 
                          noise_level=1.0, seed=42):
    """
    Create simulation dataset with known ground truth.
    
    Parameters:
    -----------
    n_samples : int
        Number of observations
    n_true_features : int
        Number of features that truly affect y
    n_noise_features : int
        Number of irrelevant noise features
    noise_level : float
        Standard deviation of noise added to y
    seed : int
        Random seed for reproducibility
        
    Returns:
    --------
    X : np.ndarray
        Feature matrix (n_samples, n_true_features + n_noise_features)
    y : np.ndarray
        Target variable
    true_features : list
        Indices of true features (0-indexed)
    coefficients : np.ndarray
        True coefficients used to generate y
    """
    np.random.seed(seed)
    
    # Step 1: Create true features
    X_true = np.random.randn(n_samples, n_true_features)
    
    # Step 2: Create y using linear function with known coefficients
    # Use varied coefficients (some positive, some negative)
    coefficients = np.array([3.0, -2.5, 1.8, -1.2, 2.0])[:n_true_features]
    
    # Generate y = X_true @ coefficients + noise
    y = X_true @ coefficients + np.random.randn(n_samples) * noise_level
    
    # Step 3: Create unrelated noise features
    X_noise = np.random.randn(n_samples, n_noise_features)
    
    # Step 4: Combine all features (true features come first)
    X = np.column_stack([X_true, X_noise])
    
    # True features are indices 0 to n_true_features-1
    true_features = list(range(n_true_features))
    
    return X, y, true_features, coefficients


def save_simulation_data(X, y, true_features, filename="simulation_data.dat"):
    """Save simulation data to file in .dat format (space-separated text)."""
    # Create DataFrame with feature names
    n_features = X.shape[1]
    feature_names = [f"X{i}" for i in range(n_features)]
    
    # Combine X and y
    data = np.column_stack([y, X])
    column_names = ["y"] + feature_names
    
    # Create DataFrame
    df = pd.DataFrame(data, columns=column_names)
    
    # Save as space-separated text file
    df.to_csv(filename, sep=' ', index=False, float_format='%.6f')
    
    print(f"✓ Saved simulation data to {filename}")
    print(f"  - Samples: {X.shape[0]}")
    print(f"  - Total features: {X.shape[1]}")
    print(f"  - True features: {true_features}")
    
    # Also save metadata about true features
    metadata_file = filename.replace('.dat', '_metadata.txt')
    with open(metadata_file, 'w') as f:
        f.write(f"True features (0-indexed): {true_features}\n")
        f.write(f"Feature names: {', '.join([feature_names[i] for i in true_features])}\n")
    print(f"✓ Saved metadata to {metadata_file}")


if __name__ == "__main__":
    print("Creating simulation datasets...\n")
    
    # Scenario 1: Easy case (low noise, few features)
    print("Scenario 1: Easy (low noise, 20 total features)")
    X1, y1, true1, coef1 = create_simulation_data(
        n_samples=300,
        n_true_features=5,
        n_noise_features=15,
        noise_level=0.5,
        seed=42
    )
    save_simulation_data(X1, y1, true1, "simulation_easy.dat")
    print(f"  - True coefficients: {coef1}")
    print()
    
    # Scenario 2: Medium case (medium noise, moderate features, more samples)
    print("Scenario 2: Medium (medium noise, 30 total features, 400 samples)")
    X2, y2, true2, coef2 = create_simulation_data(
        n_samples=400,
        n_true_features=5,
        n_noise_features=25,
        noise_level=1.0,
        seed=123
    )
    save_simulation_data(X2, y2, true2, "simulation_medium.dat")
    print(f"  - True coefficients: {coef2}")
    print()
    
    # Scenario 3: Hard case (moderate noise, more features, more samples)
    print("Scenario 3: Hard (moderate noise, 40 total features, 600 samples)")
    X3, y3, true3, coef3 = create_simulation_data(
        n_samples=600,
        n_true_features=5,
        n_noise_features=35,
        noise_level=1.2,
        seed=456
    )
    save_simulation_data(X3, y3, true3, "simulation_hard.dat")
    print(f"  - True coefficients: {coef3}")
    print()
    
    print("✓ All simulation datasets created successfully!")

# Mutation Strategy Experiments
# Testing different mutation methods and rates on baseball dataset

import numpy as np
import pandas as pd
import GA.GA
import time

# Load baseball data
baseball = pd.read_table("Data/baseball.dat", sep=r'\s+')

Y = baseball['salary']
X = baseball.drop(columns=['salary'])
feature_names = X.columns

print("="*70)
print("MUTATION EXPERIMENTS - Baseball Dataset")
print("="*70)
print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
print()

# ============================================================================
# Experiment 1: Baseline (Flip mutation, rate=0.01)
# ============================================================================
print("="*70)
print("Experiment 1: Baseline")
print("="*70)
print("Settings: mutation_method='flip', mutation_rate=0.01")
print()

t0 = time.time()
results_baseline = GA.select(X, Y, penalty=0.02, verbose=True, n_gen=100, 
                             elitism=True, mutation_method='flip', 
                             mutation_rate=0.01)
fulltime = time.time() - t0

print(f"\nFull time: {fulltime:.6f} seconds")
print("\n--- Results ---")
print(f"Selected features (indices): {results_baseline['selected']}")
print(f"Selected feature names: {feature_names[results_baseline['selected']].tolist()}")
print(f"CV R2: {results_baseline['R2']:.6f}")
print(f"Pen CV R2: {results_baseline['R2pen']:.6f}")
print()

# ============================================================================
# Experiment 2: Flip mutation with higher rate
# ============================================================================
print("="*70)
print("Experiment 2: Flip mutation (rate=0.03)")
print("="*70)
print("Settings: mutation_method='flip', mutation_rate=0.03")
print()

t0 = time.time()
results_flip_high = GA.select(X, Y, penalty=0.02, verbose=True, n_gen=100,
                              elitism=True, mutation_method='flip',
                              mutation_rate=0.03)
fulltime = time.time() - t0

print(f"\nFull time: {fulltime:.6f} seconds")
print("\n--- Results ---")
print(f"Selected features (indices): {results_flip_high['selected']}")
print(f"Selected feature names: {feature_names[results_flip_high['selected']].tolist()}")
print(f"CV R2: {results_flip_high['R2']:.6f}")
print(f"Pen CV R2: {results_flip_high['R2pen']:.6f}")
print()

# ============================================================================
# Experiment 3: Swap mutation (rate=0.03)
# ============================================================================
print("="*70)
print("Experiment 3: Swap mutation (rate=0.03)")
print("="*70)
print("Settings: mutation_method='swap', mutation_rate=0.03")
print()

t0 = time.time()
results_swap = GA.select(X, Y, penalty=0.02, verbose=True, n_gen=100,
                        elitism=True, mutation_method='swap',
                        mutation_rate=0.03)
fulltime = time.time() - t0

print(f"\nFull time: {fulltime:.6f} seconds")
print("\n--- Results ---")
print(f"Selected features (indices): {results_swap['selected']}")
print(f"Selected feature names: {feature_names[results_swap['selected']].tolist()}")
print(f"CV R2: {results_swap['R2']:.6f}")
print(f"Pen CV R2: {results_swap['R2pen']:.6f}")
print()

# ============================================================================
# Experiment 4: Swap mutation (rate=0.05)
# ============================================================================
print("="*70)
print("Experiment 4: Swap mutation (rate=0.05)")
print("="*70)
print("Settings: mutation_method='swap', mutation_rate=0.05")
print()

t0 = time.time()
results_swap_med = GA.select(X, Y, penalty=0.02, verbose=True, n_gen=100,
                            elitism=True, mutation_method='swap',
                            mutation_rate=0.05)
fulltime = time.time() - t0

print(f"\nFull time: {fulltime:.6f} seconds")
print("\n--- Results ---")
print(f"Selected features (indices): {results_swap_med['selected']}")
print(f"Selected feature names: {feature_names[results_swap_med['selected']].tolist()}")
print(f"CV R2: {results_swap_med['R2']:.6f}")
print(f"Pen CV R2: {results_swap_med['R2pen']:.6f}")
print()

# ============================================================================
# Summary
# ============================================================================
print("="*70)
print("SUMMARY")
print("="*70)

results_summary = pd.DataFrame({
    'Experiment': [
        '1: Baseline (Flip 0.01)',
        '2: Flip 0.03',
        '3: Swap 0.03',
        '4: Swap 0.05'
    ],
    'R2': [
        results_baseline['R2'],
        results_flip_high['R2'],
        results_swap['R2'],
        results_swap_med['R2']
    ],
    'R2_pen': [
        results_baseline['R2pen'],
        results_flip_high['R2pen'],
        results_swap['R2pen'],
        results_swap_med['R2pen']
    ],
    'N_features': [
        len(results_baseline['selected']),
        len(results_flip_high['selected']),
        len(results_swap['selected']),
        len(results_swap_med['selected'])
    ]
})

print(results_summary.to_string(index=False))
print()

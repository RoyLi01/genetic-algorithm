# Fitness Function Experiments
# Testing R², AIC, and BIC on diabetes dataset

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
import GA.GA
import time

# Load diabetes data
X_diab, y_diab = load_diabetes(return_X_y=True, as_frame=True)
feature_names = X_diab.columns

print("="*70)
print("FITNESS FUNCTION EXPERIMENTS - Diabetes Dataset")
print("="*70)
print(f"Dataset: {X_diab.shape[0]} samples, {X_diab.shape[1]} features")
print()

# ============================================================================
# Experiment 1: R² (Cross-validated with penalty - baseline)
# ============================================================================
print("="*70)
print("Experiment 1: R² Fitness (Baseline)")
print("="*70)
print("Settings: fitness_function='r2', penalty=0.02")
print()

t0 = time.time()
results_r2 = GA.select(X_diab, y_diab, penalty=0.02, verbose=True, n_gen=100, 
                       elitism=True, fitness_function='r2')
fulltime = time.time() - t0

print(f"\nFull time: {fulltime:.6f} seconds")
print("\n--- Results ---")
print(f"Selected features (indices): {results_r2['selected']}")
print(f"Selected feature names: {feature_names[results_r2['selected']].tolist()}")
print(f"CV R2: {results_r2['R2']:.6f}")
print(f"Pen CV R2: {results_r2['R2pen']:.6f}")
print()

# ============================================================================
# Experiment 2: AIC (Akaike Information Criterion)
# ============================================================================
print("="*70)
print("Experiment 2: AIC Fitness")
print("="*70)
print("Settings: fitness_function='aic'")
print()

t0 = time.time()
results_aic = GA.select(X_diab, y_diab, verbose=True, n_gen=100,
                        elitism=True, fitness_function='aic')
fulltime = time.time() - t0

print(f"\nFull time: {fulltime:.6f} seconds")
print("\n--- Results ---")
print(f"Selected features (indices): {results_aic['selected']}")
print(f"Selected feature names: {feature_names[results_aic['selected']].tolist()}")
print(f"AIC: {results_aic['AIC']:.6f}")
print()

# ============================================================================
# Experiment 3: BIC (Bayesian Information Criterion)
# ============================================================================
print("="*70)
print("Experiment 3: BIC Fitness")
print("="*70)
print("Settings: fitness_function='bic'")
print()

t0 = time.time()
results_bic = GA.select(X_diab, y_diab, verbose=True, n_gen=100,
                        elitism=True, fitness_function='bic')
fulltime = time.time() - t0

print(f"\nFull time: {fulltime:.6f} seconds")
print("\n--- Results ---")
print(f"Selected features (indices): {results_bic['selected']}")
print(f"Selected feature names: {feature_names[results_bic['selected']].tolist()}")
print(f"BIC: {results_bic['BIC']:.6f}")
print()

# ============================================================================
# Validation: Calculate R² for AIC and BIC selected features
# ============================================================================
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

print("="*70)
print("Cross-Validation R² for All Methods")
print("="*70)

# R² method (already have R²)
r2_cv = results_r2['R2']

# AIC method - calculate R²
X_aic = X_diab.iloc[:, results_aic['selected']]
model = LinearRegression()
scores_aic = cross_val_score(model, X_aic, y_diab, cv=10, scoring='r2')
aic_cv_r2 = np.mean(scores_aic)

# BIC method - calculate R²
X_bic = X_diab.iloc[:, results_bic['selected']]
scores_bic = cross_val_score(model, X_bic, y_diab, cv=10, scoring='r2')
bic_cv_r2 = np.mean(scores_bic)

print(f"R² method:  CV R² = {r2_cv:.6f} ({len(results_r2['selected'])} features)")
print(f"AIC method: CV R² = {aic_cv_r2:.6f} ({len(results_aic['selected'])} features)")
print(f"BIC method: CV R² = {bic_cv_r2:.6f} ({len(results_bic['selected'])} features)")
print()

# ============================================================================
# Summary
# ============================================================================
print("="*70)
print("SUMMARY")
print("="*70)

results_summary = pd.DataFrame({
    'Method': ['R² (penalty=0.02)', 'AIC', 'BIC'],
    'N_features': [
        len(results_r2['selected']),
        len(results_aic['selected']),
        len(results_bic['selected'])
    ],
    'CV_R2': [r2_cv, aic_cv_r2, bic_cv_r2],
    'Selected_Features': [
        feature_names[results_r2['selected']].tolist(),
        feature_names[results_aic['selected']].tolist(),
        feature_names[results_bic['selected']].tolist()
    ]
})

print(results_summary.to_string(index=False))
print()


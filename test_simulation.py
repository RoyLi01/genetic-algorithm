"""
Test GA feature selection on simulation data with known ground truth.
"""
import numpy as np
import pandas as pd
from GA import select
import time

def load_simulation_data(filename):
    """Load simulation data from .dat file."""
    # Load data
    df = pd.read_csv(filename, sep=r'\s+')
    
    # y is first column, X is remaining columns
    y = df.iloc[:, 0].values
    X = df.iloc[:, 1:].values
    
    # Load true features from metadata file
    metadata_file = filename.replace('.dat', '_metadata.txt')
    with open(metadata_file, 'r') as f:
        first_line = f.readline()
        # Extract list from string like "True features (0-indexed): [0, 1, 2, 3, 4]"
        true_features_str = first_line.split(': ')[1].strip()
        true_features = eval(true_features_str)  # Safe here since we created the file
    
    return X, y, true_features


def evaluate_selection(selected_features, true_features):
    """
    Evaluate feature selection results.
    
    Returns:
    --------
    metrics : dict
        Dictionary with evaluation metrics
    """
    selected_set = set(selected_features)
    true_set = set(true_features)
    
    # True positives: correct features selected
    true_positives = len(selected_set & true_set)
    
    # False positives: noise features selected
    false_positives = len(selected_set - true_set)
    
    # False negatives: true features missed
    false_negatives = len(true_set - selected_set)
    
    # True negatives: noise features correctly not selected
    # (not really useful here, just for completeness)
    
    # Metrics
    precision = true_positives / len(selected_set) if len(selected_set) > 0 else 0
    recall = true_positives / len(true_set) if len(true_set) > 0 else 0
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    perfect_selection = (selected_set == true_set)
    
    return {
        'true_positives': true_positives,
        'false_positives': false_positives,
        'false_negatives': false_negatives,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'perfect_selection': perfect_selection,
        'n_selected': len(selected_set),
        'n_true': len(true_set)
    }


def test_scenario(filename, scenario_name, n_replications=10):
    """
    Test GA on one simulation scenario with multiple replications.
    """
    print(f"\n{'='*70}")
    print(f"Testing: {scenario_name}")
    print(f"{'='*70}")
    
    # Load data
    X, y, true_features = load_simulation_data(filename)
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"True features: {list(true_features)}")
    print(f"\nRunning {n_replications} replications...")
    
    # Store results from all replications
    all_results = []
    
    for i in range(n_replications):
        # Run GA with different seed each time
        result = select(
            X, y,
            n_gen=100,
            pop_size=None,
            mutation_rate=0.02,
            mutation_method='swap',
            elitism=True,
            verbose=False,
            seed=42 + i,
            patience=30
        )
        
        # Evaluate results
        selected = result['selected']
        metrics = evaluate_selection(selected, true_features)
        metrics['R2'] = result['R2']
        metrics['R2pen'] = result['R2pen']
        all_results.append(metrics)
        
        # Print progress
        status = "✓" if metrics['perfect_selection'] else "○"
        print(f"  Rep {i+1:2d}: {status} Selected {metrics['n_selected']} features, "
              f"Precision={metrics['precision']:.2f}, Recall={metrics['recall']:.2f}, "
              f"R²={metrics['R2']:.3f}")
    
    # Aggregate results
    print(f"\n{'-'*70}")
    print("Summary Statistics:")
    print(f"{'-'*70}")
    
    perfect_rate = np.mean([r['perfect_selection'] for r in all_results]) * 100
    avg_precision = np.mean([r['precision'] for r in all_results])
    avg_recall = np.mean([r['recall'] for r in all_results])
    avg_f1 = np.mean([r['f1_score'] for r in all_results])
    avg_r2 = np.mean([r['R2'] for r in all_results])
    avg_selected = np.mean([r['n_selected'] for r in all_results])
    avg_tp = np.mean([r['true_positives'] for r in all_results])
    avg_fp = np.mean([r['false_positives'] for r in all_results])
    
    print(f"Perfect selection rate:     {perfect_rate:.1f}%")
    print(f"Average # features selected: {avg_selected:.1f} (true: {len(true_features)})")
    print(f"Average true positives:     {avg_tp:.1f} / {len(true_features)}")
    print(f"Average false positives:    {avg_fp:.1f}")
    print(f"Average Precision:          {avg_precision:.3f}")
    print(f"Average Recall:             {avg_recall:.3f}")
    print(f"Average F1 Score:           {avg_f1:.3f}")
    print(f"Average R²:                 {avg_r2:.3f}")
    
    return all_results


if __name__ == "__main__":
    print("="*70)
    print("GA Feature Selection: Simulation Study with Known Ground Truth")
    print("="*70)
    
    start_time = time.time()
    
    # Test all scenarios
    results_easy = test_scenario("simulation_easy.dat", 
                                  "Scenario 1: Easy (low noise, 20 features)",
                                  n_replications=10)
    
    results_medium = test_scenario("simulation_medium.dat",
                                   "Scenario 2: Medium (medium noise, 30 features, 400 samples)", 
                                   n_replications=10)
    
    results_hard = test_scenario("simulation_hard.dat",
                                 "Scenario 3: Hard (moderate noise, 40 features, 600 samples)",
                                 n_replications=10)
    
    # Overall summary
    elapsed = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"Overall Summary")
    print(f"{'='*70}")
    print(f"Total time: {elapsed:.1f} seconds")
    print(f"Total replications: 30")
    print(f"\nConclusion:")
    print(f"  Easy scenario:   High success expected (low noise, few features)")
    print(f"  Medium scenario: Moderate success expected (more noise & features)")
    print(f"  Hard scenario:   Lower success expected (high noise, many features)")
    print(f"\n✓ Simulation study complete!")

# Generate a graph displaying the probability of voting correctly in the same elections for both phases.
from pathlib import Path
import csv
import matplotlib.pyplot as plt
from phase2.integrated import compare_experiments


def main():
    output = Path(__file__).resolve().parents[1] / 'results' / 'phase2'
    output.mkdir(exist_ok=True)
    sizes = [1, 3, 5, 11, 21, 51, 101]
    rows = [compare_experiments(n, repetitions=10000, seed=42+n) for n in sizes]
    with (output / 'integrated_results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plt.figure(figsize=(8, 5))
    plt.plot(sizes, [100*r['exact_cjt'] for r in rows], 'o-', label='Exact CJT')
    plt.plot(sizes, [100*r['phase1_accuracy'] for r in rows], 's--', label='Phase 1: direct votes')
    plt.plot(sizes, [100*r['phase2_accuracy'] for r in rows], 'x:', label='Phase 2: Bayesian votes (same signals)')
    plt.xlabel('Number of voters (odd N)')
    plt.ylabel('Correct majorities (%)')
    plt.title('Shared inputs: Phase 1 and Phase 2 agree exactly')
    plt.ylim(50, 101)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output / 'integrated_comparison.png', dpi=160)
    for row in rows:
        print(f"N={row['n']:3} exact={row['exact_cjt']:.4f} phase1={row['phase1_accuracy']:.4f} phase2={row['phase2_accuracy']:.4f}")


if __name__ == '__main__':
    main()

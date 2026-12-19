# Write experiments that provide CSV and figures.
import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from phase1.baseline import theoretical_accuracy
from phase5.metrics import summarize_runs
from phase4.simulation import paired_election

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "phase5"


def run_batch(n=51, q=0.6, rounds=4, repetitions=300, network='small_world', seed=42,
              degree=4, rewiring=0.1):
    if repetitions < 2:
        raise ValueError('At least two replications are needed for error correlations')
    runs = [paired_election(n=n, q=q, rounds=rounds, network=network, seed=seed+i,
                            degree=degree, rewiring=rewiring) for i in range(repetitions)]
    return summarize_runs(runs)


def save_results(rows, outdir, n, q):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir/'experiment_results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(8, 5))
    for mode in sorted(set(row['mode'] for row in rows)):
        subset = [r for r in rows if r['mode'] == mode]
        ax.errorbar([r['round'] for r in subset], [r['collective_accuracy'] for r in subset],
                    yerr=[1.96*r['collective_se'] for r in subset], marker='o', label=mode,
                    capsize=2)
    ax.axhline(theoretical_accuracy(n, q), linestyle='--', label='Exact CJT (independent)')
    ax.set(xlabel='Communication round', ylabel='Correct-majority probability',
           title=f'Paired CJT experiment (N={n}, q={q})', ylim=(0, 1.03))
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir/'collective_accuracy.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=51)
    parser.add_argument('--q', type=float, default=0.6)
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--repetitions', type=int, default=300)
    parser.add_argument('--network', choices=['ring','small_world','random','complete','hub','empty'],
                        default='small_world')
    parser.add_argument('--degree', type=int, default=4)
    parser.add_argument('--rewiring', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--outdir', type=Path, default=RESULTS_DIR,
                        help='Directory for CSV and figure outputs')
    args = parser.parse_args()
    rows = run_batch(args.n, args.q, args.rounds, args.repetitions, args.network,
                     args.seed, args.degree, args.rewiring)
    save_results(rows, args.outdir, args.n, args.q)
    for row in rows:
        if row['round'] in (0, args.rounds):
            print(f"{row['mode']:14} round={row['round']} majority={row['collective_accuracy']:.3f} "
                  f"individual={row['individual_accuracy']:.3f} correlation={row['error_correlation']:.3f}")
    print('Saved to', args.outdir)


if __name__ == '__main__':
    main()

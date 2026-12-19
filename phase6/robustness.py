# Run multiple experiments for each network type
import csv
from pathlib import Path
from phase5.experiments import run_batch

# Locate the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "phase6"


def sweep(repetitions=120):
    configs = [dict(n=n, q=q, rounds=3, network='small_world')
               for n in (11, 51, 101) for q in (0.55, 0.6, 0.7)]
    configs += [dict(n=51, q=0.6, rounds=3, network=network)
                for network in ('ring', 'random', 'hub', 'complete')]
    results = []

    for idx, cfg in enumerate(configs):
        rows = run_batch(**cfg, repetitions=repetitions, seed=42+idx*10000)
        for row in rows:
            if row['round'] == cfg['rounds']:
                results.append({**cfg, **row})

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = RESULTS_DIR / "sensitivity.csv"

    with output_file.open('w', newline='') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved to: {output_file}")

    return results


if __name__ == '__main__':
    sweep()

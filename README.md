# Analysing Condorcet's Jury Theorem using Agent-Based Modelling

An honours thesis research prototype investigating whether the epistemic reliability of majority voting persists when voters communicate and become informationally dependent.

> **Status:** All six planned phases have runnable code and automated checks. The model is a **stylised research prototype**. Numerical results are conditional on the model's assumptions.

## Research question

**How do different mechanisms of information sharing affect the epistemic reliability of majority voting when the independence assumption is relaxed?**

The central comparison is between independent voters, naive evidence sharing (repeated messages counted again), and source-aware sharing (each evidence ID counted once).

## Getting started

Requires Python 3.10+ with Tkinter available (usually included on Windows and macOS; some Linux distributions require `python3-tk`).

```bash
python -m pip install -r requirements.txt
python launch_gui.py
```

The GUI has four tabs:

1. **Network Explorer:** edit experiment parameters, generate a single election, and step through communication rounds. Green nodes favour state 1. Orange nodes favour state 0. Node size represents confidence. The histogram shows the distribution of beliefs. Changing a setting requires clicking **Generate election** again.
2. **Bayesian Agent Inspector:** enter reliability and a prior, then click signal 0 or 1 to see actual BayesianAgent updates and a posterior trajectory.
3. **Monte Carlo Results:** run paired trials for independent, naive and source-aware models; compare majority accuracy over rounds with the analytical CJT benchmark. This can take time for large populations or many repetitions.
4. **Model & Phases:** summary of model assumptions and description of the six-phases I organised this project into.

### Command-line experiments

Run from the repository root:

```bash
python -m pytest -q
python -m phase2.agent_inspector
python -m phase2.compare_phases
python -m phase5.experiments --n 51 --q 0.6 --rounds 4 --repetitions 300 --network small_world
python -m phase6.robustness
```

Outputs are saved under `results/`. Phase 5 supports `--seed`, `--degree`, `--rewiring`, and `--outdir` arguments; run `python -m phase5.experiments --help` for the full list.

## Six-phases

This was a deliberate decision as it helped me ensure that each stage worked as expected before developing the next stage and gave me a starting point.

| Phase | Directory | Responsibility                                                                                      |
|---|---|-----------------------------------------------------------------------------------------------------|
| 1 — Classical CJT | `phase1/` | Independent voters, majority rule, binomial accuracy                                                |
| 2 — Bayesian agents | `phase2/` | Log-odds updates, paired Phase 1/2 comparison (check Bayesian vs Bernoulli voters), agent inspector |
| 3 — Networks | `phase3/` | Create social graphs: ring, random, small-world, complete, hub, empty                               |
| 4 — Evidence exchange | `phase4/` | Evidence provenance, synchronous rounds, three information-handling conditions                      |
| 5 — Quantitative analysis | `phase5/` | Monte Carlo aggregation, collective/individual accuracy, correlation, CSV and plots                 |
| 6 — Robustness | `phase6/` | Sensitivity sweeps over population, signal accuracy and topology                                    |

All phases share the same core implementation through imports, the code is **not copied six times**.

```text
condorcet/
├── launch_gui.py
├── ui/
│   └── app.py
├── phase1/
│   └── baseline.py
├── phase2/
│   ├── bayesian.py
│   ├── integrated.py
│   ├── agent_inspector.py
│   └── compare_phases.py
├── phase3/
│   └── networks.py
├── phase4/
│   ├── communication.py
│   └── simulation.py
├── phase5/
│   ├── metrics.py
│   └── experiments.py
├── phase6/
│   └── robustness.py
├── tests/
├── requirements.txt
└── results/
```

## Model mechanics

Each simulated election samples a hidden binary truth state, then gives each voter a conditionally independent private binary signal of reliability `q`. Agents start with prior 0.5 and update by adding a log-likelihood ratio for each signal:

```
Lᵢ(t+1) = Lᵢ(t) + (2s − 1) × ln(q / (1 − q))
```

For `q > 0.5`, one private signal yields the same vote as the classical Bernoulli baseline. Phase 2 verifies this equivalence with paired inputs. Agents vote for their more probable state, with random tie-breaking. But ties are planned to be avoid altogether by enforcing an odd number of voters

The Phase 4 communication protocol is **synchronous**: each agent sends all evidence known at the beginning of a round to all graph neighbours. Messages are applied after the snapshot is built. Source-aware agents update once per evidence ID. Naive agents treat every message as a new observation. Evidence is transmitted truthfully, and the graph is fixed within an election. This is made to avoid any potential race conditions/async issues.

### Measurements

- **Collective accuracy:** fraction of simulated elections whose majority decision equals the true state.
- **Individual accuracy:** fraction of correct individual votes.
- **Error correlation:** mean pairwise correlation of correctness indicators across trials (undefined values are reported as NaN and accounted for in Robustness tests).
- **Mean confidence:** mean posterior probability assigned to each agent's preferred alternative.
- **Value supposed by CJT:** binomial correct-majority probability under independent voting as posited by Condorset.

## Testing and reproducibility

```bash
python -m pytest -q
```

Tests cover exact CJT calculations, voting logic, Bayesian updates, equivalence of Phase 1/2 votes on the same signals, network communication, source-awareness, and GUI parameter validation. Fix random seeds for reproducible experiments and compare Monte Carlo estimates with appropriate sampling uncertainty.

Note that these test **do not give the results**, they are meant to test that the code works as intended. You have to go to each phase and run the associated file to generate the results.

## Current limitations

- Stylised binary truth, symmetric signals, fixed network and neutral priors in network experiments.
- Every agent shares all available evidence with every neighbour each round; no bandwidth limits or strategic misinformation.
- Naive agents count all retransmissions as independent; source-aware agents perfectly recognise duplicate evidence IDs.
- Mean pairwise error correlation does not capture the full joint distribution of votes.
- Tests establish implementation correctness under chosen rules and does not necessarily establish universal CJT robustness.

Next improvements: limited communication, partial provenance recognition, stronger confidence calibration, additional paired experimental controls, parameter sensitivity analyses or whatever time permits :P.

## Selected references

- Condorcet, M. de. (1785). *Essai sur l'application de l'analyse à la probabilité des décisions rendues à la pluralité des voix*.
- List, C., & Goodin, R. E. (2001). Epistemic democracy: Generalizing the Condorcet jury theorem. *Journal of Political Philosophy, 9*(3), 277–306. https://doi.org/10.1111/1467-9760.00128
- Wallick, R. R. (2012). *Agent-Based Models in Public Choice* (doctoral dissertation), Chapter 3.
- Hahn, U., von Sydow, M., & Merdes, C. (2019). How communication can make voters choose less well. *Topics in Cognitive Science, 11*(1), 194–206. https://doi.org/10.1111/tops.12401
- DeMarzo, P. M., Vayanos, D., & Zwiebel, J. (2003). Persuasion bias, social influence, and unidimensional opinions. *Quarterly Journal of Economics, 118*(3), 909–968. https://doi.org/10.1162/00335530360698469
- Zollman, K. J. S. (2007). The communication structure of epistemic communities. *Philosophy of Science, 74*(5), 574–587. https://doi.org/10.1086/525605

## License

The original repository proposed the MIT license for code. Carry over the existing `LICENSE.md` from your repository after confirming the copyright holder; third-party articles and datasets are not covered by that license.

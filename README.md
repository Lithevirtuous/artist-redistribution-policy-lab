# Artist Redistribution Policy Lab

A dependency-free Python simulation for exploring the efficiency–inequality trade-off of a stylized commission-and-transfer policy in a superstar market.

This is a **scenario model**, not an empirical estimate or policy recommendation. It does not claim that artist talent literally follows a known distribution, that streams equal income, or that one parameter grid identifies a real-world optimum. Its purpose is to make assumptions, accounting identities, and sensitivity choices inspectable.

## Model

Artist productivity `q` is sampled from a seeded Pareto distribution. Under a flat commission rate `t` and quadratic effort cost `k e² / 2`, each artist chooses effort to maximize:

```text
(1 - t) q e - k e² / 2
```

The closed-form choice is `e* = (1 - t)q/k`. Commission revenue is redistributed equally to a configurable bottom share of artists, ranked by pre-transfer payoff. The simulation reports:

- gross output and total modeled surplus;
- average effort and the commission fund;
- mean and median final payoff;
- the Gini coefficient;
- average CRRA social welfare; and
- an explicit budget-balance error.

The grid search selects the tested policy with the highest modeled welfare. “Best” always means **best under the supplied assumptions and grid**.

## Run it

```bash
python policy_lab.py --output-dir results/demo
```

Useful options:

```bash
python policy_lab.py \
  --artists 10000 \
  --pareto-alpha 2.5 \
  --inequality-aversion 1.5 \
  --rates 0,0.1,0.2,0.3,0.4 \
  --recipient-shares 0.2,0.4,0.6 \
  --seed 42
```

Outputs include the full policy grid, the selected grid point, scenario parameters, and an SVG efficiency–inequality frontier. No external dataset or API credential is needed.

Run tests:

```bash
python -m unittest discover -s tests -v
```

## Why the Pareto shape must exceed 2

Productivity is Pareto-distributed, while output and payoff scale approximately with `q²`. The program therefore requires `pareto_alpha > 2` so the modeled payoff has a finite mean. This is a model-integrity constraint, not an estimate about artists.

## Interpretation checklist

- Change the seed and report sensitivity, not one lucky draw.
- Compare multiple inequality-aversion values and recipient shares.
- Treat the flat commission as a simplification; nonlinear schedules require a different effort first-order condition.
- Do not infer causal effects or external validity from the synthetic results.
- Validate any empirical calibration under the source dataset's license and measurement limitations.

## Improvements over the exploratory notebook

- removes all credentials, scraping code, private files, and third-party data;
- replaces an arbitrary log-log fit with an explicit synthetic assumption;
- derives effort consistently from the stated objective;
- enforces budget balance and finite-mean parameter bounds;
- separates scenario inputs from results; and
- adds deterministic tests and continuous integration.

## License

MIT. See [LICENSE](LICENSE).

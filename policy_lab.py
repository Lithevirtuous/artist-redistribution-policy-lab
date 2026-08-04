#!/usr/bin/env python3
"""Reproducible, stylized redistribution-policy simulation."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import random
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Scenario:
    artists: int = 5_000
    pareto_alpha: float = 2.2
    minimum_productivity: float = 1.0
    effort_cost: float = 1.0
    outside_income: float = 1.0
    inequality_aversion: float = 1.0
    seed: int = 42


@dataclass(frozen=True)
class PolicyResult:
    commission_rate: float
    recipient_share: float
    recipients: int
    gross_output: float
    total_surplus: float
    commission_fund: float
    average_effort: float
    mean_final_payoff: float
    median_final_payoff: float
    gini_final_payoff: float
    average_social_welfare: float
    budget_balance_error: float
    output_ratio_to_baseline: float = 0.0
    surplus_ratio_to_baseline: float = 0.0


def validate_scenario(scenario: Scenario) -> None:
    if scenario.artists < 2:
        raise ValueError("artists must be at least 2")
    if scenario.pareto_alpha <= 2:
        raise ValueError("pareto_alpha must exceed 2 so the modeled payoff has a finite mean")
    if scenario.minimum_productivity <= 0 or scenario.effort_cost <= 0:
        raise ValueError("minimum_productivity and effort_cost must be positive")
    if scenario.outside_income <= 0:
        raise ValueError("outside_income must be positive for CRRA utility")
    if scenario.inequality_aversion < 0:
        raise ValueError("inequality_aversion cannot be negative")


def generate_productivity(scenario: Scenario) -> list[float]:
    """Generate a seeded Pareto productivity sample."""
    validate_scenario(scenario)
    rng = random.Random(scenario.seed)
    return [scenario.minimum_productivity * rng.paretovariate(scenario.pareto_alpha)
            for _ in range(scenario.artists)]


def gini(values: Sequence[float]) -> float:
    """Compute the Gini coefficient in O(n log n)."""
    if not values:
        raise ValueError("gini requires at least one value")
    if any(value < 0 for value in values):
        raise ValueError("gini requires non-negative values")
    ordered = sorted(values)
    total = sum(ordered)
    if total == 0:
        return 0.0
    weighted = sum(index * value for index, value in enumerate(ordered, start=1))
    return (2 * weighted) / (len(ordered) * total) - (len(ordered) + 1) / len(ordered)


def crra_utility(value: float, rho: float) -> float:
    if value <= 0:
        raise ValueError("CRRA utility requires positive payoffs")
    if math.isclose(rho, 1.0):
        return math.log(value)
    return (value ** (1 - rho) - 1) / (1 - rho)


def simulate_policy(productivity: Sequence[float], scenario: Scenario,
                    commission_rate: float, recipient_share: float) -> PolicyResult:
    """Simulate one flat commission and bottom-share transfer policy.

    Each artist chooses effort to maximize linear after-commission earnings minus
    quadratic effort cost. This produces e* = (1-t)q/k. The commission fund is
    redistributed equally to the lowest pre-transfer payoff group.
    """
    if not 0 <= commission_rate < 1:
        raise ValueError("commission_rate must be in [0, 1)")
    if not 0 < recipient_share <= 1:
        raise ValueError("recipient_share must be in (0, 1]")
    if len(productivity) != scenario.artists:
        raise ValueError("productivity length must equal scenario.artists")

    effort = [(1 - commission_rate) * q / scenario.effort_cost for q in productivity]
    output = [q * e for q, e in zip(productivity, effort)]
    effort_costs = [0.5 * scenario.effort_cost * e * e for e in effort]
    pre_transfer = [
        scenario.outside_income + (1 - commission_rate) * revenue - cost
        for revenue, cost in zip(output, effort_costs)
    ]
    commission_fund = commission_rate * sum(output)
    recipient_count = max(1, math.ceil(len(productivity) * recipient_share))
    recipient_indices = set(sorted(range(len(pre_transfer)), key=pre_transfer.__getitem__)[:recipient_count])
    transfer = commission_fund / recipient_count
    final_payoff = [value + (transfer if index in recipient_indices else 0.0)
                    for index, value in enumerate(pre_transfer)]
    total_transfers = transfer * recipient_count

    return PolicyResult(
        commission_rate=commission_rate,
        recipient_share=recipient_share,
        recipients=recipient_count,
        gross_output=sum(output),
        total_surplus=sum(final_payoff),
        commission_fund=commission_fund,
        average_effort=statistics.fmean(effort),
        mean_final_payoff=statistics.fmean(final_payoff),
        median_final_payoff=statistics.median(final_payoff),
        gini_final_payoff=gini(final_payoff),
        average_social_welfare=statistics.fmean(
            crra_utility(value, scenario.inequality_aversion) for value in final_payoff
        ),
        budget_balance_error=total_transfers - commission_fund,
    )


def search_policies(productivity: Sequence[float], scenario: Scenario,
                    commission_rates: Iterable[float], recipient_shares: Iterable[float]) -> tuple[list[PolicyResult], PolicyResult]:
    rates = sorted(set(commission_rates))
    shares = sorted(set(recipient_shares))
    if 0.0 not in rates:
        rates.insert(0, 0.0)
    baseline = simulate_policy(productivity, scenario, 0.0, 1.0)
    results = []
    for rate in rates:
        for share in shares:
            result = simulate_policy(productivity, scenario, rate, share)
            results.append(PolicyResult(
                **{**asdict(result),
                   "output_ratio_to_baseline": result.gross_output / baseline.gross_output,
                   "surplus_ratio_to_baseline": result.total_surplus / baseline.total_surplus}
            ))
    best = max(results, key=lambda item: (item.average_social_welfare, -item.commission_rate, item.recipient_share))
    return results, best


def write_results(path: Path, results: list[PolicyResult]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)


def write_frontier_svg(path: Path, results: Sequence[PolicyResult], best: PolicyResult) -> None:
    width, height = 760, 480
    left, top, plot_width, plot_height = 85, 60, 620, 340
    x_values = [result.gini_final_payoff for result in results]
    y_values = [result.surplus_ratio_to_baseline for result in results]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    x_pad = max(0.01, (x_max - x_min) * 0.08)
    y_pad = max(0.01, (y_max - y_min) * 0.08)
    x_min, x_max = x_min - x_pad, x_max + x_pad
    y_min, y_max = y_min - y_pad, y_max + y_pad

    def sx(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_width

    def sy(value: float) -> float:
        return top + plot_height - (value - y_min) / (y_max - y_min) * plot_height

    circles = []
    for result in results:
        is_best = result == best
        label = f"t={result.commission_rate:.0%}, recipients={result.recipient_share:.0%}"
        circles.append(
            f'<circle cx="{sx(result.gini_final_payoff):.1f}" cy="{sy(result.surplus_ratio_to_baseline):.1f}" '
            f'r="{7 if is_best else 4}" fill="{"#c43b36" if is_best else "#2f6f8f"}"><title>{html.escape(label)}</title></circle>'
        )
    ticks = []
    for index in range(5):
        fraction = index / 4
        x_value = x_min + fraction * (x_max - x_min)
        x_coord = sx(x_value)
        ticks.append(f'<line x1="{x_coord:.1f}" y1="{top+plot_height}" x2="{x_coord:.1f}" y2="{top+plot_height+5}" stroke="#333"/>')
        ticks.append(f'<text x="{x_coord:.1f}" y="{top+plot_height+20}" text-anchor="middle" font-family="sans-serif" font-size="11">{x_value:.2f}</text>')
        y_value = y_min + fraction * (y_max - y_min)
        y_coord = sy(y_value)
        ticks.append(f'<line x1="{left-5}" y1="{y_coord:.1f}" x2="{left}" y2="{y_coord:.1f}" stroke="#333"/>')
        ticks.append(f'<text x="{left-10}" y="{y_coord+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="11">{y_value:.2f}</text>')
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="Efficiency and inequality policy frontier">
<rect width="100%" height="100%" fill="white"/>
<text x="380" y="30" text-anchor="middle" font-family="sans-serif" font-size="19" font-weight="bold">Efficiency–inequality policy frontier</text>
<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_height}" stroke="#333"/>
<line x1="{left}" y1="{top+plot_height}" x2="{left+plot_width}" y2="{top+plot_height}" stroke="#333"/>
<text x="395" y="452" text-anchor="middle" font-family="sans-serif" font-size="13">Gini coefficient (lower is more equal)</text>
<text x="22" y="230" transform="rotate(-90 22 230)" text-anchor="middle" font-family="sans-serif" font-size="13">Total surplus / no-commission baseline</text>
<g>{''.join(ticks)}{''.join(circles)}</g>
<circle cx="565" cy="30" r="6" fill="#c43b36"/><text x="578" y="35" font-family="sans-serif" font-size="12">welfare-maximizing grid point</text>
</svg>'''
    path.write_text(svg, encoding="utf-8")


def parse_grid(value: str, name: str) -> list[float]:
    try:
        values = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise ValueError(f"{name} must be a comma-separated numeric grid") from exc
    if not values:
        raise ValueError(f"{name} cannot be empty")
    return values


def run(output_dir: Path, scenario: Scenario, rates: Sequence[float], shares: Sequence[float]) -> PolicyResult:
    productivity = generate_productivity(scenario)
    results, best = search_policies(productivity, scenario, rates, shares)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_results(output_dir / "policy_grid.csv", results)
    (output_dir / "best_policy.json").write_text(json.dumps(asdict(best), indent=2) + "\n", encoding="utf-8")
    (output_dir / "scenario.json").write_text(json.dumps(asdict(scenario), indent=2) + "\n", encoding="utf-8")
    write_frontier_svg(output_dir / "policy_frontier.svg", results, best)
    return best


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--artists", type=int, default=5_000)
    parser.add_argument("--pareto-alpha", type=float, default=2.2)
    parser.add_argument("--minimum-productivity", type=float, default=1.0)
    parser.add_argument("--effort-cost", type=float, default=1.0)
    parser.add_argument("--outside-income", type=float, default=1.0)
    parser.add_argument("--inequality-aversion", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rates", default="0,0.1,0.2,0.3,0.4,0.5")
    parser.add_argument("--recipient-shares", default="0.2,0.4,0.6")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    scenario = Scenario(
        artists=args.artists,
        pareto_alpha=args.pareto_alpha,
        minimum_productivity=args.minimum_productivity,
        effort_cost=args.effort_cost,
        outside_income=args.outside_income,
        inequality_aversion=args.inequality_aversion,
        seed=args.seed,
    )
    try:
        best = run(
            args.output_dir,
            scenario,
            parse_grid(args.rates, "rates"),
            parse_grid(args.recipient_shares, "recipient_shares"),
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    print(json.dumps(asdict(best), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

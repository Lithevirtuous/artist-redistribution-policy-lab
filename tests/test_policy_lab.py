import tempfile
import unittest
from pathlib import Path

from policy_lab import (
    Scenario,
    crra_utility,
    generate_productivity,
    gini,
    run,
    search_policies,
    simulate_policy,
)


class PolicyLabTests(unittest.TestCase):
    def setUp(self):
        self.scenario = Scenario(artists=200, pareto_alpha=2.5, seed=7)
        self.productivity = generate_productivity(self.scenario)

    def test_seeded_productivity_is_reproducible_and_bounded(self):
        self.assertEqual(self.productivity, generate_productivity(self.scenario))
        self.assertTrue(all(value >= self.scenario.minimum_productivity for value in self.productivity))

    def test_invalid_infinite_mean_tail_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "exceed 2"):
            generate_productivity(Scenario(pareto_alpha=2.0))

    def test_gini_known_cases(self):
        self.assertAlmostEqual(gini([1, 1, 1, 1]), 0.0)
        self.assertAlmostEqual(gini([0, 0, 0, 4]), 0.75)

    def test_zero_commission_has_no_fund(self):
        result = simulate_policy(self.productivity, self.scenario, 0.0, 0.4)
        self.assertEqual(result.commission_fund, 0.0)
        self.assertAlmostEqual(result.budget_balance_error, 0.0)

    def test_commission_reduces_effort_and_balances_budget(self):
        baseline = simulate_policy(self.productivity, self.scenario, 0.0, 0.4)
        policy = simulate_policy(self.productivity, self.scenario, 0.3, 0.4)
        self.assertLess(policy.average_effort, baseline.average_effort)
        self.assertLess(policy.gross_output, baseline.gross_output)
        self.assertAlmostEqual(policy.budget_balance_error, 0.0, places=10)

    def test_log_utility(self):
        self.assertAlmostEqual(crra_utility(2.0, 1.0), 0.6931471805599453)

    def test_search_includes_baseline_and_is_deterministic(self):
        results, best = search_policies(self.productivity, self.scenario, [0.2], [0.4])
        self.assertEqual(len(results), 2)
        self.assertIn(best, results)
        baseline = next(item for item in results if item.commission_rate == 0)
        self.assertAlmostEqual(baseline.output_ratio_to_baseline, 1.0)

    def test_end_to_end_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            best = run(Path(tmp), self.scenario, [0, 0.2], [0.4, 0.6])
            self.assertGreater(best.mean_final_payoff, 0)
            self.assertEqual(
                {item.name for item in Path(tmp).iterdir()},
                {"policy_grid.csv", "best_policy.json", "scenario.json", "policy_frontier.svg"},
            )


if __name__ == "__main__":
    unittest.main()

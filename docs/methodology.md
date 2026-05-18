# Methodology

## 1. Game State Modeling

The first problem defines a baseball inning as a state tuple:

```text
(batter, outs, base_state, runs_scored)
```

Where:

- `batter` represents the next hitter in the batting order.
- `outs` ranges from 0 to 2.
- `base_state` is represented as a bitmask from 0 to 7.
- `runs_scored` is tracked from 0 to 2.

This creates a structured state space for evaluating possible transitions and inning outcomes.

## 2. Standings Simulation

The second problem models selected MLB teams using:

- Current win totals
- Tiebreaker priority
- Division-winner assumptions
- Remaining head-to-head series

The simulation framework evaluates how remaining games may affect postseason seeding or standings outcomes.

## 3. Contract Expected Value Analysis

The third problem compares contract structures using:

- WAR projections by year
- Injury probability
- Salary assumptions
- Expected value calculations

The model evaluates how injury risk and salary structure affect the expected value of year-to-year versus guaranteed contract options.

## Analytical Approach

Across the three problems, the work applies:

- State-space design
- Probability modeling
- Scenario analysis
- Expected-value reasoning
- Reproducible Python implementation

# Assumptions

## Game State Model

- Batter order cycles from 1 through 9.
- Outs are limited to 0, 1, or 2 for non-terminal states.
- Base configurations are represented using a 3-bit mask.
- Runs scored are tracked in a bounded range for the modeled state space.

## Standings Simulation

- Only listed head-to-head games between selected teams are modeled directly.
- Games against unlisted opponents are assumed to average out to neutral outcomes.
- Tiebreaker rankings are assumed fixed based on the provided scenario.
- Division winners are treated as fixed inputs for the simulation.

## Contract Expected Value Model

- One WAR is treated as one unit of value.
- Annual full-season injury probability is assumed to be 20%.
- Injury results in 0 WAR for that season while salary is still paid.
- If injured in one year, the following year's WAR projection is reduced by 1.5.
- No discounting is applied to future value.

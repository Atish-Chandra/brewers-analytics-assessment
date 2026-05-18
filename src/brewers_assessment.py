

# ==============================================================================# 1ST QUESTION

import numpy as np

# STEP 2 – State space definition and why it has 648 states
# I represent a game situation as a state (b, o, B, R):
# - b  : next batter in the order, 1..9
# - o  : number of outs, 0..2
# - B  : base configuration as bitmask 0..7
#       bit 0 (1) = runner on 1st
#       bit 1 (2) = runner on 2nd
#       bit 2 (4) = runner on 3rd
# - R  : runs already scored in the inning, 0..2
#
# Total number of non-terminal states:
#   9 batters * 3 outs * 8 base masks * 3 run counts = 648
# These are exactly the states we build below.

BASE_STATES = list(range(8))  # 0..7

def next_batter(b):
    """Return next batter in order (1..9, wrapping)."""
    return 1 if b == 9 else b + 1

def build_state_space():
    # Enumerate all (b, o, B, R) with b=1..9, o=0..2, B=0..7, R=0..2
    states = []
    index = {}
    for b in range(1, 10):          # batters 1..9
        for outs in range(3):      # 0,1,2
            for B in BASE_STATES:    # 0..7
                for R in range(3):     # 0,1,2
                    s = (b, outs, B, R)
                    idx = len(states)
                    states.append(s)
                    index[s] = idx
    return states, index

states, state_index = build_state_space()
N_STATES = len(states)
print("Number of states:", N_STATES)      # should be 648


# STEP 3 – How the transition rules are defined
# For each state (b,o,B,R), the next plate appearance is:
#    Strikeout (K): outs +1, bases/runs unchanged
#    Single   (S): runners +2 bases, batter to 1st
#    HR       (HR): all runners + batter score, bases empty
#
# Based on these rules we classify, for each state and outcome:
#   'win'  : inning ends in a walk-off (R' >= 3)
#    'lose' : inning ends with 3 outs and R' < 3
#    'state': move to new non-terminal state (b',o',B',R')

def advance_on_single(B):
    """
    Given base mask B, compute (new_base_mask, runs_scored)
    when the batter hits a single and all runners advance exactly 2 bases.

    Rules:
    - Runner on 2nd -> scores
    - Runner on 3rd -> scores
    - Runner on 1st -> moves to 3rd
    - Batter goes to 1st
    """
    runs = 0
    on1 = bool(B & 1)
    on2 = bool(B & 2)
    on3 = bool(B & 4)

    # Runners from 2nd and 3rd score
    if on2:
        runs += 1
    if on3:
        runs += 1

    # Runner from 1st moves to 3rd
    new_on3 = on1
    # Batter to 1st
    new_on1 = True

    B_new = 0
    if new_on1:
        B_new |= 1  # 1st
    if new_on3:
        B_new |= 4  # 3rd

    return B_new, runs

def hr_result(B):
    """
    Given base mask B, compute (new_base_mask, runs_scored)
    when the batter hits a home run.
    All runners and batter score, bases empty after.
    """
    runs = 1  # batter
    if B & 1:
        runs += 1
    if B & 2:
        runs += 1
    if B & 4:
        runs += 1
    return 0, runs  # bases empty after HR

def batter_probs(b, p):
    """
    Return a dict with probabilities for outcomes (K, S, HR) for batter b.
    p = single probability for batters 4 and 5.
    """
    if b in [1, 2, 7, 8, 9]:
        return {'K': 0.60, 'S': 0.30, 'HR': 0.10}
    elif b in [3, 6]:
        return {'K': 0.60, 'S': 0.25, 'HR': 0.15}
    elif b in [4, 5]:
        return {'K': 0.90 - p, 'S': p, 'HR': 0.10}
    else:
        raise ValueError("Batter index out of range: {}".format(b))

OUTCOME_LIST = ['K', 'S', 'HR']

def precompute_transitions(states, state_index):
    """
    For each state and outcome (K,S,HR) precompute:
      - 'win'  if R' >= 3  (walk-off)
      - 'lose' if outs' == 3 and R' < 3
      - 'state', j for non-terminal (next state's index)
    """
    transitions = [[None] * len(OUTCOME_LIST) for _ in range(len(states))]

    for i, s in enumerate(states):
        b, o, B, R = s
        for out_idx, outcome in enumerate(OUTCOME_LIST):
            if outcome == 'K':
                o2 = o + 1
                B2 = B
                R2 = R
            elif outcome == 'S':
                B2, dR = advance_on_single(B)
                o2 = o
                R2 = R + dR
            elif outcome == 'HR':
                B2, dR = hr_result(B)
                o2 = o
                R2 = R + dR
            else:
                raise ValueError("Bad outcome")

            # Classify result according to our Markov model
            if R2 >= 3:
                transitions[i][out_idx] = ('win', None)
            elif o2 >= 3:
                transitions[i][out_idx] = ('lose', None)
            else:
                next_state = (next_batter(b), o2, B2, R2)
                j = state_index[next_state]
                transitions[i][out_idx] = ('state', j)

    return transitions

transitions = precompute_transitions(states, state_index)


# STEP 4 + STEP 5 – Bellman equation and linear system
# STEP 4: Deriving the win-probability equation:
#   For each non-terminal state s, the Bellman equation is
#
#     V(s) = sum_over_outcomes P(outcome | b) * [win prob after outcome]
#
#   where "win prob after outcome" is:
#     1  if that outcome produces a walk-off,
#     0  if it ends the inning without a walk-off,
#     V(s') if it moves to another non-terminal state s'.
#
# STEP 5: Rearranging into linear form:
#
#   V(s) - sum_{nonterminal outcomes} P(outcome|b) * V(s') =
#        sum_{win outcomes} P(outcome|b)
#
# This is one linear equation in the unknowns V(s). Below we build
# the matrix A and vector b_vec that encode these equations:
#   A * V = b_vec


def compute_walkoff_prob(p, states, state_index, transitions):
    """
    For a given p (single prob for batters 4 and 5),
    build and solve the linear system implied by the Bellman equations,
    then return V_start(p) from the initial state (1,0,empty,0).
    """
    n = len(states)
    A = np.zeros((n, n), dtype=float)
    b_vec = np.zeros(n, dtype=float)

    for i, s in enumerate(states):
        b, o, B, R = s

        # Coefficient of V(s) on the LHS is 1 (from V(s) term).
        A[i, i] = 1.0
        probs = batter_probs(b, p)

        for out_idx, outcome in enumerate(OUTCOME_LIST):
            P = probs[outcome]
            if P == 0.0:
                continue

            t_type, j = transitions[i][out_idx]

            if t_type == 'win':
                # RHS gets +P (since outcome → immediate win with value 1)
                b_vec[i] += P
            elif t_type == 'lose':
                # outcome → immediate loss with value 0: no contribution
                continue
            elif t_type == 'state':
                # outcome → non-terminal state s':
                # subtract P * V(s') on LHS to implement:
                # V(s) - P * V(s') = ...
                A[i, j] -= P
            else:
                raise ValueError("Unknown transition type")

    # Solve A * V = b_vec for all state values V(s)
    V = np.linalg.solve(A, b_vec)

    # Extract the walk-off probability from the starting state
    start_state = (1, 0, 0, 0)  # batter1, 0 outs, empty bases, 0 runs
    start_index = state_index[start_state]
    return V[start_index]

# sanity check: show walk-off probability for a few p values
for test_p in [0.0, 0.2, 0.4]:
    prob = compute_walkoff_prob(test_p, states, state_index, transitions)
    print(f"p = {test_p:.3f}, walk-off probability = {prob:.4f}")


# STEP 6 – Solving for the specific p that gives 20% walk-off
# We now have a function V_start(p) = compute_walkoff_prob(p, ...).
# This function increases with p (more singles, fewer strikeouts).
# We use bisection to solve V_start(p*) ≈ 0.20.

def find_p_for_target(target=0.20, tol=1e-4, max_iter=50):
    """
    Find p in [0, 0.9] such that V_start(p) ≈ target
    using a simple bisection method.
    """
    lo, hi = 0.0, 0.9
    prob_lo = compute_walkoff_prob(lo, states, state_index, transitions)
    prob_hi = compute_walkoff_prob(hi, states, state_index, transitions)

    print(f"p = {lo:.3f}, walk-off prob = {prob_lo:.5f}")
    print(f"p = {hi:.3f}, walk-off prob = {prob_hi:.5f}")

    assert prob_lo <= target <= prob_hi, "Target not bracketed in [0, 0.9]"

    for it in range(max_iter):
        mid = 0.5 * (lo + hi)
        prob_mid = compute_walkoff_prob(mid, states, state_index, transitions)
        print(f"Iter {it+1:2d}: p = {mid:.5f}, walk-off prob = {prob_mid:.6f}")

        if prob_mid < target:
            lo = mid
        else:
            hi = mid

        if hi - lo < tol:
            break

    p_star = 0.5 * (lo + hi)
    prob_star = compute_walkoff_prob(p_star, states, state_index, transitions)
    return p_star, prob_star

p_star, prob_at_p_star = find_p_for_target(target=0.20, tol=1e-4)

print("\nEstimated p* (single probability for batters 4 & 5): {:.6f}".format(p_star))
print("Walk-off probability at p*: {:.6f}".format(prob_at_p_star))

# 2ND QUESTIONS

import numpy as np

# STEP 2 – Represent the state of the standings (win totals)
# We store:
#   - starting wins
#   - tiebreaker priority (lower number = wins tiebreak)
#   - which teams are division winners
# Only head-to-head remaining games between these 8 teams are modeled.
# Other games vs unlisted teams are assumed to average out to 0.500.

teams = ["Brewers", "Phillies", "Dodgers", "Cubs",
         "Padres", "Mets", "Reds", "Dbacks"]

# Wins as of Sept 23, 2025
start_wins = {
    "Brewers": 95,
    "Phillies": 92,
    "Dodgers": 88,
    "Cubs": 88,
    "Padres": 86,
    "Mets": 80,
    "Reds": 80,
    "Dbacks": 79,
}

# Tiebreaker order from the table (1 = best tiebreaker)
tiebreak_rank = {
    "Brewers": 1,
    "Phillies": 2,
    "Dodgers": 3,
    "Cubs": 4,
    "Padres": 5,
    "Mets": 6,
    "Reds": 7,
    "Dbacks": 8,
}

# Division winners are fixed: these three get seeds 1–3 (in record order)
division_winners = {"Brewers", "Phillies", "Dodgers"}

# Remaining head-to-head series only (games between these listed teams)
# (teamA, teamB, number_of_games)
remaining_series = [
    ("Dodgers", "Dbacks", 3),
    ("Cubs",    "Mets",   3),
    ("Brewers", "Padres", 2),
]


# STEP 3 – Simulate the remaining regular-season H2H games
# For a single simulation:
#   * start from the Sept 23 win totals
#   * for each series, flip a fair coin for each game to decide winner
#   * update wins accordingly
# This returns the final regular-season wins for all eight teams
# under our simplified schedule model.

rng = np.random.default_rng()

def simulate_regular_season_once():
    wins = start_wins.copy()

    for teamA, teamB, n_games in remaining_series:
        # For each game, 50% chance team A wins, 50% team B wins
        # Sample number of wins for teamA from Binomial(n_games, 0.5)
        wins_A = rng.binomial(n_games, 0.5)
        wins_B = n_games - wins_A
        wins[teamA] += wins_A
        wins[teamB] += wins_B

    return wins


# STEP 4 – Determine playoff seeding from final wins
# Given final win totals:
#   * Rank division winners among themselves by (wins, tiebreak)
#     to assign seeds 1–3.
#   * Rank all non-division teams by (wins, tiebreak) to assign
#     seeds 4–6 (wild cards).
# This implements the tiebreaker rule "who was higher on Sept 23."

def determine_seeds(wins):
    # Separate division winners and others
    div_list = []
    wc_list  = []

    for team in teams:
        entry = (team, wins[team], tiebreak_rank[team])
        if team in division_winners:
            div_list.append(entry)
        else:
            wc_list.append(entry)

    # Sort by (-wins, tiebreak_rank)
    div_list.sort(key=lambda x: (-x[1], x[2]))
    wc_list.sort(key=lambda x: (-x[1], x[2]))

    seed_map = {}

    # Seeds 1–3: division winners
    for s, (team, w, rank) in enumerate(div_list, start=1):
        seed_map[s] = team

    # Seeds 4–6: top three wild cards
    for s, (team, w, rank) in enumerate(wc_list[:3], start=4):
        seed_map[s] = team

    return seed_map


#
# STEP 5 – Simulate the Wild Card round (best-of-3)
# The better-seeded team wins any single playoff game with prob 0.55.
# We simulate a best-of-3 series between:
#   * seeds 4 and 5
#   * seeds 3 and 6
# Our event of interest only depends on the winner of the 4–5 series,
# because the Brewers (seed 1) always play that winner.

def simulate_best_of_3(favorite, underdog, p_favorite=0.55):
    """Simulate a best-of-3 series. Return name of series winner."""
    fav_wins = 0
    dog_wins = 0
    while fav_wins < 2 and dog_wins < 2:
        if rng.random() < p_favorite:
            fav_wins += 1
        else:
            dog_wins += 1
    return favorite if fav_wins == 2 else underdog


def simulate_playoffs_once(wins):
    """
    Given final regular-season wins:
      * determine seeds 1–6
      * simulate the 4–5 Wild Card series (and 3–6 for completeness)
      * return the opponent that the #1 seed faces in the Division Series
    """
    seeds = determine_seeds(wins)

    # Sanity: figure out who is seed 1
    seed1_team = seeds[1]

    # Seeds for Wild Card round
    team3 = seeds[3]
    team4 = seeds[4]
    team5 = seeds[5]
    team6 = seeds[6]

    # 4 vs 5: team4 is better seed (favorite in each game)
    winner_45 = simulate_best_of_3(team4, team5, p_favorite=0.55)

    # 3 vs 6: not needed for Brewers, but we simulate for completeness
    winner_36 = simulate_best_of_3(team3, team6, p_favorite=0.55)

    # Division Series matchups:
    #   Seed 1 vs winner 4–5
    #   Seed 2 vs winner 3–6
    opponent_for_1 = winner_45

    return seed1_team, opponent_for_1


# STEP 6 – Monte Carlo estimate of P(Brewers face Padres)
# Repeatedly:
#   * simulate remaining H2H regular-season games
#   * determine seeds
#   * simulate Wild Card round
#   * check whether:
#        - Brewers are seed 1, AND
#        - their DS opponent is Padres
# The fraction of trials where this happens estimates the desired
# probability, under our modeling assumptions.

def estimate_prob_brewers_vs_padres(num_trials=100000):
    count_event = 0
    count_total = 0

    for _ in range(num_trials):
        wins = simulate_regular_season_once()
        seed1, opp_for_1 = simulate_playoffs_once(wins)
        count_total += 1

        if seed1 == "Brewers" and opp_for_1 == "Padres":
            count_event += 1

    return count_event / count_total

prob_est = estimate_prob_brewers_vs_padres(num_trials=50000)
print(f"Estimated P(Brewers face Padres in DS) ≈ {prob_est:.4f}")

# 3RD QUESTIONS

import numpy as np

#
# STEP 2 – Inputs & basic assumptions
# - 1 WAR = 1 unit of value
# - Each year: 20% chance of full-season injury (0 WAR, full salary)
# - If injured in year t, year t+1 WAR projection is reduced by 1.5
# - No discounting
# - Option A: team only signs a 1-year deal if the *expected* value
#   from that point onward is >= 0 (otherwise they walk away).

inj_prob = 0.20
p_healthy = 1.0 - inj_prob

years_y2y = [2026, 2027, 2028, 2029, 2030, 2031]
years_guar = [2026, 2027, 2028, 2029, 2030, 2031, 2032, 2033]

# Baseline WAR projections (if not injured in previous season)
WAR = {
    2026: 3.2,
    2027: 3.5,
    2028: 3.7,
    2029: 3.4,
    2030: 3.2,
    2031: 3.0,
    2032: 2.8,
    2033: 2.6,
}

# Year-to-year salaries (depend on whether player was injured last year)
salary_y2y_healthy_prev = {
    2026: 0.80,
    2027: 0.85,
    2028: 0.90,
    2029: 4.80,
    2030: 9.00,
    2031: 15.60,
}

salary_y2y_inj_prev = {
    2026: 0.80,
    2027: 0.85,
    2028: 0.90,
    2029: 2.80,
    2030: 5.25,
    2031: 9.10,
}

# Guaranteed salaries 2026–2031; 2032–2033 each have salary X
salary_guaranteed = {
    2026: 2.00,
    2027: 2.50,
    2028: 4.50,
    2029: 7.50,
    2030: 10.50,
    2031: 14.50,
    2032: "X",
    2033: "X",
}


# STEP 3 – Dynamic program for the year-to-year strategy
# State: (year, prev_inj) where prev_inj ∈ {False, True}
# V_y2y[year][prev_inj] = max expected value from that year onward
#   if the team is allowed to choose sign/decline for each season.
# Recurrence:
#   - Adjust WAR by -1.5 if prev_inj
#   - Expected WAR this season = p_healthy * adjusted_WAR
#   - Salary depends on prev_inj (year-to-year table)
#   - Immediate value = expected WAR - salary
#   - Continuation if sign:
#         p_healthy * V_y2y[year+1][False] +
#         inj_prob   * V_y2y[year+1][True]
#   - Sign value = immediate + continuation
#   - V_y2y[year][prev_inj] = max(0, sign value)

def compute_ev_year_to_year():
    # add sentinel year 2032 with value 0 (no more seasons)
    V_y2y = {year: {False: 0.0, True: 0.0} for year in years_y2y + [2032]}
    V_y2y[2032] = {False: 0.0, True: 0.0}

    for year in reversed(years_y2y):
        for prev_inj in [False, True]:
            # Adjust WAR if injured last year
            adjusted_war = WAR[year] - (1.5 if prev_inj else 0.0)
            expected_war = p_healthy * adjusted_war  # injured this year → 0 WAR

            # Salary depends on whether last year had injury
            if prev_inj:
                salary = salary_y2y_inj_prev[year]
            else:
                salary = salary_y2y_healthy_prev[year]

            immediate_value = expected_war - salary

            # Expected continuation value IF we sign this season
            cont_value = (
                p_healthy * V_y2y.get(year + 1, {False: 0.0})[False]
                + inj_prob * V_y2y.get(year + 1, {True: 0.0})[True]
            )

            sign_value = immediate_value + cont_value

            # Team can always choose to walk away (value = 0)
            V_y2y[year][prev_inj] = max(0.0, sign_value)

    # Starting state: year 2026, not injured last year
    return V_y2y[2026][False], V_y2y


# STEP 4 – Dynamic program for the guaranteed 8-year contract
# State: (year, prev_inj) as before, but the team CANNOT walk away.
# G[year][prev_inj] = expected value from that year onward, assuming
#   all salaries 2026–2033 are guaranteed and must be paid.
# Recurrence (no max with 0 here):
#   - Adjusted WAR, expected WAR, salary similar as above
#   - Immediate value = expected WAR - salary_guaranteed[year]
#   - Continuation = p_healthy * G[year+1][False] + inj_prob * G[year+1][True]
#   - G[year][prev_inj] = immediate + continuation
# Salary_guaranteed[2032] and [2033] use free parameter X.

def compute_ev_guaranteed(X):
    G = {year: {False: 0.0, True: 0.0} for year in years_guar + [2034]}
    G[2034] = {False: 0.0, True: 0.0}

    for year in reversed(years_guar):
        for prev_inj in [False, True]:
            adjusted_war = WAR[year] - (1.5 if prev_inj else 0.0)
            expected_war = p_healthy * adjusted_war

            sal = salary_guaranteed[year]
            if sal == "X":
                sal = X

            immediate_value = expected_war - sal
            cont_value = (
                p_healthy * G[year + 1][False]
                + inj_prob * G[year + 1][True]
            )

            G[year][prev_inj] = immediate_value + cont_value

    # Starting state: year 2026, not injured last year
    return G[2026][False]


# STEP 5 – Solve for X such that EV_year_to_year = EV_guaranteed(X)
# We know EV_guaranteed(X) is linear in X, because X only appears
# as a constant salary in 2032 and 2033 (always paid).
# Numerically, EV_guaranteed(X) = a + b * X. We compute:
#   a = EV_guaranteed(0)
#   a + b = EV_guaranteed(1)  →  b = EV(1) - EV(0)
# Then solve:
#   EV_y2y = a + b * X  →  X = (EV_y2y - a) / b

if __name__ == "__main__":
    ev_y2y, V_table = compute_ev_year_to_year()
    print(f"Expected value of optimal year-to-year strategy: {ev_y2y:.4f}")

    a = compute_ev_guaranteed(0.0)
    a_plus_b = compute_ev_guaranteed(1.0)
    b = a_plus_b - a

    print(f"EV_guaranteed(0) = {a:.4f}")
    print(f"Slope w.r.t X (b) = {b:.4f}")

    # Solve for break-even X
    X_star = (ev_y2y - a) / b
    print(f"Break-even X per year (2032 & 2033): {X_star:.4f}")

    # Optional: confirm EVs match at X_star
    ev_guar_star = compute_ev_guaranteed(X_star)
    print(f"EV_guaranteed(X*) = {ev_guar_star:.4f}")
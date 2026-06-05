"""
policy.py — Student Code
─────────────────────────────────────────────────────────────────────────────
The only function you need to implement: compute_policy(api)

Input:  api   — A DroneAPI object provided by server.py:
    api.get_all_states()                → list[tuple(row,col,damage)]
    api.get_possible_actions(state)     → list[str]  (empty if terminal)
    api.get_transitions(state, action)  → list[(next_state, prob)]
    api.get_reward(state, action, next_state) → float
    api.is_terminal(state)             → bool
    api.get_env_params()               → dict  {'fwd','left','right','gamma','rows','cols','portals'}
    api.get_storm_zone()               → dict | None  {r1,c1,r2,c2,eMin,eMax,eExpected}

Output: dict  — mapping state → action
    Key:   tuple (row, col, damage)  OR  string "row,col,damage"
    Value: one of 'N', 'S', 'E', 'W'

Scoring (per episode, max 5 episodes):
    Goal reached  : +300
    Medkit (fresh): +25, damage -1
    Storm S1      : -50,  damage +1
    Storm S2      : -100, damage +1
    Storm S3      : -125, damage +2
    Portal use    : -5
    Wall hit      : -3 extra
    Storm zone    : -random(eMin..eMax) each step inside
    Step cost     : -DMG_COST[damage]  where DMG_COST = [1,2,5,9,15]
    Timeout (80)  : -250
    Crash (dmg=5) : -200
─────────────────────────────────────────────────────────────────────────────
"""


def compute_policy(api):
    params = api.get_env_params()
    gamma = params['gamma']

    THETA = 1e-5
    MAX_ITER = 1000

    states = api.get_all_states()

    terminal_states = set()
    actions_cache = {}

    for s in states:
        if api.is_terminal(s):
            terminal_states.add(s)
        else:
            actions_cache[s] = api.get_possible_actions(s)

    trans_cache = {}
    reward_cache = {}

    for s in states:
        if s in terminal_states:
            continue

        for a in actions_cache[s]:
            trans = api.get_transitions(s, a)
            trans_cache[(s,a)] = trans

            reward_cache[(s,a)] = [
                (ns, p, api.get_reward(s,a,ns))
                for ns,p in trans
            ]

    # ===== OPTIMIZATION START =====
   
    pr_cache = {}
    prob_cache = {}

    for (s,a), trans in trans_cache.items():
        pr_sum = 0.0
        probs = []

        for ns, p in trans:
            r = api.get_reward(s,a,ns)
            pr_sum += p * r
            probs.append((ns, p))

        pr_cache[(s,a)] = pr_sum
        prob_cache[(s,a)] = probs
    # ===== OPTIMIZATION END =====

    V = {s:0.0 for s in states}

    action_order = ('N','S','E','W')

    for _ in range(MAX_ITER):

        delta = 0.0
        new_V = V.copy()

        for s in states:

            if s in terminal_states:
                new_V[s] = 0.0
                continue

            actions = actions_cache.get(s,())
            if not actions:
                continue

            best_val = float('-inf')

            for a in action_order:

                if a not in actions:
                    continue

                # ===== OPTIMIZATION START =====
                q = pr_cache[(s,a)]

                future = 0.0
                for ns, p in prob_cache[(s,a)]:
                    future += p * V[ns]

                q += gamma * future
                # ===== OPTIMIZATION END =====

                if q > best_val:
                    best_val = q

            new_V[s] = best_val

            diff = abs(best_val - V[s])
            if diff > delta:
                delta = diff

        V = new_V

        if delta < THETA:
            break

    policy = {}

    for s in states:

        if s in terminal_states:
            continue

        actions = actions_cache.get(s,())
        if not actions:
            continue

        best_action = None
        best_q = float('-inf')

        for a in action_order:

            if a not in actions:
                continue

            q = 0.0
            for ns, prob, reward in reward_cache[(s,a)]:
                q += prob * (reward + gamma * V[ns])

            if q > best_q:
                best_q = q
                best_action = a

        if best_action:
            policy[s] = best_action

    return policy

def compute_policy(api):

    params = api.get_env_params()
    gamma = params.get('gamma', 0.95)
    rows = params.get('rows')
    cols = params.get('cols')

    states = api.get_all_states()
    storm = api.get_storm_zone()

    actions_map = {}
    transitions_cache = {}

    goal_cells = set()

    # --- Precompute actions & transitions ---
    for s in states:
        actions = api.get_possible_actions(s)
        actions_map[s] = actions

        for a in actions:
            transitions = api.get_transitions(s, a)
            transitions_cache[(s, a)] = transitions

            for ns, _ in transitions:
                r = api.get_reward(s, a, ns)
                if r >= 250:  # detect goal
                    goal_cells.add((ns[0], ns[1]))

    
    if not goal_cells:
        goal_cells.add((rows - 1, cols - 1))

    def goal_distance(state):
        r, c, _ = state
        return min(abs(r - gr) + abs(c - gc) for gr, gc in goal_cells)

    def boundary_penalty(state):
        r, c, _ = state

        if r == 0 or c == 0 or r == rows - 1 or c == cols - 1:
            return 6.0

        if r == 1 or c == 1 or r == rows - 2 or c == cols - 2:
            return 2.0

        return 0.0

    def storm_penalty(state):

        if storm is None:
            return 0.0

        r, c, _ = state

        try:
            if storm['r1'] <= r <= storm['r2'] and storm['c1'] <= c <= storm['c2']:
                return float(storm.get('eExpected', 0.0)) * 2
        except:
            pass

        return 0.0

    def damage_penalty(state):

        _, _, dmg = state

        if dmg >= 4:
            return 40
        if dmg == 3:
            return 18
        if dmg == 2:
            return 7

        return 0

    def dead_end_penalty(state):

        actions = actions_map.get(state, [])
        exits = 0

        for a in actions:
            for ns, p in transitions_cache[(state, a)]:
                if ns != state and p > 0:
                    exits += 1

        if exits <= 1:
            return 20

        return 0

    def loop_penalty(s, a):

        penalty = 0

        for ns, p1 in transitions_cache[(s, a)]:

            if ns == s:
                penalty += 20

            for a2 in actions_map.get(ns, []):
                for ns2, _ in transitions_cache.get((ns, a2), []):

                    if ns2 == s:
                        penalty += 12

        return penalty

    V = {s: 0 for s in states}
    policy = {}

    theta = 1e-4
    max_iters = 90

  
    for _ in range(max_iters):

        delta = 0

        for s in states:

            if api.is_terminal(s):
                continue

            actions = actions_map.get(s, [])
            if not actions:
                continue

            best_q = float('-inf')

            for a in actions:

                q = 0
                lp = loop_penalty(s, a)

                for ns, prob in transitions_cache[(s, a)]:

                    reward = api.get_reward(s, a, ns)

                    penalty = 0
                    penalty += boundary_penalty(ns)
                    penalty += storm_penalty(ns)
                    penalty += damage_penalty(ns)
                    penalty += dead_end_penalty(ns)

                    if ns == s:
                        penalty += 20

                    penalty += lp

                    
                    d = goal_distance(ns)
                    goal_bonus = 15 / (d + 1)

                    shaped = reward - penalty + goal_bonus

                    q += prob * (shaped + gamma * V[ns])

                if q > best_q:
                    best_q = q

            delta = max(delta, abs(V[s] - best_q))
            V[s] = best_q

        if delta < theta:
            break

 
    for s in states:

        if api.is_terminal(s):
            continue

        actions = actions_map.get(s, [])
        if not actions:
            continue

        best_action = None
        best_q = float('-inf')

        for a in actions:

            q = 0
            lp = loop_penalty(s, a)

            for ns, prob in transitions_cache[(s, a)]:

                reward = api.get_reward(s, a, ns)

                penalty = 0
                penalty += boundary_penalty(ns)
                penalty += storm_penalty(ns)
                penalty += damage_penalty(ns)
                penalty += dead_end_penalty(ns)

                if ns == s:
                    penalty += 20

                penalty += lp

                d = goal_distance(ns)
                goal_bonus = 15 / (d + 1)

                shaped = reward - penalty + goal_bonus

                q += prob * (shaped + gamma * V[ns])

            if q > best_q:
                best_q = q
                best_action = a

        if best_action:
            policy[s] = best_action

    return policy

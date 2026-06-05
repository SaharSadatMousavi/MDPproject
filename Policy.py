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

    THETA = 1e-4
    MAX_ITER = 500

    states = api.get_all_states()

    V = {s: 0.0 for s in states}
    policy = {}

    action_order = ['N', 'S', 'E', 'W']  # جدید: ترتیب ثابت برای اکشن‌ها جهت جلوگیری از رفتار تصادفی (tie-breaking)

   
    # VALUE ITERATION
  
    for iteration in range(MAX_ITER):

        delta = 0.0

        new_V = V.copy()  # تغییر: استفاده از کپی برای انجام آپدیت همزمان (Synchronous Update)

        for s in states:

            if api.is_terminal(s):
                new_V[s] = 0.0
                continue

            actions = api.get_possible_actions(s)

            if not actions:
                continue

            best_val = float('-inf')

            for a in action_order:  # تغییر: استفاده از ترتیب ثابت اکشن‌ها

                if a not in actions:
                    continue

                q = 0.0  # تغییر: محاسبه واضح مقدار Q برای خوانایی بیشتر

                transitions = api.get_transitions(s, a)

                for ns, prob in transitions:

                    reward = api.get_reward(s, a, ns)

                    q += prob * (reward + gamma * V[ns])  # تغییر: استفاده مستقیم از V[ns] به‌جای V.get

                if q > best_val:
                    best_val = q

            new_V[s] = best_val

            delta = max(delta, abs(best_val - V[s]))

        V = new_V  # تغییر: اعمال آپدیت کامل بعد از پایان هر iteration

        if delta < THETA:
            print(f"[policy.py] Converged in {iteration + 1} iterations (delta={delta:.2e})")
            break
    else:
        print(f"[policy.py] Reached MAX_ITER={MAX_ITER} (delta={delta:.2e})")

  
    # GREEDY POLICY EXTRACTION
  
    for s in states:

        if api.is_terminal(s):
            continue

        actions = api.get_possible_actions(s)

        if not actions:
            continue

        best_action = None
        best_q = float('-inf')

        for a in action_order:  # تغییر: همان ترتیب ثابت برای پایداری policy

            if a not in actions:
                continue

            q = 0.0  # تغییر: محاسبه شفاف Q

            transitions = api.get_transitions(s, a)

            for ns, prob in transitions:

                reward = api.get_reward(s, a, ns)

                q += prob * (reward + gamma * V[ns])  # تغییر: استفاده مستقیم از مقدار V

            if q > best_q:
                best_q = q
                best_action = a

        if best_action is not None:  # تغییر: شرط امن‌تر برای جلوگیری از خطا
            policy[s] = best_action

    print(f"[policy.py] Policy covers {len(policy)} states")

    return policy

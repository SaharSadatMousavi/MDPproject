def compute_policy(api):
    env_params = api.get_env_params()
    GAMMA = env_params.get('gamma', 0.99) 
    THETA = 1e-5                         
    MAX_ITERS = 1000                     
    
    states = api.get_all_states()
    V = {state: 0.0 for state in states}
    policy = {}

    goal_state = next((s for s in states if api.is_terminal(s)), None)
    goal_pos = (goal_state[0], goal_state[1]) if goal_state else (0, 0)

    def manhattan_dist(r, c):
        return abs(r - goal_pos[0]) + abs(c - goal_pos[1])

    def compute_q_value(state, action):
        q = 0.0
        transitions = api.get_transitions(state, action)
        
        for next_state, prob in transitions:
            base_reward = api.get_reward(state, action, next_state)
            reward = base_reward
            
            r, c, current_damage = state
            nr, nc, next_damage = next_state
            
            is_next_terminal = api.is_terminal(next_state) or next_damage >= 5
           
            if base_reward <= -100 and not is_next_terminal:
                reward -= 200
            elif base_reward <= -45 and not is_next_terminal:
                reward -= 100
           
            if api.is_terminal(next_state) and next_damage < 5:
                reward += 400
            elif next_damage >= 5:
                reward -= 400
            
            if r == nr and c == nc:
                reward -= 50  

            if current_damage == 0 and next_damage == 0 and base_reward > 10 and not is_next_terminal:
                reward -= 40  
            
            dist_current = manhattan_dist(r, c)
            dist_next = manhattan_dist(nr, nc)
            
            jump_distance = abs(nr - r) + abs(nc - c)
            is_portal_jump = jump_distance > 1

            if is_portal_jump:
                if dist_next > dist_current:
                    reward -= 100
            else:
                if dist_next > dist_current and not is_next_terminal:
                    reward -= 0.5 
        
            if is_next_terminal:
                q += prob * reward
            else:
                q += prob * (reward + GAMMA * V[next_state])
            
        return q

    deltas_history = []

    for iteration in range(MAX_ITERS):
        delta = 0.0
        for state in states:
            damage = state[2]
            
            if api.is_terminal(state) or damage >= 5:
                continue
                
            actions = api.get_possible_actions(state)
            if not actions:
                continue

            old_v = V[state]
            max_q = float('-inf')
            
            for action in actions:
                q_val = compute_q_value(state, action)
                if q_val > max_q:
                    max_q = q_val
                    
            V[state] = max_q
            delta = max(delta, abs(old_v - V[state]))
            
        deltas_history.append(delta)
            
        if delta < THETA:
            print(f"Value Iteration converged after {iteration+1} iterations.")
            break

    for state in states:
        if api.is_terminal(state) or state[2] >= 5:
            continue
            
        actions = api.get_possible_actions(state)
        if not actions:
            continue
            
        best_action = actions[0]
        max_q = float('-inf')
        
        for action in actions:
            q_val = compute_q_value(state, action)
            if q_val > max_q:
                max_q = q_val
                best_action = action
                
        policy[state] = best_action

    # فراخوانی ویژوالایز برای تولید تصاویر
    try:
        import visualize
        print("Running visualizations...")
        visualize.run_visualizations(api, V, policy, deltas_history)
    except ImportError:
        print("Visualization skipped: 'visualize.py' not found.")
    except Exception as e:
        print(f"Visualization error: {e}")

    return policy

def compute_policy(api):
    params = api.get_env_params()
    gamma = params['gamma']
   
    THETA = 1e-7 
    MAX_ITER = 2000 
    
    states = api.get_all_states()
    terminal_states = [s for s in states if api.is_terminal(s)]
    
    V = {s: 0.0 for s in states}
    
 
    cache = {}
    for s in states:
        if s in terminal_states: continue
        for a in api.get_possible_actions(s):
            cache[(s, a)] = api.get_transitions(s, a)

 
    for _ in range(MAX_ITER):
        delta = 0
        for s in states:
            if s in terminal_states: continue
            
            old_v = V[s]
            action_values = []
            
            for a in api.get_possible_actions(s):
                q_value = 0
                for next_s, prob in cache[(s, a)]:
                    # محاسبه پاداش دقیق شامل هزینه قدم، دیوار، مدکیت و طوفان
                    reward = api.get_reward(s, a, next_s)
                    q_value += prob * (reward + gamma * V[next_s])
                action_values.append(q_value)
            
            if action_values:
                V[s] = max(action_values)
                delta = max(delta, abs(old_v - V[s]))
        
        if delta < THETA:
            break

    
    policy = {}
    for s in states:
        if s in terminal_states: continue
        best_a = None
        max_q = float('-inf')
        
     
        for a in ['N', 'S', 'E', 'W']:
            if (s, a) not in cache: continue
            q = sum(p * (api.get_reward(s, a, ns) + gamma * V[ns]) 
                    for ns, p in cache[(s, a)])
            if q > max_q:
                max_q = q
                best_a = a
        policy[s] = best_a
        
    return policy

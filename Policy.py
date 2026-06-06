def compute_policy(api):
    params = api.get_env_params()
    gamma = params['gamma']
    
    # برای شکستن لوپ‌های لعنتی، دقت را بسیار بالا می‌بریم
    THETA = 1e-9 
    MAX_ITER = 2000 
    
    states = api.get_all_states()
    terminal_states = [s for s in states if api.is_terminal(s)]
    
    # مقداردهی اولیه: هدف پاداش مثبت دارد، بقیه صفر
    V = {s: 0.0 for s in states}
    
    # کش کردن برای سرعت و دقت در محاسبات احتمالی
    transitions_cache = {}
    for s in states:
        if api.is_terminal(s): continue
        for a in api.get_possible_actions(s):
            # خروجی get_transitions شامل احتمال و مقصد (حتی مقصد پورتال) است
            transitions_cache[(s, a)] = api.get_transitions(s, a)

    #  بدنه اصلی Value Iteration
    for i in range(MAX_ITER):
        delta = 0
        for s in states:
            if api.is_terminal(s): continue
            
            old_v = V[s]
            best_q = float('-inf')
            
            for a in api.get_possible_actions(s):
                current_q = 0
                for next_s, prob in transitions_cache[(s, a)]:
                    # پاداش شامل جریمه پورتال (-5) و جریمه دیوار و استورم است
                    reward = api.get_reward(s, a, next_s)
                    
                    # فرمول بل‌من: ارزش فعلی = پاداش لحظه‌ای + ارزش آتی با ضریب تخفیف
                    current_q += prob * (reward + gamma * V[next_s])
                
                if current_q > best_q:
                    best_q = current_q
            
            V[s] = best_q
            delta = max(delta, abs(old_v - V[s]))
        
        # اگر تغییرات ناچیز شد، یعنی به بهترین استراتژی رسیدیم
        if delta < THETA:
            break

    #  استخراج پالیسی نهایی با اولویت‌بندی جهت‌ها 
    policy = {}
    for s in states:
        if api.is_terminal(s): continue
        
        best_a = 'N'
        max_q = float('-inf')
        
        # بررسی دقیق هر چهار جهت برای پیدا کردن بهترین Q-Value
        for a in ['N', 'S', 'E', 'W']:
            if (s, a) not in transitions_cache: continue
            
            q_val = sum(p * (api.get_reward(s, a, ns) + gamma * V[ns]) 
                        for ns, p in transitions_cache[(s, a)])
            
            if q_val > max_q:
                max_q = q_val
                best_a = a
                
        policy[s] = best_a
        
    return policy

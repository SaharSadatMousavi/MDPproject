import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import numpy as np
import os

def extract_grid_data(api, V, policy, target_damage):
   
    states = api.get_all_states()
    if not states:
        return np.zeros((1, 1)), {}, 1, 1
        
    max_r = max(s[0] for s in states)
    max_c = max(s[1] for s in states)
    rows, cols = max_r + 1, max_c + 1

   
    v_matrix = np.full((rows, cols), np.nan)
    policy_map = {}
    
    for r in range(rows):
        for c in range(cols):
            state = (r, c, target_damage)
            if state in states:
                v_matrix[r, c] = V.get(state, 0.0)
                if state in policy:
                    policy_map[(r, c)] = policy[state]
                
    return v_matrix, policy_map, rows, cols

def run_visualizations(api, V, policy, deltas_history, theta=1e-5):
   
    save_dir = "plots"
    os.makedirs(save_dir, exist_ok=True)
    
    
    states = api.get_all_states()
    goal_state = next((s for s in states if api.is_terminal(s)), None)
    goal_pos = (goal_state[0], goal_state[1]) if goal_state else None

    
    max_r = max(s[0] for s in states)
    max_c = max(s[1] for s in states)
    rows, cols = max_r + 1, max_c + 1

   
    # نمودار ۱: Value Heatmap (اجباری)
   
    fig_v, axes_v = plt.subplots(1, 5, figsize=(25, 5))
    fig_v.suptitle('Value Heatmap for all Damage Levels', fontsize=16, fontweight='bold')
    
    for d in range(5):
        ax = axes_v[d]
        v_matrix, _, _, _ = extract_grid_data(api, V, policy, target_damage=d)
        
        
        im = ax.imshow(v_matrix, cmap='RdYlGn', origin='upper')
        ax.set_title(f'Damage = {d}')
        ax.set_xlabel('col')
        ax.set_ylabel('row')
        
        
        if goal_pos:
            ax.text(goal_pos[1], goal_pos[0], 'G', ha='center', va='center', color='black', fontweight='bold', fontsize=18)
            
        fig_v.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(f"{save_dir}/value_heatmap.png", bbox_inches='tight', dpi=150)
    plt.close(fig_v)

  
    # نمودار ۲: Convergence Plot
   
    plt.figure(figsize=(8, 6))
    
    
    plt.semilogy(deltas_history, color='blue', linewidth=2, label='Max $\Delta V$')
    
    
    plt.axhline(y=theta, color='red', linestyle='--', linewidth=2, label=f'Threshold ($\\theta$={theta})')
    
    plt.title('Convergence Plot of Value Iteration')
    plt.xlabel('Iteration')
    plt.ylabel('Max $\Delta V$ (log scale)')
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.legend()
    
    plt.savefig(f"{save_dir}/convergence.png", bbox_inches='tight', dpi=150)
    plt.close()

    
    # نمودار ۳: Policy Map 
   
    fig_p, axes_p = plt.subplots(1, 5, figsize=(25, 5))
    fig_p.suptitle('Policy Map for all Damage Levels', fontsize=16, fontweight='bold')
    
   
    action_arrows = {'N': (0, -0.4), 'S': (0, 0.4), 'E': (0.4, 0), 'W': (-0.4, 0)}

    for d in range(5):
        ax = axes_p[d]
        v_matrix, policy_map, _, _ = extract_grid_data(api, V, policy, target_damage=d)
        
        ax.set_xlim(-0.5, cols - 0.5)
        ax.set_ylim(rows - 0.5, -0.5)
        ax.set_title(f'Damage = {d}')
        ax.set_xlabel('col')
        ax.set_ylabel('row')
        
   
        ax.set_xticks(np.arange(-0.5, cols, 1))
        ax.set_yticks(np.arange(-0.5, rows, 1))
        ax.grid(color='black', linestyle='-', linewidth=0.5)
        ax.set_xticklabels([])
        ax.set_yticklabels([])

        for r in range(rows):
            for c in range(cols):
                state = (r, c, d)
                
               
                if state not in states:
                    rect = plt.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor='black', edgecolor='none')
                    ax.add_patch(rect)
               
                elif api.is_terminal(state):
                    rect = plt.Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor='lime', edgecolor='none', alpha=0.6)
                    ax.add_patch(rect)
                    ax.text(c, r, 'G', ha='center', va='center', color='darkgreen', fontweight='bold', fontsize=14)
               
                elif (r, c) in policy_map:
                    act = policy_map[(r, c)]
                    if act in action_arrows:
                        dx, dy = action_arrows[act]
                       
                        ax.arrow(c - dx*0.5, r - dy*0.5, dx, dy, head_width=0.2, head_length=0.2, fc='blue', ec='blue')

    plt.tight_layout()
    plt.savefig(f"{save_dir}/policy_map.png", bbox_inches='tight', dpi=150)
    plt.close(fig_p)

   
    #نمودار امتیازی 
   
    avg_values_by_damage = []
    labels = []
    
    for d in range(5):
        vals = [V[s] for s in states if s[2] == d and not api.is_terminal(s)]
        if vals:
            avg_values_by_damage.append(np.mean(vals))
            labels.append(f'D={d}')
            
    if avg_values_by_damage:
        plt.figure(figsize=(8, 5))
        bars = plt.bar(labels, avg_values_by_damage, color=['green', 'yellowgreen', 'gold', 'orange', 'red'])
        plt.title('Bonus: Average State Value by Damage Level (Feature Impact)')
        plt.xlabel('Damage Level')
        plt.ylabel('Average Value (V)')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        
        # نمایش مقادیر روی ستون‌ها
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, yval, f'{yval:.1f}', ha='center', va='bottom', fontweight='bold')
            
        plt.savefig(f"{save_dir}/feature_values_bonus.png", bbox_inches='tight', dpi=150)
        plt.close()

    print(f"Visualization complete! Plots saved in '{os.path.abspath(save_dir)}'")
    print("Files created: value_heatmap.png, convergence.png, policy_map.png, feature_values_bonus.png")

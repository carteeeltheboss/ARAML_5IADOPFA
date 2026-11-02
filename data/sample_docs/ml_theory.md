# Reinforcement Learning & Alignment Theory

## Coordination Policy: Contextual Bandits (Real RL)
To solve multi-agent routing without heavy overhead on local hardware, a contextual bandit (LinUCB with Thompson sampling comparison) selects coordination actions from the action space {direct, rag, action_plan}.
The agent extracts query features (length, intent keywords, embedding norm, file presence) and updates ridge regression estimates A_a and b_a based on real feedback rewards:
Reward r = f(user_feedback, task_completion, latency_penalty).
The exploration parameter alpha controls the trade-off between exploiting high-reward actions and exploring uncertain coordination routes.

## Preference Tuning: Direct Preference Optimization (DPO)
To adapt the agent to Karim's personal 'vibe' and concise tone, Direct Preference Optimization (DPO) is utilized:
L_DPO = -E[log sigma(beta * log(pi_theta(y_w|x)/pi_ref(y_w|x)) - beta * log(pi_theta(y_l|x)/pi_ref(y_l|x)))].
Unlike classical PPO which trains an auxiliary reward model and runs policy rollouts, DPO directly optimizes the policy weights via LoRA adapters using pairs of preferred (y_w) and rejected (y_l) responses.

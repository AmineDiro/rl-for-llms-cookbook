# Policy Gradients from Scratch

Hands-on exercises for learning RL algorithms used in LLM post-training (RLHF/RLVR).

## What's Inside

Implement 8 policy gradient algorithms from scratch:

| Algorithm | Source | Key Innovation |
|-----------|--------|----------------|
| Vanilla PG | Classic | Simplest form |
| REINFORCE | Williams, 1992 | Baseline for variance reduction |
| RLOO | - | Leave-one-out baseline |
| PPO-Clip | Schulman et al., 2017 | Clipped importance sampling |
| GRPO | DeepSeek | Group-relative advantages, no critic |
| GSPO | Qwen3 | Sequence-level ratios |
| CISPO | MiniMax-M1 | Clip weights, not objective |
| DAPO | ByteDance Seed-Thinking | Decoupled clipping |

## Getting Started

1. **Open the notebook**
   ```bash
   jupyter notebook policy_gradients_exercise.ipynb
   ```

2. **Install dependencies**
   ```bash
   pip install torch
   # or with uv:
   uv pip install torch
   ```

3. **Work through each algorithm**
   - Read the math and explanations
   - Implement the loss function
   - Run `check_*()` to verify your implementation
   - Reveal the solution only after trying!


## Prerequisites

- Basic understanding of PyTorch tensors
- Familiarity with policy gradient concepts (helpful but not required)

## License

MIT

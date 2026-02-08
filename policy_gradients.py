#!/usr/bin/env python3
"""
Policy Gradient Objectives for LLM Post-Training
=================================================

HOW TO USE:
1. Implement each function below using only the math definition provided
2. Run: pytest policy_gradients.py
3. Your implementations will be tested against hidden reference implementations

DO NOT look at _reference.py until you're done!

These are the core algorithms used in modern LLM RLHF/RLVR:
- Vanilla PG & REINFORCE: The classics
- RLOO: REINFORCE Leave-One-Out (used in many RLHF pipelines)
- PPO: Proximal Policy Optimization (the workhorse)
- GRPO: Group Relative Policy Optimization (DeepSeek)
- GSPO: Group Sequence Policy Optimization (Qwen3)
- CISPO: Clipped Importance Sampling Policy Optimization (MiniMax-M1)
- DAPO: Decoupled Alignment Policy Optimization (ByteDance Seed-Thinking)
"""

from typing import Tuple

import torch
import torch.nn.functional as F

torch.manual_seed(42)


# =============================================================================
# YOUR IMPLEMENTATIONS - Fill these in!
# =============================================================================


def vanilla_pg_loss(
    log_probs: torch.Tensor,
    rewards: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    Vanilla Policy Gradient Loss

    Math:
        L = -𝔼[Σ_t log π(a_t|s_t) · R]

    This is the simplest form - no baseline, no variance reduction.
    For LLMs, we sum token log-probs per sequence, weight by reward.

    Args:
        log_probs: Log probabilities of tokens, shape (batch, seq_len)
        rewards: Rewards for each sequence, shape (batch,)
        mask: Attention mask, shape (batch, seq_len), 1 for real tokens, 0 for padding

    Returns:
        Scalar loss (mean over batch)
    """
    return -((mask * log_probs).sum(dim=-1) * rewards).mean()


def reinforce_loss(
    log_probs: torch.Tensor,
    rewards: torch.Tensor,
    baseline: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    REINFORCE with Moving Average Baseline (Williams, 1992)

    Math:
        L = -𝔼[Σ_t log π(a_t|s_t) · (R - b)]

    Where b is a baseline (e.g., moving average of rewards).
    The baseline reduces variance without biasing the gradient.

    Args:
        log_probs: Log probabilities of tokens, shape (batch, seq_len)
        rewards: Rewards for each sequence, shape (batch,)
        baseline: Baseline value (moving average), scalar or shape (batch,)
        mask: Attention mask, shape (batch, seq_len), 1 for real tokens, 0 for padding

    Returns:
        Scalar loss (mean over batch)
    """
    return -((mask * log_probs).sum(dim=-1) * (rewards - baseline)).mean()


def rloo_loss(
    log_probs: torch.Tensor,
    rewards: torch.Tensor,
    num_samples_per_prompt: int,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    REINFORCE Leave-One-Out (RLOO)

    For K samples per prompt, the baseline for sample i is the mean of
    the OTHER K-1 samples (leave-one-out).

    Math:
        For sample i with reward R_i:
        baseline_i = (1/(K-1)) · Σ_{j≠i} R_j

        Equivalently (more efficient):
        baseline_i = (K·mean(R) - R_i) / (K-1)

        advantage_i = R_i - baseline_i
        L = -𝔼[Σ_t log π(a_t|s_t) · advantage]

    Args:
        log_probs: Log probs, shape (batch, seq_len) where batch = num_prompts * num_samples_per_prompt
        rewards: Rewards per sequence, shape (batch,)
        num_samples_per_prompt: K, number of samples generated per prompt
        mask: Attention mask, shape (batch, seq_len), 1 for real tokens, 0 for padding

    Returns:
        Scalar loss
    """
    raise NotImplementedError("Implement RLOO loss")


def ppo_clip_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    epsilon: float = 0.2,
) -> torch.Tensor:
    """
    PPO-Clip Objective (Proximal Policy Optimization)

    Math:
        r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t) = exp(log π - log π_old)

        L_CLIP = 𝔼[min(r_t(θ)·A, clip(r_t(θ), 1-ε, 1+ε)·A)]

    Token-level clipping: each token has its own importance ratio.
    Advantages are sequence-level but broadcast to tokens.
    We return negative (loss to minimize).

    Args:
        log_probs: Current policy log probs, shape (batch, seq_len)
        old_log_probs: Old policy log probs, shape (batch, seq_len)
        advantages: Advantage estimates per sequence, shape (batch,)
        mask: Attention mask, shape (batch, seq_len), 1 for real tokens, 0 for padding
        epsilon: Clipping parameter (typically 0.2)

    Returns:
        Scalar loss
    """
    ratio = torch.exp(log_probs - old_log_probs)
    clipped_loss = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon)
    expanded_advantages = advantages.unsqueeze(dim=-1)
    token_loss = torch.min(
        ratio * expanded_advantages,
        clipped_loss * expanded_advantages,
    )
    # normalized per sequence
    return -(token_loss * mask).sum() / mask.sum()


def grpo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    num_samples_per_prompt: int,
    mask: torch.Tensor,
    epsilon: float = 0.2,
    beta: float = 0.01,
    ref_log_probs: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Group Relative Policy Optimization (GRPO) - DeepSeek

    Key innovation: No critic! Advantages computed from group statistics.

    Math:
        For G samples per prompt with rewards {R_1, ..., R_G}:

        Advantage (group-normalized, sequence-level):
        A_i = (R_i - mean(R)) / std(R)

        Importance ratio (token-level):
        r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)

        Policy loss (PPO-style clipping, token-level):
        L_policy = -𝔼[min(r_t·A, clip(r_t, 1-ε, 1+ε)·A)]

        KL penalty (added to loss, not reward):
        L_KL = β · 𝔼[log π_θ - log π_ref]  (approximate KL, masked mean)

    Args:
        log_probs: Current policy log probs, shape (batch, seq_len)
        old_log_probs: Old policy log probs (behavior policy), shape (batch, seq_len)
        rewards: Rewards per sequence, shape (batch,)
        num_samples_per_prompt: G, group size
        mask: Attention mask, shape (batch, seq_len), 1 for real tokens, 0 for padding
        epsilon: Clipping parameter
        beta: KL penalty coefficient
        ref_log_probs: Reference policy log probs for KL, shape (batch, seq_len) (optional, uses old if None)

    Returns:
        Tuple of (total_loss, advantages) for monitoring
    """

    (B, _), G = log_probs.shape, num_samples_per_prompt
    rewards = rewards.view(-1, G)

    # TODO: probably + 1e-7
    advantages = (rewards - rewards.mean(dim=-1).unsqueeze(-1)) / (
        rewards.std(dim=-1) + 1e-7
    ).unsqueeze(dim=-1)

    advantages = advantages.view(-1)

    ratio = torch.exp(log_probs - old_log_probs)
    clipped_loss = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon)

    expanded_advantages = advantages.unsqueeze(dim=-1)
    token_loss = torch.min(
        ratio * expanded_advantages,
        clipped_loss * expanded_advantages,
    )
    loss = -(token_loss * mask).sum() / mask.sum()

    if ref_log_probs is None:
        ref_log_probs = old_log_probs

    kl_diff = log_probs - ref_log_probs
    loss += beta * (mask * kl_diff).sum() / mask.sum()

    return (loss, advantages)


def gspo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    num_samples_per_prompt: int,
    mask: torch.Tensor,
    epsilon: float = 4e-4,
) -> torch.Tensor:
    """
    Group Sequence Policy Optimization (GSPO) - Qwen3

    Key innovation: Sequence-level importance ratios instead of token-level.
    This dramatically improves stability, especially for MoE models.

    Math:
        Sequence-level importance ratio (length-normalized):
        s_i(θ) = [π_θ(y_i|x) / π_θ_old(y_i|x)]^(1/|y_i|)
               = exp( (1/|y_i|) · Σ_t log(π_θ(y_t|...)) - log(π_θ_old(y_t|...)) )

        Computed as:
        s_i(θ) = exp(Σ_t(log π - log π_old) / seq_length)

        Group-relative advantage (same as GRPO):
        A_i = (R_i - mean(R)) / std(R)

        GSPO objective:
        L = -𝔼[(1/G) · Σ_i min(s_i·A_i, clip(s_i, 1-ε, 1+ε)·A_i)]

    Note: GSPO uses much smaller epsilon (~4e-4) than PPO/GRPO (~0.2)
    because the sequence-level ratio has different scale.

    Args:
        log_probs: Token log probs, shape (batch, seq_len)
        old_log_probs: Old token log probs, shape (batch, seq_len)
        rewards: Rewards per sequence, shape (batch,)
        num_samples_per_prompt: G, group size
        mask: Attention mask, shape (batch, seq_len), 1 for real tokens, 0 for padding
              (seq_lengths computed as mask.sum(dim=1))
        epsilon: Clipping parameter (much smaller than PPO!)

    Returns:
        Scalar loss
    """
    (BG, S), G = log_probs.shape, num_samples_per_prompt
    rewards = rewards.view(-1, G)
    B = BG // G

    # per group reward normalization
    advantages = (rewards - rewards.mean(dim=-1).unsqueeze(-1)) / (
        rewards.std(dim=-1) + 1e-7
    ).unsqueeze(dim=-1)
    # Flattens the advantages B*G
    advantages = advantages.view(-1)

    seqs_len = mask.sum(dim=-1)
    # Sequence level ratio
    seq_ratio = torch.exp(
        (1 / seqs_len) * (mask * (log_probs - old_log_probs)).sum(dim=-1)
    )

    clipped_loss = torch.clamp(seq_ratio, 1.0 - epsilon, 1.0 + epsilon)

    seq_loss = -torch.min(
        seq_ratio * advantages,
        clipped_loss * advantages,
    )

    return seq_loss.mean()


def cispo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    epsilon_high: float = 1.5,
) -> torch.Tensor:
    """
    Clipped Importance Sampling Policy Optimization (CISPO) - MiniMax-M1

    Key innovation: Clip the IS weights, not the objective.
    This preserves gradients for ALL tokens (including rare "fork" tokens
    like "Wait", "However", "Aha" that trigger reasoning).

    Math:
        r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)

        Clipped weight (detached - doesn't contribute to gradient):
        w_t = detach(min(r_t, ε_high))

        Loss (gradient comes from log π, not the weight):
        L = -𝔼[w_t · A · log π_θ(a_t|s_t)]

    Unlike PPO/GRPO where clipped tokens get ZERO gradient,
    CISPO caps the weight but always includes the token.

    Args:
        log_probs: Current policy log probs, shape (batch, seq_len)
        old_log_probs: Old policy log probs, shape (batch, seq_len)
        advantages: Advantages per sequence, shape (batch,)
        mask: Attention mask, shape (batch, seq_len), 1 for real tokens, 0 for padding
        epsilon_high: Upper clipping bound for IS weights

    Returns:
        Scalar loss
    """
    raise NotImplementedError("Implement CISPO loss")


def dapo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    num_samples_per_prompt: int,
    mask: torch.Tensor,
    epsilon_low: float = 0.2,
    epsilon_high: float = 0.28,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Decoupled Alignment Policy Optimization (DAPO) - ByteDance Seed-Thinking

    Key innovations:
    1. Decoupled clipping: Different bounds for positive vs negative advantages
    2. Clip-Higher: Remove upper bound when A > 0 (encourage good behavior)
    3. Clip-Lower: Remove lower bound when A < 0 (discourage bad behavior)

    Math:
        Group-normalized advantage (same as GRPO):
        A_i = (R_i - mean(R)) / std(R)

        Token-level importance ratio:
        r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)

        Decoupled clipping (the key insight!):
        - When A > 0: clip(r_t, 1-ε_low, +∞)     # No upper bound! Let it learn from good examples
        - When A ≤ 0: clip(r_t, 0, 1+ε_high)    # No lower bound! Let it unlearn bad examples

        Policy loss:
        L = -𝔼[min(r_t·A, clip_decoupled(r_t)·A)]

    Why this works:
    - PPO/GRPO clip both directions → model can "hide" behind the clip
    - DAPO removes the restrictive bound based on advantage sign
    - Positive A: we WANT the ratio to grow (increase good token probs)
    - Negative A: we WANT the ratio to shrink (decrease bad token probs)

    Args:
        log_probs: Current policy log probs, shape (batch, seq_len)
        old_log_probs: Old policy log probs (behavior policy), shape (batch, seq_len)
        rewards: Rewards per sequence, shape (batch,)
        num_samples_per_prompt: G, group size
        mask: Attention mask, shape (batch, seq_len), 1 for real tokens, 0 for padding
        epsilon_low: Lower clipping bound (typically 0.2)
        epsilon_high: Upper clipping bound (typically 0.28, slightly asymmetric)

    Returns:
        Tuple of (total_loss, advantages) for monitoring
    """
    raise NotImplementedError("Implement DAPO loss")


# =============================================================================
# PYTEST TESTS
# =============================================================================

import pytest

from _reference import (
    ref_cispo_loss,
    ref_dapo_loss,
    ref_grpo_loss,
    ref_gspo_loss,
    ref_ppo_clip_loss,
    ref_reinforce_loss,
    ref_rloo_loss,
    ref_vanilla_pg_loss,
)


@pytest.fixture
def test_data():
    """Shared test tensors for all tests."""
    torch.manual_seed(42)

    num_prompts = 8
    num_samples_per_prompt = 4
    batch_size = num_prompts * num_samples_per_prompt  # 32
    seq_len = 16

    # Token-level tensors (LLM-style)
    log_probs = torch.randn(batch_size, seq_len)
    old_log_probs = log_probs + torch.randn(batch_size, seq_len) * 0.1
    ref_log_probs = log_probs + torch.randn(batch_size, seq_len) * 0.05

    # Sequence-level tensors
    rewards = torch.randn(batch_size) * 10
    baseline = rewards.mean()
    advantages = torch.randn(batch_size)

    # Attention mask (variable length sequences)
    seq_lengths = torch.randint(10, seq_len + 1, (batch_size,))
    mask = torch.zeros(batch_size, seq_len)
    for i in range(batch_size):
        mask[i, : seq_lengths[i]] = 1.0

    return {
        "log_probs": log_probs,
        "old_log_probs": old_log_probs,
        "ref_log_probs": ref_log_probs,
        "rewards": rewards,
        "baseline": baseline,
        "advantages": advantages,
        "mask": mask,
        "seq_lengths": seq_lengths,
        "num_prompts": num_prompts,
        "num_samples_per_prompt": num_samples_per_prompt,
        "batch_size": batch_size,
        "seq_len": seq_len,
    }


def test_vanilla_pg_loss(test_data):
    result = vanilla_pg_loss(
        test_data["log_probs"],
        test_data["rewards"],
        test_data["mask"],
    )
    expected = ref_vanilla_pg_loss(
        test_data["log_probs"],
        test_data["rewards"],
        test_data["mask"],
    )
    assert torch.allclose(result, expected, rtol=1e-4, atol=1e-6)


def test_reinforce_loss(test_data):
    result = reinforce_loss(
        test_data["log_probs"],
        test_data["rewards"],
        test_data["baseline"],
        test_data["mask"],
    )
    expected = ref_reinforce_loss(
        test_data["log_probs"],
        test_data["rewards"],
        test_data["baseline"],
        test_data["mask"],
    )
    assert torch.allclose(result, expected, rtol=1e-4, atol=1e-6)


def test_ppo_clip_loss(test_data):
    result = ppo_clip_loss(
        test_data["log_probs"],
        test_data["old_log_probs"],
        test_data["advantages"],
        test_data["mask"],
    )
    expected = ref_ppo_clip_loss(
        test_data["log_probs"],
        test_data["old_log_probs"],
        test_data["advantages"],
        test_data["mask"],
    )
    assert torch.allclose(result, expected, rtol=1e-4, atol=1e-6)


def test_grpo_loss(test_data):
    result = grpo_loss(
        test_data["log_probs"],
        test_data["old_log_probs"],
        test_data["rewards"],
        test_data["num_samples_per_prompt"],
        test_data["mask"],
        ref_log_probs=test_data["ref_log_probs"],
    )
    expected = ref_grpo_loss(
        test_data["log_probs"],
        test_data["old_log_probs"],
        test_data["rewards"],
        test_data["num_samples_per_prompt"],
        test_data["mask"],
        ref_log_probs=test_data["ref_log_probs"],
    )
    # GRPO returns (loss, advantages) tuple
    assert isinstance(result, tuple) and len(result) == 2
    assert torch.allclose(result[0], expected[0], rtol=1e-4, atol=1e-6)
    assert torch.allclose(result[1], expected[1], rtol=1e-4, atol=1e-6)


def test_gspo_loss(test_data):
    result = gspo_loss(
        test_data["log_probs"],
        test_data["old_log_probs"],
        test_data["rewards"],
        test_data["num_samples_per_prompt"],
        test_data["mask"],
    )
    expected = ref_gspo_loss(
        test_data["log_probs"],
        test_data["old_log_probs"],
        test_data["rewards"],
        test_data["num_samples_per_prompt"],
        test_data["mask"],
    )
    assert torch.allclose(result, expected, rtol=1e-4, atol=1e-6)


@pytest.mark.xfail(raises=NotImplementedError, reason="Not implemented yet")
def test_rloo_loss(test_data):
    result = rloo_loss(
        test_data["log_probs"],
        test_data["rewards"],
        test_data["num_samples_per_prompt"],
        test_data["mask"],
    )
    expected = ref_rloo_loss(
        test_data["log_probs"],
        test_data["rewards"],
        test_data["num_samples_per_prompt"],
        test_data["mask"],
    )
    assert torch.allclose(result, expected, rtol=1e-4, atol=1e-6)


@pytest.mark.xfail(raises=NotImplementedError, reason="Not implemented yet")
def test_cispo_loss(test_data):
    result = cispo_loss(
        test_data["log_probs"],
        test_data["old_log_probs"],
        test_data["advantages"],
        test_data["mask"],
    )
    expected = ref_cispo_loss(
        test_data["log_probs"],
        test_data["old_log_probs"],
        test_data["advantages"],
        test_data["mask"],
    )
    assert torch.allclose(result, expected, rtol=1e-4, atol=1e-6)


@pytest.mark.xfail(raises=NotImplementedError, reason="Not implemented yet")
def test_dapo_loss(test_data):
    result = dapo_loss(
        test_data["log_probs"],
        test_data["old_log_probs"],
        test_data["rewards"],
        test_data["num_samples_per_prompt"],
        test_data["mask"],
    )
    expected = ref_dapo_loss(
        test_data["log_probs"],
        test_data["old_log_probs"],
        test_data["rewards"],
        test_data["num_samples_per_prompt"],
        test_data["mask"],
    )
    # DAPO returns (loss, advantages) tuple
    assert isinstance(result, tuple) and len(result) == 2
    assert torch.allclose(result[0], expected[0], rtol=1e-4, atol=1e-6)
    assert torch.allclose(result[1], expected[1], rtol=1e-4, atol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

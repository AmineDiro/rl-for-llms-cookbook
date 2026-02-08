#!/usr/bin/env python3
"""
Reference implementations for policy gradient objectives.
DO NOT look at this until you've tried implementing them yourself!
"""

from typing import Tuple

import torch


def ref_vanilla_pg_loss(
    log_probs: torch.Tensor,
    rewards: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    Vanilla Policy Gradient Loss
    L = -𝔼[Σ_t log π(a_t|s_t) · R]
    """
    # Sum token log probs per sequence (masked)
    seq_log_probs = (log_probs * mask).sum(dim=1)  # (batch,)
    # Weight by reward and average over batch
    return -(seq_log_probs * rewards).mean()


def ref_reinforce_loss(
    log_probs: torch.Tensor,
    rewards: torch.Tensor,
    baseline: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    REINFORCE with baseline
    L = -𝔼[Σ_t log π(a_t|s_t) · (R - b)]
    """
    # Sum token log probs per sequence (masked)
    seq_log_probs = (log_probs * mask).sum(dim=1)  # (batch,)
    # Compute advantages
    advantages = rewards - baseline
    return -(seq_log_probs * advantages).mean()


def ref_rloo_loss(
    log_probs: torch.Tensor,
    rewards: torch.Tensor,
    num_samples_per_prompt: int,
    mask: torch.Tensor,
) -> torch.Tensor:
    """
    REINFORCE Leave-One-Out (RLOO)
    baseline_i = (K·mean(R) - R_i) / (K-1)
    advantage_i = R_i - baseline_i
    L = -𝔼[Σ_t log π(a_t|s_t) · advantage]
    """
    K = num_samples_per_prompt

    # Sum token log probs per sequence (masked)
    seq_log_probs = (log_probs * mask).sum(dim=1)  # (batch,)

    # Reshape to (num_prompts, K)
    num_prompts = seq_log_probs.shape[0] // K
    rewards_grouped = rewards.view(num_prompts, K)

    # Compute leave-one-out baseline for each sample
    # baseline_i = (K * mean - R_i) / (K - 1) = (sum - R_i) / (K - 1)
    reward_sum = rewards_grouped.sum(dim=1, keepdim=True)  # (num_prompts, 1)
    baseline = (reward_sum - rewards_grouped) / (K - 1)  # (num_prompts, K)

    # Flatten back
    baseline = baseline.view(-1)

    # Compute advantages and loss
    advantages = rewards - baseline
    return -(seq_log_probs * advantages).mean()


def ref_ppo_clip_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    epsilon: float = 0.2,
) -> torch.Tensor:
    """
    PPO-Clip Objective (token-level)
    r_t(θ) = exp(log π_t - log π_old_t)
    L_CLIP = 𝔼[min(r_t·A, clip(r_t, 1-ε, 1+ε)·A)]
    Return negative for minimization.
    """
    # Token-level importance ratio
    ratio = torch.exp(log_probs - old_log_probs)  # (batch, seq_len)

    # Clipped ratio
    clipped_ratio = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon)

    # Broadcast advantages to token level: (batch,) -> (batch, 1)
    advantages_expanded = advantages.unsqueeze(1)

    # PPO objective: min of unclipped and clipped
    surr1 = ratio * advantages_expanded
    surr2 = clipped_ratio * advantages_expanded

    # Masked mean over all tokens
    token_losses = torch.min(surr1, surr2)
    return -(token_losses * mask).sum() / mask.sum()


def ref_grpo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    num_samples_per_prompt: int,
    mask: torch.Tensor,
    epsilon: float = 0.2,
    beta: float = 0.01,
    ref_log_probs: torch.Tensor = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Group Relative Policy Optimization (GRPO) - DeepSeek

    A_i = (R_i - mean(R)) / std(R)  (group-normalized, sequence-level)
    r_t(θ) = exp(log π_t - log π_old_t)  (token-level)
    L_policy = -𝔼[min(r_t·A, clip(r_t, 1-ε, 1+ε)·A)]
    L_KL = β · 𝔼[log π_θ - log π_ref]
    """
    G = num_samples_per_prompt
    num_prompts = log_probs.shape[0] // G

    # Reshape rewards to compute group statistics
    rewards_grouped = rewards.view(num_prompts, G)

    # Group-normalized advantages (sequence-level)
    mean_r = rewards_grouped.mean(dim=1, keepdim=True)
    std_r = rewards_grouped.std(dim=1, keepdim=True)
    # Add small epsilon for numerical stability
    advantages = (rewards_grouped - mean_r) / (std_r + 1e-8)
    advantages = advantages.view(-1)  # Flatten back to (batch,)

    # Token-level importance ratio
    ratio = torch.exp(log_probs - old_log_probs)  # (batch, seq_len)

    # PPO-style clipping
    clipped_ratio = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon)

    # Broadcast advantages to token level
    advantages_expanded = advantages.unsqueeze(1)  # (batch, 1)
    surr1 = ratio * advantages_expanded
    surr2 = clipped_ratio * advantages_expanded

    # Masked mean for policy loss
    token_losses = torch.min(surr1, surr2)
    policy_loss = -(token_losses * mask).sum() / mask.sum()

    # KL penalty (masked mean)
    if ref_log_probs is None:
        ref_log_probs = old_log_probs
    kl_diff = log_probs - ref_log_probs
    kl_penalty = beta * (kl_diff * mask).sum() / mask.sum()

    total_loss = policy_loss + kl_penalty

    return total_loss, advantages


def ref_gspo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    num_samples_per_prompt: int,
    mask: torch.Tensor,
    epsilon: float = 4e-4,
) -> torch.Tensor:
    """
    Group Sequence Policy Optimization (GSPO) - Qwen3

    s_i(θ) = exp(Σ_t(log π_t - log π_old_t) / seq_length)
    A_i = (R_i - mean(R)) / std(R)
    L = -𝔼[min(s·A, clip(s, 1-ε, 1+ε)·A)]
    """
    G = num_samples_per_prompt
    num_prompts = log_probs.shape[0] // G

    # Compute sequence lengths from mask
    seq_lengths = mask.sum(dim=1)  # (batch,)

    # Compute masked sum of log prob differences
    log_ratio_sum = ((log_probs - old_log_probs) * mask).sum(dim=1)  # (batch,)

    # Sequence-level importance ratio (length-normalized)
    seq_ratio = torch.exp(log_ratio_sum / seq_lengths)

    # Group-normalized advantages
    rewards_grouped = rewards.view(num_prompts, G)
    mean_r = rewards_grouped.mean(dim=1, keepdim=True)
    std_r = rewards_grouped.std(dim=1, keepdim=True)
    advantages = (rewards_grouped - mean_r) / (std_r + 1e-8)
    advantages = advantages.view(-1)

    # Clipping
    clipped_ratio = torch.clamp(seq_ratio, 1.0 - epsilon, 1.0 + epsilon)
    surr1 = seq_ratio * advantages
    surr2 = clipped_ratio * advantages

    return -torch.min(surr1, surr2).mean()


def ref_cispo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    epsilon_high: float = 1.5,
) -> torch.Tensor:
    """
    Clipped Importance Sampling Policy Optimization (CISPO) - MiniMax-M1

    r_t = exp(log_probs - old_log_probs)
    w_t = detach(min(r_t, ε_high))
    L = -𝔼[w_t · A · log π]
    """
    # Token-level importance ratio
    ratio = torch.exp(log_probs - old_log_probs)  # (batch, seq_len)

    # Clipped weight (detached - no gradient through the weight)
    weight = torch.clamp(ratio, max=epsilon_high).detach()

    # Broadcast advantages to token level
    advantages_expanded = advantages.unsqueeze(1)  # (batch, 1)

    # Token-level loss
    token_losses = weight * advantages_expanded * log_probs

    # Masked mean
    return -(token_losses * mask).sum() / mask.sum()


def ref_dapo_loss(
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

    Decoupled clipping:
    - When A > 0: clip(r_t, 1-ε_low, +∞)
    - When A ≤ 0: clip(r_t, 0, 1+ε_high)
    L = -𝔼[min(r_t·A, clip_decoupled(r_t)·A)]
    """
    G = num_samples_per_prompt
    num_prompts = log_probs.shape[0] // G

    # Group-normalized advantages (same as GRPO)
    rewards_grouped = rewards.view(num_prompts, G)
    mean_r = rewards_grouped.mean(dim=1, keepdim=True)
    std_r = rewards_grouped.std(dim=1, keepdim=True)
    advantages = (rewards_grouped - mean_r) / (std_r + 1e-8)
    advantages = advantages.view(-1)  # (batch,)

    # Token-level importance ratio
    ratio = torch.exp(log_probs - old_log_probs)  # (batch, seq_len)

    # Broadcast advantages to token level
    advantages_expanded = advantages.unsqueeze(1)  # (batch, 1)

    # Decoupled clipping: different bounds based on advantage sign
    # For A > 0: clip to [1-ε_low, +∞) - remove upper bound
    # For A ≤ 0: clip to [0, 1+ε_high] - remove lower bound
    pos_mask = (advantages_expanded > 0).float()
    neg_mask = 1.0 - pos_mask

    # Positive advantages: only lower bound
    clipped_ratio_pos = torch.clamp(ratio, min=1.0 - epsilon_low)
    # Negative advantages: only upper bound
    clipped_ratio_neg = torch.clamp(ratio, max=1.0 + epsilon_high)

    # Combine based on advantage sign
    clipped_ratio = pos_mask * clipped_ratio_pos + neg_mask * clipped_ratio_neg

    # PPO-style objective
    surr1 = ratio * advantages_expanded
    surr2 = clipped_ratio * advantages_expanded
    token_losses = torch.min(surr1, surr2)

    # Masked mean
    policy_loss = -(token_losses * mask).sum() / mask.sum()

    return policy_loss, advantages

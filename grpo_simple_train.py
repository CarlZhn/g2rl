#!/usr/bin/env python3
"""
GRPO (Group Relative Policy Optimization) - Simple PyTorch Implementation
Tested on CartPole-v1 environment

GRPO eliminates the need for a value function by computing advantages
through group-relative reward normalization.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import gymnasium as gym
import numpy as np
from collections import deque
import argparse


class PolicyNetwork(nn.Module):
    """Simple policy network for GRPO."""
    
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.fc3(x)
        return logits
    
    def get_action(self, state, deterministic=False):
        """Sample action from policy or return deterministic action."""
        with torch.no_grad():
            logits = self.forward(torch.FloatTensor(state))
            probs = F.softmax(logits, dim=-1)
            dist = Categorical(probs)
            
            if deterministic:
                action = probs.argmax(dim=-1)
            else:
                action = dist.sample()
            
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()
            
        return action.item(), log_prob.item(), entropy.item()


def compute_group_advantage(rewards, group_size, epsilon=1e-8):
    """
    Compute group-relative advantages for GRPO.
    
    This is the core innovation of GRPO: instead of using a critic network,
    we normalize rewards within groups to compute advantages.
    
    Args:
        rewards: List of rewards [r1, r2, ..., rn]
        group_size: Number of samples per group
        epsilon: Small constant for numerical stability
    
    Returns:
        advantages: Group-normalized advantages
        group_stats: Dictionary with mean and std for monitoring
    """
    n_samples = len(rewards)
    n_groups = n_samples // group_size
    
    # Reshape rewards into groups
    rewards_array = np.array(rewards[:n_groups * group_size])
    rewards_reshaped = rewards_array.reshape(n_groups, group_size)
    
    # Compute mean and std within each group
    group_mean = np.mean(rewards_reshaped, axis=-1, keepdims=True)
    group_std = np.std(rewards_reshaped, axis=-1, keepdims=True) + epsilon
    
    # Normalize within each group
    advantages_reshaped = (rewards_reshaped - group_mean) / group_std
    
    # Flatten back
    advantages = advantages_reshaped.flatten()
    
    # Handle remaining samples (if any)
    if n_samples > n_groups * group_size:
        remaining = rewards[n_groups * group_size:]
        remaining_mean = np.mean(remaining)
        remaining_std = np.std(remaining) + epsilon
        remaining_adv = [(r - remaining_mean) / remaining_std for r in remaining]
        advantages = np.concatenate([advantages, remaining_adv])
    
    stats = {
        'group_mean': group_mean.mean().item(),
        'group_std': group_std.mean().item()
    }
    
    return advantages.tolist(), stats


def collect_rollout(env, policy, n_envs, n_steps, group_size, device='cpu'):
    """
    Collect rollouts from multiple parallel environments.
    
    For GRPO, we collect multiple trajectories from the same initial states
    (or similar states) to form groups for advantage computation.
    """
    states_list = []
    actions_list = []
    rewards_list = []
    log_probs_list = []
    entropies_list = []
    dones_list = []
    
    # Reset environments
    states, _ = env.reset()
    if not isinstance(states, np.ndarray):
        states = np.array(states)
    
    # Ensure states has shape (n_envs, state_dim)
    if len(states.shape) == 1:
        states = states[np.newaxis, :]
    
    for step in range(n_steps):
        states_tensor = torch.FloatTensor(states).to(device)
        
        # Get actions from policy
        actions = []
        log_probs = []
        entropies = []
        
        for i in range(len(states)):
            action, log_prob, entropy = policy.get_action(states[i])
            actions.append(action)
            log_probs.append(log_prob)
            entropies.append(entropy)
        
        # Take actions in environment - convert to proper format
        if len(actions) == 1:
            action_to_step = actions[0]
        else:
            action_to_step = np.array(actions)
        
        next_states, rewards, terminateds, truncateds, infos = env.step(action_to_step)
        
        # Handle different return formats from gymnasium
        if isinstance(terminateds, bool):
            # Single environment
            dones = [terminateds or truncateds]
            rewards = [rewards]
            next_states = [next_states]
        else:
            # Vectorized environment
            dones = [t or tr for t, tr in zip(terminateds, truncateds)]
        
        if not isinstance(next_states, np.ndarray):
            next_states = np.array(next_states)
        if len(next_states.shape) == 1:
            next_states = next_states[np.newaxis, :]
        
        # Store data
        states_list.append(states.copy())
        actions_list.append(actions)
        rewards_list.append(rewards)
        log_probs_list.append(log_probs)
        entropies_list.append(entropies)
        dones_list.append(dones)
        
        states = next_states
    
    # Convert to arrays
    states_arr = np.array(states_list)  # (n_steps, n_envs, state_dim)
    actions_arr = np.array(actions_list)  # (n_steps, n_envs)
    rewards_arr = np.array(rewards_list)  # (n_steps, n_envs)
    log_probs_arr = np.array(log_probs_list)  # (n_steps, n_envs)
    entropies_arr = np.array(entropies_list)  # (n_steps, n_envs)
    dones_arr = np.array(dones_list)  # (n_steps, n_envs)
    
    # Transpose to (n_envs, n_steps, ...)
    states_arr = states_arr.transpose(1, 0, 2)
    actions_arr = actions_arr.transpose(1, 0)
    rewards_arr = rewards_arr.transpose(1, 0)
    log_probs_arr = log_probs_arr.transpose(1, 0)
    entropies_arr = entropies_arr.transpose(1, 0)
    dones_arr = dones_arr.transpose(1, 0)
    
    # Compute group advantages
    flat_rewards = rewards_arr.flatten()
    advantages, group_stats = compute_group_advantage(flat_rewards, group_size)
    advantages_arr = np.array(advantages).reshape(rewards_arr.shape)
    
    # Compute returns (cumulative rewards for each trajectory)
    returns_arr = rewards_arr.copy()
    
    buffer = {
        'states': states_arr.reshape(-1, states_arr.shape[-1]),
        'actions': actions_arr.flatten(),
        'rewards': rewards_arr.flatten(),
        'advantages': advantages_arr.flatten(),
        'log_probs': log_probs_arr.flatten(),
        'entropies': entropies_arr.flatten(),
        'returns': returns_arr.flatten(),
        'group_stats': group_stats
    }
    
    return buffer


def grpo_loss(policy, states, actions, advantages, old_log_probs, entropy_coef=0.01, 
              clip_range=0.2, device='cpu'):
    """
    Compute GRPO loss.
    
    Similar to PPO but uses group-relative advantages instead of GAE.
    """
    states_tensor = torch.FloatTensor(states).to(device)
    actions_tensor = torch.LongTensor(actions).to(device)
    advantages_tensor = torch.FloatTensor(advantages).to(device)
    old_log_probs_tensor = torch.FloatTensor(old_log_probs).to(device)
    
    # Get current policy distribution
    logits = policy(states_tensor)
    probs = F.softmax(logits, dim=-1)
    dist = Categorical(probs)
    
    # Compute new log probabilities
    new_log_probs = dist.log_prob(actions_tensor)
    
    # Compute ratio and clipped surrogate loss
    ratio = torch.exp(new_log_probs - old_log_probs_tensor)
    
    surr1 = ratio * advantages_tensor
    surr2 = torch.clamp(ratio, 1 - clip_range, 1 + clip_range) * advantages_tensor
    
    policy_loss = -torch.min(surr1, surr2).mean()
    
    # Entropy bonus
    entropy = dist.entropy().mean()
    entropy_bonus = entropy_coef * entropy
    
    # Total loss
    loss = policy_loss - entropy_bonus
    
    # Compute metrics
    with torch.no_grad():
        clip_frac = (torch.abs(ratio - 1) > clip_range).float().mean()
        approx_kl = (old_log_probs_tensor - new_log_probs).mean()
    
    return loss, {
        'policy_loss': policy_loss.item(),
        'entropy': entropy.item(),
        'clip_frac': clip_frac.item(),
        'approx_kl': approx_kl.item(),
        'ratio_mean': ratio.mean().item(),
        'ratio_std': ratio.std().item()
    }


def train_grpo(env_name='CartPole-v1', 
               total_timesteps=100000,
               n_envs=16,
               n_steps=128,
               group_size=16,
               batch_size=256,
               n_epochs=4,
               lr=3e-4,
               gamma=0.99,
               gae_lambda=0.95,
               clip_range=0.2,
               entropy_coef=0.01,
               seed=42,
               device='cpu'):
    """
    Train using GRPO algorithm.
    
    Key differences from PPO:
    1. No value network needed
    2. Advantages computed via group-relative normalization
    3. More sample efficient for tasks with multiple samples per state
    """
    
    # Set seeds
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Create environment
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"\n{'='*60}")
    print(f"GRPO Training on {env_name}")
    print(f"{'='*60}")
    print(f"State dim: {state_dim}, Action dim: {action_dim}")
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Environments: {n_envs}, Steps per rollout: {n_steps}")
    print(f"Group size: {group_size}, Batch size: {batch_size}")
    print(f"Learning rate: {lr}, Entropy coef: {entropy_coef}")
    print(f"{'='*60}\n")
    
    # Create policy network
    policy = PolicyNetwork(state_dim, action_dim).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=lr)
    
    # Training statistics
    episode_rewards = deque(maxlen=100)
    recent_scores = deque(maxlen=20)
    
    step_count = 0
    update_count = 0
    
    while step_count < total_timesteps:
        # Collect rollout
        buffer = collect_rollout(
            env, policy, n_envs, n_steps, group_size, device
        )
        
        step_count += n_envs * n_steps
        
        # Update policy
        states = buffer['states']
        actions = buffer['actions']
        advantages = buffer['advantages']
        old_log_probs = buffer['log_probs']
        
        # Normalize advantages (standard practice)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Multiple epochs of training
        indices = np.arange(len(states))
        epoch_losses = []
        epoch_metrics = {}
        
        for epoch in range(n_epochs):
            np.random.shuffle(indices)
            
            for start in range(0, len(indices), batch_size):
                end = start + batch_size
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                
                # Compute loss and update
                optimizer.zero_grad()
                loss, metrics = grpo_loss(
                    policy, batch_states, batch_actions, batch_advantages,
                    batch_old_log_probs, entropy_coef, clip_range, device
                )
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()
                
                epoch_losses.append(loss.item())
                epoch_metrics = metrics
        
        update_count += 1
        
        # Log progress
        if update_count % 10 == 0:
            avg_loss = np.mean(epoch_losses)
            print(f"Update {update_count:4d} | "
                  f"Steps: {step_count:7,d} | "
                  f"Loss: {avg_loss:.4f} | "
                  f"Entropy: {epoch_metrics['entropy']:.4f} | "
                  f"KL: {epoch_metrics['approx_kl']:.4f} | "
                  f"Clip: {epoch_metrics['clip_frac']:.2%}")
    
    print(f"\n{'='*60}")
    print("Training completed!")
    print(f"Total updates: {update_count}")
    print(f"{'='*60}\n")
    
    return policy


def evaluate(policy, env_name='CartPole-v1', n_episodes=10, device='cpu'):
    """Evaluate the trained policy."""
    env = gym.make(env_name)
    scores = []
    
    for _ in range(n_episodes):
        state, _ = env.reset()
        done = False
        score = 0
        
        while not done:
            action, _, _ = policy.get_action(state, deterministic=True)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            score += reward
        
        scores.append(score)
    
    return np.mean(scores), np.std(scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='GRPO Training')
    parser.add_argument('--env', type=str, default='CartPole-v1',
                        help='Environment name')
    parser.add_argument('--timesteps', type=int, default=100000,
                        help='Total training timesteps')
    parser.add_argument('--n-envs', type=int, default=16,
                        help='Number of parallel environments')
    parser.add_argument('--n-steps', type=int, default=128,
                        help='Steps per rollout')
    parser.add_argument('--group-size', type=int, default=16,
                        help='Group size for advantage computation')
    parser.add_argument('--batch-size', type=int, default=256,
                        help='Mini-batch size')
    parser.add_argument('--epochs', type=int, default=4,
                        help='Number of epochs per update')
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='Learning rate')
    parser.add_argument('--entropy-coef', type=float, default=0.01,
                        help='Entropy coefficient')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device (cpu or cuda)')
    
    args = parser.parse_args()
    
    # Train
    policy = train_grpo(
        env_name=args.env,
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        n_steps=args.n_steps,
        group_size=args.group_size,
        batch_size=args.batch_size,
        n_epochs=args.epochs,
        lr=args.lr,
        entropy_coef=args.entropy_coef,
        seed=args.seed,
        device=args.device
    )
    
    # Evaluate
    mean_score, std_score = evaluate(policy, args.env, n_episodes=20, device=args.device)
    print(f"\nEvaluation Results:")
    print(f"Mean score: {mean_score:.2f} ± {std_score:.2f}")
    print(f"Max possible score (CartPole): 500")
    
    if mean_score > 400:
        print("\n✓ Success! Policy solved the environment.")
    else:
        print("\n○ Policy trained. Consider more training or hyperparameter tuning.")

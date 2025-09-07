import torch
import rldurham as rld
import numpy as np
import argparse
import os
import copy
import torch.nn.functional as F
import math
import matplotlib.pyplot as plt

class ReplayBuffer(object):
    def __init__(self, state_dim, action_dim, max_size=int(1e6)):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        self.state = np.zeros((max_size, state_dim))
        self.action = np.zeros((max_size, action_dim))
        self.next_state = np.zeros((max_size, state_dim))
        self.reward = np.zeros((max_size, 1))
        self.not_done = np.zeros((max_size, 1))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def add(self, state, action, next_state, reward, done):
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.next_state[self.ptr] = next_state
        self.reward[self.ptr] = reward
        self.not_done[self.ptr] = 1. - done
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.state[ind]).to(self.device),
            torch.FloatTensor(self.action[ind]).to(self.device),
            torch.FloatTensor(self.next_state[ind]).to(self.device),
            torch.FloatTensor(self.reward[ind]).to(self.device),
            torch.FloatTensor(self.not_done[ind]).to(self.device)
        )
        
# Gaussian Policy (Actor)
class GaussianPolicy(torch.nn.Module):
    def __init__(self, state_dim, action_dim, max_action, hidden_dim=256):
        super(GaussianPolicy, self).__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(state_dim, hidden_dim), torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim), torch.nn.ReLU()
        )
        self.mean = torch.nn.Linear(hidden_dim, action_dim)
        self.log_std = torch.nn.Linear(hidden_dim, action_dim)
        self.max_action = max_action

    def forward(self, state):
        x = self.net(state)
        mean = self.mean(x)
        log_std = self.log_std(x).clamp(-20, 2)
        std = log_std.exp()
        return mean, std

    def sample(self, state):
        mean, std = self.forward(state)
        dist = torch.distributions.Normal(mean, std)
        z = dist.rsample()
        action = torch.tanh(z) * self.max_action
        # change-of-vars correction
        log_prob = dist.log_prob(z) - torch.log((1 - action.pow(2)/self.max_action**2) + 1e-6)
        return action, log_prob.sum(1, keepdim=True), torch.tanh(mean) * self.max_action
        
# Twin Q-Networks (Critic)
class QNetwork(torch.nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(QNetwork, self).__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(state_dim + action_dim, hidden_dim), torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim), torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, 1)
        )

    def forward(self, state, action):
        return self.net(torch.cat([state, action], 1))
        
class SAC(object):
    def __init__(self, state_dim, action_dim, max_action,
                 discount=0.99, tau=0.005,
                 lr=3e-4, alpha_lr=3e-4, target_entropy=None):
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # networks
        self.policy = GaussianPolicy(state_dim, action_dim, max_action).to(self.device)
        self.q1 = QNetwork(state_dim, action_dim).to(self.device)
        self.q2 = QNetwork(state_dim, action_dim).to(self.device)
        self.q1_target = copy.deepcopy(self.q1).to(self.device)
        self.q2_target = copy.deepcopy(self.q2).to(self.device)
        # optimizers
        self.policy_optim = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.q1_optim = torch.optim.Adam(self.q1.parameters(), lr=lr)
        self.q2_optim = torch.optim.Adam(self.q2.parameters(), lr=lr)
        # entropy coeff
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=alpha_lr)
        self.target_entropy = -action_dim if target_entropy is None else target_entropy
        # hyperparams
        self.discount = discount
        self.tau = tau
        self.max_action = max_action

    def select_action(self, state, evaluate=False):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        if evaluate:
            _, _, action = self.policy.sample(state)
            return action.cpu().data.numpy().flatten()
        action, _, _ = self.policy.sample(state)
        return action.cpu().data.numpy().flatten()

    def train(self, replay_buffer, batch_size=256):
        state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)
        # sample next action
        with torch.no_grad():
            next_action, next_log_prob, _ = self.policy.sample(next_state)
            q1_next = self.q1_target(next_state, next_action)
            q2_next = self.q2_target(next_state, next_action)
            q_next = torch.min(q1_next, q2_next) - torch.exp(self.log_alpha) * next_log_prob
            target_q = reward + not_done * self.discount * q_next
        # update critics
        q1_loss = F.mse_loss(self.q1(state, action), target_q)
        q2_loss = F.mse_loss(self.q2(state, action), target_q)
        self.q1_optim.zero_grad(); q1_loss.backward(); self.q1_optim.step()
        self.q2_optim.zero_grad(); q2_loss.backward(); self.q2_optim.step()
        # update policy
        action_pi, log_prob, _ = self.policy.sample(state)
        q1_pi = self.q1(state, action_pi)
        q2_pi = self.q2(state, action_pi)
        policy_loss = (torch.exp(self.log_alpha) * log_prob - torch.min(q1_pi, q2_pi)).mean()
        self.policy_optim.zero_grad(); policy_loss.backward(); self.policy_optim.step()
        # update alpha
        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.alpha_optim.zero_grad(); alpha_loss.backward(); self.alpha_optim.step()
        # soft update targets
        for param, target in zip(self.q1.parameters(), self.q1_target.parameters()):
            target.data.copy_(self.tau * param.data + (1 - self.tau) * target.data)
        for param, target in zip(self.q2.parameters(), self.q2_target.parameters()):
            target.data.copy_(self.tau * param.data + (1 - self.tau) * target.data)

# env = rld.make("rldurham/Walker", render_mode="rgb_array")
env = rld.make("rldurham/Walker", render_mode="rgb_array", hardcore=True) # only attempt this when your agent has solved the non-hardcore version

# get statistics, logs, and videos
env = rld.Recorder(
    env,
    smoothing=10,                       # track rolling averages (useful for plotting)
    video=True,                         # enable recording videos
#     video_folder="videos-sac",              # folder for videos
    video_folder="videos-hardcore-sac",              # folder for videos
#     video_prefix="gljd44-agent-sac-video",  # prefix for videos (replace xxxx00 with your username)
    video_prefix="gljd44-agent-hardcore-sac-video",  # prefix for videos (replace xxxx00 with your username)
    logs=True,                          # keep logs
)

# training on CPU recommended
rld.check_device()

# environment info
discrete_act, discrete_obs, act_dim, obs_dim = rld.env_info(env, print_out=True)

# render start image
env.reset(seed=42)
rld.render(env)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tracker = rld.InfoTracker()

# Set seeds
seed, observation, info = rld.seed_everything(42, env)

# switch video recording off (only switch on every x episodes as this is slow)
# env.video = False


episode_sums  = []
episode_means = []
episode_stds  = []


state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
max_action = float(env.action_space.high[0])

# Agent and replay buffer
agent = SAC(state_dim, action_dim, max_action)
replay_buffer = ReplayBuffer(state_dim, action_dim)

total_steps = 0
batch_size = 256
start_steps = int(25e3)
# eval_interval = int(5e3)

state, info = env.reset()
episode_reward = 0
episode_steps = 0

max_episodes = 2000
max_episode_steps = 2000

total_steps = 0
episode_num = 0
done = False
t=0

while episode_num < max_episodes:
    total_steps += 1

    
    if t==0:
        t=1
        print(episode_num)
    
#     env.info = episode_num % 10 == 0   # track every x episodes (usually tracking every episode is fine)
    env.video = episode_num % 10 == 0  # record videos every x episodes (set BEFORE calling reset!)
    
    episode_steps += 1

    # select action
    if total_steps < start_steps:
        action = env.action_space.sample()
    else:
        action = agent.select_action(state)

    # step env
    next_state, reward, terminated, truncated, info = env.step(action) 
    done = (terminated or truncated or episode_steps >= 2000)
    done_bool = float(done)

    replay_buffer.add(state, action, next_state, reward, done_bool)
    
    state = next_state
    episode_reward += reward

    # train
    if total_steps >= start_steps:
        agent.train(replay_buffer, batch_size)
    
    # episode end
    if done:
        t=0
        print(f"Episode {episode_num+1}/{max_episodes} Reward: {episode_reward:.2f} Steps: {episode_steps}")
        tracker.track(info)
        fig, ax = tracker.plot(r_mean_=True, r_std_=True, r_sum=dict(linestyle=':', marker='x'))  
        
        fig.savefig('graph-hardcore-sac.png',        
            dpi=300,              
            bbox_inches='tight',  
            transparent=False) 
        
        state, info = env.reset()
        done = False
        episode_reward = 0
        episode_timesteps = 0
        episode_num += 1
        episode_steps = 0
        

    

    # periodic evaluation
#     if episode_num % (eval_interval // max_episode_steps) == 0:
#         eval_reward = 0
#         eval_episodes = 5
#         for _ in range(eval_episodes):
#             s, info = env.reset()
#             done_eval = False
#             steps_eval = 0
#             while not done_eval and steps_eval < max_episode_steps:
#                 a = agent.select_action(s, evaluate=True)
# #                 s, r, done_eval, _ = env.step(a)
#                 s, r, terminated, truncated, info = env.step(a)
#                 done_eval = (terminated or truncated or steps_eval >= max_episode_steps)
#                 eval_reward += r
#                 steps_eval += 1
#         avg_eval = eval_reward / eval_episodes
#         print(f"Episode {episode_num} Eval Avg Reward: {avg_eval:.2f}")


# don't forget to close environment (e.g. triggers last video save)
env.close()

# env.write_log(folder="logs-sac", file="gljd44-agent-sac-log.txt")
env.write_log(folder="logs-hardcore-sac", file="gljd44-agent-hardcore-sac-log.txt")
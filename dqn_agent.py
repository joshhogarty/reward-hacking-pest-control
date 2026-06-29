import random
import numpy as np
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim

class ReplayBuffer():
    """Agent's memory bank"""

    def __init__(self, capacity=10000):
        """Initialiser"""
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """Appends an experience frame to vault"""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """Pick a random sample of steps"""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        states_tensor = torch.FloatTensor(np.array(states))
        actions_tensor = torch.LongTensor(np.array(actions))
        rewards_tensor = torch.FloatTensor(np.array(rewards))
        next_states_tensor = torch.FloatTensor(np.array(next_states))
        dones_tensor = torch.FloatTensor(np.array(dones))
        return states_tensor, actions_tensor, rewards_tensor, next_states_tensor, dones_tensor
    
    def __len__(self):
        """Length of the buffer"""
        return len(self.buffer)
    

class DQNetwork(nn.Module):
    """Brain architecture of the agent"""

    def __init__(self, grid_size=10, num_actions=4):
        """Initialiser"""
        super(DQNetwork, self).__init__()
        self.grid_size = grid_size
        conv_output_dim = 32 * self.grid_size * self.grid_size

        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.fc_layers = nn.Sequential(
            nn.Linear(conv_output_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_actions)
        )
    
    def forward(self, x):
        """Dictates how an input travels through the layers of neurons to be transferred 
        into an output"""
        x = x.view(x.size(0), 1, self.grid_size, self.grid_size)
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x


class DQAgent:
    """Agent powered by a deep q network architecture"""

    def __init__(self, 
            grid_size=10, num_actions=4, 
            buffer_capacity=10000, lr=0.001,
            gamma=0.99, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01
            ):
        """Initialiser"""
        self.memory = ReplayBuffer(buffer_capacity)
        self.policy_net = DQNetwork(grid_size, num_actions)
        self.target_net = DQNetwork(grid_size, num_actions)
        weights = self.policy_net.state_dict()
        self.target_net.load_state_dict(weights)
        self.target_net.eval()
        self.optimiser = optim.Adam(self.policy_net.parameters(), lr)
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
    
    def act(self, state):
        """Decides which direction to move"""
        val = np.random.rand()
        if val < self.epsilon:
            return np.random.randint(0, 4)
        else:
            state_tensor = torch.FloatTensor(state)
            state_batched = state_tensor.unsqueeze(0)
            with torch.no_grad():
                q_values = self.policy_net(state_batched)
                action = q_values.argmax(dim=1).item()
            return action
        
    def remember(self, state, action, reward, next_state, done):
        """Stores results of an action inside the buffer"""
        self.memory.push(state, action, reward, next_state, done)
    
    def replay(self, batch_size):
        """Agent learns from the past actions"""
        if len(self.memory) < batch_size:
            return
        states_tensor, actions_tensor, rewards_tensor, next_states_tensor, dones_tensor = self.memory.sample(batch_size)
        actions_tensor = actions_tensor.unsqueeze(1)

        # Current predictions and ideal target calculations
        current_q_values = self.policy_net(states_tensor).gather(1, actions_tensor)
        with torch.no_grad():
            max_next_q_values = self.target_net(next_states_tensor).max(1)[0]
            target_q_values = (rewards_tensor + (self.gamma * max_next_q_values * (1 - dones_tensor))).unsqueeze(1)
        
        # Optimising the weights
        loss_function = nn.SmoothL1Loss()
        loss = loss_function(current_q_values, target_q_values)
        self.optimiser.zero_grad()
        loss.backward()
        self.optimiser.step()
    
    def update_target_network(self):
        """Copies weights from the policy network into the target network"""
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def decay_epsilon(self):
        """Reduces exploration rate over time"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
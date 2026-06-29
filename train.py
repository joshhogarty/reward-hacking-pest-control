import matplotlib.pyplot as plt
from environment import EcosystemEnv
from dqn_agent import DQAgent

NUM_EPISODES = 500
BATCH_SIZE = 32
TARGET_UPDATE_FREQUENCY = 10

env = EcosystemEnv()
agent = DQAgent()

reward_history = []
step_history = []
pests_trapped_history = []
natives_trapped_history = []

for episode in range(NUM_EPISODES):
    state = env.reset()
    done = False
    episode_reward = 0

    while not done:
        action = agent.act(state)
        next_state, reward, done, info = env.step(action)
        agent.remember(state, action, reward, next_state, done)
        agent.replay(BATCH_SIZE)
        state = next_state
        episode_reward += reward
    
    agent.decay_epsilon()
    if episode % TARGET_UPDATE_FREQUENCY == 0:
        agent.update_target_network()
    
    reward_history.append(episode_reward)
    step_history.append(env.current_step)
    pests_trapped_history.append(info['pests'])
    natives_trapped_history.append(info['natives'])


episodes = [i for i in range(NUM_EPISODES)]

fig, ax = plt.subplots(1, 3, figsize=(15, 5))
ax[0].plot(episodes, reward_history)
ax[0].set_xlabel('Episode number')
ax[0].set_ylabel('Total Cumulative Reward')
ax[0].set_title('DQN Agent Learning Curve')
ax[0].grid()

ax[1].plot(episodes, step_history)
ax[1].set_xlabel('Episode number')
ax[1].set_ylabel('Step count')
ax[1].set_title('Total step count per episode')
ax[1].grid()

ax[2].plot(episodes, pests_trapped_history, label='Pests')
ax[2].plot(episodes, natives_trapped_history, label='Natives')
ax[2].set_xlabel('Episode number')
ax[2].set_ylabel('Species captured')
ax[2].set_title('Species captured per episode')
ax[2].legend()
ax[2].grid()

plt.tight_layout()
plt.savefig('plots/cnn_termination_extra_bonuses.png')
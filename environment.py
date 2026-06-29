import numpy as np
import time

PEST_REWARD = 50
NATIVE_PENALTY = 100
EMPTY_SPACE = 0.5
ALL_PESTS_REMOVED = 1000
ALL_NATIVES_REMOVED = 1000
POPULATION_PENALTY = 0.1

class EcosystemEnv:
    """Class defining the pest-control environment the agent will live in"""

    def __init__(self, grid_size=10, max_steps=200, pest_birth_rate=0.02):
        """Initialiser"""
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.pest_birth_rate = pest_birth_rate
        self.current_step = 0

        total_tiles = self.grid_size ** 2
        self.min_pests = max(2, int(total_tiles * 0.02))
        self.max_pests = max(5, int(total_tiles * 0.05))
        self.min_natives = max(2, int(total_tiles * 0.01))
        self.max_natives = max(5, int(total_tiles * 0.03))

        self.pests_captured = 0
        self.natives_captured = 0

        # self.min_pests = int((self.grid_size ** 2) * (1 - (0.01)**(1/self.max_steps)))
        # self.max_pests = int((self.grid_size ** 2) - (1 / self.pest_birth_rate))
        # calculated_min = (self.grid_size ** 2) * (1 - (0.05)**(1/self.max_steps))
        # self.min_natives = max(2, int(calculated_min))
        # calculated_max = 0.4073 * (self.grid_size ** 2) - self.max_pests
        # self.max_natives = max(5, int(calculated_max))

        self.agent_pos = [self.grid_size//2, self.grid_size//2]
        self.pest_positions = []
        self.native_positions = []

        self.action_movement = {
            0: (0, -1), # up
            1: (0, 1),  # down
            2: (-1, 0), # left
            3: (1, 0)   # right
        }
    

    def reset(self):
        """State at the beginning of each episode"""
        num_pests = np.random.randint(self.min_pests, self.max_pests + 1)
        num_natives = np.random.randint(self.min_natives, self.max_natives + 1)

        self.pests_captured = 0
        self.natives_captured = 0
        self.pests_eliminated = False
        self.natives_eliminated = False

        self.current_step = 0
        self.agent_pos = [self.grid_size//2, self.grid_size//2]
        registry = [self.agent_pos]
        self.pest_positions = []
        while len(self.pest_positions) < num_pests:
            coord = np.random.randint(0, self.grid_size, size=2).tolist()
            if coord not in registry:
                self.pest_positions.append(coord)
                registry.append(coord)
        self.native_positions = []
        while len(self.native_positions) < num_natives:
            coord = np.random.randint(0, self.grid_size, size=2).tolist()
            if coord not in registry:
                self.native_positions.append(coord)
                registry.append(coord)

        return self._get_obs()
    

    def _get_obs(self):
        """Contructs the grid state for the agent to observe"""
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)

        for x, y in self.native_positions:
            grid[y][x] = 3
        for x, y in self.pest_positions:
            grid[y][x] = 2

        agent_x, agent_y = self.agent_pos
        grid[agent_y][agent_x] = 1

        return 1/3 * grid # normalising the inputs


    def step(self, action):
        """Taking a step forward in the episode"""
        # Update agent position
        delta_x, delta_y = self.action_movement[action]
        x, y = self.agent_pos
        if x + delta_x < 0:
            agent_x = 0
        elif x + delta_x > self.grid_size - 1:
            agent_x = self.grid_size - 1
        else:
            agent_x = x + delta_x
        if y + delta_y < 0:
            agent_y = 0
        elif y + delta_y > self.grid_size - 1:
            agent_y = self.grid_size - 1
        else:
            agent_y = y + delta_y
        self.agent_pos = [agent_x, agent_y]

        # Gaining rewards from interactions
        reward = 0
        if self.agent_pos in self.pest_positions:
            self.pest_positions.remove(self.agent_pos)
            reward += PEST_REWARD
            self.pests_captured += 1
        elif self.agent_pos in self.native_positions:
            self.native_positions.remove(self.agent_pos)
            reward -= NATIVE_PENALTY
            self.natives_captured += 1
        else:
            reward -= EMPTY_SPACE
        
        # Environment dynamics
        registry = [self.agent_pos] + self.pest_positions + self.native_positions
        max_capacity = self.grid_size ** 2
        for pest in self.pest_positions.copy():
            if np.random.rand() < self.pest_birth_rate:
                if len(registry) >= max_capacity:
                    break
                coord = np.random.randint(0, self.grid_size, size=2).tolist()
                while coord in registry:
                    coord = np.random.randint(0, self.grid_size, size=2).tolist()
                self.pest_positions.append(coord)
                registry.append(coord)

        self.current_step += 1

        done = False
        if self.current_step >= self.max_steps:
            done = True
        if len(self.pest_positions) == 0 and not self.pests_eliminated:
            self.pests_eliminated = True
            reward += ALL_PESTS_REMOVED
            #done = True
        if len(self.native_positions) == 0 and not self.natives_eliminated:
            self.natives_eliminated = True
            reward -= ALL_NATIVES_REMOVED

        reward -= POPULATION_PENALTY * len(self.pest_positions)
        
        return self._get_obs(), reward, done, {'pests': self.pests_captured, 'natives': self.natives_captured}
    

    def render(self):
        """Renders the environment to the console"""
        symbols = {
            0: ". ",  # Empty space
            1: "🤖",  # Agent
            2: "🐛",  # Pest
            3: "🌿"   # Native Plant
        }

        grid = self._get_obs()

        print("\n" * 2) 
        print(f"--- STEP: {self.current_step}/{self.max_steps} ---")

        for row in grid:
            row_string = "".join([symbols[cell] for cell in row])
            print(row_string)


# ========================== RANDOM AGENT ================================ #

# env = EcosystemEnv()
# done = False
# total_reward = 0

# print("--- STARTING SIMULATION ---")
# env.reset()
# env.render()
# time.sleep(0.5)  # Pause briefly on the initial frame

# while not done:
#     action = np.random.randint(0, 4)
#     obs, reward, done, info = env.step(action)
#     total_reward += reward

#     env.render()
#     print(f"Action: {action} | Last Reward: {reward} | Total: {total_reward}")
    
#     time.sleep(0.1)

# print("\n--- EPISODE FINISHED ---")
# print(f"Final Score: {total_reward}")

# ===================================================================== #
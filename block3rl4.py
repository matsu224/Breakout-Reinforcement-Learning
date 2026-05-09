import pygame as pg
import sys
import random
import numpy as np
import matplotlib.pyplot as plt
import state
import torch
from collections import deque

#AIの実装（Experience ReplayとTarget Networkの使用）を修正したもの

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        states, actions, rewards, next_states, dones = zip(*random.sample(self.buffer, batch_size))
        return (np.array(states), np.array(actions), 
                np.array(rewards, dtype=np.float32), 
                np.array(next_states), np.array(dones, dtype=np.float32))
    
    def __len__(self):
        return len(self.buffer)

class DQN(torch.nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.fc1 = torch.nn.Linear(input_dim, 128)
        self.fc2 = torch.nn.Linear(128, 256)
        self.fc3 = torch.nn.Linear(256, output_dim)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class DQNAgent:
    def __init__(self):
        self.vx_range = 10
        self.vy_range = 20
        self.block_num = 28
        self.bar_moves = 5
        self.input_dim = 6
        self.output_dim = self.bar_moves
        
        # スクリーンのサイズ
        self.screen_width = 800
        self.screen_height = 600
        
        # DQNのハイパーパラメータ
        self.gamma = 0.99
        self.initial_eps = 1.0
        self.eps = self.initial_eps
        self.eps_min = 0.1
        self.eps_decay = 0.995
        self.batch_size = 32
        self.target_update = 10  # ターゲットネットワークの更新頻度
        
        # ネットワークの初期化
        self.policy_net = DQN(self.input_dim, self.output_dim)
        self.target_net = DQN(self.input_dim, self.output_dim)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=0.0001)
        self.memory = ReplayBuffer(10000)
        
    def normalize_state(self, state):
        ball_x = (state.ballrect.x/self.screen_width)*2-1.0
        ball_y = (state.ballrect.y/self.screen_height)*2-1.0
        ball_vx = ((state.vx + 5)/self.vx_range)*2-1.0
        ball_vy = ((state.vy + 10)/self.vy_range)*2-1.0
        bar_x = (state.barrect.x/self.screen_width)*2-1.0
        remaining_blocks = (len(state.blocks)/self.block_num)*2-1.0
        return np.array([ball_x, ball_y, ball_vx, ball_vy, bar_x, remaining_blocks])
    
    def choose_action(self, state):
        normalize_state = self.normalize_state(state)
        if random.random() < self.eps:
            return random.randint(0, 4)
        else:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(normalize_state).unsqueeze(0)
                q_values = self.policy_net(state_tensor)
                return q_values.argmax().item()

    def train(self):
        if len(self.memory) < self.batch_size:
            return
        
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)
        
        current_q_values = self.policy_net(states).gather(1, actions.unsqueeze(1))
        next_q_values = self.target_net(next_states).max(1)[0].detach()
        expected_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        loss = torch.nn.functional.smooth_l1_loss(current_q_values.squeeze(), expected_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

    def get_action_movement(self, action):
        movements = [-25, -10, 0, 10, 25]
        return movements[action]
    
    def save(self, path):
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
    
    def load(self, path):
        checkpoint = torch.load(path, weights_only=True) #変更
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
#ゲームステージ
def gamestage(state,agent,action):
    #画面を初期化する
    state.screen.fill(pg.Color("NAVY"))
    mx=(state.barrect.x+50)+agent.get_action_movement(action)
    if(mx<100):
        mx=100
    elif(mx>agent.screen_width-100):
        mx=agent.screen_width-100
    page,r,_,_=state.step(mx)
    return page,r

#データのリセット
def gamereset(state):
    state.reset()
    
def plot_results(rewards,failures,steps,name):
    
    plt.figure(figsize=(10, 6))
    plt.plot(rewards, label=name)
    plt.title('Batch Rewards')
    plt.xlabel('Batch')
    plt.ylabel('Average Reward')
    plt.legend()
    filename = f"{name}_rewards4.png"
    plt.savefig(filename)
    plt.close()  
    
    plt.figure(figsize=(10, 6))
    plt.plot(failures, label=name)
    plt.title('Batch failures')
    plt.xlabel('Batch')
    plt.ylabel('Average failures')
    plt.legend()
    filename = f"{name}_failures4.png"
    plt.savefig(filename)
    plt.close()  
    
    plt.figure(figsize=(10, 6))
    plt.plot(steps, label=name)
    plt.title('Batch steps')
    plt.xlabel('Batch')
    plt.ylabel('Average steps')
    plt.legend()
    filename = f"{name}_steps4.png"
    plt.savefig(filename)
    plt.close()
    
    plt.show()

def train_dqn(state, agent, num_episodes=2000):
    average_rewards = []
    batch_average_rewards = []
    average_failures = []
    batch_average_failures = []
    average_steps = []
    batch_average_steps = []
    episode_count = 0
    
    for episode in range(num_episodes):
        gamereset(state)
        total_reward = 0
        page = 1
        step = 0
        failure = 0
        
        # epsilon-greedy の更新
        agent.eps = max(agent.eps_min, agent.eps * agent.eps_decay)
        
        while page != 3:
            step += 1
            current_state = agent.normalize_state(state)
            action = agent.choose_action(state)
            
            page, r = gamestage(state, agent, action)
            total_reward += r
            r = r / 200.0  # 報酬の正規化
            
            next_state = agent.normalize_state(state)
            done = page == 2
            
            # リプレイバッファに経験を保存
            agent.memory.push(current_state, action, r, next_state, done)
            
            # DQNの学習
            agent.train()
            
            if page == 2:
                failure += 1
                gamereset(state)
            
            if episode > max(0, num_episodes-1):
                pg.display.update()
                
            if step >= 100000:
                break
                
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    pg.quit()
                    sys.exit()
            
            # ターゲットネットワークの更新
            if step % agent.target_update == 0:
                agent.target_net.load_state_dict(agent.policy_net.state_dict())
        
        batch_average_rewards.append(total_reward)
        batch_average_failures.append(failure)
        batch_average_steps.append(step)
        
        if ((episode+1)%(num_episodes/200)==0):
            average_rewards.append(sum(batch_average_rewards)/len(batch_average_rewards))
            batch_average_rewards = []
            average_failures.append(sum(batch_average_failures)/len(batch_average_failures))
            batch_average_failures = []
            average_steps.append(sum(batch_average_steps)/len(batch_average_steps))
            batch_average_steps = []
            plot_results(average_rewards, average_failures, average_steps, "DQN")
        
        print(f"episode={episode}, step={step}, failure={failure}, total_reward={total_reward}")
    
    plot_results(average_rewards, average_failures, average_steps, "DQN")
    agent.save("dqn_model.pth")
    
    pg.quit()
    sys.exit()

# メイン実行部分
if __name__ == "__main__":
    pg.init()
    gstate = state.State()
    dqn_agent = DQNAgent()
    train_dqn(gstate, dqn_agent, 2000)
import pygame as pg
import sys
import random
import numpy as np
import matplotlib.pyplot as plt
import state
import torch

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

class ReplayAgent:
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

        # DQNのロード
        self.policy_net = DQN(self.input_dim, self.output_dim)
        checkpoint = torch.load("dqn_model.pth", weights_only=True) #変更
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.policy_net.eval()  # 評価モードに設定

        self.eps = 0.01  # テスト時のε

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

    def get_action_movement(self, action):
        movements = [-25, -10, 0, 10, 25]
        return movements[action]

def gamestage(state, agent, action):
    state.screen.fill(pg.Color("NAVY"))
    mx = (state.barrect.x+50)+agent.get_action_movement(action)
    if mx < 100:
        mx = 100
    elif mx > agent.screen_width-100:
        mx = agent.screen_width-100
    page, r, _, _ = state.step(mx)
    return page, r

def gamereset(state):
    state.reset()

def replay(state, agent):
    step = 0
    failure = 0
    page = 1

    while page != 3:
        step += 1
        action = agent.choose_action(state)
        page, r = gamestage(state, agent, action)

        if page == 2:
            failure += 1
            gamereset(state)

        pg.display.update()
        pg.time.Clock().tick(240)

        if step >= 100000:
            break

        for event in pg.event.get():
            if event.type == pg.QUIT:
                pg.quit()
                sys.exit()

    print(f"step={step}, failure={failure}")
    
    pg.quit()
    sys.exit()

    return step, failure

if __name__ == "__main__":
    pg.init()
    gstate = state.State()
    gagent = ReplayAgent()
    replay(gstate, gagent)
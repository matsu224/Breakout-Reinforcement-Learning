#ゲームの準備をする
import pygame as pg,sys
import random
import numpy as np
import matplotlib.pyplot as plt
import state
import torch

class TorchQTable: #バッチ毎渡すこともできる #inputは-1~1に収めるといい
    def __init__(self, module):
        self.module = module
        self.optim = torch.optim.SGD(self.module.parameters(),lr=0.001)#lr=...で学習率も渡せる
    def train_one(self, x, y):
        x = torch.from_numpy(x).float()
        y = torch.from_numpy(y).float()
        self.optim.zero_grad()
        output = self.module(x) # forward
        loss = torch.nn.functional.mse_loss(output, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.module.parameters(), max_norm=1.0) # 勾配クリッピング 
        #torch.nn.utils.clip_grad_norm_(self.module.parameters(), max_norm=0.5) # 勾配クリッピングの強化
        self.optim.step()
    def value(self, x):
        x = torch.from_numpy(x)
        x = x.float()
        with torch.no_grad():
            return self.module(x).numpy()
    def save(self, path):
        torch.save(self.module.state_dict(), path)
    def load(self, path):
        state_dict = torch.load(path, weights_only=True)
        self.module.load_state_dict(state_dict)

'''
class MLPQTable(TorchQTable): #ほぼDQN
    def __init__(self, input_dim, output_dim, hidden_dim1=128, hidden_dim2=256):
        module = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim1),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim1, hidden_dim2),  # Add another layer
            torch.nn.ReLU(),  # Add another layer
            torch.nn.Linear(hidden_dim2, output_dim),
        )
        super().__init__(module)
'''

class MLPQTable(TorchQTable): #ほぼDQN
    def __init__(self, input_dim, output_dim, hidden_dim=32):
        module = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, output_dim),
        )
        super().__init__(module)

class RL_agent:
    def __init__(self):
        self.vx_range = 10  # x速度の範囲(-5<=vx<=5)
        self.vy_range = 20  # y速度の範囲(-10<=vy<=10)
        self.block_num = 28 # ブロック数
        self.bar_moves = 5 # ->今いる位置から0,1,2(左、動かない、右)で管理することにする->少し左、少し右、を追加
        self.input_dim=6 #ボールのx座標、y座標、x速度、y速度、バー位置、ブロック数
        self.output_dim=self.bar_moves

        # スクリーンのサイズ
        self.screen_width = 800
        self.screen_height = 600

        # Qテーブルの初期化
        self.q_table = MLPQTable(self.input_dim, self.output_dim)
        
        # 学習パラメータ
        self.learning_rate = 0.001 #実際に使うlrはTorchQTableの中で設定
        self.gamma=0.99
        self.initial_eps=1.0
        self.eps=self.initial_eps

    def normalize_state(self, state): #各パラメータを-1から1の範囲に正規化

        # ボールのx座標
        ball_x = (state.ballrect.x/self.screen_width)*2-1.0
        
        # ボールのy座標
        ball_y = (state.ballrect.y/self.screen_height)*2-1.0
        
        # ボールのx速度
        ball_vx = ((state.vx + 5)/self.vx_range)*2-1.0
        
        # ボールのy速度
        ball_vy = ((state.vy + 10)/self.vy_range)*2-1.0
        
        # バーのx座標
        bar_x = (state.barrect.x/self.screen_width)*2-1.0
        
        # 残りブロック数の離散化、0-28のブロックを分割
        remaining_blocks = (len(state.blocks)/self.block_num)*2-1.0
        
        return (ball_x, ball_y, ball_vx, ball_vy, bar_x, remaining_blocks)

    def choose_action(self, state): #ε-greedym法

        # 正規化された状態を取得
        normalize_state = self.normalize_state(state)
        
        if random.random() < self.eps:
            return random.randint(0, 4)
        else:
            return np.argmax(self.q_table.value(np.array(normalize_state)))

    def update_q_table_q(self, state, action, reward, next_state,next_action): #Q学習
        normalize_state = self.normalize_state(state)
        next_normalize_state = self.normalize_state(next_state)
        current_q = self.q_table.value(np.array(normalize_state)) 
        next_q = self.q_table.value(np.array(next_normalize_state)) 
        best_next_action = np.argmax(next_q) 
        target = current_q.copy() 
        target[action] = reward + self.gamma * next_q[best_next_action] 
        self.q_table.train_one(np.array(normalize_state), target)
        
    def update_q_table_s(self, state, action, reward, next_state,next_action): #Sarsa
        normalize_state = self.normalize_state(state)
        next_normalize_state = self.normalize_state(next_state)
        current_q = self.q_table.value(np.array(normalize_state)) 
        next_q = self.q_table.value(np.array(next_normalize_state)) 
        target = current_q.copy() 
        target[action] = reward + self.gamma * next_q[next_action] 
        self.q_table.train_one(np.array(normalize_state), target)

    def get_action_movement(self, action):
        movements=[-25,-10,0,10,25]
        return movements[action]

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
    filename = f"{name}_rewards3.png"
    plt.savefig(filename)
    plt.close()  
    
    plt.figure(figsize=(10, 6))
    plt.plot(failures, label=name)
    plt.title('Batch failures')
    plt.xlabel('Batch')
    plt.ylabel('Average failures')
    plt.legend()
    filename = f"{name}_failures3.png"
    plt.savefig(filename)
    plt.close()  
    
    plt.figure(figsize=(10, 6))
    plt.plot(steps, label=name)
    plt.title('Batch steps')
    plt.xlabel('Batch')
    plt.ylabel('Average steps')
    plt.legend()
    filename = f"{name}_steps3.png"
    plt.savefig(filename)
    plt.close()
    
    plt.show()
    
#train関数
def train(name,state,agent,num_episodes=1000):

    average_rewards = []
    batch_average_rewards = []
    average_failures = []
    batch_average_failures = []
    average_steps = []
    batch_average_steps = []
    
    if(name=="Qlearning"):
        update=agent.update_q_table_q #ただしq学習の際はnext_actionは使わない
    elif(name=="Sarsa"):
        update=agent.update_q_table_s

    for episode in range(num_episodes):
        gamereset(state)
        total_reward = 0
        page=1
        
        agent.eps = max(0.3, agent.initial_eps * (num_episodes - episode) / num_episodes) #epsを段々減らす
        #agent.eps = max(0.1, agent.initial_eps * (0.995 ** episode)) #より安定した探索になる（かもしれない）
        agent.learning_rate = 0.001 #固定、ただし実際に使うlrはTorchQTableの中で設定
        
        prev_state = state
        action = agent.choose_action(prev_state)
        
        step=0
        failure=0

        while page!=3: #pageは全てのブロックが消えると3になる
            
            step+=1
            page,r=gamestage(state,agent,action)
            total_reward += r
            
            r=r/200.0 #学習に使う報酬を-1から1の範囲に収める
                
            next_action = agent.choose_action(state)
            update(prev_state, action, r, state, next_action)
            prev_state, action = state, next_action
            
            if page==2:
                #失敗した時に続けて学習しないようにする
                failure+=1
                gamereset(state)
                prev_state = state
                action = agent.choose_action(prev_state)
            
            #画面を表示する
            #pg.display.update() #毎回の画面表示はなし
            if episode>max(0,num_episodes-1): #学習の高速化のため<-想像以上に速くなるので採用
                pg.display.update()
            #pg.time.Clock().tick(60) #毎回の待機時間はなし
                        
            if step >= 100000:  # 無限ループ防止（長すぎる場合はそのエピソードを打ち切る）
                break
            
            #途中で終了するためのプログラム
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    pg.quit()
                    sys.exit()

        batch_average_rewards.append(total_reward)
        batch_average_failures.append(failure)
        batch_average_steps.append(step)
        
        if((episode+1)%(num_episodes/200)==0): #適切な間隔でグラフを更新
            average_rewards.append(sum(batch_average_rewards)/len(batch_average_rewards))
            batch_average_rewards = []
            average_failures.append(sum(batch_average_failures)/len(batch_average_failures))
            batch_average_failures = []
            average_steps.append(sum(batch_average_steps)/len(batch_average_steps))
            batch_average_steps = []
            plot_results(average_rewards,average_failures,average_steps,name)

        print("episode=",episode," ","step=",step," ","failure=",failure," ","total_reward=",total_reward)
    
    plot_results(average_rewards,average_failures,average_steps,name)
    
    agent.q_table.save("qtable3.pth") 
    
    pg.quit()
    sys.exit() #おそらくreturnは実行されない

    return average_rewards,average_failures,average_steps

pg.init()
gstate=state.State()
rlagent=RL_agent()
#name="Qlearning"
name="Sarsa"
rewards,failures=train(name,gstate,rlagent,2000)
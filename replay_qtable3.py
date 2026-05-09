import pygame as pg,sys
import random
import numpy as np
import matplotlib.pyplot as plt
import state
import torch

class TorchQTable: #バッチ毎渡すこともできる #inputは-1~1に収めるといい
    def __init__(self, module):
        self.module = module
        self.optim = torch.optim.SGD(self.module.parameters(),lr=0.01)#lr=...で学習率も渡せる
    def train_one(self, x, y):
        x = torch.from_numpy(x).float()
        y = torch.from_numpy(y).float()
        self.optim.zero_grad()
        output = self.module(x) # forward
        loss = torch.nn.functional.mse_loss(output, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.module.parameters(), max_norm=1.0) # 勾配クリッピング 
        self.optim.step()
    def value(self, x):
        x = torch.from_numpy(x)
        x = x.float()
        with torch.no_grad():
            return self.module(x).numpy()
    def save(self, path):
        torch.save(self.module.state_dict(), path)
    def load(self, path):
        state_dict = torch.load(path, weights_only=True) #変更
        self.module.load_state_dict(state_dict)

class MLPQTable(TorchQTable): #ほぼDQN
    def __init__(self, input_dim, output_dim, hidden_dim=32):
        module = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, output_dim),
        )
        super().__init__(module)

class replay_agent:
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

        # Qテーブルのロード
        self.q_table = MLPQTable(input_dim=6, output_dim=5)
        self.q_table.load("qtable3.pth")

        self.eps=0.01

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
        
        # 残りブロック数、0-28のブロックを分割
        remaining_blocks = (len(state.blocks)/self.block_num)*2-1.0
        
        return (ball_x, ball_y, ball_vx, ball_vy, bar_x, remaining_blocks)
    
    def choose_action(self, state): #ε-greedym法

        # 正規化された状態を取得
        normalize_state = self.normalize_state(state)
        
        if random.random() < self.eps:
            return random.randint(0, 4)
        else:
            return np.argmax(self.q_table.value(np.array(normalize_state)))

    def get_action_movement(self, action):
        movements=[-25,-10,0,10,25]
        return movements[action]

#ゲームステージ
def gamestage(state,agent,action):
    #画面を初期化する
    state.screen.fill(pg.Color("NAVY"))
    #ユーザーからの入力の代わりにchoose_action()でバーの位置を取得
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
    
#replay関数
def replay(state,agent):

    step=0
    failure=0
    page=1

    while page!=3: #pageは全てのブロックが消えると3になる
        
        step+=1
        action=agent.choose_action(state)
        page,r=gamestage(state,agent,action)
        
        if page==2:
            failure+=1
            gamereset(state)
        
        #画面を表示する
        pg.display.update()
        pg.time.Clock().tick(240)
                    
        if step >= 100000:  # 無限ループ防止（長すぎる場合はそのエピソードを打ち切ってみる）
            break
        
        #途中で終了するためのプログラム
        for event in pg.event.get():
            if event.type == pg.QUIT:
                pg.quit()
                sys.exit()

    print("step=",step," ","failure=",failure," ")
    
    pg.quit()
    sys.exit() #おそらくreturnは実行されない

    return episode_rewards,episode_failures,episode_steps

pg.init()
gstate=state.State()
gagent=replay_agent()
replay(gstate,gagent)

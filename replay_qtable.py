import pygame as pg,sys
import random
import numpy as np
import matplotlib.pyplot as plt
import state

class replay_agent:
    def __init__(self):
        # 状態空間の離散化パラメータ
        self.x_bins = 32  # x座標の分割数
        self.y_bins = 24   # y座標の分割数
        self.vx_bins = 5  # x速度の分割数
        self.vy_bins = 2  # y速度の分割数 # 一旦正か負かだけ考えることにする？
        self.bar_bins = 32 # バー位置の分割数 
        self.block_bins = 28 # ブロック数の分割数
        self.bar_moves = 5 # ->今いる位置から0,1,2(左、動かない、右)で管理することにする

        # スクリーンのサイズ
        self.screen_width = 800
        self.screen_height = 600

        # Qテーブルのロード
        loaded_objects = np.load("qtable.npz")
        self.q_table = loaded_objects["qtable"]

        self.eps=0.01

    def discretize_state(self, state): #clip関数を使ってもいい

        # ボールのx座標の離散化
        ball_x = min(self.x_bins-1,(int(state.ballrect.x / (self.screen_width / self.x_bins))))
        
        # ボールのy座標の離散化
        ball_y = min(self.y_bins-1,(int(state.ballrect.y / (self.screen_height / self.y_bins))))
        
        # ボールのx速度の離散化、-25<=vx<=25に注意（もっと小さいかも）->-5<=vx<=5に修正
        ball_vx = min(self.vx_bins-1,(int((state.vx + 5) / (10 / self.vx_bins))))
        
        # ボールのy速度の離散化、-10<=vy<=10（ただし-5<vy<5の範囲は取らないかもしれない）
        ball_vy = min(self.vy_bins-1,(int((-state.vy + 10) / (20 / self.vy_bins))))
        
        # バーのx座標の離散化
        bar_x = min(self.bar_bins-1,(int(state.barrect.x / (self.screen_width / self.bar_bins))))
        
        # 残りブロック数の離散化、0-28のブロックを分割
        remaining_blocks = min(self.block_bins-1,(int(len(state.blocks) / (28 / self.block_bins))))
        
        return (ball_x, ball_y, ball_vx, ball_vy, bar_x, remaining_blocks)

    def choose_action(self, state): #ε-greedym法

        # 離散化された状態を取得
        discrete_state = self.discretize_state(state)

        if random.random() < self.eps:
            return random.randint(0, 4) #0,1,2(左、動かない、右)を選択->2つ追加
        else:
            return np.argmax(self.q_table[discrete_state])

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

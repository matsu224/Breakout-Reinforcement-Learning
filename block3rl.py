#ゲームの準備をする
import pygame as pg,sys
import random
import numpy as np
import matplotlib.pyplot as plt
import state

#page = 1 #pageは一旦stateのメンバ変数にはしないことにしている

class RL_agent:
    def __init__(self):
        # 状態空間の離散化パラメータ
        self.x_bins = 32  # x座標の分割数
        self.y_bins = 24   # y座標の分割数
        self.vx_bins = 5  # x速度の分割数
        self.vy_bins = 2  # y速度の分割数 # 一旦正か負かだけ考えることにする？
        self.bar_bins = 32 # バー位置の分割数 
        self.block_bins = 28 # ブロック数の分割数
        self.bar_moves = 5 # ->今いる位置から0,1,2(左、動かない、右)で管理することにする->少し左、少し右、を追加

        # スクリーンのサイズ
        self.screen_width = 800
        self.screen_height = 600

        # Qテーブルの初期化 # qtableの各マスが何回
        self.q_table = np.random.uniform(low=-0.01, high=0.01, size=(self.x_bins, self.y_bins, self.vx_bins, 
             self.vy_bins, self.bar_bins, self.block_bins, self.bar_moves))

        # 学習パラメータ
        self.learning_rate = 0.1
        self.gamma=0.999
        self.initial_eps=1.0
        self.eps=self.initial_eps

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

    def update_q_table_q(self, state, action, reward, next_state,next_action): #一旦Q学習で実装 #next_stateはwhile文の中で定義する必要あり
        
        # 現在と次の状態を離散化
        current_discrete_state = self.discretize_state(state)
        next_discrete_state = self.discretize_state(next_state)
        
        # 現在のQ値
        current_q = self.q_table[current_discrete_state][action]
        
        # 次の状態の最大Q値
        max_next_q = np.max(self.q_table[next_discrete_state])
        
        # Q学習の更新則
        new_q = current_q + self.learning_rate * (
            reward + self.gamma * max_next_q - current_q
        )
        
        # Q値を更新
        self.q_table[current_discrete_state][action] = new_q
        
    def update_q_table_s(self, state, action, reward, next_state,next_action): #Sarsa #next_stateはwhile文の中で定義する必要あり
        
        # 現在と次の状態を離散化
        current_discrete_state = self.discretize_state(state)
        next_discrete_state = self.discretize_state(next_state)
        
        # 現在のQ値
        current_q = self.q_table[current_discrete_state][action]
        
        # 次の状態の最大Q値
        next_q = self.q_table[next_discrete_state][next_action]
        
        # Q学習の更新則
        new_q = current_q + self.learning_rate * (
            reward + self.gamma * next_q - current_q
        )
        
        # Q値を更新
        self.q_table[current_discrete_state][action] = new_q

    def get_action_movement(self, action):
        movements=[-25,-10,0,10,25]
        return movements[action]

#ゲームステージ
def gamestage(state,agent,action):
    #画面を初期化する
    state.screen.fill(pg.Color("NAVY"))
    #ユーザーからの入力の代わりにchoose_action()でバーの位置を取得
    #mx=choose_action()
    mx=(state.barrect.x+50)+agent.get_action_movement(action)
    #print(state.barrect.x,agent.get_action_movement(action))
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
    filename = f"{name}_rewards.png"
    plt.savefig(filename)
    plt.close()  
    
    plt.figure(figsize=(10, 6))
    plt.plot(failures, label=name)
    plt.title('Batch failures')
    plt.xlabel('Batch')
    plt.ylabel('Average failures')
    plt.legend()
    filename = f"{name}_failures.png"
    plt.savefig(filename)
    plt.close()  
    
    plt.figure(figsize=(10, 6))
    plt.plot(steps, label=name)
    plt.title('Batch steps')
    plt.xlabel('Batch')
    plt.ylabel('Average steps')
    plt.legend()
    filename = f"{name}_steps.png"
    plt.savefig(filename)
    plt.close()
    
    plt.show()
    
#train関数の雛形
def train(name,state,agent,num_episodes=500):
    episode_rewards = []
    episode_failures = []
    episode_steps  = []
    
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
        
        #agent.eps = agent.initial_eps * (num_episodes - episode) / num_episodes #epsを段々減らす
        agent.eps = max(0.01, agent.initial_eps * (0.999 ** episode)) #より安定した探索になる？
        
        agent.learning_rate = max(0.01, 0.1 * (0.9999 ** episode)) #学習率も動的に動かす？
        
        prev_state = state
        action = agent.choose_action(prev_state)
        
        step=0
        failure=0

        while page!=3: #pageは全てのブロックが消えると3になる
            
            step+=1
            page,r=gamestage(state,agent,action)
            total_reward += r
                
            next_action = agent.choose_action(state)
            update(prev_state, action, r, state, next_action)
            prev_state, action = state, next_action
            
            if page==2:
                #失敗した時に続けて学習しないようにする
                failure+=1
                gamereset(state)
                prev_state = state
                action = agent.choose_action(prev_state)
                #continue;
            
            #画面を表示する
            #pg.display.update()
            if episode>max(0,num_episodes-1): #学習の高速化のため<-想像以上に速くなるので採用
                pg.display.update()
            #pg.time.Clock().tick(60)
                        
            if step >= 100000:  # 無限ループ防止（長すぎる場合はそのエピソードを打ち切ってみる）
                break
            
            #途中で終了するためのプログラム
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    #plot_results(episode_rewards,episode_failures,episode_steps,name)
                    pg.quit()
                    sys.exit()

        batch_average_rewards.append(total_reward)
        batch_average_failures.append(failure)
        batch_average_steps.append(step)
        
        if((episode+1)%(num_episodes/200)==0):
            average_rewards.append(sum(batch_average_rewards)/len(batch_average_rewards))
            batch_average_rewards = []
            average_failures.append(sum(batch_average_failures)/len(batch_average_failures))
            batch_average_failures = []
            average_steps.append(sum(batch_average_steps)/len(batch_average_steps))
            batch_average_steps = []
            plot_results(average_rewards,average_failures,average_steps,name)

        print("episode=",episode," ","step=",step," ","failure=",failure," ","total_reward=",total_reward)
    
    plot_results(average_rewards,average_failures,average_steps,name)
    
    np.savez_compressed("qtable.npz", qtable=agent.q_table) 
    
    pg.quit()
    sys.exit() #おそらくreturnは実行されない

    return episode_rewards,episode_failures,episode_steps

pg.init()
gstate=state.State()
rlagent=RL_agent()
#name="Qlearning"
name="Sarsa"
rewards,failures=train(name,gstate,rlagent,5000)
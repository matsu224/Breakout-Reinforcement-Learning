import pygame as pg
import random

ballimg=pg.image.load("images/kaeru.png")
ballimg=pg.transform.scale(ballimg,(30,30))

class State:
    def __init__(self):
        #self.vx=random.randint(-10,10)
        self.vx=self.vx=random.randint(-5,5) #学習の妨げになりそうなら一旦この値に変更
        self.vy=-5
        self.blocks=[]
        for yy in range(4):
            for xx in range(7):
                self.blocks.append(pg.Rect(50+xx*100,40+yy*50,80,30))
        self.ballrect=pg.Rect(400,450,30,30)
        self.barrect=pg.Rect(400,500,100,20)
        self.score=0
        self.screen=pg.display.set_mode((800,600))
    def reset(self):
        #self.vx=random.randint(-10,10)
        self.vx=self.vx=random.randint(-5,5) #学習の妨げになりそうなら一旦この値に変更
        self.vy=-5
        self.ballrect.x=self.barrect.x+50 #400固定から修正
        self.ballrect.y=450
        self.score=0
        self.blocks=[]
        for yy in range(4):
            for xx in range(7):
                self.blocks.append(pg.Rect(50+xx*100,40+yy*50,80,30))
    def step(self,mx):
        page=1
        bar_ball=0
        block_ball=0
        reward=0 #報酬、基本は1ステップごとに_とする、後で調整する
        #バーの処理
        self.barrect.x=mx-50
        pg.draw.rect(self.screen,pg.Color("CYAN"),self.barrect)
        #ボールの処理
        if self.ballrect.y<0:
            self.vy=-self.vy
        if self.ballrect.x<0 or self.ballrect.x>800-30:
            self.vx=-self.vx
        if self.barrect.colliderect(self.ballrect):
            #self.vx=((self.ballrect.x+15)-(self.barrect.x+50))/4
            self.vx=((self.ballrect.x+15)-(self.barrect.x+50))/13 #これで-5<=vx<=5になる？
            #self.vy=random.randint(-10,-5)
            self.vy=-5 #学習の妨げになりそうなら一旦この値に変更
            bar_ball=1
            reward=10 #跳ね返した時にも報酬を追加
        self.ballrect.x+=self.vx
        self.ballrect.y+=self.vy
        self.screen.blit(ballimg,self.ballrect)
        #ブロックの処理
        n=0
        for block in self.blocks:
            pg.draw.rect(self.screen,pg.Color("GOLD"),block)
            #ブロックとボールが衝突したら、ボールを跳ね返してブロックを消す
            if block.colliderect(self.ballrect):
                reward=10 #ブロックを消すと報酬
                block_ball=1
                self.vy=-self.vy
                self.blocks[n]=pg.Rect(0,0,0,0)
                self.score+=1
                if self.score==28:
                    reward=100 #クリアした時にも報酬をあげてみる
                    page=3
            n+=1
            
        # バーとボールの水平位置の差を計算
        horizontal_distance = abs((self.ballrect.x + 15) - (self.barrect.x + 50))
        # 差が小さいほど報酬を大きく
        if horizontal_distance < 200 and bar_ball!=1 and page!=3: #bar_ball!=1->衝突していない、page!=3->クリアはしていない
            position_reward = (200 - horizontal_distance) * 0.025  # 最大5の報酬
            reward += position_reward
            
        #ボールの処理2
        if self.ballrect.y>600:
            page=2
            reward-=200 #落ちると罰則<-極端すぎると不安定？
            
        return page,reward,bar_ball,block_ball
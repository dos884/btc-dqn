import csv
import numpy as np
from random import randint

class Env:
    def __init__(self):
        with open("Bitcoin_BTCUSDT.csv", "r") as f:
            lines = [l for l in f]
            self.num_lines = len(lines)-1
            self.GAME_LENGTH=48*60
            self.start_index=0
            self.index=0
            self.usdt=1.0
            self.btc=0.0
            # reader = csv.reader(f)
            self.DB=np.zeros([self.num_lines, 5], dtype=np.float32)
            # I=[]
            i=0
            for line in lines:
                row = line.split(",")
                if i>0:
                    for j in range(5):
                        self.DB[i-1,j]=float(row[j+1])
                i+=1
        print("closing file")

    def reset(self):
        self.start_index=randint(0,self.num_lines-self.GAME_LENGTH-1)
        self.index=0
        self.usdt=1.0
        self.btc=0.0
        observation=self.DB[self.start_index]
        return observation

    def step(self, action):
        price = self.DB[self.index, 3]
        if action < 10:
            # amount=min(0.1*(action+1), self.usdt)
            amount=0.1*(action+1)*self.usdt
            self.btc+=amount/price
            self.usdt-=amount
        if action>10:
            amount=0.1*(action-10)*self.btc
            self.usdt+=amount*price
            self.btc-=amount
        self.index+=1
        new_obs = self.DB[self.index]
        reward = self.usdt+self.btc*new_obs[3]
        done = self.index>self.GAME_LENGTH
        return new_obs, reward, done
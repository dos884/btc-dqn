import csv
import numpy as np
from random import randint

class Env:
    def __init__(self):
        with open("Bitcoin_BTCUSDT.csv", "r") as f:
            lines = [l for l in f]
            self.num_lines = len(lines)-1
            self.GAME_LENGTH=48*60
            self.EPSILON = 1e-8
            self.NN_OBS_WINDOW = 100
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
        self.start_index=randint(self.NN_OBS_WINDOW,self.num_lines-self.GAME_LENGTH-1)
        self.index=0
        observation=self.DB[self.start_index-self.NN_OBS_WINDOW:self.start_index]
        observation = observation.flatten()
        return observation

    def step(self, action):
        index = self.index+self.start_index
        price = self.DB[index, 3]
        if action == 1 and self.usdt>self.EPSILON:
            # BUY BTC

            self.btc+=self.usdt/price
            self.usdt=0.0
        if action == 2 and self.btc > self.EPSILON:
            # BUY USDT
            self.usdt+=self.btc*price
            self.btc=0.0
        self.index+=1
        new_obs = self.DB[index-self.NN_OBS_WINDOW+1:index+1]
        new_obs = new_obs.flatten()
        reward = self.usdt+self.btc*new_obs[3]
        done = self.index>self.GAME_LENGTH
        return new_obs, reward, done

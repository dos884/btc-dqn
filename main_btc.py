from btc_env_all_in import Env
from dqn import Agent
import matplotlib.pyplot as plt


if __name__=='__main__':
    env = Env()
    print(env.DB)
    agent = Agent(0.99,1.0,0.001,[500],64,3)
    scores = []
    n_games = 500
    for i in range(n_games):
        obs=env.reset()
        done = False
        reward = 0
        A=[]
        B=[]
        H=[]
        while not done:
            action = agent.choose_action(obs)
            obs_,reward,done = env.step(action)
            scores.append(reward)
            agent.store_transition(obs, action,reward,obs_,done)
            # print(f"price{obs[3]}, act{action}, re{reward}")
            A.append(action)
            B.append(obs[3])
            H.append(reward*5000)
            agent.learn()
            obs=obs_
        # I=[i for i in range(len(A))]
        # plt.plot(I,B)
        # plt.plot(I,H)
        # plt.show()

        print(f"ep {i} score {reward}")

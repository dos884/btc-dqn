# This is a sample Python script.
import numpy as np
import torch as T
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.
class DeepQNetwork(nn.Module):
    def __init__(self, lr, input_dims, n_actions):
        super(DeepQNetwork,self).__init__()
        self.input_dims = input_dims
        self.fc1_dims = 256
        self. fc2_dims = 256
        self.net = nn.Sequential(
            nn.Linear(*self.input_dims,256),
            nn.ReLU(),
            nn.Linear(256,256),
            nn.ReLU(),
            nn.Linear(256,256),
            nn.ReLU(),
            nn.Linear(256,256),
            nn.ReLU(),
            nn.Linear(256,n_actions)
        )
        self.n_actions=n_actions
        self.fc1=nn.Linear(*self.input_dims, self.fc1_dims)
        self.fc2=nn.Linear(self.fc1_dims,self.fc2_dims)
        self.fc3=nn.Linear(self.fc2_dims, self.n_actions)
        self.optimizer= optim.Adam(self.parameters(), lr=lr)
        self.loss = nn.MSELoss()
        self.device=T.device('cuda:0' if T.cuda.is_available() else 'cpu')
        self.to(self.device)

    def forward(self, state):
        actions= self.net(state)
        return actions


class Agent():
    def __init__(self, gamma, eps, lr, input_dims, batch_size, n_actions,
                 max_mem_size=100000, eps_end=0.01, eps_dec=5e-4):
        self.gamma=gamma
        self.eps=eps
        self.lr=lr
        self.eps_min=eps_end
        self.eps_dec=eps_dec
        self.action_space = [i for i in range(n_actions)]
        self.mem_size = max_mem_size
        self.batch_size = batch_size
        self.mem_ctr = 0

        self.Q_eval=DeepQNetwork(self.lr,input_dims,n_actions)

        self.state_memory=np.zeros((self.mem_size,*input_dims), dtype=np.float32)
        self.new_state_memory=np.zeros((self.mem_size, *input_dims), dtype=np.float32)
        self.action_memory=np.zeros(self.mem_size,dtype=np.int32)
        self.reward_memory=np.zeros(self.mem_size, dtype=np.float32)
        self.terminal_memory=np.zeros(self.mem_size, dtype=np.bool)

    def store_transition(self, state, action, reward, state_, terminal):
        index = self.mem_ctr % self.mem_size
        self.state_memory[index] = state
        self.new_state_memory[index] = state_
        self.reward_memory[index] = reward
        self.action_memory[index] = action
        self.terminal_memory[index] = terminal

        self.mem_ctr += 1

    def choose_action(self, observation):
        if np.random.random() > self.eps:
            state = T.tensor([observation],dtype=T.float32).to(self.Q_eval.device)
            actions = self.Q_eval.forward(state)
            action = T.argmax(actions).item()
        else:
            action = np.random.choice(self.action_space)

        return action

    def learn(self):
        if self.mem_ctr < self.batch_size:
            return

        self.Q_eval.optimizer.zero_grad()

        max_mem = min(self.mem_ctr, self.mem_size)

        batch = np.random.choice(max_mem, self.batch_size, replace=False)
        batch_index =T.tensor(np.arange(self.batch_size, dtype=np.int32), dtype=T.long)

        state_batch = T.tensor(self.state_memory[batch], dtype=T.float32).to(self.Q_eval.device)
        new_state_batch = T.tensor(self.new_state_memory[batch], dtype=T.float32).to(self.Q_eval.device)
        action_batch = T.tensor(self.action_memory[batch],dtype=T.long)
        reward_batch = T.tensor(self.reward_memory[batch], dtype=T.float32).to(self.Q_eval.device)
        terminal_batch = T.tensor(self.terminal_memory[batch], dtype=T.bool).to(self.Q_eval.device)
        a=self.Q_eval.forward(state_batch)
        q_eval = a[batch_index, action_batch]
        q_next = self.Q_eval.forward(new_state_batch)
        q_next[terminal_batch] = 0.0

        q_target = reward_batch + self.gamma * T.max(q_next, dim=1)[0]

        loss = self.Q_eval.loss(q_target, q_eval).to(self.Q_eval.device)
        loss.backward()
        self.Q_eval.optimizer.step()

        # self.iter_cntr += 1
        self.eps = self.eps - self.eps_dec \
            if self.eps > self.eps_min else self.eps_min


def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press Ctrl+F8 to toggle the breakpoint.


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print_hi('PyCharm')

# See PyCharm help at https://www.jetbrains.com/help/pycharm/

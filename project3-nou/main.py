import torchvision
import numpy as np
from rl_agent import QLearningAgent
from kmeans import KMeansEnv

dataset = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=True
)

image, _ = dataset[0]
image = np.array(image)

env = KMeansEnv(image)
agent = QLearningAgent()

k = 1

for episode in range(50):
    action_idx = agent.choose_action(k) #agentul alege o actiune pe baza valorii curente k
    action = agent.actions[action_idx] 


    print(f"Episod {episode}: k={k}, actiune={action}")


    if action == 0:
        print("Agentul a ales sa opreasca")
        break

    #k + action - valoarea propusa pentru noul k
    new_k = min(k + action, agent.k_max)

    reward = env.step(new_k)
    print(f"Reward primit: {reward}")
    #mediul - ruleaza k means cu new_k pe imagine
    
    agent.update(k, action_idx, reward, new_k)

    k = new_k

print("k optim invatat:", k)
print(agent.q_table)

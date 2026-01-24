import numpy as np
import random

class QLearningAgent:
    def __init__(self, k_max=30, actions=[1, 5, 0]):
        self.k_max = k_max
        self.actions = actions 
        self.q_table = np.zeros((k_max + 1, len(actions)))

        self.alpha = 0.1 # learning rate
        self.gamma = 0.9 # cat de mult valoreaza reward urile viitoare comparativ cu cele imediate
        self.epsilon = 0.2 # probabilitatea ca agentul sa exploreze

    #decide ce actiune sa ia agentul in starea k
    def choose_action(self, k):
        if random.random() < self.epsilon: #verifica daca aventul trebuie sa exploreze
            return random.randint(0, len(self.actions) - 1) #daca da, alege o actiune la intamplare
        return np.argmax(self.q_table[k]) # daca nu, alege actiunea cu cea mai mare valoare Q pentru starea k

    #actualizeaza Q-value u pentru starea k in actiunea aleasa
    def update(self, k, action, reward, next_k):
        best_next = np.max(self.q_table[next_k])
        self.q_table[k, action] += self.alpha * (
            reward + self.gamma * best_next - self.q_table[k, action]                                                    
        )
from collections import deque
import random


class ReplayMemory():
    def __init__(self, maxLen, seed=None):
        self.memory = deque([],maxlen=maxLen)
    
    def append(self, new_experience):
        self.memory.append(new_experience)
        
    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
    
    # curr buffer size
    def __len__(self):
        return len(self.memory)
        
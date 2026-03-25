import torch
import torch.nn as nn

class DQN(nn.Module):
    def __init__(self, state_dim=12, action_dim=2):
        super(DQN, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),

            nn.Linear(256, 256),
            nn.ReLU(),

            nn.Linear(256, action_dim)
        )

        # 🔥 Better initialization (reduces Q-value explosion)
        for m in self.model:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight)

    def forward(self, x):
        return self.model(x)
from models.flow_matching import ConditionalFlow, VelocityField, mlp


class InitialCFM(ConditionalFlow):
    def __init__(self, width=128, action_dim=12):
        super().__init__()
        self.goal = mlp(3, 32, 32)
        self.field = VelocityField(32, width, action_dim)

    def encode(self, batch):
        return self.goal(batch["goal"])

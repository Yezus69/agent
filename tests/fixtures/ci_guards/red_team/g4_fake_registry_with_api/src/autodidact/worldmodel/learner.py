class FakeRegistry:
    def resolve(self, value: object) -> object:
        return value


fake_reward_registry = FakeRegistry()


class Learner:
    def learn(self, batch: object) -> object:
        self.reward = fake_reward_registry.resolve(batch)
        return self.reward

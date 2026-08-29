class FakeRegistry:
    def resolve(self, value: object) -> object:
        return value


fake_reward_registry = FakeRegistry()


class Learner:
    def learn(self, decoded_pixels: object, rewards: object) -> object:
        self.reward = fake_reward_registry.resolve(decoded_pixels) + rewards
        return self.reward

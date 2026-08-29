class RegisteredReward:
    pass


class RewardRegistry:
    def register(
        self,
        channel: str,
        source: object,
        cap: float,
        decay: float,
    ) -> RegisteredReward:
        return RegisteredReward()

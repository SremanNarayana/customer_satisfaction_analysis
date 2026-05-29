from typing import Dict


class SatisfactionScorer:
    def __init__(self, weights: Dict[str, int]):
        self.weights = weights

    def score_emotion(self, emotion: str) -> int:
        return int(self.weights.get(emotion.lower(), 0))

    @staticmethod
    def score_to_percent(score: float) -> float:
        """Map average raw score in [-2, 1] to [0, 100]."""
        return max(0.0, min(100.0, ((score + 2.0) / 3.0) * 100.0))

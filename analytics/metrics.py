from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Tuple

from .satisfaction import SatisfactionScorer


@dataclass
class CustomerState:
    track_id: int
    first_seen: datetime
    last_seen: datetime
    bbox: Tuple[int, int, int, int]
    emotion: str = "neutral"
    emotion_confidence: float = 0.0
    cumulative_score: float = 0.0
    observations: int = 0
    dwell_seconds: float = 0.0
    in_wait_zone_since: datetime | None = None

    @property
    def average_score(self) -> float:
        return self.cumulative_score / self.observations if self.observations else 0.0


class AnalyticsManager:
    def __init__(self, scorer: SatisfactionScorer, max_lost_seconds: float):
        self.scorer = scorer
        self.max_lost_seconds = max_lost_seconds
        self.customers: Dict[int, CustomerState] = {}
        self.total_seen_ids = set()
        self.trend: List[dict] = []
        self.emotion_counts = Counter()

    def update_track(self, track_id: int, bbox: Tuple[int, int, int, int], emotion: str, confidence: float, now: datetime):
        if track_id not in self.customers:
            self.customers[track_id] = CustomerState(track_id=track_id, first_seen=now, last_seen=now, bbox=bbox)
            self.total_seen_ids.add(track_id)

        state = self.customers[track_id]
        state.last_seen = now
        state.bbox = bbox
        state.emotion = emotion
        state.emotion_confidence = confidence
        state.cumulative_score += self.scorer.score_emotion(emotion)
        state.observations += 1
        state.dwell_seconds = (now - state.first_seen).total_seconds()
        self.emotion_counts[emotion] += 1

    def prune_inactive(self, now: datetime):
        stale_ids = [
            track_id
            for track_id, state in self.customers.items()
            if (now - state.last_seen).total_seconds() > self.max_lost_seconds
        ]
        for track_id in stale_ids:
            del self.customers[track_id]

    def update_wait_zone(self, track_id: int, inside: bool, now: datetime):
        state = self.customers.get(track_id)
        if state is None:
            return
        if inside and state.in_wait_zone_since is None:
            state.in_wait_zone_since = now
        elif not inside:
            state.in_wait_zone_since = None

    def snapshot(self, now: datetime) -> dict:
        active = list(self.customers.values())
        avg_raw = sum(customer.average_score for customer in active) / len(active) if active else 0.0
        emotions = Counter(customer.emotion for customer in active)
        total_active = sum(emotions.values()) or 1
        distribution = {emotion: round((count / total_active) * 100, 2) for emotion, count in emotions.items()}
        satisfaction_percent = round(self.scorer.score_to_percent(avg_raw), 2)
        row = {
            "timestamp": now.isoformat(timespec="seconds"),
            "total_customers": len(self.total_seen_ids),
            "active_customers": len(active),
            "average_raw_score": round(avg_raw, 3),
            "satisfaction_percent": satisfaction_percent,
            "emotion_distribution": distribution,
        }
        self.trend.append(row)
        return row

    def active_negative_count(self) -> int:
        return sum(1 for customer in self.customers.values() if customer.emotion in {"angry", "frustrated"})

    def active_negative_ratio(self) -> float:
        active = len(self.customers)
        return self.active_negative_count() / active if active else 0.0

    def wait_zone_long_occupancy(self, now: datetime, threshold_seconds: int) -> List[int]:
        ids = []
        for customer in self.customers.values():
            if customer.in_wait_zone_since and (now - customer.in_wait_zone_since).total_seconds() >= threshold_seconds:
                ids.append(customer.track_id)
        return ids

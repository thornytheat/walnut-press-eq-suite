from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExpellerEnvelope:
    expeller_id: str
    barrel_temp_min_c: float
    barrel_temp_max_c: float
    auger_rpm_min: float
    auger_rpm_max: float
    cake_gap_min_mm: float
    cake_gap_max_mm: float
    rated_feed_kg_hr: float


@dataclass(frozen=True)
class CultivarEnvelope:
    cultivar: str
    typical_oil_pct: float
    moisture_min_pct: float
    moisture_max_pct: float
    long_tail_preserved: bool
    max_expected_cake_oil_pct: float


@dataclass(frozen=True)
class ChamberFaultFlag:
    code: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class GuardVerdict:
    sample_uid: str
    expeller_id: str
    cultivar: str
    status: str
    weight: float
    long_tail_preserved: bool
    flags: tuple[ChamberFaultFlag, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["flags"] = [flag.to_dict() for flag in self.flags]
        return data


@dataclass(frozen=True)
class ExpellerCircuitBreaker:
    """单台榨油机在当前分片内的熔断分带裁定（按腔室去重统计）。"""

    expeller_id: str
    active_chamber_total: int
    faulty_chamber_count: int
    faulty_chamber_ratio: float
    tripped: bool
    faulty_zones: tuple[int, ...]
    isolated_samples: int
    contained_samples: int
    containment_weight_cap: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["faulty_zones"] = list(self.faulty_zones)
        return data


@dataclass(frozen=True)
class CircuitBreakerAdjudication:
    """系统对整片分片的熔断分带裁定摘要。"""

    shard_id: str
    breaker_triggered: bool
    tripped_expellers: tuple[str, ...]
    expeller_breakers: tuple[ExpellerCircuitBreaker, ...]
    jam_flypoint_isolated_count: int
    breaker_contained_count: int
    long_tail_salvaged_count: int
    unlabeled_cultivar_count: int
    single_sensor_degraded_count: int
    high_oil_drift_rejected_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "breaker_triggered": self.breaker_triggered,
            "tripped_expellers": list(self.tripped_expellers),
            "expeller_breakers": [item.to_dict() for item in self.expeller_breakers],
            "jam_flypoint_isolated_count": self.jam_flypoint_isolated_count,
            "breaker_contained_count": self.breaker_contained_count,
            "long_tail_salvaged_count": self.long_tail_salvaged_count,
            "unlabeled_cultivar_count": self.unlabeled_cultivar_count,
            "single_sensor_degraded_count": self.single_sensor_degraded_count,
            "high_oil_drift_rejected_count": self.high_oil_drift_rejected_count,
        }


@dataclass(frozen=True)
class ShardWeightDecision:
    shard_id: str
    total_count: int
    accepted_count: int
    downweighted_count: int
    isolated_count: int
    masked_count: int
    long_tail_preserved_count: int
    mean_active_weight: float
    quarantine_recommended: bool
    breaker: CircuitBreakerAdjudication | None = field(default=None)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["breaker"] = None if self.breaker is None else self.breaker.to_dict()
        return data

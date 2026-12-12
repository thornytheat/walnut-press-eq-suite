from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from ..oil_standard.contracts import ScaledChamberVector
from .contracts import (
    ChamberFaultFlag,
    CircuitBreakerAdjudication,
    CultivarEnvelope,
    ExpellerCircuitBreaker,
    ExpellerEnvelope,
    GuardVerdict,
    ShardWeightDecision,
)

DEFAULT_PHYSICAL_OIL_BOUNDS: tuple[float, float] = (1.5, 28.0)

# 熔断分带参数
DEFAULT_BREAKER_FAULT_RATIO: float = 0.5
DEFAULT_BREAKER_CONTAINMENT_CAP: float = 0.5
BREAKER_FAULT_CODES: frozenset[str] = frozenset(
    {"thermocouple_fly_point", "auger_chamber_jam"}
)

# 分带降权系数
SINGLE_SENSOR_DEGRADE_WEIGHT: float = 0.85
PARTIAL_SENTINEL_WEIGHT: float = 0.65
THERMAL_DRIFT_WEIGHT: float = 0.55
OIL_METER_DRIFT_WEIGHT: float = 0.5


class ExpellerGuardService:
    def __init__(
        self,
        expeller_envelopes: dict[str, ExpellerEnvelope] | None = None,
        cultivar_envelopes: dict[str, CultivarEnvelope] | None = None,
        physical_oil_bounds: tuple[float, float] | None = None,
        quarantine_isolation_ratio: float = 0.5,
        breaker_fault_ratio: float = DEFAULT_BREAKER_FAULT_RATIO,
        breaker_containment_cap: float = DEFAULT_BREAKER_CONTAINMENT_CAP,
    ) -> None:
        loaded_exp, loaded_bounds = self._load_expeller_config()
        self._expellers = loaded_exp if expeller_envelopes is None else dict(expeller_envelopes)
        self._cultivars = self._load_cultivar_config() if cultivar_envelopes is None else dict(cultivar_envelopes)
        self._physical_bounds = loaded_bounds if physical_oil_bounds is None else physical_oil_bounds
        self._quarantine_ratio = float(quarantine_isolation_ratio)
        self._breaker_ratio = float(breaker_fault_ratio)
        self._breaker_cap = float(breaker_containment_cap)

    def _load_expeller_config(self) -> tuple[dict[str, ExpellerEnvelope], tuple[float, float]]:
        cfg_path = Path(__file__).resolve().parents[3] / "config" / "expeller_lines.json"
        envelopes: dict[str, ExpellerEnvelope] = {}
        bounds = DEFAULT_PHYSICAL_OIL_BOUNDS
        if cfg_path.is_file():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                raw_bounds = data.get("physical_residual_oil_bounds_pct")
                if isinstance(raw_bounds, list) and len(raw_bounds) == 2:
                    bounds = (float(raw_bounds[0]), float(raw_bounds[1]))
                for item in data.get("expellers", []):
                    env = ExpellerEnvelope(
                        str(item["expeller_id"]),
                        float(item["barrel_temp_min_c"]),
                        float(item["barrel_temp_max_c"]),
                        float(item["auger_rpm_min"]),
                        float(item["auger_rpm_max"]),
                        float(item["cake_gap_min_mm"]),
                        float(item["cake_gap_max_mm"]),
                        float(item["rated_feed_kg_hr"]),
                    )
                    envelopes[env.expeller_id] = env
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return envelopes, bounds

    def _load_cultivar_config(self) -> dict[str, CultivarEnvelope]:
        cfg_path = Path(__file__).resolve().parents[3] / "config" / "nut_moisture.json"
        envelopes: dict[str, CultivarEnvelope] = {}
        if cfg_path.is_file():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                for name, item in data.get("cultivars", {}).items():
                    band = item.get("moisture_band_pct", [3.5, 9.5])
                    envelopes[str(name)] = CultivarEnvelope(
                        str(name),
                        float(item.get("typical_oil_pct", 63.0)),
                        float(band[0]),
                        float(band[1]),
                        bool(item.get("long_tail_preserved", False)),
                        float(item.get("max_expected_cake_oil_pct", 13.0)),
                    )
            except (OSError, ValueError, KeyError, TypeError):
                pass
        return envelopes

    def _expeller_for(self, expeller_id: str) -> ExpellerEnvelope:
        return self._expellers.get(
            expeller_id, ExpellerEnvelope(expeller_id, 20.0, 150.0, 6.0, 48.0, 0.4, 4.0, 450.0)
        )

    def _cultivar_for(self, cultivar: str) -> CultivarEnvelope:
        return self._cultivars.get(
            cultivar, CultivarEnvelope(cultivar, 63.0, 3.5, 9.5, False, 13.0)
        )

    def _is_registered_cultivar(self, cultivar: str) -> bool:
        return cultivar in self._cultivars

    def evaluate_vector(self, vector: ScaledChamberVector) -> GuardVerdict:
        if not vector.active_press:
            flag = ChamberFaultFlag("cavity_masked", "info", "empty or padded chamber slot")
            return GuardVerdict(vector.sample_uid, vector.expeller_id, vector.cultivar, "masked", 0.0, False, (flag,))

        moisture, barrel_temp, auger_rpm, cake_gap, feed_rate, oil_content = vector.raw_features
        valid = vector.valid_mask
        exp_env = self._expeller_for(vector.expeller_id)
        cult_env = self._cultivar_for(vector.cultivar)
        flags: list[ChamberFaultFlag] = []
        hard_fault = False
        weight = 1.0

        low_oil, high_oil = self._physical_bounds
        if (not math.isfinite(vector.residual_oil_pct)) or not (low_oil <= vector.residual_oil_pct <= high_oil):
            hard_fault = True
            flags.append(ChamberFaultFlag("residual_oil_out_of_bounds", "hard", f"cake oil {vector.residual_oil_pct:.3f}%"))

        if valid[1] and (barrel_temp < 10.0 or barrel_temp > 175.0):
            hard_fault = True
            flags.append(ChamberFaultFlag("thermocouple_fly_point", "hard", f"barrel temp {barrel_temp:.2f}C"))
        elif valid[1] and (barrel_temp < exp_env.barrel_temp_min_c or barrel_temp > exp_env.barrel_temp_max_c):
            weight *= THERMAL_DRIFT_WEIGHT
            flags.append(ChamberFaultFlag("thermal_drift", "soft", f"barrel temp {barrel_temp:.2f}C outside nominal"))

        if valid[2] and valid[4] and auger_rpm <= 1.0 and feed_rate > 80.0:
            hard_fault = True
            flags.append(ChamberFaultFlag("auger_chamber_jam", "hard", f"stalled {auger_rpm:.2f} rpm at {feed_rate:.1f} kg/hr"))

        if valid[3] and (cake_gap <= 0.05 or cake_gap > 8.0):
            hard_fault = True
            flags.append(ChamberFaultFlag("cake_gap_fault", "hard", f"cake gap {cake_gap:.3f} mm invalid"))

        # 传感器掉线分级：单通道掉线不再照常全权重参算，按轻度退化降权
        if vector.sentinel_hits >= 4:
            hard_fault = True
            flags.append(ChamberFaultFlag("sensor_bus_loss", "hard", f"{vector.sentinel_hits} missing channels"))
        elif vector.sentinel_hits >= 2:
            weight *= PARTIAL_SENTINEL_WEIGHT
            flags.append(ChamberFaultFlag("partial_sentinel_degradation", "soft", f"{vector.sentinel_hits} missing channels"))
        elif vector.sentinel_hits == 1:
            weight *= SINGLE_SENSOR_DEGRADE_WEIGHT
            flags.append(ChamberFaultFlag("single_sensor_degradation", "soft", f"{vector.sentinel_hits} missing channel"))

        # 薄壳高油豁免仅对已注册的长尾品种生效；含油仪漂高的普通仁不得串入薄壳高油校准带
        is_registered = self._is_registered_cultivar(vector.cultivar)
        is_high_oil_thin = cult_env.long_tail_preserved
        unlabeled = not is_registered
        long_tail_kept = False
        if not hard_fault:
            if not is_registered:
                flags.append(
                    ChamberFaultFlag(
                        "unlabeled_cultivar_standard_band",
                        "info",
                        f"{vector.cultivar} not registered, routed to standard band",
                    )
                )
            if vector.residual_oil_pct > 13.0:
                if is_high_oil_thin and vector.residual_oil_pct <= max(cult_env.max_expected_cake_oil_pct, 18.5):
                    long_tail_kept = True
                    flags.append(
                        ChamberFaultFlag(
                            "high_oil_thin_shell_preserved",
                            "info",
                            f"{vector.cultivar} {vector.residual_oil_pct:.2f}%",
                        )
                    )
                elif vector.residual_oil_pct > cult_env.max_expected_cake_oil_pct:
                    # 普通仁（含未标品种）含油仪/残油漂高：显式拒绝长尾豁免并降权，不进薄壳校准
                    weight *= OIL_METER_DRIFT_WEIGHT
                    flags.append(
                        ChamberFaultFlag(
                            "oil_meter_drift_high_oil_rejected",
                            "soft",
                            f"{vector.cultivar} cake oil {vector.residual_oil_pct:.2f}% rejected from thin-shell band",
                        )
                    )
            elif is_high_oil_thin and valid[0] and moisture < cult_env.moisture_min_pct + 1.0:
                long_tail_kept = True

        if hard_fault:
            return GuardVerdict(vector.sample_uid, vector.expeller_id, vector.cultivar, "isolated", 0.0, False, tuple(flags))

        status = "accepted" if weight >= 0.999999 else "downweighted"
        return GuardVerdict(vector.sample_uid, vector.expeller_id, vector.cultivar, status, weight, long_tail_kept, tuple(flags))

    def _has_breaker_fault(self, verdict: GuardVerdict) -> bool:
        return verdict.status == "isolated" and any(flag.code in BREAKER_FAULT_CODES for flag in verdict.flags)

    def _adjudicate_breakers(
        self, shard_id: str, vectors: Sequence[ScaledChamberVector], verdicts: Sequence[GuardVerdict]
    ) -> tuple[dict[str, ExpellerCircuitBreaker], int, int, int, int, int, int]:
        """按机台聚合腔室级卡料/飞点故障，裁定熔断分带。

        单次线性扫描完成全部统计：仅依赖本批样本自身特征，与切分/到达顺序无关，
        不产生与样本量平方相关的开销，峰值内存只随机台数增长。
        健康工况（无任何隔离样本）走快路径，跳过熔断集合/字典构建。
        """
        any_isolated = any(v.status == "isolated" for v in verdicts)
        active_zones: dict[str, set[int]] = {}
        faulty_zones: dict[str, set[int]] = {}
        isolated_by_exp: dict[str, int] = {}
        retained_by_exp: dict[str, int] = {}
        jam_flypoint_isolated = 0
        single_sensor = oil_drift = long_tail = unlabeled = 0

        for vec, verdict in zip(vectors, verdicts):
            if not vec.active_press or verdict.status == "masked":
                continue
            if verdict.long_tail_preserved:
                long_tail += 1
            expeller_id = vec.expeller_id
            if any_isolated:
                active_zones.setdefault(expeller_id, set()).add(vec.chamber_zone)
            if verdict.status == "isolated":
                isolated_by_exp[expeller_id] = isolated_by_exp.get(expeller_id, 0) + 1
                flag_codes = {flag.code for flag in verdict.flags}
                if flag_codes & BREAKER_FAULT_CODES:
                    jam_flypoint_isolated += 1
                    faulty_zones.setdefault(expeller_id, set()).add(vec.chamber_zone)
            elif verdict.status in ("accepted", "downweighted"):
                retained_by_exp[expeller_id] = retained_by_exp.get(expeller_id, 0) + 1
            # 摘要计数：软/信息标志场景才解析标志码，隔离样本已在上面解析过
            if verdict.flags and verdict.status != "isolated":
                flag_codes = {flag.code for flag in verdict.flags}
                if "single_sensor_degradation" in flag_codes:
                    single_sensor += 1
                if "oil_meter_drift_high_oil_rejected" in flag_codes:
                    oil_drift += 1
                if "unlabeled_cultivar_standard_band" in flag_codes:
                    unlabeled += 1

        breaker_map: dict[str, ExpellerCircuitBreaker] = {}
        contained_total = 0
        if any_isolated:
            for expeller_id in sorted(active_zones):
                total_zones = len(active_zones[expeller_id])
                fz = faulty_zones.get(expeller_id, set())
                faulty_count = len(fz)
                ratio = (faulty_count / total_zones) if total_zones else 0.0
                tripped = total_zones > 0 and ratio > self._breaker_ratio
                retained = retained_by_exp.get(expeller_id, 0)
                if tripped:
                    contained_total += retained
                breaker_map[expeller_id] = ExpellerCircuitBreaker(
                    expeller_id=expeller_id,
                    active_chamber_total=total_zones,
                    faulty_chamber_count=faulty_count,
                    faulty_chamber_ratio=ratio,
                    tripped=tripped,
                    faulty_zones=tuple(sorted(fz)),
                    isolated_samples=isolated_by_exp.get(expeller_id, 0),
                    contained_samples=retained if tripped else 0,
                    containment_weight_cap=self._breaker_cap if tripped else 1.0,
                )

        return (
            breaker_map,
            jam_flypoint_isolated,
            contained_total,
            single_sensor,
            oil_drift,
            long_tail,
            unlabeled,
        )

    def _apply_breaker_banding(
        self,
        verdicts: Sequence[GuardVerdict],
        vectors: Sequence[ScaledChamberVector],
        breaker_map: dict[str, ExpellerCircuitBreaker],
    ) -> list[GuardVerdict]:
        """对熔断机台的健康腔室样本执行容纳分带：权重上收但不整片硬拦，长尾样本仍保留。"""
        tripped_ids = frozenset(exp for exp, breaker in breaker_map.items() if breaker.tripped)
        if not tripped_ids:
            return list(verdicts)
        adjusted: list[GuardVerdict] = []
        for vec, verdict in zip(vectors, verdicts):
            if (
                vec.expeller_id in tripped_ids
                and vec.active_press
                and verdict.status in ("accepted", "downweighted")
                and verdict.weight > self._breaker_cap
            ):
                breaker = breaker_map[vec.expeller_id]
                capped_flags = tuple(verdict.flags) + (
                    ChamberFaultFlag(
                        "circuit_breaker_banded",
                        "soft",
                        f"{vec.expeller_id} breaker tripped ({breaker.faulty_chamber_count}/"
                        f"{breaker.active_chamber_total} chambers), weight capped at {self._breaker_cap:.2f}",
                    ),
                )
                verdict = GuardVerdict(
                    verdict.sample_uid,
                    verdict.expeller_id,
                    verdict.cultivar,
                    "downweighted",
                    self._breaker_cap,
                    verdict.long_tail_preserved,
                    capped_flags,
                )
            adjusted.append(verdict)
        return adjusted

    def evaluate_shard(
        self, shard_id: str, vectors: Sequence[ScaledChamberVector]
    ) -> tuple[list[GuardVerdict], ShardWeightDecision]:
        base_verdicts = [self.evaluate_vector(vec) for vec in vectors]
        (
            breaker_map,
            jam_flypoint_isolated,
            contained_total,
            single_sensor,
            oil_drift,
            long_tail,
            unlabeled,
        ) = self._adjudicate_breakers(shard_id, vectors, base_verdicts)
        verdicts = self._apply_breaker_banding(base_verdicts, vectors, breaker_map)

        # 单次遍历同时完成状态计数与有效权重和，避免对裁定结果多轮扫描
        accepted = downweighted = isolated = masked = 0
        weight_terms: list[float] = []
        for verdict in verdicts:
            status = verdict.status
            if status == "accepted":
                accepted += 1
                weight_terms.append(verdict.weight)
            elif status == "downweighted":
                downweighted += 1
                weight_terms.append(verdict.weight)
            elif status == "isolated":
                isolated += 1
            else:
                masked += 1
        non_masked = len(verdicts) - masked
        mean_w = math.fsum(weight_terms) / len(weight_terms) if weight_terms else 0.0
        quarantine = non_masked > 0 and (isolated / non_masked) >= self._quarantine_ratio

        tripped = tuple(sorted(exp for exp, b in breaker_map.items() if b.tripped))
        adjudication = CircuitBreakerAdjudication(
            shard_id=shard_id,
            breaker_triggered=bool(tripped),
            tripped_expellers=tripped,
            expeller_breakers=tuple(breaker_map[exp] for exp in sorted(breaker_map)),
            jam_flypoint_isolated_count=jam_flypoint_isolated,
            breaker_contained_count=contained_total,
            long_tail_salvaged_count=long_tail,
            unlabeled_cultivar_count=unlabeled,
            single_sensor_degraded_count=single_sensor,
            high_oil_drift_rejected_count=oil_drift,
        )
        decision = ShardWeightDecision(
            shard_id,
            len(verdicts),
            accepted,
            downweighted,
            isolated,
            masked,
            long_tail,
            mean_w,
            quarantine,
            adjudication,
        )
        return verdicts, decision

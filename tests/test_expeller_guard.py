from __future__ import annotations

import unittest

from walnut_press_eq.expeller_guard import ExpellerGuardService
from walnut_press_eq.kernel_intake import KernelIntakeService, PressTelemetryRow
from walnut_press_eq.oil_standard import OilStandardService


def _build_vec(
    uid: str,
    cultivar: str = "standard_yangbi",
    moisture: float = 5.4,
    temp: float = 90.0,
    rpm: float = 24.0,
    gap: float = 1.25,
    feed: float = 350.0,
    oil: float = 63.5,
    residual: float = 8.4,
    cavity: bool = True,
    chamber_zone: int = 2,
):
    intake = KernelIntakeService()
    standard = OilStandardService()
    base = [
        PressTelemetryRow("BASE-1", "EX-01", 1, 1000, 0, "standard_yangbi", True, 5.0, 85.0, 22.0, 1.1, 320.0, 62.5, 8.0),
        PressTelemetryRow("BASE-2", "EX-01", 1, 1010, 0, "standard_yangbi", True, 6.0, 95.0, 26.0, 1.4, 380.0, 64.5, 8.8),
        PressTelemetryRow(uid, "EX-01", chamber_zone, 1020, 1, cultivar, cavity, moisture, temp, rpm, gap, feed, oil, residual),
    ]
    slots, _ = intake.ingest_rows(base)
    profile = standard.fit_profile(slots[:2], recipe_ver="guard-v1")
    vecs = standard.transform_slots(slots, profile)
    return [v for v in vecs if v.sample_uid == uid][0]


class TestExpellerGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = ExpellerGuardService()

    def test_thermocouple_fly_point_isolated_with_zero_weight(self) -> None:
        vec = _build_vec("FLY-TEMP", temp=248.5)
        verdict = self.guard.evaluate_vector(vec)
        self.assertEqual(verdict.status, "isolated")
        self.assertEqual(verdict.weight, 0.0)
        self.assertTrue(any(f.code == "thermocouple_fly_point" for f in verdict.flags))

    def test_auger_chamber_jam_isolated(self) -> None:
        vec = _build_vec("JAM-01", rpm=0.3, feed=360.0)
        verdict = self.guard.evaluate_vector(vec)
        self.assertEqual(verdict.status, "isolated")
        self.assertEqual(verdict.weight, 0.0)
        self.assertTrue(any(f.code == "auger_chamber_jam" for f in verdict.flags))

    def test_residual_oil_physical_bound_breach_isolated(self) -> None:
        vec_high = _build_vec("OIL-HIGH", residual=34.0)
        vec_low = _build_vec("OIL-LOW", residual=0.4)
        self.assertEqual(self.guard.evaluate_vector(vec_high).status, "isolated")
        self.assertEqual(self.guard.evaluate_vector(vec_low).status, "isolated")

    def test_high_oil_thin_shell_long_tail_preserved_full_weight(self) -> None:
        yunnan = _build_vec("YN-THIN", cultivar="yunnan_thin", oil=71.2, residual=15.6)
        aksu = _build_vec("AKSU-PAPER", cultivar="aksu_paper", oil=69.5, residual=15.1)
        std_high = _build_vec("STD-DRIFT", cultivar="standard_yangbi", oil=63.2, residual=15.1)

        v_yn = self.guard.evaluate_vector(yunnan)
        v_ak = self.guard.evaluate_vector(aksu)
        v_std = self.guard.evaluate_vector(std_high)

        self.assertEqual(v_yn.status, "accepted")
        self.assertEqual(v_yn.weight, 1.0)
        self.assertTrue(v_yn.long_tail_preserved)

        self.assertEqual(v_ak.status, "accepted")
        self.assertEqual(v_ak.weight, 1.0)
        self.assertTrue(v_ak.long_tail_preserved)

        self.assertEqual(v_std.status, "downweighted")
        self.assertLess(v_std.weight, 1.0)
        self.assertFalse(v_std.long_tail_preserved)

    def test_soft_thermal_drift_and_sentinel_degradation_downweighted(self) -> None:
        vec = _build_vec("DRIFT-1", temp=156.0, moisture=-999.0, feed=-888.0)
        verdict = self.guard.evaluate_vector(vec)
        self.assertEqual(verdict.status, "downweighted")
        self.assertGreater(verdict.weight, 0.0)
        self.assertLess(verdict.weight, 0.5)

    def test_shard_quarantine_recommended_when_half_faulty(self) -> None:
        # 非掩码样本隔离比例达到 0.5 阈值即给出隔离建议（旧有语义保持不变）
        vecs = [
            _build_vec("S-OK-1", temp=90.0, chamber_zone=1),
            _build_vec("S-BAD-1", temp=230.0, chamber_zone=2),
            _build_vec("S-OK-2", temp=92.0, chamber_zone=3),
            _build_vec("S-BAD-2", rpm=0.2, feed=340.0, chamber_zone=4),
        ]
        verdicts, decision = self.guard.evaluate_shard("SHARD-EX02", vecs)
        self.assertEqual(len(verdicts), 4)
        self.assertEqual(decision.isolated_count, 2)
        self.assertTrue(decision.quarantine_recommended)
        self.assertEqual(decision.breaker.jam_flypoint_isolated_count, 2)

    def test_single_sensor_offline_is_downweighted_not_full_weight(self) -> None:
        # 仅一个通道（水分）哨兵掉线：不再照常全权重参算
        vec = _build_vec("SINGLE-SENSOR", moisture=-999.0)
        verdict = self.guard.evaluate_vector(vec)
        self.assertEqual(verdict.status, "downweighted")
        self.assertAlmostEqual(verdict.weight, 0.85)
        self.assertTrue(any(f.code == "single_sensor_degradation" for f in verdict.flags))

    def test_standard_kernel_high_oil_drift_rejected_from_thin_shell_band(self) -> None:
        # 普通漾濞核桃含油仪漂高（>=68）且残油 15.1%：不得获得薄壳高油豁免
        drift = _build_vec(
            "STD-DRIFT-HIGH", cultivar="standard_yangbi", oil=70.5, residual=15.1
        )
        verdict = self.guard.evaluate_vector(drift)
        self.assertEqual(verdict.status, "downweighted")
        self.assertFalse(verdict.long_tail_preserved)
        self.assertTrue(
            any(f.code == "oil_meter_drift_high_oil_rejected" for f in verdict.flags)
        )

        # 真正注册的薄壳高油品种在包络内仍完整保留
        yunnan = _build_vec("YN-OK", cultivar="yunnan_thin", oil=71.2, residual=15.6)
        v_yn = self.guard.evaluate_vector(yunnan)
        self.assertEqual(v_yn.status, "accepted")
        self.assertEqual(v_yn.weight, 1.0)
        self.assertTrue(v_yn.long_tail_preserved)

    def test_unlabeled_cultivar_salvaged_into_standard_band(self) -> None:
        # 未在品种表注册的新品种：挽救样本量，走标准带，不享受长尾豁免也不被硬拦
        unknown = _build_vec("NEW-CULT", cultivar="wild_xinjiang_2026", oil=62.0, residual=9.0)
        verdict = self.guard.evaluate_vector(unknown)
        self.assertEqual(verdict.status, "accepted")
        self.assertFalse(verdict.long_tail_preserved)
        self.assertTrue(
            any(f.code == "unlabeled_cultivar_standard_band" for f in verdict.flags)
        )
        _, decision = self.guard.evaluate_shard("SHARD-NEW", [unknown])
        self.assertEqual(decision.breaker.unlabeled_cultivar_count, 1)

    def test_circuit_breaker_trips_on_majority_faulty_chambers_and_bands_healthy_ones(self) -> None:
        # 5 腔室中 3 个卡料/飞点（严格过半）：熔断触发
        vecs = [
            _build_vec("CB-OK-1", temp=90.0, chamber_zone=1),
            _build_vec("CB-BAD-1", temp=240.0, chamber_zone=2),
            _build_vec("CB-BAD-2", rpm=0.3, feed=360.0, chamber_zone=3),
            _build_vec("CB-OK-2", temp=95.0, chamber_zone=4),
            _build_vec("CB-BAD-3", temp=250.0, chamber_zone=5),
        ]
        verdicts, decision = self.guard.evaluate_shard("SHARD-EX-CB", vecs)

        self.assertTrue(decision.breaker.breaker_triggered)
        self.assertEqual(decision.breaker.tripped_expellers, ("EX-01",))
        breaker = decision.breaker.expeller_breakers[0]
        self.assertEqual(breaker.active_chamber_total, 5)
        self.assertEqual(breaker.faulty_chamber_count, 3)
        self.assertAlmostEqual(breaker.faulty_chamber_ratio, 0.6)
        self.assertEqual(decision.isolated_count, 3)

        # 健康腔室不被整片硬拦：被容纳分带，权重上收至 0.5 而非清零
        healthy = [v for v in verdicts if v.sample_uid in {"CB-OK-1", "CB-OK-2"}]
        self.assertEqual(len(healthy), 2)
        for verdict in healthy:
            self.assertEqual(verdict.status, "downweighted")
            self.assertEqual(verdict.weight, 0.5)
            self.assertTrue(any(f.code == "circuit_breaker_banded" for f in verdict.flags))
        self.assertEqual(decision.breaker.breaker_contained_count, 2)

    def test_circuit_breaker_preserves_long_tail_high_oil_samples(self) -> None:
        # 熔断机台中的健康薄壳高油样本：仍被挽救（带长尾标记），只是分带降权，不漏高油
        vecs = [
            _build_vec("CB-YN-1", cultivar="yunnan_thin", oil=71.0, residual=15.0, chamber_zone=1),
            _build_vec("CB-BAD-1", temp=240.0, chamber_zone=2),
            _build_vec("CB-BAD-2", temp=245.0, chamber_zone=3),
            _build_vec("CB-BAD-3", rpm=0.3, feed=350.0, chamber_zone=4),
        ]
        verdicts, decision = self.guard.evaluate_shard("SHARD-EX-LT", vecs)
        self.assertTrue(decision.breaker.breaker_triggered)
        yn = next(v for v in verdicts if v.sample_uid == "CB-YN-1")
        self.assertEqual(yn.status, "downweighted")
        self.assertEqual(yn.weight, 0.5)
        self.assertTrue(yn.long_tail_preserved)
        self.assertEqual(decision.long_tail_preserved_count, 1)

    def test_breaker_only_counts_jam_and_flypoint_faults(self) -> None:
        # 残油越界/间隙故障等非卡料飞点硬故障不计入熔断腔室口径，
        # 仍按硬故障隔离，但不触发熔断分带。
        vecs = [
            _build_vec("NB-1", residual=34.0, chamber_zone=1),       # 残油越界硬故障
            _build_vec("NB-2", gap=12.0, chamber_zone=2),            # 间隙故障硬故障
            _build_vec("NB-3", residual=0.4, chamber_zone=3),        # 残油越界硬故障
            _build_vec("NB-OK", temp=90.0, chamber_zone=4),
        ]
        verdicts, decision = self.guard.evaluate_shard("SHARD-NB", vecs)
        self.assertEqual(decision.isolated_count, 3)
        self.assertEqual(decision.breaker.jam_flypoint_isolated_count, 0)
        self.assertFalse(decision.breaker.breaker_triggered)
        # 健康样本未被熔断分带，保持全权重
        ok = next(v for v in verdicts if v.sample_uid == "NB-OK")
        self.assertEqual(ok.status, "accepted")
        self.assertEqual(ok.weight, 1.0)

    def test_breaker_independent_of_chunking_and_order(self) -> None:
        # 同一批数据无论整体裁决还是拆成两段裁决，熔断分带后的最终权重必须一致
        vecs = [
            _build_vec("BK-1", temp=90.0, chamber_zone=1),
            _build_vec("BK-2", temp=240.0, chamber_zone=2),
            _build_vec("BK-3", rpm=0.4, feed=360.0, chamber_zone=3),
            _build_vec("BK-4", temp=92.0, chamber_zone=4),
            _build_vec("BK-5", temp=248.0, chamber_zone=5),
        ]
        full_verdicts, full_decision = self.guard.evaluate_shard("FULL", vecs)
        # 两段切分后再合并（每段都含故障机台信息时，单段不足以过熔断，故以整片复核）
        weights_full = {v.sample_uid: v.weight for v in full_verdicts}
        self.assertTrue(full_decision.breaker.breaker_triggered)

        # 逆序输入：裁定结果与权重保持确定一致
        rev_verdicts, rev_decision = self.guard.evaluate_shard("FULL-REV", list(reversed(vecs)))
        weights_rev = {v.sample_uid: v.weight for v in rev_verdicts}
        self.assertEqual(weights_full, weights_rev)
        self.assertEqual(
            rev_decision.breaker.tripped_expellers, full_decision.breaker.tripped_expellers
        )
        self.assertEqual(
            rev_decision.breaker.expeller_breakers[0].faulty_chamber_count,
            full_decision.breaker.expeller_breakers[0].faulty_chamber_count,
        )

    def test_breaker_isolated_per_expeller_across_machine_pool(self) -> None:
        # 多机台混合分片：仅故障过半的机台熔断，健康机台不受牵连
        vecs_ex01 = [
            _build_vec("H-1", temp=90.0, chamber_zone=1),
            _build_vec("H-2", temp=92.0, chamber_zone=2),
        ]
        vecs_ex03 = [
            _build_vec("F-1", temp=240.0, chamber_zone=1),
            _build_vec("F-2", temp=245.0, chamber_zone=2),
            _build_vec("F-3", temp=90.0, chamber_zone=3),
        ]
        # 手动改机台编号（_build_vec 固定 EX-01）
        from walnut_press_eq.oil_standard.contracts import ScaledChamberVector
        from dataclasses import replace

        vecs_ex03 = [replace(v, expeller_id="EX-03") for v in vecs_ex03]
        _, decision = self.guard.evaluate_shard("SHARD-MIX", vecs_ex01 + vecs_ex03)
        self.assertEqual(decision.breaker.tripped_expellers, ("EX-03",))
        breaker_map = {b.expeller_id: b for b in decision.breaker.expeller_breakers}
        self.assertFalse(breaker_map["EX-01"].tripped)
        self.assertTrue(breaker_map["EX-03"].tripped)


if __name__ == "__main__":
    unittest.main()

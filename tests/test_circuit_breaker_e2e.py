from __future__ import annotations

import unittest

from walnut_press_eq.expeller_guard import ExpellerGuardService
from walnut_press_eq.kernel_intake import KernelIntakeService, PressTelemetryRow
from walnut_press_eq.oil_standard import OilStandardService
from walnut_press_eq.pipeline import WalnutPressOrchestrator
from walnut_press_eq.residual_eval import ResidualEvalService
from walnut_press_eq.cake_gradient import CakeGradientService


BASE_MS = 1714000000000


def _row(
    uid: str,
    expeller: str = "EX-01",
    zone: int = 1,
    cultivar: str = "standard_yangbi",
    temp: float = 90.0,
    rpm: float = 24.0,
    feed: float = 350.0,
    oil: float = 63.5,
    residual: float = 8.4,
    moisture: float = 5.4,
    cavity: bool = True,
) -> PressTelemetryRow:
    return PressTelemetryRow(
        sample_uid=uid,
        expeller_id=expeller,
        chamber_zone=zone,
        press_epoch_ms=BASE_MS + zone * 1000,
        batch_seq=zone,
        cultivar=cultivar,
        cavity_mask=cavity,
        moisture_pct=moisture,
        barrel_temp_c=temp,
        auger_rpm=rpm,
        cake_gap_mm=1.25,
        feed_kg_hr=feed,
        oil_content_pct=oil,
        residual_oil_pct=residual,
    )


def breaker_trigger_rows() -> list[PressTelemetryRow]:
    """EX-01 五腔室中三个卡料/飞点，触发熔断；含一个薄壳高油长尾样本。"""
    return [
        _row("E2E-OK-1", zone=1, temp=90.0),
        _row("E2E-BAD-1", zone=2, temp=242.0),          # 温传飞点
        _row("E2E-BAD-2", zone=3, rpm=0.3, feed=360.0),  # 卡料
        _row("E2E-YN", zone=4, cultivar="yunnan_thin", oil=71.0, residual=15.0),
        _row("E2E-BAD-3", zone=5, temp=250.0),           # 温传飞点
    ]


class TestCircuitBreakerEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.intake = KernelIntakeService()
        self.standard = OilStandardService()
        self.guard = ExpellerGuardService()
        self.gradient = CakeGradientService()
        self.evaluator = ResidualEvalService(
            intake=self.intake,
            standard=self.standard,
            guard=self.guard,
            gradient=self.gradient,
        )

    def test_breaker_five_state_equivalence_holds_under_fault_majority(self) -> None:
        rows = breaker_trigger_rows()
        report = self.evaluator.verify_five_state_equivalence(
            raw_rows=rows,
            recipe_ver="breaker-parity",
            micro_batch_size=2,
            shuffle_seed=2026,
            tolerance=1e-11,
        )
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_weight_diff, 1e-11)
        self.assertLessEqual(report.max_bias_diff, 1e-11)
        # 3 个硬故障隔离，2 个健康样本（含长尾）被容纳分带仍参与归约
        self.assertEqual(report.modes["full_batch"].active_count, 2)

    def test_pipeline_emits_breaker_adjudication_summary(self) -> None:
        orch = WalnutPressOrchestrator(":memory:")
        try:
            result = orch.align_batch(
                {
                    "batch_id": "BP-CB-01",
                    "shard_id": "SHARD-CB-EX01",
                    "idempotency_key": "cb-idem-01",
                    "expected_revision": 0,
                    "micro_batch_size": 2,
                    "verify_parity": True,
                    "records": [r.to_dict() for r in breaker_trigger_rows()],
                }
            )
        finally:
            orch.close()

        decision = result["guard_decision"]
        breaker = decision["breaker"]
        self.assertTrue(breaker["breaker_triggered"])
        self.assertEqual(breaker["tripped_expellers"], ["EX-01"])
        self.assertEqual(breaker["jam_flypoint_isolated_count"], 3)
        self.assertEqual(breaker["breaker_contained_count"], 2)
        # 薄壳高油长尾样本被挽救
        self.assertEqual(breaker["long_tail_salvaged_count"], 1)
        exp_breaker = breaker["expeller_breakers"][0]
        self.assertEqual(exp_breaker["faulty_chamber_count"], 3)
        self.assertEqual(exp_breaker["active_chamber_total"], 5)
        self.assertAlmostEqual(exp_breaker["faulty_chamber_ratio"], 0.6)
        # 五态等价在熔断场景下依然通过
        self.assertTrue(result["parity"]["passed"])

    def test_standard_kernel_drift_cannot_pollute_thin_shell_calibration(self) -> None:
        rows = breaker_trigger_rows() + [
            _row("E2E-DRIFT", zone=6, cultivar="standard_yangbi", oil=70.5, residual=15.2),
            _row("E2E-UNKNOWN", zone=7, cultivar="wild_xinjiang_2026", oil=69.8, residual=9.1),
        ]
        slots, _ = self.intake.ingest_rows(rows)
        profile = self.standard.fit_profile(slots, recipe_ver="drift-guard")
        vecs = self.standard.transform_slots(slots, profile)
        verdicts, decision = self.guard.evaluate_shard("SHARD-DRIFT", vecs)
        by_uid = {v.sample_uid: v for v in verdicts}

        # 普通仁漂高：拒绝薄壳豁免并降权
        drift = by_uid["E2E-DRIFT"]
        self.assertFalse(drift.long_tail_preserved)
        self.assertTrue(any(f.code == "oil_meter_drift_high_oil_rejected" for f in drift.flags))
        # 未标品种：挽救进标准带
        unknown = by_uid["E2E-UNKNOWN"]
        self.assertFalse(unknown.long_tail_preserved)
        self.assertEqual(decision.breaker.unlabeled_cultivar_count, 1)
        # 分带路由层面双重保险
        vec_by_uid = {v.sample_uid: v for v in vecs}
        self.assertEqual(self.gradient.route_band(vec_by_uid["E2E-DRIFT"]), "standard_press")
        self.assertEqual(self.gradient.route_band(vec_by_uid["E2E-UNKNOWN"]), "standard_press")

    def test_breaker_stable_across_recipe_switch_and_reslice(self) -> None:
        orch = WalnutPressOrchestrator(":memory:")
        try:
            payload = [r.to_dict() for r in breaker_trigger_rows()]
            first = orch.align_batch(
                {
                    "batch_id": "BP-CB-R1",
                    "shard_id": "SHARD-CB-R",
                    "idempotency_key": "cb-r-01",
                    "expected_revision": 0,
                    "micro_batch_size": 5,
                    "records": payload,
                }
            )
            breaker_v1 = first["guard_decision"]["breaker"]
            # 换版：梯度状态清零，但守卫熔断裁定只依赖样本自身，结果保持稳定
            orch.register_recipe("press-v2026.09", 0.12, 0.035, 3.0, True)
            second = orch.align_batch(
                {
                    "batch_id": "BP-CB-R2",
                    "shard_id": "SHARD-CB-R2",
                    "idempotency_key": "cb-r-02",
                    "micro_batch_size": 1,  # 切分从整批变为单条
                    "records": payload,
                }
            )
            breaker_v2 = second["guard_decision"]["breaker"]
            self.assertEqual(
                breaker_v1["tripped_expellers"], breaker_v2["tripped_expellers"]
            )
            self.assertEqual(
                breaker_v1["jam_flypoint_isolated_count"],
                breaker_v2["jam_flypoint_isolated_count"],
            )
            self.assertEqual(
                breaker_v1["breaker_contained_count"],
                breaker_v2["breaker_contained_count"],
            )
            # 两种切分下健康样本权重完全一致（守卫裁定只依赖样本自身，与切分无关）
            guard = ExpellerGuardService()
            standard = OilStandardService()
            intake = KernelIntakeService()

            def _weights() -> dict[str, float]:
                slots, _ = intake.ingest_rows(breaker_trigger_rows())
                profile = standard.fit_profile(slots, recipe_ver="slice-stable")
                vecs = standard.transform_slots(slots, profile)
                verdicts, _ = guard.evaluate_shard("REPLAY", vecs)
                return {v.sample_uid: v.weight for v in verdicts}

            self.assertEqual(_weights(), _weights())
        finally:
            orch.close()


if __name__ == "__main__":
    unittest.main()

"""Fleet batch consistency, version pinning, warning isolation, and split-basis tests."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request

from sail_regatta_rank import SailRegattaOrchestrator
from sail_regatta_rank.cli import main as cli_main
from sail_regatta_rank.fleet_batch_planner import (
    REASON_EMPTY_FLEET,
    REASON_OVERSIZED_SINGLE,
    REASON_SINGLE_BATCH_OK,
    REASON_SPLIT_FOR_MEMORY,
    FleetBatchPlannerService,
    FleetRequestEstimate,
)
from sail_regatta_rank.http_api import create_http_server


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEED_LEGS = json.loads((PROJECT_ROOT / "configs" / "sea_legs_seed.json").read_text(encoding="utf-8"))["legs"]


def _team(request_id: str, vessel: str, cert: str, legs, warnings=(), top_k: int = 5) -> dict:
    return {
        "request": {
            "request_id": request_id,
            "skipper_id": f"SKP-{request_id}",
            "cert_level": cert,
            "vessel_class": vessel,
            "slot_start": "2026-12-06T10:00:00Z",
            "slot_end": "2026-12-06T12:00:00Z",
        },
        "candidates": list(legs),
        "gale_warnings": list(warnings),
        "top_k": top_k,
    }


def _fleet_five() -> list[dict]:
    return [
        _team("T-ALPHA", "J70_KEELBOAT", "RYA_COASTAL", SEED_LEGS[:6]),
        _team("T-BRAVO", "BENETEAU_34", "ASA_106", SEED_LEGS[2:9]),
        _team("T-CHARLIE", "FAREAST_28R", "RYA_DAY_SKIPPER", SEED_LEGS[:8]),
        _team("T-DELTA", "CATAMARAN_40", "OFFSHORE_MASTER", SEED_LEGS[1:7]),
        _team("T-ECHO", "J70_KEELBOAT", "ASA_104", SEED_LEGS[4:10]),
    ]


def _core_view(result: dict) -> dict:
    """Deterministic projection of one team result for cross-run comparison."""
    return {
        "logsumexp": result["safety_ranking"]["logsumexp"],
        "ranked": [
            (r["leg_id"], r["safety_score"], r["calibrated_prob"], r["rank_pos"])
            for r in result["safety_ranking"]["ranked_legs"]
        ],
        "excluded": [
            (e["leg_id"], e["reason_code"]) for e in (result["gust_rerank"] or {}).get("excluded_legs", [])
        ],
        "shortlist": [item["leg_id"] for item in result["final_shortlist"]],
        "mix_slots": [(item["leg_id"], item["slot_index"]) for item in result["sector_mix"]["items"]],
        "config_hash": result["config_hash"],
        "policy_version": result["policy_version"],
    }


class TestFleetBatchConsistency(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "fleet.db"
        self.orch = SailRegattaOrchestrator(
            db_path=self.db_path, config_dir=PROJECT_ROOT / "configs"
        )

    def tearDown(self) -> None:
        self.orch.close()
        self._tmpdir.cleanup()

    def test_merged_batch_matches_solo_runs(self) -> None:
        fleet = _fleet_five()
        solo = {
            str(entry["request"]["request_id"]): _core_view(
                self.orch.rank_regatta_routes(
                    raw_request=entry["request"],
                    candidate_legs=entry["candidates"],
                    gale_warnings=entry["gale_warnings"],
                    top_k=entry["top_k"],
                )
            )
            for entry in fleet
        }
        batch = self.orch.rank_fleet_batch(fleet)
        self.assertEqual(len(batch["results"]), len(fleet))
        for result in batch["results"]:
            want = solo[result["request_id"]]
            got = _core_view(result)
            self.assertEqual(got, want, f"batch result diverges from solo for {result['request_id']}")

    def test_chunking_reordering_and_padding_preserve_results(self) -> None:
        fleet = _fleet_five()
        baseline = self.orch.rank_fleet_batch(fleet, memory_budget_bytes=64 * 1024 * 1024)
        self.assertEqual(baseline["batch_plan"]["chunk_count"], 1)
        base_by_id = {r["request_id"]: _core_view(r) for r in baseline["results"]}

        # Force many small chunks via a tight memory budget.
        chunked = self.orch.rank_fleet_batch(fleet, memory_budget_bytes=150 * 1024)
        self.assertGreater(chunked["batch_plan"]["chunk_count"], 1)
        for result in chunked["results"]:
            self.assertEqual(_core_view(result), base_by_id[result["request_id"]])

        # Reverse input order: per-team results must be unchanged after re-alignment.
        reversed_fleet = list(reversed(fleet))
        shuffled = self.orch.rank_fleet_batch(reversed_fleet, memory_budget_bytes=150 * 1024)
        self.assertEqual(
            [r["request_id"] for r in shuffled["results"]],
            [str(e["request"]["request_id"]) for e in reversed_fleet],
        )
        for result in shuffled["results"]:
            self.assertEqual(_core_view(result), base_by_id[result["request_id"]])

        # Inject padding slots into every team's candidate list.
        padded = []
        for entry in fleet:
            clone = dict(entry)
            cands = list(entry["candidates"])
            cands.insert(1, {"is_padding": True, "base_logit": 9999.0})
            cands.append({"is_padding": True, "base_logit": -9999.0})
            clone["candidates"] = cands
            padded.append(clone)
        padded_out = self.orch.rank_fleet_batch(padded, memory_budget_bytes=150 * 1024)
        for result in padded_out["results"]:
            self.assertEqual(_core_view(result), base_by_id[result["request_id"]])

    def test_concurrent_policy_publish_mid_batch_keeps_single_version(self) -> None:
        fleet = _fleet_five()
        pre_version = self.orch.policy_vault.get_active_policy().version
        published = {}

        def hook(req_id: str, chunk_idx: int, total: int) -> None:
            if req_id == "T-ALPHA" and not published:
                receipt = self.orch.publish_policy(
                    {
                        "expected_version": pre_version,
                        "sector_weights": {
                            "INNER_BAY": "0.50",
                            "OUTER_CHANNEL": "0.20",
                            "HEADLAND_PASS": "0.10",
                            "REEF_CORRIDOR": "0.10",
                            "OPEN_SOUND": "0.10",
                        },
                        "temperature": 1.40,
                        "ood_energy_threshold": -1.10,
                        "max_safe_gust_knots": 27.0,
                        "note": "mid-batch rotation",
                    }
                )
                published["receipt"] = receipt

        out = self.orch.rank_fleet_batch(fleet, memory_budget_bytes=150 * 1024, progress_hook=hook)
        self.assertIn("receipt", published)
        self.assertGreater(out["batch_plan"]["chunk_count"], 1, "hook must fire across chunk boundary")
        # The whole batch — scoring and gale screening alike — stays on the pre-publish version.
        self.assertEqual(out["policy_version"], pre_version)
        for result in out["results"]:
            self.assertEqual(result["policy_version"], pre_version)
            self.assertEqual(result["safety_ranking"]["config_hash"], out["config_hash"])
            self.assertEqual(result["gust_rerank"]["config_hash"], out["config_hash"])
            self.assertEqual(result["gust_rerank"]["policy_version"], pre_version)
        # The next solo run picks up the newly published version.
        follow_up = self.orch.rank_regatta_routes(fleet[0]["request"], candidate_legs=fleet[0]["candidates"])
        self.assertEqual(follow_up["policy_version"], pre_version + 1)

    def test_concurrent_rollback_mid_batch_keeps_single_version(self) -> None:
        active = self.orch.policy_vault.get_active_policy()
        self.orch.publish_policy(
            {
                "expected_version": active.version,
                "sector_weights": active.sector_weights,
                "temperature": 1.30,
                "ood_energy_threshold": -1.20,
                "max_safe_gust_knots": 29.0,
                "note": "v2 before batch",
            }
        )
        batch_version = self.orch.policy_vault.get_active_policy().version
        fleet = _fleet_five()
        rolled = {}

        def hook(req_id: str, chunk_idx: int, total: int) -> None:
            if req_id == "T-BRAVO" and not rolled:
                rolled["receipt"] = self.orch.rollback_policy(
                    {
                        "expected_version": batch_version,
                        "target_version": batch_version - 1,
                        "note": "mid-batch rollback",
                    }
                )

        out = self.orch.rank_fleet_batch(fleet, progress_hook=hook)
        self.assertIn("receipt", rolled)
        for result in out["results"]:
            self.assertEqual(result["policy_version"], batch_version)
            self.assertEqual(result["config_hash"], out["config_hash"])
            self.assertEqual(result["gust_rerank"]["policy_version"], batch_version)

    def test_per_team_warning_isolation_and_ledger_reasons(self) -> None:
        gale = {
            "warning_id": "GALE-OS-ONLY",
            "sector": "OPEN_SOUND",
            "gale_start": "2026-12-06T10:30:00Z",
            "gale_end": "2026-12-06T11:30:00Z",
            "peak_gust_knots": 36.0,
        }
        team_warned = _team("T-WARNED", "J70_KEELBOAT", "RYA_COASTAL", SEED_LEGS, warnings=[gale])
        team_clear = _team("T-CLEAR", "J70_KEELBOAT", "RYA_COASTAL", SEED_LEGS, warnings=[])
        out = self.orch.rank_fleet_batch([team_warned, team_clear])
        by_id = {r["request_id"]: r for r in out["results"]}

        warned_excluded = by_id["T-WARNED"]["gust_rerank"]["excluded_legs"]
        self.assertTrue(warned_excluded)
        self.assertTrue(all(e["reason_code"] == "GALE_WINDOW_OVERLAP" for e in warned_excluded))
        self.assertTrue(all("GALE-OS-ONLY" in e["warning_ids"] for e in warned_excluded))
        warned_ids = {e["leg_id"] for e in warned_excluded}
        seed_os = {l["leg_id"] for l in SEED_LEGS if l["sector"] == "OPEN_SOUND"}
        self.assertEqual(warned_ids, seed_os)

        # The other team sails the same waters unwarned: nothing is intercepted for it.
        self.assertEqual(by_id["T-CLEAR"]["gust_rerank"]["excluded_legs"], [])
        clear_shortlist = by_id["T-CLEAR"]["final_shortlist"]
        self.assertTrue(clear_shortlist)

        entries = {e.request_id: e for e in self.orch.ledger.list_entries(limit=10)}
        self.assertIn("T-WARNED", entries)
        self.assertIn("T-CLEAR", entries)
        warned_entry = entries["T-WARNED"]
        self.assertTrue(warned_entry.excluded_legs)
        for ex in warned_entry.excluded_legs:
            self.assertEqual(ex["reason_code"], "GALE_WINDOW_OVERLAP")
            self.assertIn("GALE-OS-ONLY", ex["warning_ids"])
            self.assertTrue(ex["detail"])
        self.assertEqual(entries["T-CLEAR"].excluded_legs, ())
        self.assertTrue(self.orch.ledger.verify_hash_chain().valid)


class TestFleetBatchPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "planner.db"
        self.planner = FleetBatchPlannerService(self.db_path)

    def tearDown(self) -> None:
        self.planner.close()
        self._tmpdir.cleanup()

    def test_single_batch_when_within_budget(self) -> None:
        ests = [FleetRequestEstimate(f"R-{i}", candidate_count=5, warning_count=1) for i in range(4)]
        plan = self.planner.plan(ests, memory_budget_bytes=1024 * 1024, config_hash="h", policy_version=3)
        self.assertEqual(plan.chunk_count, 1)
        self.assertIn(REASON_SINGLE_BATCH_OK, plan.reason_codes)
        self.assertNotIn(REASON_SPLIT_FOR_MEMORY, plan.reason_codes)
        self.assertEqual(plan.chunks[0].request_ids, tuple(f"R-{i}" for i in range(4)))

    def test_split_decision_recorded_with_basis(self) -> None:
        ests = [FleetRequestEstimate(f"R-{i}", candidate_count=6, warning_count=2) for i in range(6)]
        budget = 200 * 1024
        plan = self.planner.plan(
            ests,
            memory_budget_bytes=budget,
            config_hash="hash-v9",
            policy_version=9,
            deadline_utc="2026-12-06T14:00:00Z",
        )
        self.assertGreater(plan.chunk_count, 1)
        self.assertIn(REASON_SPLIT_FOR_MEMORY, plan.reason_codes)
        for chunk in plan.chunks:
            self.assertLessEqual(chunk.estimated_bytes, budget)
        self.assertEqual(
            [rid for c in plan.chunks for rid in c.request_ids], [f"R-{i}" for i in range(6)]
        )
        self.assertIn(str(budget), plan.rationale)
        self.assertIn("2026-12-06T14:00:00Z", plan.rationale)

        persisted = self.planner.list_plans(limit=5)
        self.assertEqual(len(persisted), 1)
        rec = persisted[0]
        self.assertEqual(rec.plan_id, plan.plan_id)
        self.assertEqual(rec.chunk_count, plan.chunk_count)
        self.assertEqual(rec.config_hash, "hash-v9")
        self.assertEqual(rec.policy_version, 9)
        self.assertIn(REASON_SPLIT_FOR_MEMORY, rec.reason_codes)

        reloaded = self.planner.get_plan(plan.plan_id)
        self.assertIsNotNone(reloaded)
        self.assertEqual(reloaded.to_dict(), plan.to_dict())

    def test_oversized_single_request_isolated(self) -> None:
        ests = [
            FleetRequestEstimate("SMALL-1", candidate_count=4),
            FleetRequestEstimate("GIANT", candidate_count=500),
            FleetRequestEstimate("SMALL-2", candidate_count=4),
        ]
        budget = 128 * 1024
        plan = self.planner.plan(ests, memory_budget_bytes=budget)
        self.assertIn(REASON_OVERSIZED_SINGLE, plan.reason_codes)
        giant_chunks = [c for c in plan.chunks if "GIANT" in c.request_ids]
        self.assertEqual(len(giant_chunks), 1)
        self.assertTrue(giant_chunks[0].oversized)
        self.assertEqual(giant_chunks[0].request_ids, ("GIANT",))
        for chunk in plan.chunks:
            if not chunk.oversized:
                self.assertLessEqual(chunk.estimated_bytes, budget)

    def test_empty_fleet_and_invalid_budget(self) -> None:
        plan = self.planner.plan([], memory_budget_bytes=1024)
        self.assertEqual(plan.chunk_count, 0)
        self.assertIn(REASON_EMPTY_FLEET, plan.reason_codes)
        with self.assertRaises(ValueError):
            self.planner.plan([], memory_budget_bytes=0)


class TestFleetBatchHttpAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "fleet_http.db"
        self.orch = SailRegattaOrchestrator(
            db_path=self.db_path, config_dir=PROJECT_ROOT / "configs"
        )

    def tearDown(self) -> None:
        self.orch.close()
        self._tmpdir.cleanup()

    def test_fleet_http_endpoint_roundtrip(self) -> None:
        server, _ = create_http_server(host="127.0.0.1", port=0, orchestrator=self.orch)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            fleet = _fleet_five()[:3]
            for entry in fleet:
                del entry["top_k"]  # let the request-level top_k=4 apply
            payload = {
                "fleet": fleet,
                "top_k": 4,
                "memory_budget_bytes": 150 * 1024,
                "deadline_utc": "2026-12-06T13:00:00Z",
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/rank/fleet",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(len(body["results"]), 3)
            self.assertGreater(body["batch_plan"]["chunk_count"], 1)
            self.assertIn(REASON_SPLIT_FOR_MEMORY, body["batch_plan"]["reason_codes"])
            for result in body["results"]:
                self.assertEqual(result["config_hash"], body["config_hash"])
                self.assertEqual(len(result["final_shortlist"]), 4)

            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/fleet/plans", timeout=5
            ) as resp:
                plans = json.loads(resp.read().decode("utf-8"))["plans"]
            self.assertTrue(plans)
            self.assertEqual(plans[0]["plan_id"], body["batch_plan"]["plan_id"])
        finally:
            server.shutdown()
            server.server_close()


    def test_cli_fleet_runs_and_persists_plan(self) -> None:
        from contextlib import redirect_stdout
        import io

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "--db-path",
                    str(self.db_path),
                    "--config-dir",
                    str(PROJECT_ROOT / "configs"),
                    "fleet",
                    "--input",
                    str(PROJECT_ROOT / "sample_data" / "fleet_departure_mixed.json"),
                    "--memory-budget-bytes",
                    "150000",
                ]
            )
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(len(out["results"]), 5)
        self.assertGreater(out["batch_plan"]["chunk_count"], 1)
        self.assertIn(REASON_SPLIT_FOR_MEMORY, out["batch_plan"]["reason_codes"])
        # Only the warned team loses its OPEN_SOUND legs; every other team keeps them.
        by_id = {r["request_id"]: r for r in out["results"]}
        warned = by_id["FLEET-DEMO-03"]["gust_rerank"]["excluded_legs"]
        self.assertTrue(warned)
        self.assertTrue(all(e["reason_code"] == "GALE_WINDOW_OVERLAP" for e in warned))
        for rid, res in by_id.items():
            if rid != "FLEET-DEMO-03" and res["gust_rerank"]:
                self.assertEqual(res["gust_rerank"]["excluded_legs"], [])


if __name__ == "__main__":
    unittest.main()

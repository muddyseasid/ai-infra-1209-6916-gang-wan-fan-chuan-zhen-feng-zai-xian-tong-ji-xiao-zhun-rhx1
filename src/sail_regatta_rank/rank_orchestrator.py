"""End-to-end orchestration pipeline connecting all eight regatta ranking subsystems."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any, Callable, Sequence

from .fleet_batch_planner import (
    FleetBatchPlan,
    FleetBatchPlannerService,
    FleetRequestEstimate,
)
from .gust_window_rerank import (
    GaleWarningWindow,
    GustRerankCandidate,
    GustWindowRerankService,
    RegattaTimeDecayConfig,
)
from .leg_safety_ranker import (
    LegCandidateInput,
    LegSafetyRankerService,
    RankerCalibrationConfig,
)
from .regatta_eval_suite import EvalQueryCase, RegattaEvalSuiteService
from .regatta_policy_vault import (
    PolicyMutationReceipt,
    PolicyPublishRequest,
    PolicyRollbackRequest,
    RegattaPolicySnapshot,
    RegattaPolicyVaultService,
    StalePolicyVersionError,
)
from .sail_rank_ledger import SailRankLedgerService
from .sector_div_mixer import SectorDivMixerService, SectorMixInput, SectorQuotaSpec
from .skipper_ctx_prep import SkipperContextPrepService, SkipperRouteRequest
from .sqlite_store import SqliteWalStore
from .swell_welford_norm import SeaLegTelemetry, SwellWelfordNormService


DEFAULT_FLEET_MEMORY_BUDGET_BYTES = 64 * 1024 * 1024


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class SailRegattaOrchestrator:
    """Coordinates skipper cleaning, Welford norm, safety ranking, gust rerank, and sector mixing."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        config_dir: str | Path | None = None,
        fleet_memory_budget_bytes: int = DEFAULT_FLEET_MEMORY_BUDGET_BYTES,
    ) -> None:
        self._project_root = _default_project_root()
        self._config_dir = Path(config_dir) if config_dir else self._project_root / "configs"
        self._db_path = str(db_path)
        if fleet_memory_budget_bytes <= 0:
            raise ValueError("fleet_memory_budget_bytes must be positive")
        self._fleet_memory_budget_bytes = int(fleet_memory_budget_bytes)
        # Guards policy snapshot reads against concurrent publish/rollback so that one
        # batch always scores and screens gale windows under a single effective version.
        self._config_lock = threading.RLock()

        self.store = SqliteWalStore(self._db_path)
        self.skipper_prep = SkipperContextPrepService()
        self.welford_norm = SwellWelfordNormService()
        self.safety_ranker = LegSafetyRankerService()
        self.sector_mixer = SectorDivMixerService(window_size=3, max_in_window=1)
        self.gust_rerank = GustWindowRerankService()
        self.policy_vault = RegattaPolicyVaultService(self._db_path)
        self.ledger = SailRankLedgerService(self._db_path)
        self.eval_suite = RegattaEvalSuiteService()
        self.fleet_planner = FleetBatchPlannerService(self._db_path)

        # Subscribe downstream caches to policy version/config_hash rotation broadcasts.
        self.policy_vault.register_subscriber("leg_safety_ranker", self.safety_ranker)
        self.policy_vault.register_subscriber("gust_window_rerank", self.gust_rerank)
        self.policy_vault.register_subscriber("sail_rank_ledger", self.ledger)

        seed_policy = self._load_json_if_exists(self._config_dir / "regatta_policy.json")
        active = self.policy_vault.seed_if_empty(seed_policy)
        self._sync_downstream_configs(active)

        seed_catalog = self._load_json_if_exists(self._config_dir / "sea_legs_seed.json")
        self._default_legs: list[dict[str, Any]] = (
            list(seed_catalog.get("legs", [])) if isinstance(seed_catalog, dict) else []
        )

    @staticmethod
    def _load_json_if_exists(path: Path) -> Any:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def _sync_downstream_configs(self, snap: RegattaPolicySnapshot) -> None:
        self.safety_ranker.update_config(
            RankerCalibrationConfig(
                config_hash=snap.config_hash,
                policy_version=snap.version,
                temperature=snap.temperature,
                ood_energy_threshold=snap.ood_energy_threshold,
                max_safe_gust_knots=snap.max_safe_gust_knots,
                max_safe_swell_m=snap.max_safe_swell_m,
            )
        )
        self.gust_rerank.update_config(
            RegattaTimeDecayConfig(
                config_hash=snap.config_hash,
                policy_version=snap.version,
                half_life_hours=snap.half_life_hours,
                prime_breeze_boost=snap.prime_breeze_boost,
                max_safe_gust_knots=snap.max_safe_gust_knots,
            )
        )
        if self.ledger.active_config_hash != snap.config_hash:
            self.ledger.invalidate_cache(snap.config_hash, snap.version)

    @staticmethod
    def _configs_from_snapshot(
        snap: RegattaPolicySnapshot,
    ) -> tuple[RankerCalibrationConfig, RegattaTimeDecayConfig]:
        """Build immutable per-run configs pinned to one policy snapshot."""
        ranker_cfg = RankerCalibrationConfig(
            config_hash=snap.config_hash,
            policy_version=snap.version,
            temperature=snap.temperature,
            ood_energy_threshold=snap.ood_energy_threshold,
            max_safe_gust_knots=snap.max_safe_gust_knots,
            max_safe_swell_m=snap.max_safe_swell_m,
        )
        gust_cfg = RegattaTimeDecayConfig(
            config_hash=snap.config_hash,
            policy_version=snap.version,
            half_life_hours=snap.half_life_hours,
            prime_breeze_boost=snap.prime_breeze_boost,
            max_safe_gust_knots=snap.max_safe_gust_knots,
        )
        return ranker_cfg, gust_cfg

    def _snapshot_configs(
        self,
    ) -> tuple[RegattaPolicySnapshot, RankerCalibrationConfig, RegattaTimeDecayConfig]:
        """Atomically read the active policy and derive pinned configs for one run/batch."""
        with self._config_lock:
            active_policy = self.policy_vault.get_active_policy()
            self._sync_downstream_configs(active_policy)
            ranker_cfg, gust_cfg = self._configs_from_snapshot(active_policy)
        return active_policy, ranker_cfg, gust_cfg

    def close(self) -> None:
        self.policy_vault.close()
        self.ledger.close()
        self.fleet_planner.close()
        self.store.close()

    def rank_regatta_routes(
        self,
        raw_request: dict[str, Any],
        candidate_legs: Sequence[dict[str, Any]] | None = None,
        gale_warnings: Sequence[dict[str, Any]] = (),
        top_k: int = 5,
        persist_ledger: bool = True,
    ) -> dict[str, Any]:
        """Run full 6-stage ranking + gust filtering + sector mixing + ledger persistence."""
        active_policy, ranker_cfg, gust_cfg = self._snapshot_configs()
        return self._rank_one_core(
            raw_request=raw_request,
            candidate_legs=candidate_legs,
            gale_warnings=gale_warnings,
            top_k=top_k,
            persist_ledger=persist_ledger,
            active_policy=active_policy,
            ranker_cfg=ranker_cfg,
            gust_cfg=gust_cfg,
        )

    def _rank_one_core(
        self,
        raw_request: dict[str, Any],
        candidate_legs: Sequence[dict[str, Any]] | None,
        gale_warnings: Sequence[dict[str, Any]],
        top_k: int,
        persist_ledger: bool,
        active_policy: RegattaPolicySnapshot,
        ranker_cfg: RankerCalibrationConfig,
        gust_cfg: RegattaTimeDecayConfig,
    ) -> dict[str, Any]:
        """Score one team under pinned configs; shared by solo and fleet batch paths."""
        req_obj = SkipperRouteRequest.from_dict(raw_request)
        prep = self.skipper_prep.prepare(req_obj)

        raw_legs = list(candidate_legs) if candidate_legs is not None else list(self._default_legs)
        # Padding slots carry no telemetry: keep them out of Welford statistics entirely
        # so padded batches normalize identically to unpadded solo runs.
        telemetry_items = [
            SeaLegTelemetry.from_dict(item) for item in raw_legs if not item.get("is_padding")
        ]
        norm_report = self.welford_norm.normalize_batch(telemetry_items)
        norm_by_id = {item.leg_id: item for item in norm_report.normalized_legs}

        ranker_inputs: list[LegCandidateInput] = []
        raw_by_id: dict[str, dict[str, Any]] = {}
        for item in raw_legs:
            if item.get("is_padding"):
                ranker_inputs.append(LegCandidateInput.padding_slot(len(ranker_inputs)))
                continue
            lid = str(item["leg_id"])
            raw_by_id[lid] = item
            nf = norm_by_id[lid]
            ranker_inputs.append(
                LegCandidateInput(
                    leg_id=lid,
                    sector=str(item.get("sector", "INNER_BAY")),
                    base_logit=float(item.get("base_logit", item.get("base_safety_logit", 2.5))),
                    sea_state_index=nf.sea_state_index,
                    gust_knots=float(item.get("gust_knots", 14.0)),
                    swell_height_m=float(item.get("swell_height_m", 0.8)),
                    min_depth_m=float(item.get("min_depth_m", 3.0)),
                    vessel_draft_m=prep.draft_m,
                    vessel_class=prep.vessel_class,
                    cert_rank=prep.cert_rank,
                    min_cert_rank=int(item.get("min_cert_rank", 1)),
                    buoy_visibility=float(item.get("buoy_visibility", 0.9)),
                    is_padding=False,
                )
            )

        safety_res = self.safety_ranker.score_request(
            prep.request_id, ranker_inputs, config_override=ranker_cfg
        )

        if safety_res.ood.ood_rejected:
            ledger_entry = None
            if persist_ledger:
                ledger_entry = self.ledger.append_decision(
                    request_id=prep.request_id,
                    skipper_id=prep.skipper_id,
                    config_hash=active_policy.config_hash,
                    policy_version=active_policy.version,
                    selected_leg_ids=(),
                    excluded_legs=(),
                    ood_rejected=True,
                    ood_reasons=safety_res.ood.reasons,
                    quota_summary={},
                )
            return {
                "request_id": prep.request_id,
                "config_hash": active_policy.config_hash,
                "policy_version": active_policy.version,
                "skipper_context": prep.to_dict(),
                "welford_diagnostics": list(norm_report.diagnostics),
                "safety_ranking": safety_res.to_dict(),
                "gust_rerank": None,
                "sector_mix": None,
                "final_shortlist": [],
                "ood_rejected": True,
                "ledger_entry": ledger_entry.to_dict() if ledger_entry else None,
            }

        gust_candidates = [
            GustRerankCandidate(
                leg_id=rl.leg_id,
                sector=rl.sector,
                safety_score=rl.safety_score,
                gust_knots=float(raw_by_id[rl.leg_id].get("gust_knots", 14.0)),
                forecast_updated_at=str(
                    raw_by_id[rl.leg_id].get("forecast_updated_at", "2026-12-06T07:30:00Z")
                ),
                metadata={
                    "name": raw_by_id[rl.leg_id].get("name", rl.leg_id),
                    "calibrated_prob": rl.calibrated_prob,
                    "raw_logit": rl.raw_logit,
                },
            )
            for rl in safety_res.ranked_legs
        ]
        warning_objs = [GaleWarningWindow.from_dict(w) for w in gale_warnings]
        gust_res = self.gust_rerank.rerank(
            candidates=gust_candidates,
            warnings=warning_objs,
            slot_start=prep.slot_start_utc,
            slot_end=prep.slot_end_utc,
            skipper_max_gust_knots=prep.max_gust_knots,
            config_override=gust_cfg,
        )

        # Boost preferred sectors slightly before sliding-window diversification.
        pref_set = set(prep.preferred_sectors)
        mix_inputs = [
            SectorMixInput(
                leg_id=gl.leg_id,
                sector=gl.sector,
                score=gl.reranked_score + (0.05 if gl.sector in pref_set else 0.0),
                metadata={
                    "decay_weight": gl.decay_weight,
                    "breeze_bonus": gl.breeze_bonus,
                    "forecast_age_hours": gl.forecast_age_hours,
                    **gl.metadata,
                },
            )
            for gl in gust_res.reranked_legs
        ]
        quota_specs = [
            SectorQuotaSpec.from_raw(sec, weight)
            for sec, weight in sorted(active_policy.sector_weights.items())
        ]
        mix_res = self.sector_mixer.mix_routes(mix_inputs, quota_specs, top_k=top_k)

        selected_ids = [item.leg_id for item in mix_res.items]
        excluded_dicts = [ex.to_dict() for ex in gust_res.excluded_legs]
        ledger_entry = None
        if persist_ledger:
            ledger_entry = self.ledger.append_decision(
                request_id=prep.request_id,
                skipper_id=prep.skipper_id,
                config_hash=active_policy.config_hash,
                policy_version=active_policy.version,
                selected_leg_ids=selected_ids,
                excluded_legs=excluded_dicts,
                ood_rejected=False,
                ood_reasons=(),
                quota_summary=mix_res.actual_counts,
            )

        return {
            "request_id": prep.request_id,
            "config_hash": active_policy.config_hash,
            "policy_version": active_policy.version,
            "skipper_context": prep.to_dict(),
            "welford_diagnostics": list(norm_report.diagnostics),
            "safety_ranking": safety_res.to_dict(),
            "gust_rerank": gust_res.to_dict(),
            "sector_mix": mix_res.to_dict(),
            "final_shortlist": [item.to_dict() for item in mix_res.items],
            "ood_rejected": False,
            "ledger_entry": ledger_entry.to_dict() if ledger_entry else None,
        }

    def rank_batch_routes(
        self, batch_payloads: Sequence[dict[str, Any]]
    ) -> dict[str, Any]:
        """Run batch-invariant safety ranking over heterogeneous padded candidate sets."""
        active_policy, ranker_cfg, _ = self._snapshot_configs()

        batch_inputs: list[tuple[str, list[LegCandidateInput]]] = []
        for idx, entry in enumerate(batch_payloads):
            req_id = str(entry.get("request_id") or f"BATCH-{idx + 1}")
            vessel = str(entry.get("vessel_class") or "J70_KEELBOAT")
            draft = float(entry.get("draft_m", 1.45))
            cert_rank = int(entry.get("cert_rank", 2))
            cands: list[LegCandidateInput] = []
            for slot_idx, item in enumerate(entry.get("candidates", [])):
                if item.get("is_padding"):
                    cands.append(
                        LegCandidateInput.padding_slot(
                            slot_idx, float(item.get("base_logit", 9999.0))
                        )
                    )
                else:
                    cands.append(
                        LegCandidateInput(
                            leg_id=str(item["leg_id"]),
                            sector=str(item.get("sector", "INNER_BAY")),
                            base_logit=float(item.get("base_logit", item.get("base_safety_logit", 2.5))),
                            sea_state_index=float(item.get("sea_state_index", 0.0)),
                            gust_knots=float(item.get("gust_knots", 14.0)),
                            swell_height_m=float(item.get("swell_height_m", 0.8)),
                            min_depth_m=float(item.get("min_depth_m", 3.5)),
                            vessel_draft_m=draft,
                            vessel_class=vessel,
                            cert_rank=cert_rank,
                            min_cert_rank=int(item.get("min_cert_rank", 1)),
                            buoy_visibility=float(item.get("buoy_visibility", 0.9)),
                            is_padding=False,
                        )
                    )
            batch_inputs.append((req_id, cands))

        return self.safety_ranker.score_batch(batch_inputs, config_override=ranker_cfg).to_dict()

    def rank_fleet_batch(
        self,
        fleet_payloads: Sequence[dict[str, Any]],
        top_k: int = 5,
        memory_budget_bytes: int | None = None,
        deadline_utc: str | None = None,
        persist_ledger: bool = True,
        progress_hook: Callable[[str, int, int], None] | None = None,
    ) -> dict[str, Any]:
        """Rank a whole fleet with one pinned policy version and memory-bounded chunking.

        Every team runs the exact same 6-stage pipeline as ``rank_regatta_routes`` under
        the policy snapshot captured at batch start, so merged-batch scores and sector
        ordering match solo trial runs regardless of chunking, input order, padding, or
        concurrent policy publish/rollback. Each team's gale warnings only screen that
        team's own legs, and every interception reason is written to the ledger.
        """
        budget = int(memory_budget_bytes or self._fleet_memory_budget_bytes)
        active_policy, ranker_cfg, gust_cfg = self._snapshot_configs()

        # Assign stable unique ids (input order) so duplicate or missing request ids in
        # the payload cannot collapse distinct teams in the plan or the result map.
        input_ids: list[str] = []
        seen_ids: set[str] = set()
        for idx, entry in enumerate(fleet_payloads):
            raw_req = entry.get("request") or entry
            base_id = str(raw_req.get("request_id") or f"FLEET-{idx + 1}")
            req_id = base_id
            suffix = 2
            while req_id in seen_ids:
                req_id = f"{base_id}#{suffix}"
                suffix += 1
            seen_ids.add(req_id)
            input_ids.append(req_id)

        estimates = [
            FleetRequestEstimate(
                request_id=input_ids[idx],
                candidate_count=len(entry.get("candidates") or ()),
                warning_count=len(entry.get("gale_warnings") or ()),
            )
            for idx, entry in enumerate(fleet_payloads)
        ]
        plan: FleetBatchPlan = self.fleet_planner.plan(
            estimates,
            memory_budget_bytes=budget,
            config_hash=active_policy.config_hash,
            policy_version=active_policy.version,
            deadline_utc=deadline_utc,
        )

        entry_by_id = {input_ids[idx]: entry for idx, entry in enumerate(fleet_payloads)}

        results_by_id: dict[str, dict[str, Any]] = {}
        total_chunks = max(1, plan.chunk_count)
        for chunk in plan.chunks:
            # Process one memory-bounded chunk at a time; per-chunk intermediates are
            # released before the next chunk starts, bounding peak memory by the plan.
            for req_id in chunk.request_ids:
                entry = entry_by_id[req_id]
                raw_request = dict(entry.get("request") or entry)
                raw_request.setdefault("request_id", req_id)
                outcome = self._rank_one_core(
                    raw_request=raw_request,
                    candidate_legs=entry.get("candidates"),
                    gale_warnings=entry.get("gale_warnings") or (),
                    top_k=int(entry.get("top_k", top_k)),
                    persist_ledger=persist_ledger,
                    active_policy=active_policy,
                    ranker_cfg=ranker_cfg,
                    gust_cfg=gust_cfg,
                )
                results_by_id[req_id] = outcome
                if progress_hook is not None:
                    progress_hook(req_id, chunk.chunk_index, total_chunks)

        return {
            "config_hash": active_policy.config_hash,
            "policy_version": active_policy.version,
            "batch_plan": plan.to_dict(),
            "results": [results_by_id[req_id] for req_id in input_ids],
        }

    def publish_policy(self, payload: dict[str, Any]) -> PolicyMutationReceipt:
        req = PolicyPublishRequest(
            expected_version=int(payload["expected_version"]),
            sector_weights=dict(payload["sector_weights"]),
            temperature=float(payload["temperature"]),
            ood_energy_threshold=float(payload["ood_energy_threshold"]),
            max_safe_gust_knots=float(payload["max_safe_gust_knots"]),
            max_safe_swell_m=float(payload.get("max_safe_swell_m", 2.6)),
            half_life_hours=float(payload.get("half_life_hours", 4.0)),
            prime_breeze_boost=float(payload.get("prime_breeze_boost", 0.18)),
            effective_from=str(payload.get("effective_from", "2026-12-06T00:00:00Z")),
            author=str(payload.get("author", "ops_admin")),
            note=str(payload.get("note", "policy update")),
        )
        with self._config_lock:
            receipt = self.policy_vault.publish_policy(req)
            self._sync_downstream_configs(receipt.snapshot)
        return receipt

    def rollback_policy(self, payload: dict[str, Any]) -> PolicyMutationReceipt:
        req = PolicyRollbackRequest(
            expected_version=int(payload["expected_version"]),
            target_version=int(payload["target_version"]),
            author=str(payload.get("author", "ops_admin")),
            note=str(payload.get("note", "rollback")),
        )
        with self._config_lock:
            receipt = self.policy_vault.rollback_to(req)
            self._sync_downstream_configs(receipt.snapshot)
        return receipt

    def evaluate_offline(self, raw_cases: Sequence[dict[str, Any]], k: int = 5) -> dict[str, Any]:
        cases = [EvalQueryCase.from_dict(item) for item in raw_cases]
        summary = self.eval_suite.evaluate_suite(cases, k=k).to_dict()
        active = self.policy_vault.get_active_policy()
        run_id = f"EVAL-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"
        self.store.save_eval_run(run_id, active.config_hash, summary)
        summary["run_id"] = run_id
        summary["config_hash"] = active.config_hash
        return summary

    def export_ledger(self, output_path: str | Path) -> dict[str, Any]:
        return self.ledger.export_json_atomic(output_path).to_dict()

    def run_demo(self, sample_dir: str | Path | None = None) -> dict[str, Any]:
        """Execute representative ranking, policy rotation, and evaluation flow."""
        sdir = Path(sample_dir) if sample_dir else self._project_root / "sample_data"
        requests_doc = self._load_json_if_exists(sdir / "skipper_requests_mixed.json") or {}
        gale_doc = self._load_json_if_exists(sdir / "gale_windows_dirty.json") or {}
        eval_doc = self._load_json_if_exists(sdir / "eval_regatta_edge.json") or {}

        reqs = requests_doc.get("requests", [])
        clean_req = reqs[0] if reqs else {
            "request_id": "DEMO-CLEAN-01",
            "skipper_id": "SKP-1001",
            "cert_level": "沿岸船长",
            "vessel_class": "博纳多34",
            "slot_start": "2026-12-06T10:00:00Z",
            "slot_end": "2026-12-06T12:00:00Z",
        }
        warnings = gale_doc.get("warnings", [])
        ranked = self.rank_regatta_routes(clean_req, gale_warnings=warnings, top_k=5)
        eval_summary = self.evaluate_offline(eval_doc.get("queries", []), k=5)
        chain_check = self.ledger.verify_hash_chain().to_dict()

        return {
            "mode": "demo",
            "active_policy": self.policy_vault.get_active_policy().to_dict(),
            "ranked_result": ranked,
            "eval_summary": eval_summary,
            "ledger_chain_verification": chain_check,
        }

    def run_degraded(self, sample_dir: str | Path | None = None) -> dict[str, Any]:
        """Execute degraded/dirty edge scenarios: OOD storm, zero-variance sea, stale lock, empty eval."""
        sdir = Path(sample_dir) if sample_dir else self._project_root / "sample_data"
        requests_doc = self._load_json_if_exists(sdir / "skipper_requests_mixed.json") or {}
        eval_doc = self._load_json_if_exists(sdir / "eval_regatta_edge.json") or {}

        reqs = requests_doc.get("requests", [])
        ood_req = next(
            (r for r in reqs if "OOD" in str(r.get("request_id", ""))),
            {
                "request_id": "DEG-OOD-01",
                "skipper_id": "SKP-9999",
                "cert_level": "未知",
                "vessel_class": "HYDROFOIL_PROTOTYPE_X",
                "draft_m": 2.4,
                "max_gust_knots": 42.0,
                "slot_start": "2026-12-06T18:00:00+08:00",
                "slot_end": "2026-12-06T20:00:00+08:00",
            },
        )

        # Scenario 1: OOD vessel + extreme gale storm legs.
        storm_legs = [
            {
                **leg,
                "gust_knots": 38.5,
                "swell_height_m": 3.4,
                "base_safety_logit": 0.05,
            }
            for leg in self._default_legs[:4]
        ]
        ood_outcome = self.rank_regatta_routes(ood_req, candidate_legs=storm_legs, top_k=3)

        # Scenario 2: Zero-variance flat calm sea state across all legs.
        flat_legs = [
            {
                "leg_id": f"FLAT-{i}",
                "sector": ["INNER_BAY", "OUTER_CHANNEL", "HEADLAND_PASS"][i % 3],
                "swell_height_m": 0.5,
                "gust_knots": 12.0,
                "distance_nm": 5.0,
                "tidal_drift_knots": 0.4,
                "depth_margin_m": 2.0,
                "base_safety_logit": 3.0 - 0.1 * i,
            }
            for i in range(6)
        ]
        flat_outcome = self.rank_regatta_routes(
            {
                "request_id": "DEG-ZEROVAR-02",
                "skipper_id": "SKP-2002",
                "cert_level": "日间船长",
                "vessel_class": "j70",
                "slot_start": "2026-12-06T12:00:00Z",
                "slot_end": "2026-12-06T14:00:00Z",
            },
            candidate_legs=flat_legs,
            top_k=4,
        )

        # Scenario 3: Stale optimistic lock rejection.
        active = self.policy_vault.get_active_policy()
        stale_error = ""
        try:
            self.publish_policy(
                {
                    "expected_version": active.version - 1 if active.version > 1 else 99,
                    "sector_weights": active.sector_weights,
                    "temperature": active.temperature,
                    "ood_energy_threshold": active.ood_energy_threshold,
                    "max_safe_gust_knots": active.max_safe_gust_knots,
                }
            )
        except StalePolicyVersionError as exc:
            stale_error = str(exc)

        # Scenario 4: Empty & zero-relevant evaluation cases.
        edge_queries = [
            q
            for q in eval_doc.get("queries", [])
            if not q.get("ranked_leg_ids") or not any(v > 0 for v in (q.get("relevance_by_leg") or {}).values())
        ]
        if not edge_queries:
            edge_queries = [
                {
                    "query_id": "EDGE-EMPTY",
                    "ranked_leg_ids": [],
                    "relevance_by_leg": {},
                    "sector_by_leg": {},
                },
                {
                    "query_id": "EDGE-ZEROREL",
                    "ranked_leg_ids": ["LEG-IB-101"],
                    "relevance_by_leg": {"LEG-IB-101": 0},
                    "sector_by_leg": {"LEG-IB-101": "INNER_BAY"},
                },
            ]
        edge_eval = self.evaluate_offline(edge_queries, k=5)

        return {
            "mode": "degraded",
            "ood_rejection": {
                "ood_rejected": ood_outcome["ood_rejected"],
                "reasons": ood_outcome["safety_ranking"]["ood"]["reasons"],
            },
            "zero_variance_welford": {
                "diagnostics": flat_outcome["welford_diagnostics"],
                "shortlist_count": len(flat_outcome["final_shortlist"]),
            },
            "stale_policy_conflict": stale_error,
            "edge_evaluation": edge_eval,
        }

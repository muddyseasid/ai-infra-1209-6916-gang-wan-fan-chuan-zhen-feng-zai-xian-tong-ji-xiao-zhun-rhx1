"""Memory-budget-aware fleet batch splitting planner with persisted decision basis."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Sequence

from .contracts import (
    REASON_EMPTY_FLEET,
    REASON_OVERSIZED_SINGLE,
    REASON_SINGLE_BATCH_OK,
    REASON_SPLIT_FOR_MEMORY,
    FleetBatchPlan,
    FleetBatchPlanRecord,
    FleetChunkPlan,
    FleetRequestEstimate,
    MemoryEstimationModel,
)


class FleetBatchPlannerService:
    """Decides when a merged fleet batch must be split so peak memory stays within budget.

    Merging the whole fleet into one batch is the fastest way to meet the departure
    deadline (one policy snapshot, one lock acquisition, shared fixed overhead), but the
    merged peak memory may exceed the duty machine's budget. The planner therefore packs
    teams sequentially into chunks whose estimated footprint fits the budget, and records
    the full basis of every decision for audit.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        model: MemoryEstimationModel | None = None,
    ) -> None:
        self._db_path = str(db_path)
        self._model = model or MemoryEstimationModel()
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS fleet_batch_plans (
                plan_id TEXT PRIMARY KEY,
                config_hash TEXT NOT NULL,
                policy_version INTEGER NOT NULL,
                fleet_size INTEGER NOT NULL,
                memory_budget_bytes INTEGER NOT NULL,
                estimated_total_bytes INTEGER NOT NULL,
                estimated_peak_chunk_bytes INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                reason_codes_json TEXT NOT NULL,
                deadline_utc TEXT,
                plan_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

    def close(self) -> None:
        self._conn.close()

    @property
    def model(self) -> MemoryEstimationModel:
        return self._model

    def plan(
        self,
        requests: Sequence[FleetRequestEstimate],
        memory_budget_bytes: int,
        config_hash: str = "",
        policy_version: int = 0,
        deadline_utc: str | None = None,
        persist: bool = True,
    ) -> FleetBatchPlan:
        """Split the fleet into memory-bounded chunks and record the decision basis."""
        if memory_budget_bytes <= 0:
            raise ValueError(f"memory_budget_bytes must be positive, got {memory_budget_bytes!r}")

        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        plan_id = f"PLAN-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"
        model = self._model

        per_team = [
            (est.request_id, model.estimate_request_bytes(est.candidate_count, est.warning_count))
            for est in requests
        ]
        estimated_total = model.base_overhead_bytes + sum(size for _, size in per_team)

        chunks: list[FleetChunkPlan] = []
        reason_codes: list[str] = []

        if not per_team:
            reason_codes.append(REASON_EMPTY_FLEET)
            estimated_peak = model.base_overhead_bytes
        else:
            current_ids: list[str] = []
            current_bytes = model.base_overhead_bytes
            for request_id, size in per_team:
                if current_ids and current_bytes + size > memory_budget_bytes:
                    chunks.append(
                        FleetChunkPlan(
                            chunk_index=len(chunks),
                            request_ids=tuple(current_ids),
                            estimated_bytes=current_bytes,
                            oversized=False,
                        )
                    )
                    current_ids = []
                    current_bytes = model.base_overhead_bytes
                current_ids.append(request_id)
                current_bytes += size
                if size > memory_budget_bytes:
                    # A single team already exceeds the budget: it must sail in its own
                    # chunk so other teams are not pushed over the limit with it.
                    chunks.append(
                        FleetChunkPlan(
                            chunk_index=len(chunks),
                            request_ids=tuple(current_ids),
                            estimated_bytes=current_bytes,
                            oversized=True,
                        )
                    )
                    current_ids = []
                    current_bytes = model.base_overhead_bytes
            if current_ids:
                chunks.append(
                    FleetChunkPlan(
                        chunk_index=len(chunks),
                        request_ids=tuple(current_ids),
                        estimated_bytes=current_bytes,
                        oversized=False,
                    )
                )

            estimated_peak = max((c.estimated_bytes for c in chunks), default=model.base_overhead_bytes)
            if len(chunks) <= 1:
                reason_codes.append(REASON_SINGLE_BATCH_OK)
            else:
                reason_codes.append(REASON_SPLIT_FOR_MEMORY)
            if any(c.oversized for c in chunks):
                reason_codes.append(REASON_OVERSIZED_SINGLE)

        total_candidates = sum(max(0, est.candidate_count) for est in requests)
        estimated_ms = round(1.5 * len(requests) + 0.05 * total_candidates, 3)

        if REASON_SINGLE_BATCH_OK in reason_codes:
            rationale = (
                f"Merged single batch estimated at {estimated_total} bytes, within duty-machine "
                f"budget {memory_budget_bytes} bytes; one batch meets the departure deadline fastest."
            )
        elif REASON_SPLIT_FOR_MEMORY in reason_codes:
            rationale = (
                f"Merged batch would peak at {estimated_total} bytes, exceeding duty-machine budget "
                f"{memory_budget_bytes} bytes; split into {len(chunks)} sequential chunks with peak "
                f"chunk estimate {estimated_peak} bytes. Chunks run in input order so per-team "
                f"results stay identical to solo scoring."
            )
        else:
            rationale = "Empty fleet: no teams to schedule."
        if REASON_OVERSIZED_SINGLE in reason_codes:
            oversized_ids = [rid for c in chunks if c.oversized for rid in c.request_ids]
            rationale += (
                f" Teams {oversized_ids} individually exceed the budget and are isolated into "
                f"dedicated chunks."
            )
        if deadline_utc:
            rationale += f" Departure deadline recorded as {deadline_utc}."

        plan = FleetBatchPlan(
            plan_id=plan_id,
            config_hash=config_hash,
            policy_version=policy_version,
            fleet_size=len(requests),
            memory_budget_bytes=memory_budget_bytes,
            estimated_total_bytes=estimated_total,
            estimated_peak_chunk_bytes=estimated_peak,
            chunks=tuple(chunks),
            reason_codes=tuple(reason_codes),
            estimation_model=model,
            deadline_utc=deadline_utc,
            estimated_processing_ms=estimated_ms,
            rationale=rationale,
            created_at=now_iso,
        )
        if persist:
            self._persist_plan(plan)
        return plan

    def _persist_plan(self, plan: FleetBatchPlan) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                INSERT INTO fleet_batch_plans (
                    plan_id, config_hash, policy_version, fleet_size, memory_budget_bytes,
                    estimated_total_bytes, estimated_peak_chunk_bytes, chunk_count,
                    reason_codes_json, deadline_utc, plan_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plan.plan_id,
                    plan.config_hash,
                    plan.policy_version,
                    plan.fleet_size,
                    plan.memory_budget_bytes,
                    plan.estimated_total_bytes,
                    plan.estimated_peak_chunk_bytes,
                    plan.chunk_count,
                    json.dumps(list(plan.reason_codes)),
                    plan.deadline_utc,
                    json.dumps(plan.to_dict(), ensure_ascii=False, sort_keys=True),
                    plan.created_at,
                ),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def list_plans(self, limit: int = 20) -> list[FleetBatchPlanRecord]:
        """List recent persisted splitting decisions, newest first."""
        rows = self._conn.execute(
            "SELECT * FROM fleet_batch_plans ORDER BY created_at DESC, plan_id DESC LIMIT ?",
            (max(1, limit),),
        ).fetchall()
        return [
            FleetBatchPlanRecord(
                plan_id=str(r["plan_id"]),
                config_hash=str(r["config_hash"]),
                policy_version=int(r["policy_version"]),
                fleet_size=int(r["fleet_size"]),
                memory_budget_bytes=int(r["memory_budget_bytes"]),
                estimated_total_bytes=int(r["estimated_total_bytes"]),
                estimated_peak_chunk_bytes=int(r["estimated_peak_chunk_bytes"]),
                chunk_count=int(r["chunk_count"]),
                reason_codes=tuple(json.loads(r["reason_codes_json"])),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def get_plan(self, plan_id: str) -> FleetBatchPlan | None:
        """Reload a full persisted plan document by plan_id."""
        row = self._conn.execute(
            "SELECT plan_json FROM fleet_batch_plans WHERE plan_id = ?", (plan_id,)
        ).fetchone()
        if row is None:
            return None
        doc = json.loads(row["plan_json"])
        model_doc = doc.get("estimation_model", {})
        return FleetBatchPlan(
            plan_id=str(doc["plan_id"]),
            config_hash=str(doc["config_hash"]),
            policy_version=int(doc["policy_version"]),
            fleet_size=int(doc["fleet_size"]),
            memory_budget_bytes=int(doc["memory_budget_bytes"]),
            estimated_total_bytes=int(doc["estimated_total_bytes"]),
            estimated_peak_chunk_bytes=int(doc["estimated_peak_chunk_bytes"]),
            chunks=tuple(
                FleetChunkPlan(
                    chunk_index=int(c["chunk_index"]),
                    request_ids=tuple(c["request_ids"]),
                    estimated_bytes=int(c["estimated_bytes"]),
                    oversized=bool(c["oversized"]),
                )
                for c in doc["chunks"]
            ),
            reason_codes=tuple(doc["reason_codes"]),
            estimation_model=MemoryEstimationModel(
                base_overhead_bytes=int(model_doc.get("base_overhead_bytes", 64 * 1024)),
                per_request_bytes=int(model_doc.get("per_request_bytes", 32 * 1024)),
                per_candidate_bytes=int(model_doc.get("per_candidate_bytes", 3 * 1024)),
                per_warning_bytes=int(model_doc.get("per_warning_bytes", 1024)),
            ),
            deadline_utc=doc.get("deadline_utc"),
            estimated_processing_ms=float(doc.get("estimated_processing_ms", 0.0)),
            rationale=str(doc.get("rationale", "")),
            created_at=str(doc["created_at"]),
        )

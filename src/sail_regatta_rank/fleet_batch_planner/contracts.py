"""Contracts for memory-aware fleet batch splitting decisions and their audit records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# Reason codes recorded in every batch-splitting decision rationale.
REASON_SINGLE_BATCH_OK = "SINGLE_BATCH_WITHIN_MEMORY_BUDGET"
REASON_SPLIT_FOR_MEMORY = "SPLIT_FOR_MEMORY_BUDGET"
REASON_OVERSIZED_SINGLE = "OVERSIZED_SINGLE_REQUEST"
REASON_EMPTY_FLEET = "EMPTY_FLEET"


@dataclass(frozen=True)
class MemoryEstimationModel:
    """Deterministic byte-estimation model for one fleet team inside a merged batch."""

    base_overhead_bytes: int = 64 * 1024
    per_request_bytes: int = 32 * 1024
    per_candidate_bytes: int = 3 * 1024
    per_warning_bytes: int = 1024

    def estimate_request_bytes(self, candidate_count: int, warning_count: int) -> int:
        """Estimate peak incremental bytes one team contributes to a merged batch."""
        return (
            self.per_request_bytes
            + max(0, candidate_count) * self.per_candidate_bytes
            + max(0, warning_count) * self.per_warning_bytes
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_overhead_bytes": self.base_overhead_bytes,
            "per_request_bytes": self.per_request_bytes,
            "per_candidate_bytes": self.per_candidate_bytes,
            "per_warning_bytes": self.per_warning_bytes,
        }


@dataclass(frozen=True)
class FleetRequestEstimate:
    """Size-relevant attributes of one fleet team used by the splitting planner."""

    request_id: str
    candidate_count: int
    warning_count: int = 0


@dataclass(frozen=True)
class FleetChunkPlan:
    """One executable sub-batch slice with its estimated peak memory footprint."""

    chunk_index: int
    request_ids: tuple[str, ...]
    estimated_bytes: int
    oversized: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_index": self.chunk_index,
            "request_ids": list(self.request_ids),
            "estimated_bytes": self.estimated_bytes,
            "oversized": self.oversized,
        }


@dataclass(frozen=True)
class FleetBatchPlan:
    """Immutable splitting decision: chunk layout plus the recorded basis for it."""

    plan_id: str
    config_hash: str
    policy_version: int
    fleet_size: int
    memory_budget_bytes: int
    estimated_total_bytes: int
    estimated_peak_chunk_bytes: int
    chunks: tuple[FleetChunkPlan, ...]
    reason_codes: tuple[str, ...]
    estimation_model: MemoryEstimationModel
    deadline_utc: str | None = None
    estimated_processing_ms: float = 0.0
    rationale: str = ""
    created_at: str = ""

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "fleet_size": self.fleet_size,
            "memory_budget_bytes": self.memory_budget_bytes,
            "estimated_total_bytes": self.estimated_total_bytes,
            "estimated_peak_chunk_bytes": self.estimated_peak_chunk_bytes,
            "chunk_count": self.chunk_count,
            "chunks": [c.to_dict() for c in self.chunks],
            "reason_codes": list(self.reason_codes),
            "estimation_model": self.estimation_model.to_dict(),
            "deadline_utc": self.deadline_utc,
            "estimated_processing_ms": self.estimated_processing_ms,
            "rationale": self.rationale,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class FleetBatchPlanRecord:
    """Persisted audit row of a splitting decision stored in the SQLite plan ledger."""

    plan_id: str
    config_hash: str
    policy_version: int
    fleet_size: int
    memory_budget_bytes: int
    estimated_total_bytes: int
    estimated_peak_chunk_bytes: int
    chunk_count: int
    reason_codes: tuple[str, ...]
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "config_hash": self.config_hash,
            "policy_version": self.policy_version,
            "fleet_size": self.fleet_size,
            "memory_budget_bytes": self.memory_budget_bytes,
            "estimated_total_bytes": self.estimated_total_bytes,
            "estimated_peak_chunk_bytes": self.estimated_peak_chunk_bytes,
            "chunk_count": self.chunk_count,
            "reason_codes": list(self.reason_codes),
            "created_at": self.created_at,
        }

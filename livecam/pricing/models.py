"""Tolerant Pydantic models for Lium public stats/nodes feeds and archived snapshots."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class LiumModelStat(BaseModel):
    model_config = ConfigDict(extra="allow")

    gpu_model: str
    gpus_listed: int = Field(default=0, ge=0)
    gpus_rented: int = Field(default=0, ge=0)
    from_price: float | None = None
    utilisation_30d: float | None = None
    median_price_30d: float | None = None


class LiumStatsFeed(BaseModel):
    model_config = ConfigDict(extra="allow")

    generated_at: str = ""
    models: list[LiumModelStat] = Field(default_factory=list)


class SnapshotMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    captured_at: str
    prefix: str
    stats_url: str
    nodes_url: str
    stats_sha256: str
    nodes_sha256: str
    stats_bytes: int = Field(ge=0)
    nodes_bytes: int = Field(ge=0)
    models_count: int = Field(ge=0)
    nodes_count: int = Field(ge=0)

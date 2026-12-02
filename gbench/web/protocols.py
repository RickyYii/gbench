# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Open-core plugin protocols, dataclasses, and safe entry-point loader."""

from __future__ import annotations

import importlib.metadata
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

if TYPE_CHECKING:
    from fastapi import APIRouter, Request

    from gbench.web.schemas import JobSpec

PLUGIN_API_VERSION = 1
PLUGIN_ENTRY_POINT_GROUP = "gbench.web.plugins"
_PLUGIN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


@dataclass
class Principal:
    """Authenticated caller identity."""

    id: str
    email: Optional[str] = None
    display_name: Optional[str] = None
    roles: Tuple[str, ...] = ()
    badges: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QuotaSnapshot:
    """Caller quota / credit balance snapshot."""

    remaining: Optional[int]
    limit: Optional[int]
    unit: str = "credits"
    label: str = "Job credits"
    unlimited: bool = False


@dataclass
class ComputeProfile:
    """Managed or external compute target selectable in the Run Composer."""

    id: str
    label: str
    description: str = ""
    gpu_type: Optional[str] = None
    gpus_per_node: Optional[int] = None
    region: Optional[str] = None
    available: bool = True
    reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SubmissionDecision:
    """Outcome of SubmissionPolicy evaluation before enqueuing a job."""

    allowed: bool
    status_code: int = 200
    code: str = "ok"
    message: str = ""
    existing_job_id: Optional[str] = None
    existing_run_id: Optional[str] = None
    dedup_key: Optional[str] = None
    idempotency_key: Optional[str] = None


class SubmissionRejectedError(Exception):
    """Structured rejection raised by JobExecutor.enqueue on atomic deny."""

    def __init__(self, decision: SubmissionDecision) -> None:
        self.decision = decision
        super().__init__(decision.message or decision.code)


@dataclass
class LogEvent:
    """Resumable SSE log frame with monotonic or opaque cursor."""

    cursor: str
    line: str


@dataclass
class ArtifactStream:
    """Downloadable artifact payload from an external ArtifactStore."""

    filename: str
    media_type: str
    content_bytes: Optional[bytes] = None
    file_path: Optional[Path] = None
    chunks: Optional[Iterable[bytes]] = None


@runtime_checkable
class AuthProvider(Protocol):
    """Pluggable request authentication and host/origin policy."""

    mode: str
    requires_loopback_bind: bool

    def allowed_hosts(self) -> Optional[Sequence[str]]:
        ...

    def allowed_origins(self) -> Optional[Sequence[str]]:
        ...

    async def authenticate(self, request: "Request") -> Principal:
        ...

    def is_admin(self, principal: Principal) -> bool:
        ...


@runtime_checkable
class StateStore(Protocol):
    """Optional external persistence backend for jobs, leases, and quotas."""

    def list_jobs(
        self, status: Optional[str] = None, limit: int = 200
    ) -> List[Dict[str, Any]]:
        ...

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        ...

    def create_job(
        self,
        spec: "JobSpec",
        argv: List[str],
        results_dir: str,
        priority: int = 0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ...

    def update_job(
        self, job_id: str, **fields: Any
    ) -> Optional[Dict[str, Any]]:
        ...

    def list_leases(self) -> List[Dict[str, Any]]:
        ...

    def get_paused(self) -> bool:
        ...

    def set_paused(self, paused: bool) -> None:
        ...

    def reserve_submission(
        self,
        *,
        principal_id: str,
        idempotency_key: Optional[str],
        dedup_key: Optional[str],
        **kwargs: Any,
    ) -> SubmissionDecision:
        ...

    def release_submission(
        self,
        *,
        job_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        dedup_key: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        ...

    def get_quota(self, principal: Principal) -> Optional[QuotaSnapshot]:
        ...


@runtime_checkable
class JobExecutor(Protocol):
    """Optional external job execution backend."""

    async def start(self) -> None:
        ...

    async def stop(self) -> None:
        ...

    async def enqueue(
        self,
        spec: "JobSpec",
        *,
        priority: int = 0,
        principal: Optional[Principal] = None,
        idempotency_key: Optional[str] = None,
        force_rerun: bool = False,
    ) -> Dict[str, Any]:
        ...

    async def cancel_job(self, job_id: str) -> Dict[str, Any]:
        ...

    async def reorder_jobs(self, job_ids: List[str]) -> List[Dict[str, Any]]:
        ...

    async def clone_job(
        self, job_id: str, enqueue: bool = True
    ) -> Dict[str, Any]:
        ...

    async def set_paused(self, paused: bool) -> None:
        ...

    def capacity_snapshot(self) -> Dict[str, Any]:
        ...

    def job_progress(self, job: Dict[str, Any]) -> Dict[str, Any]:
        ...


@runtime_checkable
class SubmissionPolicy(Protocol):
    """Optional pre-submission quota and deduplication gate."""

    async def evaluate(
        self,
        principal: Principal,
        spec: "JobSpec",
        *,
        idempotency_key: Optional[str] = None,
        force_rerun: bool = False,
    ) -> SubmissionDecision:
        ...

    async def get_quota(
        self, principal: Principal
    ) -> Optional[QuotaSnapshot]:
        ...


@runtime_checkable
class LogStreamProvider(Protocol):
    """Optional external job log retrieval and resumable SSE streaming."""

    def get_logs(self, job_id: str) -> List[str]:
        ...

    def subscribe_logs(
        self, job_id: str, *, last_event_id: Optional[str] = None
    ) -> AsyncIterator[LogEvent]:
        ...


@runtime_checkable
class ArtifactStore(Protocol):
    """Optional external run index and artifact streaming store."""

    def status(self) -> Dict[str, Any]:
        ...

    def list_runs(self) -> List[Dict[str, Any]]:
        ...

    def get_run_detail(self, run_id: str) -> Optional[Dict[str, Any]]:
        ...

    def get_run_traces(
        self,
        run_id: str,
        suite: str,
        *,
        model: Optional[str] = None,
        offset: int = 0,
        limit: int = 50,
    ) -> Dict[str, Any]:
        ...

    def compare_runs(self, run_ids: List[str]) -> Dict[str, Any]:
        ...

    def sync_run(self, run_dir: Path, **kwargs: Any) -> Dict[str, Any]:
        ...

    def open_artifact(self, run_id: str, rel_path: str) -> ArtifactStream:
        ...


@runtime_checkable
class CatalogExtension(Protocol):
    """Optional compute profiles, feature flags, router, and endpoint guard."""

    def compute_profiles(self) -> List[ComputeProfile]:
        ...

    def extra_features(self) -> Dict[str, Any]:
        ...

    def router(self) -> Optional["APIRouter"]:
        ...

    def validate_remote_endpoint(self, url: str) -> Optional[str]:
        ...


@dataclass
class ProviderBundle:
    """Container of optional extension providers injected into create_app."""

    api_version: int = PLUGIN_API_VERSION
    auth: Optional[AuthProvider] = None
    state_store: Optional[StateStore] = None
    executor: Optional[JobExecutor] = None
    policy: Optional[SubmissionPolicy] = None
    log_stream: Optional[LogStreamProvider] = None
    artifacts: Optional[ArtifactStore] = None
    catalog_ext: Optional[CatalogExtension] = None
    on_startup: Optional[Callable[[], Awaitable[None]]] = None
    on_shutdown: Optional[Callable[[], Awaitable[None]]] = None


def validate_plugin_name(plugin_name: str) -> str:
    """Validate plugin name against strict entry-point identifier rules."""
    clean = (plugin_name or "").strip()
    if not _PLUGIN_NAME_RE.fullmatch(clean):
        raise ValueError(
            f"Invalid plugin name {plugin_name!r}: must match "
            f"{_PLUGIN_NAME_RE.pattern}"
        )
    return clean


def load_plugin_bundle(
    plugin_name: str, *, context: Dict[str, Any]
) -> ProviderBundle:
    """Safely load a ProviderBundle from registered gbench.web.plugins."""
    clean_name = validate_plugin_name(plugin_name)
    eps = importlib.metadata.entry_points(group=PLUGIN_ENTRY_POINT_GROUP)
    matched = [ep for ep in eps if ep.name == clean_name]
    if not matched:
        raise LookupError(
            f"Plugin {clean_name!r} is not registered in entry-point group "
            f"{PLUGIN_ENTRY_POINT_GROUP!r}"
        )
    target = matched[0].load()
    bundle = target(context) if callable(target) else target
    if not isinstance(bundle, ProviderBundle):
        raise RuntimeError(
            f"Plugin {clean_name!r} returned {type(bundle).__name__}, "
            "expected ProviderBundle"
        )
    if bundle.api_version != PLUGIN_API_VERSION:
        raise RuntimeError(
            f"Plugin {clean_name!r} api_version={bundle.api_version} "
            f"does not match host PLUGIN_API_VERSION={PLUGIN_API_VERSION}"
        )
    return bundle

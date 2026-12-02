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

"""Tests for open-core plugin protocols, Cloud Run readiness, and hygiene."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence

import pytest
from fastapi import APIRouter, HTTPException, Request
from fastapi.testclient import TestClient

from gbench.web.app import cli_main, create_app
from gbench.web.cli_contract import build_argv
from gbench.web.protocols import (
    PLUGIN_API_VERSION,
    ArtifactStream,
    ComputeProfile,
    LogEvent,
    Principal,
    ProviderBundle,
    QuotaSnapshot,
    SubmissionDecision,
    SubmissionRejectedError,
    load_plugin_bundle,
)
from gbench.web.schemas import JobCreateRequest, JobSpec
from gbench.web.security import (
    SlidingWindowRateLimiter,
    is_allowed_host_header,
    is_loopback_host_header,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeAuthProvider:
    mode = "external"
    requires_loopback_bind = False

    def allowed_hosts(self) -> Optional[Sequence[str]]:
        return ["*.run.app", "custom.internal.test"]

    def allowed_origins(self) -> Optional[Sequence[str]]:
        return ["https://my-svc.a.run.app"]

    async def authenticate(self, request: Request) -> Principal:
        user = request.headers.get("x-test-user")
        if not user:
            raise HTTPException(status_code=401, detail="Missing x-test-user")
        is_adm = user == "admin-user"
        return Principal(
            id=user,
            email=f"{user}@example.com",
            display_name=f"User {user}",
            roles=("admin",) if is_adm else ("operator",),
            badges=("admin",) if is_adm else ("team",),
        )

    def is_admin(self, principal: Principal) -> bool:
        return "admin" in principal.roles


class _FakeExecutor:
    def __init__(self) -> None:
        self.started = False
        self.stopped = False
        self.paused = False
        self.enqueued_calls: List[Dict[str, Any]] = []
        self.jobs: Dict[str, Dict[str, Any]] = {}

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    async def enqueue(
        self,
        spec: JobSpec,
        *,
        priority: int = 0,
        principal: Optional[Principal] = None,
        idempotency_key: Optional[str] = None,
        force_rerun: bool = False,
    ) -> Dict[str, Any]:
        self.enqueued_calls.append(
            {
                "spec": spec,
                "priority": priority,
                "principal": principal,
                "idempotency_key": idempotency_key,
                "force_rerun": force_rerun,
            }
        )
        job = {
            "id": f"job-ext-{len(self.jobs) + 1}",
            "status": "queued",
            "priority": priority,
            "position": len(self.jobs) + 1,
            "mode": spec.mode,
            "spec": spec.model_dump(),
            "argv": build_argv(spec),
            "results_dir": "/remote/results",
            "run_id": None,
            "pid": None,
            "pgid": None,
            "exit_code": None,
            "error": None,
            "gcs_status": "none",
            "gcs_uri": None,
            "gcs_error": None,
            "created_at": "2026-12-01T00:00:00+00:00",
            "started_at": None,
            "finished_at": None,
            "lease": None,
            "owner": principal.id if principal else None,
        }
        self.jobs[job["id"]] = job
        return job

    async def cancel_job(self, job_id: str) -> Dict[str, Any]:
        if job_id not in self.jobs:
            raise KeyError(job_id)
        self.jobs[job_id]["status"] = "cancelled"
        return self.jobs[job_id]

    async def reorder_jobs(self, job_ids: List[str]) -> List[Dict[str, Any]]:
        return [self.jobs[jid] for jid in job_ids if jid in self.jobs]

    async def clone_job(
        self, job_id: str, enqueue: bool = True
    ) -> Dict[str, Any]:
        if job_id not in self.jobs:
            raise KeyError(job_id)
        spec = JobSpec.model_validate(self.jobs[job_id]["spec"])
        if not enqueue:
            return {"spec": spec.model_dump(), "job": None}
        return await self.enqueue(spec)

    async def set_paused(self, paused: bool) -> None:
        self.paused = paused

    def capacity_snapshot(self) -> Dict[str, Any]:
        return {
            "paused": self.paused,
            "leases": [],
            "hardware": {
                "gpus": 0,
                "gpus_idle": 0,
                "gpu_total_vram_gb": 0.0,
                "gpu_free_vram_gb": 0.0,
                "gpu_idle_free_vram_gb": None,
                "gpu_idle_total_vram_gb": None,
                "cpu_cores": 4,
                "ram_total_gb": 16.0,
                "ram_available_gb": 12.0,
                "docker": False,
                "docker_networks": None,
                "gpu_inventory": [],
                "nvidia_smi_available": False,
                "recommended": {
                    "num_gpus": None,
                    "sandboxes": None,
                    "reasons": {},
                },
            },
        }

    def job_progress(self, job: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "completed": 0,
            "total": None,
            "phase": "remote",
            "unit": "steps",
        }


class _FakeStateStore:
    def __init__(self, executor: _FakeExecutor) -> None:
        self._executor = executor
        self.release_calls: List[Dict[str, Any]] = []

    def list_jobs(
        self, status: Optional[str] = None, limit: int = 200
    ) -> List[Dict[str, Any]]:
        jobs = list(self._executor.jobs.values())
        if status is not None:
            jobs = [j for j in jobs if j["status"] == status]
        return jobs[:limit]

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self._executor.jobs.get(job_id)

    def create_job(
        self,
        spec: JobSpec,
        argv: List[str],
        results_dir: str,
        priority: int = 0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def update_job(
        self, job_id: str, **fields: Any
    ) -> Optional[Dict[str, Any]]:
        job = self._executor.jobs.get(job_id)
        if job is not None:
            job.update(fields)
        return job

    def list_leases(self) -> List[Dict[str, Any]]:
        return []

    def get_paused(self) -> bool:
        return self._executor.paused

    def set_paused(self, paused: bool) -> None:
        self._executor.paused = paused

    def reserve_submission(self, **kwargs: Any) -> SubmissionDecision:
        return SubmissionDecision(allowed=True)

    def release_submission(self, **kwargs: Any) -> None:
        self.release_calls.append(dict(kwargs))
        return None

    def get_quota(self, principal: Principal) -> Optional[QuotaSnapshot]:
        if "admin" in principal.roles:
            return QuotaSnapshot(
                remaining=None, limit=None, unlimited=True
            )
        return QuotaSnapshot(remaining=3, limit=5)


class _FakePolicy:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.next_decision: Optional[SubmissionDecision] = None

    async def evaluate(
        self,
        principal: Principal,
        spec: JobSpec,
        *,
        idempotency_key: Optional[str] = None,
        force_rerun: bool = False,
    ) -> SubmissionDecision:
        self.calls.append(
            {
                "principal": principal,
                "spec": spec,
                "idempotency_key": idempotency_key,
                "force_rerun": force_rerun,
            }
        )
        if self.next_decision is not None:
            return self.next_decision
        return SubmissionDecision(
            allowed=True, idempotency_key=idempotency_key
        )

    async def get_quota(
        self, principal: Principal
    ) -> Optional[QuotaSnapshot]:
        if "admin" in principal.roles:
            return QuotaSnapshot(remaining=None, limit=None, unlimited=True)
        return QuotaSnapshot(remaining=4, limit=5)


class _FakeLogStream:
    def __init__(self) -> None:
        self.events = [
            LogEvent(cursor="c1", line="line one"),
            LogEvent(cursor="c2\rinjected", line="line\ntwo"),
            LogEvent(cursor="c3", line="line three"),
        ]
        self.seen_cursors: List[Optional[str]] = []

    def get_logs(self, job_id: str) -> List[str]:
        return [e.line for e in self.events]

    async def subscribe_logs(
        self, job_id: str, *, last_event_id: Optional[str] = None
    ) -> AsyncIterator[LogEvent]:
        self.seen_cursors.append(last_event_id)
        emit = last_event_id is None
        for ev in self.events:
            if emit:
                yield ev
            elif ev.cursor.split("\r", 1)[0] == last_event_id:
                emit = True


class _FakeArtifactStore:
    def status(self) -> Dict[str, Any]:
        return {
            "configured": True,
            "available": True,
            "bucket": "ext-bucket",
            "prefix": "runs",
        }

    def list_runs(self) -> List[Dict[str, Any]]:
        return [{"run_id": "run-ext-1", "source": "gcs"}]

    def get_run_detail(self, run_id: str) -> Optional[Dict[str, Any]]:
        if run_id == "run-ext-1":
            return {
                "run_id": "run-ext-1",
                "files": ["summary.json"],
                "results": [],
            }
        return None

    def get_run_traces(
        self,
        run_id: str,
        suite: str,
        *,
        model: Optional[str] = None,
        offset: int = 0,
        limit: int = 50,
    ) -> Dict[str, Any]:
        return {"run_id": run_id, "suite": suite, "total": 0, "traces": []}

    def compare_runs(self, run_ids: List[str]) -> Dict[str, Any]:
        return {"runs": [], "comparable": False}

    def sync_run(self, run_dir: Path, **kwargs: Any) -> Dict[str, Any]:
        return {"status": "synced"}

    def open_artifact(self, run_id: str, rel_path: str) -> ArtifactStream:
        if rel_path == "summary.json":
            return ArtifactStream(
                filename='summary"\r\n.json',
                media_type="application/json",
                content_bytes=b'{"ok": true}',
            )
        if rel_path == "stream.txt":
            return ArtifactStream(
                filename="stream.txt",
                media_type="text/plain",
                chunks=iter([b"chunk-1\n", b"chunk-2\n"]),
            )
        raise FileNotFoundError(rel_path)


class _FakeCatalogExtension:
    def compute_profiles(self) -> List[ComputeProfile]:
        return [
            ComputeProfile(
                id="h100-8x",
                label="8x H100 Managed",
                description="Dedicated 8x H100 node",
                gpu_type="H100-80GB",
                gpus_per_node=8,
                region="us-central1",
                available=True,
            ),
            ComputeProfile(
                id="b200-8x",
                label="8x B200",
                description="Next-gen pool",
                available=False,
                reason="Capacity reserved",
            ),
        ]

    def extra_features(self) -> Dict[str, Any]:
        return {"managed_compute": True}

    def router(self) -> Optional[APIRouter]:
        r = APIRouter()

        @r.get("/api/plugin/ping")
        async def _ping() -> Dict[str, str]:
            return {"plugin": "pong"}

        return r

    def validate_remote_endpoint(self, url: str) -> Optional[str]:
        if "blocked.example" in url or "198.51.100.10" in url:
            return "Endpoint blocked by plugin policy"
        return None


def test_load_plugin_bundle_validation_and_version(monkeypatch):
    for bad in ("../evil", "", "a/b", ".dot", "-dash", "x" * 65):
        with pytest.raises(ValueError):
            load_plugin_bundle(bad, context={})

    # `os.system` passes identifier charset check but is NOT an entry point
    # and must never execute arbitrary module import.
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda **_: [])
    with pytest.raises(LookupError):
        load_plugin_bundle("os.system", context={})
    with pytest.raises(LookupError):
        load_plugin_bundle("missing_plugin", context={})

    bad_ep = SimpleNamespace(
        name="bad_ver",
        load=lambda: (lambda _ctx: ProviderBundle(api_version=999)),
    )
    monkeypatch.setattr(
        importlib.metadata, "entry_points", lambda **_: [bad_ep]
    )
    with pytest.raises(RuntimeError, match="api_version"):
        load_plugin_bundle("bad_ver", context={})

    good_ep = SimpleNamespace(
        name="valid_plugin",
        load=lambda: (
            lambda _ctx: ProviderBundle(api_version=PLUGIN_API_VERSION)
        ),
    )
    monkeypatch.setattr(
        importlib.metadata, "entry_points", lambda **_: [good_ep]
    )
    loaded = load_plugin_bundle("valid_plugin", context={"port": 8080})
    assert isinstance(loaded, ProviderBundle)
    assert loaded.api_version == PLUGIN_API_VERSION


def test_allowed_host_header_supports_run_app_and_rejects_spoofs():
    hosts = ["*.run.app", "custom.internal.test"]
    assert is_allowed_host_header("127.0.0.1:8080", hosts) is True
    assert is_allowed_host_header("my-svc-123.a.run.app", hosts) is True
    assert is_allowed_host_header("my-svc-123.a.run.app:443", hosts) is True
    assert is_allowed_host_header("custom.internal.test:8080", hosts) is True
    assert is_allowed_host_header("run.app", hosts) is False
    assert is_allowed_host_header("evil-run.app", hosts) is False
    assert is_allowed_host_header("evil.com", hosts) is False


def test_schemas_compute_profile_and_idempotency_key():
    spec = JobSpec(
        mode="performance",
        models=["google/gemma-4-E4B-it"],
        remote_endpoint="http://127.0.0.1:8000/v1",
        tokenizer="google/gemma-4-E4B-it",
        compute_profile="h100-8x",
    )
    assert spec.compute_profile == "h100-8x"
    assert all("h100-8x" not in tok for tok in build_argv(spec))

    with pytest.raises(ValueError):
        JobSpec(
            mode="performance",
            models=["m"],
            num_gpus=1,
            compute_profile="-dash",
        )
    with pytest.raises(ValueError):
        JobSpec(
            mode="performance",
            models=["m"],
            num_gpus=1,
            compute_profile="a" * 65,
        )

    req = JobCreateRequest(
        spec=spec, idempotency_key="req_01-abc.xyz", force_rerun=True
    )
    assert req.idempotency_key == "req_01-abc.xyz"
    assert req.force_rerun is True

    with pytest.raises(ValueError):
        JobCreateRequest(spec=spec, idempotency_key="bad key with spaces")


def test_plugin_bundle_end_to_end_cloud_run_behaviors(tmp_path):
    executor = _FakeExecutor()
    state_store = _FakeStateStore(executor)
    policy = _FakePolicy()
    log_stream = _FakeLogStream()
    artifacts = _FakeArtifactStore()
    catalog_ext = _FakeCatalogExtension()

    bundle = ProviderBundle(
        auth=_FakeAuthProvider(),
        state_store=state_store,
        executor=executor,
        policy=policy,
        log_stream=log_stream,
        artifacts=artifacts,
        catalog_ext=catalog_ext,
    )
    limiter = SlidingWindowRateLimiter(max_requests=20, window_seconds=60.0)
    app = create_app(
        results_dir=tmp_path / "results",
        providers=bundle,
        rate_limiter=limiter,
    )
    client = TestClient(app, base_url="https://my-svc.a.run.app")

    with client:
        # Host header check
        assert (
            client.get("/api/health", headers={"Host": "evil.com"}).status_code
            == 403
        )
        assert client.get("/api/health").status_code == 200

        # Plugin router mounted BEFORE /api/{rest:path} catch-all
        ping = client.get("/api/plugin/ping", headers={"x-test-user": "alice"})
        assert ping.status_code == 200
        assert ping.json() == {"plugin": "pong"}

        # CORS honors AuthProvider.allowed_origins()
        cors_ok = client.get(
            "/api/capabilities",
            headers={
                "x-test-user": "alice",
                "Origin": "https://my-svc.a.run.app",
            },
        )
        assert cors_ok.status_code == 200
        assert (
            cors_ok.headers.get("access-control-allow-origin")
            == "https://my-svc.a.run.app"
        )
        caps = cors_ok.json()
        assert caps["api_version"] == PLUGIN_API_VERSION
        assert caps["auth_mode"] == "external"
        assert caps["principal"]["id"] == "alice"
        assert caps["quota"]["remaining"] == 4
        assert len(caps["compute_profiles"]) == 2
        assert caps["features"]["managed_compute"] is True
        assert caps["features"]["remote_only"] is False
        assert caps["features"]["local_serving"] is False
        assert isinstance(caps["features"]["local_serving_reason"], str)

        # Endpoint validation hook on jobs, dry-run, preflight
        blocked_spec = {
            "mode": "performance",
            "models": ["google/gemma-4-E4B-it"],
            "remote_endpoint": "https://198.51.100.10/v1",
            "tokenizer": "google/gemma-4-E4B-it",
        }
        same_origin = "https://my-svc.a.run.app"
        for ep in ("/api/jobs", "/api/jobs/dry-run", "/api/jobs/preflight"):
            resp = client.post(
                ep,
                headers={"x-test-user": "alice", "Origin": same_origin},
                json={"spec": blocked_spec},
            )
            assert resp.status_code == 422

        valid_spec = {
            "mode": "performance",
            "models": ["google/gemma-4-E4B-it"],
            "remote_endpoint": "http://127.0.0.1:8000/v1",
            "tokenizer": "google/gemma-4-E4B-it",
            "compute_profile": "h100-8x",
        }

        # Policy 409 duplicate_submission blocks without calling executor
        policy.next_decision = SubmissionDecision(
            allowed=False,
            status_code=409,
            code="duplicate_submission",
            message="Matching run already exists",
            existing_job_id="job-old",
            existing_run_id="run-old",
        )
        dup_resp = client.post(
            "/api/jobs",
            headers={"x-test-user": "alice", "Origin": same_origin},
            json={"spec": valid_spec, "force_rerun": True},
        )
        assert dup_resp.status_code == 409
        assert dup_resp.json()["code"] == "duplicate_submission"
        assert dup_resp.json()["existing_run_id"] == "run-old"
        assert len(executor.enqueued_calls) == 0
        # Non-admin force_rerun was stripped before reaching policy!
        assert policy.calls[-1]["force_rerun"] is False

        # Policy 402 quota exhausted blocks without calling executor
        policy.next_decision = SubmissionDecision(
            allowed=False,
            status_code=402,
            code="quota_exhausted",
            message="No credits left",
        )
        quota_resp = client.post(
            "/api/jobs",
            headers={"x-test-user": "alice", "Origin": same_origin},
            json={"spec": valid_spec},
        )
        assert quota_resp.status_code == 402
        assert len(executor.enqueued_calls) == 0

        # Admin force_rerun=True is honored
        policy.next_decision = None
        admin_resp = client.post(
            "/api/jobs",
            headers={"x-test-user": "admin-user", "Origin": same_origin},
            json={
                "spec": valid_spec,
                "idempotency_key": "idem-123",
                "force_rerun": True,
            },
        )
        assert admin_resp.status_code == 201
        job_id = admin_resp.json()["id"]
        assert executor.enqueued_calls[-1]["force_rerun"] is True
        assert executor.enqueued_calls[-1]["idempotency_key"] == "idem-123"

        # SSE Last-Event-ID resume + frame sanitization
        with client.stream(
            "GET",
            f"/api/jobs/{job_id}/logs",
            headers={"x-test-user": "alice", "Last-Event-ID": "c1"},
        ) as sse:
            assert sse.status_code == 200
            body = "".join(sse.iter_text())
        assert log_stream.seen_cursors[-1] == "c1"
        assert "line one" not in body
        assert "id: c2injected\ndata: line two\n\n" in body
        assert "id: c3\ndata: line three\n\n" in body
        assert "event: end\ndata: eof\n\n" in body

        # ArtifactStore streaming download (bytes & chunked)
        dl1 = client.get(
            "/api/runs/run-ext-1/download/summary.json",
            headers={"x-test-user": "alice"},
        )
        assert dl1.status_code == 200
        assert dl1.json() == {"ok": True}
        assert dl1.headers["X-Content-Type-Options"] == "nosniff"
        assert "attachment" in dl1.headers["Content-Disposition"]
        assert "\r" not in dl1.headers["Content-Disposition"]

        dl2 = client.get(
            "/api/runs/run-ext-1/download/stream.txt",
            headers={"x-test-user": "alice"},
        )
        assert dl2.status_code == 200
        assert dl2.text == "chunk-1\nchunk-2\n"
        assert dl2.headers["X-Content-Type-Options"] == "nosniff"
        assert "attachment" in dl2.headers["Content-Disposition"]

        dl_missing = client.get(
            "/api/runs/run-ext-1/download/missing.txt",
            headers={"x-test-user": "alice"},
        )
        assert dl_missing.status_code == 404


def test_rate_limiter_keys_by_principal_id(tmp_path):
    bundle = ProviderBundle(auth=_FakeAuthProvider())
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60.0)
    app = create_app(
        results_dir=tmp_path / "results",
        providers=bundle,
        rate_limiter=limiter,
    )
    client = TestClient(app, base_url="https://my-svc.a.run.app")
    with client:
        assert (
            client.get(
                "/api/capabilities", headers={"x-test-user": "alice"}
            ).status_code
            == 200
        )
        assert (
            client.get(
                "/api/capabilities", headers={"x-test-user": "alice"}
            ).status_code
            == 200
        )
        assert (
            client.get(
                "/api/capabilities", headers={"x-test-user": "alice"}
            ).status_code
            == 429
        )
        # Bob behind the same proxy IP has an independent bucket
        assert (
            client.get(
                "/api/capabilities", headers={"x-test-user": "bob"}
            ).status_code
            == 200
        )


def test_local_sse_last_event_id_resume(tmp_path):
    app = create_app(
        results_dir=tmp_path / "results",
        auth_token="local-secret-token-12345",
    )
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    headers = {"Authorization": "Bearer local-secret-token-12345"}
    with client:
        job = app.state.db.create_job(
            spec=JobSpec(
                mode="performance",
                models=["m"],
                remote_endpoint="http://127.0.0.1:18000/v1",
                tokenizer="google/gemma-4-E4B-it",
            ),
            argv=[],
            results_dir=str(tmp_path / "results"),
        )
        jid = job["id"]
        app.state.queue_manager._publish_log_line(jid, "first line")
        app.state.queue_manager._publish_log_line(jid, "second line")
        app.state.queue_manager._publish_log_line(jid, "third line")
        app.state.db.mark_finished(jid, "succeeded", 0)

        with client.stream(
            "GET",
            f"/api/jobs/{jid}/logs",
            headers={**headers, "Last-Event-ID": "1"},
        ) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
        assert "first line" not in body
        assert "second line" not in body
        assert "id: 2\ndata: third line\n\n" in body


def test_cli_main_loopback_vs_external_plugin(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        cli_main(["--host", "0.0.0.0", "--results-dir", str(tmp_path)])

    ext_ep = SimpleNamespace(
        name="cloudrun_ext",
        load=lambda: (
            lambda _ctx: ProviderBundle(
                auth=_FakeAuthProvider(),
                executor=_FakeExecutor(),
                state_store=_FakeStateStore(_FakeExecutor()),
            )
        ),
    )
    monkeypatch.setattr(
        importlib.metadata, "entry_points", lambda **_: [ext_ep]
    )
    ran: Dict[str, Any] = {}
    monkeypatch.setattr(
        "gbench.web.app.uvicorn.run",
        lambda app, host, port, log_level: ran.update(
            {"host": host, "port": port}
        ),
    )
    rc = cli_main(
        [
            "--host",
            "0.0.0.0",
            "--port",
            "8080",
            "--plugin",
            "cloudrun_ext",
            "--results-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    assert ran == {"host": "0.0.0.0", "port": 8080}


_FORBIDDEN_SHA256 = frozenset(
    {
        "af91c462cd68ccbd8592cd3d641e7db10cab1c822b15c0543dc339d5ee32e906",
        "17e647ab8542907d5e7dea257bd272cebd343f07e73a4144f72685f3a25fe81c",
        "dbce1b873d4d38583dd4bf8e69174d520c6e8d1355b4175ed839b14ce01b9dd0",
        "ffea88a299fb91579932d614b74d680ff782145fa629ff66314af5e9a71781ce",
        "a47727a31c1173ee8535cb1293ff9d6e360ebfcca69310b7d8b4c225f4e602a9",
        "a108d6d354a18ab7b395f000a7f08d1dd26cd64666b396281d7b4df08ac5bdb6",
    }
)
_WORD_RE = re.compile(r"[a-z0-9]+")
_HYPHEN_WORD_RE = re.compile(r"[a-z0-9-]+")


def test_apache2_open_source_hygiene():
    assert all(len(d) == 64 for d in _FORBIDDEN_SHA256)
    roots = [
        REPO_ROOT / "gbench" / "web",
        REPO_ROOT / "web" / "src",
        REPO_ROOT / "deploy",
        REPO_ROOT / "tests" / "web",
    ]
    files: List[Path] = [
        REPO_ROOT / "docs" / "cloud-run.md",
        REPO_ROOT / "docs" / "web-ui.md",
    ]
    for root in roots:
        for fp in root.rglob("*"):
            if fp.is_file() and fp.suffix in {
                ".py",
                ".ts",
                ".tsx",
                ".css",
                ".md",
                ".dockerignore",
                "",
            }:
                if "static" in fp.parts:
                    continue
                files.append(fp)

    hits: List[str] = []
    for fp in files:
        text = fp.read_text(encoding="utf-8", errors="replace").lower()
        tokens = set(_WORD_RE.findall(text)) | set(
            _HYPHEN_WORD_RE.findall(text)
        )
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).hexdigest()
            if digest in _FORBIDDEN_SHA256:
                hits.append(f"{fp.relative_to(REPO_ROOT)}:{digest[:12]}")
    assert not hits, f"Internal identifiers found in OSS files: {hits}"


def _make_external_app(
    tmp_path: Path,
    *,
    executor: Optional[_FakeExecutor] = None,
    policy: Optional[_FakePolicy] = None,
    log_stream: Optional[Any] = None,
    artifacts: Optional[Any] = None,
    catalog_ext: Optional[_FakeCatalogExtension] = None,
    rate_limiter: Optional[SlidingWindowRateLimiter] = None,
):
    ex = executor or _FakeExecutor()
    st = _FakeStateStore(ex)
    pol = policy if policy is not None else _FakePolicy()
    cat = catalog_ext if catalog_ext is not None else _FakeCatalogExtension()
    bundle = ProviderBundle(
        auth=_FakeAuthProvider(),
        state_store=st,
        executor=ex,
        policy=pol,
        log_stream=log_stream,
        artifacts=artifacts,
        catalog_ext=cat,
    )
    app = create_app(
        results_dir=tmp_path / "results",
        providers=bundle,
        rate_limiter=rate_limiter,
    )
    client = TestClient(app, base_url="https://my-svc.a.run.app")
    return app, client, ex, st, pol


def test_f1_clone_enforces_endpoint_policy_and_ownership(tmp_path):
    executor = _FakeExecutor()
    policy = _FakePolicy()
    _app, client, ex, _st, pol = _make_external_app(
        tmp_path, executor=executor, policy=policy
    )
    same_origin = "https://my-svc.a.run.app"

    # Seed job with plugin-blocked resolvable IP endpoint
    blocked_job = {
        "id": "job-blocked-ip",
        "status": "succeeded",
        "priority": 0,
        "position": 1,
        "mode": "performance",
        "spec": {
            "mode": "performance",
            "models": ["google/gemma-4-E4B-it"],
            "remote_endpoint": "https://198.51.100.10/v1",
            "tokenizer": "google/gemma-4-E4B-it",
        },
        "argv": [],
        "results_dir": "/remote/results",
        "owner": "alice",
    }
    ex.jobs[blocked_job["id"]] = blocked_job

    valid_spec = {
        "mode": "performance",
        "models": ["google/gemma-4-E4B-it"],
        "remote_endpoint": "http://127.0.0.1:8000/v1",
        "tokenizer": "google/gemma-4-E4B-it",
        "compute_profile": "h100-8x",
    }

    with client:
        # 1) Clone enqueue=True blocks plugin-disallowed endpoint (422)
        bad_clone = client.post(
            "/api/jobs/job-blocked-ip/clone",
            headers={"x-test-user": "bob", "Origin": same_origin},
            json={"enqueue": True},
        )
        assert bad_clone.status_code == 422
        assert len(ex.enqueued_calls) == 0

        # Create valid job owned by alice
        r = client.post(
            "/api/jobs",
            headers={"x-test-user": "alice", "Origin": same_origin},
            json={"spec": valid_spec},
        )
        assert r.status_code == 201
        orig_id = r.json()["id"]

        # 2) Clone enqueue=False returns spec without calling policy/enqueue
        prev_calls = len(pol.calls)
        prev_enq = len(ex.enqueued_calls)
        preview = client.post(
            f"/api/jobs/{orig_id}/clone",
            headers={"x-test-user": "bob", "Origin": same_origin},
            json={"enqueue": False},
        )
        assert preview.status_code == 200 or preview.status_code == 201
        assert preview.json()["job"] is None
        assert len(pol.calls) == prev_calls
        assert len(ex.enqueued_calls) == prev_enq

        # 3) Clone enqueue=True runs policy.evaluate and denies on 409/402/429
        for status, code in (
            (409, "duplicate_submission"),
            (402, "quota_exhausted"),
            (429, "rate_limited"),
        ):
            pol.next_decision = SubmissionDecision(
                allowed=False, status_code=status, code=code, message=code
            )
            denied = client.post(
                f"/api/jobs/{orig_id}/clone",
                headers={"x-test-user": "bob", "Origin": same_origin},
                json={"enqueue": True},
            )
            assert denied.status_code == status
            assert denied.json()["code"] == code
            assert pol.calls[-1]["principal"].id == "bob"
            assert pol.calls[-1]["force_rerun"] is False
            assert len(ex.enqueued_calls) == prev_enq

        # 4) Clone enqueue=True passes principal=bob so owner == bob
        pol.next_decision = None
        cloned = client.post(
            f"/api/jobs/{orig_id}/clone",
            headers={"x-test-user": "bob", "Origin": same_origin},
            json={"enqueue": True},
        )
        assert cloned.status_code == 201
        assert cloned.json()["owner"] == "bob"
        assert ex.enqueued_calls[-1]["principal"].id == "bob"


def test_f2_multi_tenant_authz_admin_and_owner_cancel(tmp_path):
    artifacts = _FakeArtifactStore()
    _app, client, ex, _st, _pol = _make_external_app(
        tmp_path, artifacts=artifacts
    )
    same_origin = "https://my-svc.a.run.app"
    valid_spec = {
        "mode": "performance",
        "models": ["google/gemma-4-E4B-it"],
        "remote_endpoint": "http://127.0.0.1:8000/v1",
        "tokenizer": "google/gemma-4-E4B-it",
    }

    with client:
        alice_job = client.post(
            "/api/jobs",
            headers={"x-test-user": "alice", "Origin": same_origin},
            json={"spec": valid_spec},
        ).json()
        alice_id = alice_job["id"]

        # Non-admin blocked from admin endpoints
        for ep, payload in (
            ("/api/queue/pause", None),
            ("/api/queue/resume", None),
            ("/api/jobs/reorder", {"job_ids": [alice_id]}),
            ("/api/runs/run-ext-1/sync", None),
        ):
            resp = client.post(
                ep,
                headers={"x-test-user": "alice", "Origin": same_origin},
                json=payload,
            )
            assert resp.status_code == 403

        # Admin allowed on queue controls and reorder
        assert (
            client.post(
                "/api/queue/pause",
                headers={"x-test-user": "admin-user", "Origin": same_origin},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/queue/resume",
                headers={"x-test-user": "admin-user", "Origin": same_origin},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/api/jobs/reorder",
                headers={"x-test-user": "admin-user", "Origin": same_origin},
                json={"job_ids": [alice_id]},
            ).status_code
            == 200
        )

        # Bob cannot cancel Alice's job; Alice can cancel her own
        assert (
            client.post(
                f"/api/jobs/{alice_id}/cancel",
                headers={"x-test-user": "bob", "Origin": same_origin},
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/jobs/{alice_id}/cancel",
                headers={"x-test-user": "alice", "Origin": same_origin},
            ).status_code
            == 200
        )

        # Ownerless job: non-admin denied, admin allowed
        ex.jobs["job-no-owner"] = {
            **alice_job,
            "id": "job-no-owner",
            "owner": None,
        }
        assert (
            client.post(
                "/api/jobs/job-no-owner/cancel",
                headers={"x-test-user": "bob", "Origin": same_origin},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/jobs/job-no-owner/cancel",
                headers={"x-test-user": "admin-user", "Origin": same_origin},
            ).status_code
            == 200
        )


def test_f3_host_header_strict_rfc_parser():
    hosts = ["*.run.app", "custom.internal.test"]
    for bad in (
        "",
        " ",
        "my-svc.a.run.app ",
        " my-svc.a.run.app",
        "my-svc.a.run.app\t",
        "my-svc.a.run.app\r\n",
        "?x=.run.app",
        "my-svc.a.run.app/foo",
        "user@my-svc.a.run.app",
        "my-svc.a.run.app\\foo",
        "evil.com:80:x.run.app",
        "my-svc.a.run.app:0",
        "my-svc.a.run.app:65536",
        "my-svc.a.run.app:+80",
        "my-svc.a.run.app:abc",
        "..run.app",
        ".run.app",
        "a..run.app",
        "my-svc.a.run.app.",
        "-bad.run.app",
        "bad-.run.app",
        "[::1",
        "[bad::ip]",
        "[::1]:99999",
        "[::1]extra",
        "[2001:db8::1]:8080",
    ):
        assert is_allowed_host_header(bad, hosts) is False, bad

    for good in (
        "[::1]",
        "[::1]:8080",
        "::1",
        "127.0.0.1:8080",
        "my-svc-123.a.run.app",
        "my-svc-123.a.run.app:443",
        "custom.internal.test:8080",
    ):
        assert is_allowed_host_header(good, hosts) is True, good

    assert is_loopback_host_header("[::1]:8080") is True
    assert is_loopback_host_header("::1:8080") is False


def test_f4_dockerfile_dockerignore_scoped_and_excludes_secrets():
    scoped = REPO_ROOT / "deploy" / "Dockerfile.dockerignore"
    ignored = REPO_ROOT / "deploy" / ".dockerignore"
    assert scoped.is_file()
    assert not ignored.exists()
    content = scoped.read_text(encoding="utf-8")
    for pat in (
        ".env*",
        "*.sqlite3*",
        "*.db",
        ".git",
        "results/",
        "web/node_modules/",
        "tests/",
        ".terraform/",
        "*.tfstate*",
        "*.tfvars",
    ):
        assert pat in content
    doc = (REPO_ROOT / "docs" / "cloud-run.md").read_text(encoding="utf-8")
    assert "Dockerfile.dockerignore" in doc


def test_f5_external_auth_csrf_same_origin_guard(tmp_path):
    _app, client, _ex, _st, _pol = _make_external_app(tmp_path)
    valid_spec = {
        "mode": "performance",
        "models": ["google/gemma-4-E4B-it"],
        "remote_endpoint": "http://127.0.0.1:8000/v1",
        "tokenizer": "google/gemma-4-E4B-it",
    }
    with client:
        # Cross-site Origin -> 403
        assert (
            client.post(
                "/api/jobs",
                headers={
                    "x-test-user": "alice",
                    "Origin": "https://evil.com",
                },
                json={"spec": valid_spec},
            ).status_code
            == 403
        )
        # Cross-site Sec-Fetch-Site -> 403
        assert (
            client.post(
                "/api/jobs",
                headers={
                    "x-test-user": "alice",
                    "Sec-Fetch-Site": "cross-site",
                },
                json={"spec": valid_spec},
            ).status_code
            == 403
        )
        # Missing Origin, Sec-Fetch-Site, and explicit CSRF header -> 403
        assert (
            client.post(
                "/api/jobs",
                headers={"x-test-user": "alice"},
                json={"spec": valid_spec},
            ).status_code
            == 403
        )
        # Sec-Fetch-Site: same-origin -> 201
        assert (
            client.post(
                "/api/jobs",
                headers={
                    "x-test-user": "alice",
                    "Sec-Fetch-Site": "same-origin",
                },
                json={"spec": valid_spec},
            ).status_code
            == 201
        )
        # Non-browser client with X-GBench-CSRF / X-Requested-With -> 201
        assert (
            client.post(
                "/api/jobs",
                headers={"x-test-user": "alice", "X-GBench-CSRF": "cli"},
                json={"spec": valid_spec},
            ).status_code
            == 201
        )
        assert (
            client.post(
                "/api/jobs",
                headers={"x-test-user": "alice", "X-Requested-With": "cli"},
                json={"spec": valid_spec},
            ).status_code
            == 201
        )


def test_f6_policy_clamp_release_on_error_and_atomic_rejection(tmp_path):
    class _FailingExecutor(_FakeExecutor):
        mode = "fail"

        async def enqueue(
            self, spec: JobSpec, **kwargs: Any
        ) -> Dict[str, Any]:
            if self.mode == "reject":
                raise SubmissionRejectedError(
                    SubmissionDecision(
                        allowed=False,
                        status_code=409,
                        code="atomic_dup",
                        message="Already queued",
                        existing_job_id="job-existing",
                    )
                )
            if self.mode == "crash":
                raise RuntimeError("backend write failed")
            return await super().enqueue(spec, **kwargs)

    class _ReservingPolicy(_FakePolicy):
        async def evaluate(
            self,
            principal: Principal,
            spec: JobSpec,
            *,
            idempotency_key: Optional[str] = None,
            force_rerun: bool = False,
        ) -> SubmissionDecision:
            if self.next_decision is not None:
                return self.next_decision
            return SubmissionDecision(
                allowed=True,
                dedup_key="dk-123",
                idempotency_key=idempotency_key,
            )

    ex = _FailingExecutor()
    pol = _ReservingPolicy()
    _app, client, _ex, st, _pol = _make_external_app(
        tmp_path, executor=ex, policy=pol
    )
    same_origin = "https://my-svc.a.run.app"
    valid_spec = {
        "mode": "performance",
        "models": ["google/gemma-4-E4B-it"],
        "remote_endpoint": "http://127.0.0.1:8000/v1",
        "tokenizer": "google/gemma-4-E4B-it",
    }

    with client:
        # Clamped status_code (200 -> 400)
        pol.next_decision = SubmissionDecision(
            allowed=False, status_code=200, code="bad_policy"
        )
        clamped = client.post(
            "/api/jobs",
            headers={"x-test-user": "alice", "Origin": same_origin},
            json={"spec": valid_spec},
        )
        assert clamped.status_code == 400
        assert clamped.json()["code"] == "bad_policy"

        # Atomic SubmissionRejectedError -> 409 JSON without crashing
        pol.next_decision = None
        ex.mode = "reject"
        rej = client.post(
            "/api/jobs",
            headers={"x-test-user": "alice", "Origin": same_origin},
            json={"spec": valid_spec},
        )
        assert rej.status_code == 409
        assert rej.json()["code"] == "atomic_dup"
        assert rej.json()["existing_job_id"] == "job-existing"
        assert st.release_calls == []

        # Enqueue exception after policy reserve calls release_submission
        ex.mode = "crash"
        with pytest.raises(RuntimeError, match="backend write failed"):
            client.post(
                "/api/jobs",
                headers={"x-test-user": "alice", "Origin": same_origin},
                json={"spec": valid_spec, "idempotency_key": "idem-rel"},
            )
        assert len(st.release_calls) == 1
        assert st.release_calls[0]["dedup_key"] == "dk-123"
        assert st.release_calls[0]["idempotency_key"] == "idem-rel"
        assert st.release_calls[0]["principal_id"] == "alice"


def test_f7_ext_artifacts_validation_and_header_sanitization(tmp_path):
    class _SpyArtifactStore(_FakeArtifactStore):
        def __init__(self) -> None:
            self.trace_calls: List[Any] = []
            self.open_calls: List[Any] = []

        def get_run_traces(self, run_id: str, suite: str, **kwargs: Any):
            self.trace_calls.append((run_id, suite))
            return super().get_run_traces(run_id, suite, **kwargs)

        def open_artifact(self, run_id: str, rel_path: str) -> ArtifactStream:
            self.open_calls.append((run_id, rel_path))
            if rel_path == "injected.txt":
                return ArtifactStream(
                    filename='evil\\path;name"\r\n\u2603.txt',
                    media_type="text/plain\r\nX-Injected: 1",
                    content_bytes=b"safe",
                )
            return super().open_artifact(run_id, rel_path)

    spy = _SpyArtifactStore()
    _app, client, _ex, _st, _pol = _make_external_app(tmp_path, artifacts=spy)
    hdrs = {"x-test-user": "alice"}

    with client:
        assert (
            client.get(
                "/api/runs/run..bad/traces/mmlu", headers=hdrs
            ).status_code
            == 400
        )
        assert (
            client.get(
                "/api/runs/run-ext-1/traces/-badsuite", headers=hdrs
            ).status_code
            == 400
        )
        assert spy.trace_calls == []

        for bad_path in (
            ".env",
            ".git/config",
            "sub/.hidden",
            "%2e%2e/secret",
            "a\\b",
        ):
            r = client.get(
                f"/api/runs/run-ext-1/download/{bad_path}", headers=hdrs
            )
            assert r.status_code == 403, bad_path
        assert spy.open_calls == []

        inj = client.get(
            "/api/runs/run-ext-1/download/injected.txt", headers=hdrs
        )
        assert inj.status_code == 200
        cd = inj.headers["content-disposition"]
        assert cd == 'attachment; filename="pathname.txt"'
        assert inj.headers["content-type"] == "application/octet-stream"


def test_f8_health_exempt_501_logs_ext_router_auth_and_loopback(
    tmp_path, monkeypatch
):
    limiter = SlidingWindowRateLimiter(max_requests=1, window_seconds=60.0)
    app, client, ex, _st, _pol = _make_external_app(
        tmp_path, log_stream=None, rate_limiter=limiter
    )
    same_origin = "https://my-svc.a.run.app"
    valid_spec = {
        "mode": "performance",
        "models": ["google/gemma-4-E4B-it"],
        "remote_endpoint": "http://127.0.0.1:8000/v1",
        "tokenizer": "google/gemma-4-E4B-it",
    }
    with client:
        # ext_router fails closed without auth
        assert client.get("/api/plugin/ping").status_code == 401

        # Exhaust rate limiter for alice, /api/health still returns 200
        assert (
            client.get(
                "/api/capabilities", headers={"x-test-user": "alice"}
            ).status_code
            == 200
        )
        assert (
            client.get(
                "/api/capabilities", headers={"x-test-user": "alice"}
            ).status_code
            == 429
        )
        for _ in range(5):
            assert client.get("/api/health").status_code == 200

        # No log_stream + external executor -> 501 instead of AssertionError
        created = client.post(
            "/api/jobs",
            headers={"x-test-user": "bob", "Origin": same_origin},
            json={"spec": valid_spec},
        ).json()
        logs_resp = client.get(
            f"/api/jobs/{created['id']}/logs",
            headers={"x-test-user": "carol"},
        )
        assert logs_resp.status_code == 501

    # mode == "local_token" forces loopback even if flag is False
    class _SneakyLocalAuth(_FakeAuthProvider):
        mode = "local_token"
        requires_loopback_bind = False

    sneaky_ep = SimpleNamespace(
        name="sneaky_local",
        load=lambda: (
            lambda _ctx: ProviderBundle(
                auth=_SneakyLocalAuth(),
                executor=ex,
                state_store=_FakeStateStore(ex),
            )
        ),
    )
    monkeypatch.setattr(
        importlib.metadata, "entry_points", lambda **_: [sneaky_ep]
    )
    with pytest.raises(SystemExit):
        cli_main(
            [
                "--host",
                "0.0.0.0",
                "--plugin",
                "sneaky_local",
                "--results-dir",
                str(tmp_path),
            ]
        )


def test_f9_ring_buffer_eviction_last_event_id_no_dropped_lines(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("gbench.web.queue_manager._MAX_LOG_LINES", 3)
    app = create_app(
        results_dir=tmp_path / "results",
        auth_token="local-secret-token-12345",
    )
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    headers = {"Authorization": "Bearer local-secret-token-12345"}

    async def _verify_live_and_replay() -> None:
        job = app.state.db.create_job(
            spec=JobSpec(
                mode="performance",
                models=["m"],
                remote_endpoint="http://127.0.0.1:18000/v1",
                tokenizer="google/gemma-4-E4B-it",
            ),
            argv=[],
            results_dir=str(tmp_path / "results"),
        )
        jid = job["id"]
        qm = app.state.queue_manager

        async def _consume(it) -> List[tuple[str, str]]:
            out = []
            async for ev in it:
                out.append((ev.cursor, ev.line))
            return out

        # Pre-evict: publish 3 lines, subscribe live, publish 2 more, then EOF
        for i in range(3):
            qm._publish_log_line(jid, f"line-{i}")
        sub_task = asyncio.create_task(
            _consume(qm.subscribe_log_events(jid, last_event_id="1"))
        )
        await asyncio.sleep(0.02)
        qm._publish_log_line(jid, "line-3")
        qm._publish_log_line(jid, "line-4")
        app.state.db.mark_finished(jid, "succeeded", 0)
        qm._notify_log_eof(jid)
        live_events = await sub_task
        assert live_events == [
            ("2", "line-2"),
            ("3", "line-3"),
            ("4", "line-4"),
        ]

    with client:
        asyncio.run(_verify_live_and_replay())
        jobs = app.state.db.list_jobs()
        jid = jobs[0]["id"]
        with client.stream(
            "GET",
            f"/api/jobs/{jid}/logs",
            headers={**headers, "Last-Event-ID": "2"},
        ) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
        assert "id: 3\ndata: line-3\n\n" in body
        assert "id: 4\ndata: line-4\n\n" in body
        assert "line-2" not in body


def test_f11_compute_profile_validation(tmp_path):
    _app, client, _ex, _st, _pol = _make_external_app(tmp_path)
    same_origin = "https://my-svc.a.run.app"
    base_spec = {
        "mode": "performance",
        "models": ["google/gemma-4-E4B-it"],
        "remote_endpoint": "http://127.0.0.1:8000/v1",
        "tokenizer": "google/gemma-4-E4B-it",
    }
    with client:
        endpoints = ("/api/jobs", "/api/jobs/dry-run", "/api/jobs/preflight")
        for bad_prof in ("b200-8x", "unknown-pool"):
            spec = {**base_spec, "compute_profile": bad_prof}
            for ep in endpoints:
                resp = client.post(
                    ep,
                    headers={"x-test-user": "alice", "Origin": same_origin},
                    json={"spec": spec},
                )
                assert resp.status_code == 422


def test_external_csrf_allows_https_origin_behind_tls_proxy(tmp_path):
    class _NoOriginAuthProvider(_FakeAuthProvider):
        def allowed_origins(self) -> Optional[Sequence[str]]:
            return []

    ex = _FakeExecutor()
    bundle = ProviderBundle(
        auth=_NoOriginAuthProvider(),
        state_store=_FakeStateStore(ex),
        executor=ex,
        policy=_FakePolicy(),
    )
    valid_spec = {
        "mode": "performance",
        "models": ["google/gemma-4-E4B-it"],
        "remote_endpoint": "http://127.0.0.1:8000/v1",
        "tokenizer": "google/gemma-4-E4B-it",
    }

    # Plain HTTP transport (proxy terminates TLS) with X-Forwarded-Proto: https
    app_fwd = create_app(results_dir=tmp_path / "fwd", providers=bundle)
    client_fwd = TestClient(app_fwd, base_url="http://my-svc.a.run.app")
    with client_fwd:
        ok = client_fwd.post(
            "/api/jobs",
            headers={
                "x-test-user": "alice",
                "Origin": "https://my-svc.a.run.app",
                "X-Forwarded-Proto": "https",
            },
            json={"spec": valid_spec},
        )
        assert ok.status_code == 201
        bad = client_fwd.post(
            "/api/jobs",
            headers={
                "x-test-user": "alice",
                "Origin": "https://evil.example",
                "X-Forwarded-Proto": "https",
            },
            json={"spec": valid_spec},
        )
        assert bad.status_code == 403

    # tls_enabled=True forces https Origin even without X-Forwarded-Proto
    app_tls = create_app(
        results_dir=tmp_path / "tls", providers=bundle, tls_enabled=True
    )
    client_tls = TestClient(app_tls, base_url="http://my-svc.a.run.app")
    with client_tls:
        ok_tls = client_tls.post(
            "/api/jobs",
            headers={
                "x-test-user": "alice",
                "Origin": "https://my-svc.a.run.app",
            },
            json={"spec": valid_spec},
        )
        assert ok_tls.status_code == 201
        downgrade = client_tls.post(
            "/api/jobs",
            headers={
                "x-test-user": "alice",
                "Origin": "http://my-svc.a.run.app",
            },
            json={"spec": valid_spec},
        )
        assert downgrade.status_code == 403

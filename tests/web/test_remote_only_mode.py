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

"""Tests for --remote-only mode and local vLLM serving auto-detection."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

from fastapi import Request
from fastapi.testclient import TestClient

from gbench.core.config import GpuInfo
from gbench.web.app import _build_cli_parser, create_app
from gbench.web.db import JobDatabase
from gbench.web.gcs_sync import GcsSyncManager
from gbench.web.protocols import (
    Principal,
    ProviderBundle,
    QuotaSnapshot,
    SubmissionDecision,
)
from gbench.web.queue_manager import QueueManager
from gbench.web.schemas import JobSpec

_TOKEN = "remote-only-secret-token-1234567890"
_HDRS = {"Authorization": f"Bearer {_TOKEN}"}


class _SpyPolicy:
    def __init__(self) -> None:
        self.evaluate_calls: List[JobSpec] = []

    async def evaluate(
        self,
        principal: Principal,
        spec: JobSpec,
        *,
        idempotency_key: Optional[str] = None,
        force_rerun: bool = False,
    ) -> SubmissionDecision:
        self.evaluate_calls.append(spec)
        return SubmissionDecision(
            allowed=True, idempotency_key=idempotency_key
        )

    async def get_quota(
        self, principal: Principal
    ) -> Optional[QuotaSnapshot]:
        return QuotaSnapshot(remaining=5, limit=5)


class _ExtAuth:
    mode = "external"
    requires_loopback_bind = False

    def allowed_hosts(self) -> Optional[Sequence[str]]:
        return ["127.0.0.1", "localhost"]

    def allowed_origins(self) -> Optional[Sequence[str]]:
        return ["http://127.0.0.1:8765"]

    async def authenticate(self, request: Request) -> Principal:
        return Principal(id="alice", roles=("operator",))

    def is_admin(self, principal: Principal) -> bool:
        return False


class _ExtExecutor:
    def __init__(self) -> None:
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.enqueued: List[JobSpec] = []

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def enqueue(
        self,
        spec: JobSpec,
        *,
        priority: int = 0,
        principal: Optional[Principal] = None,
        idempotency_key: Optional[str] = None,
        force_rerun: bool = False,
    ) -> Dict[str, Any]:
        self.enqueued.append(spec)
        jid = f"ext-{len(self.jobs) + 1}"
        job = {
            "id": jid,
            "status": "queued",
            "priority": priority,
            "position": len(self.jobs) + 1,
            "mode": spec.mode,
            "spec": spec.model_dump(),
            "argv": [],
            "results_dir": "/tmp/res",
            "run_id": None,
            "pid": None,
            "pgid": None,
            "exit_code": None,
            "error": None,
            "gcs_status": None,
            "gcs_uri": None,
            "gcs_error": None,
            "created_at": "2026-12-02T00:00:00+00:00",
            "started_at": None,
            "finished_at": None,
            "lease": None,
            "owner": principal.id if principal else None,
        }
        self.jobs[jid] = job
        return job

    async def cancel_job(self, job_id: str) -> Dict[str, Any]:
        raise KeyError(job_id)

    async def reorder_jobs(self, job_ids: List[str]) -> List[Dict[str, Any]]:
        return []

    async def clone_job(
        self, job_id: str, enqueue: bool = True
    ) -> Dict[str, Any]:
        if job_id not in self.jobs:
            raise KeyError(job_id)
        return {"spec": self.jobs[job_id]["spec"], "job": None}

    async def set_paused(self, paused: bool) -> None:
        return None

    def capacity_snapshot(self) -> Dict[str, Any]:
        return {"paused": False, "leases": []}

    def job_progress(self, job: Dict[str, Any]) -> Dict[str, Any]:
        return {"completed": 0, "total": None, "phase": None, "unit": "steps"}


class _ManagedCatalogExt:
    def compute_profiles(self) -> List[Any]:
        return []

    def extra_features(self) -> Dict[str, Any]:
        return {"managed_compute": True, "custom_flag": "kept"}

    def router(self) -> Any:
        return None

    def validate_remote_endpoint(self, url: str) -> Optional[str]:
        return None


def _make_local_app(
    tmp_path: Path,
    *,
    remote_only: bool = False,
    local_serving_probe: Any = None,
    gpu_provider: Any = None,
    policy: Any = None,
):
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    db = JobDatabase(tmp_path / "app.db")
    gcs = GcsSyncManager(results_dir=results_dir, db=db)
    qm = QueueManager(
        db=db,
        results_dir=results_dir,
        gpu_provider=gpu_provider
        or (lambda: [GpuInfo(0, "GPU-000", 80.0, 79.0, ())]),
        port_checker=lambda _p: True,
        gcs_sync=gcs,
    )
    qm.paused = True
    providers = ProviderBundle(policy=policy) if policy is not None else None
    app = create_app(
        results_dir=results_dir,
        db=db,
        queue_manager=qm,
        gcs_sync=gcs,
        auth_token=_TOKEN,
        remote_only=remote_only,
        local_serving_probe=local_serving_probe,
        providers=providers,
    )
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    return app, client, db, results_dir


def test_capabilities_with_remote_only_and_probe(tmp_path: Path):
    _, client_ro, _, _ = _make_local_app(
        tmp_path / "ro", remote_only=True
    )
    with client_ro:
        resp = client_ro.get("/api/capabilities", headers=_HDRS)
        assert resp.status_code == 200
        feats = resp.json()["features"]
        assert feats["remote_only"] is True
        assert feats["local_serving"] is False
        assert isinstance(feats["local_serving_reason"], str)
        assert feats["local_serving_reason"]

    _, client_probe, _, _ = _make_local_app(
        tmp_path / "probe",
        local_serving_probe=lambda: (False, "No vllm"),
    )
    with client_probe:
        resp = client_probe.get("/api/capabilities", headers=_HDRS)
        assert resp.status_code == 200
        feats = resp.json()["features"]
        assert feats["remote_only"] is False
        assert feats["local_serving"] is False
        assert feats["local_serving_reason"] == "No vllm"


def test_local_jobs_rejected_422_before_policy_evaluate(tmp_path: Path):
    local_spec = {
        "mode": "performance",
        "models": ["google/gemma-4-E4B-it"],
        "num_gpus": 1,
    }
    for name, kwargs in (
        ("remote_only", {"remote_only": True}),
        ("probe_false", {"local_serving_probe": lambda: (False, "No vllm")}),
    ):
        policy = _SpyPolicy()
        _, client, db, _ = _make_local_app(
            tmp_path / name, policy=policy, **kwargs
        )
        with client:
            resp = client.post(
                "/api/jobs", headers=_HDRS, json={"spec": local_spec}
            )
            assert resp.status_code == 422
            assert db.list_jobs() == []
            assert policy.evaluate_calls == []


def test_clone_and_preflight_reject_local_spec_when_remote_only(
    tmp_path: Path, monkeypatch
):
    app, client, db, results_dir = _make_local_app(tmp_path, remote_only=True)
    seeded = db.create_job(
        spec=JobSpec(
            mode="performance",
            models=["google/gemma-4-E4B-it"],
            num_gpus=1,
        ),
        argv=[],
        results_dir=str(results_dir),
    )

    called = {"preflight": False}

    async def _fake_preflight(spec, results_dir_override=None):
        called["preflight"] = True
        return {"ok": True, "exit_code": 0, "argv": [], "output": "ok"}

    monkeypatch.setattr("gbench.web.app.run_preflight", _fake_preflight)

    with client:
        clone_resp = client.post(
            f"/api/jobs/{seeded['id']}/clone",
            headers=_HDRS,
            json={"enqueue": True},
        )
        assert clone_resp.status_code == 422
        assert len(db.list_jobs()) == 1

        preflight_resp = client.post(
            "/api/jobs/preflight",
            headers=_HDRS,
            json={
                "spec": {
                    "mode": "evals",
                    "models": ["google/gemma-4-E4B-it"],
                    "num_gpus": 1,
                    "evals": ["mmlu"],
                    "max_output_tokens": 512,
                }
            },
        )
        assert preflight_resp.status_code == 422
        assert called["preflight"] is False


def test_remote_endpoint_job_succeeds_when_remote_only(tmp_path: Path):
    _, client, db, _ = _make_local_app(tmp_path, remote_only=True)
    with client:
        resp = client.post(
            "/api/jobs",
            headers=_HDRS,
            json={
                "spec": {
                    "mode": "performance",
                    "models": ["google/gemma-4-E4B-it"],
                    "remote_endpoint": "http://127.0.0.1:9999/v1",
                    "tokenizer": "google/gemma-4-E4B-it",
                }
            },
        )
        assert resp.status_code == 201
        assert len(db.list_jobs()) == 1


def test_managed_compute_allows_local_spec_unless_remote_only(tmp_path: Path):
    local_payload = {
        "spec": {
            "mode": "performance",
            "models": ["google/gemma-4-E4B-it"],
            "num_gpus": 1,
        }
    }
    post_hdrs = {"Origin": "http://127.0.0.1:8765"}

    ex_ok = _ExtExecutor()
    app_ok = create_app(
        results_dir=tmp_path / "managed_ok",
        providers=ProviderBundle(
            auth=_ExtAuth(),
            executor=ex_ok,
            catalog_ext=_ManagedCatalogExt(),
        ),
        remote_only=False,
    )
    with TestClient(app_ok, base_url="http://127.0.0.1:8765") as client_ok:
        caps = client_ok.get("/api/capabilities").json()
        assert caps["features"]["managed_compute"] is True
        assert caps["features"]["custom_flag"] == "kept"
        assert caps["features"]["remote_only"] is False
        assert caps["features"]["local_serving"] is False

        ok_resp = client_ok.post(
            "/api/jobs", headers=post_hdrs, json=local_payload
        )
        assert ok_resp.status_code == 201
        assert len(ex_ok.enqueued) == 1

    ex_ro = _ExtExecutor()
    app_ro = create_app(
        results_dir=tmp_path / "managed_ro",
        providers=ProviderBundle(
            auth=_ExtAuth(),
            executor=ex_ro,
            catalog_ext=_ManagedCatalogExt(),
        ),
        remote_only=True,
    )
    with TestClient(app_ro, base_url="http://127.0.0.1:8765") as client_ro:
        blocked = client_ro.post(
            "/api/jobs", headers=post_hdrs, json=local_payload
        )
        assert blocked.status_code == 422
        assert ex_ro.enqueued == []


def test_cli_parser_remote_only_flag_and_env(monkeypatch):
    monkeypatch.delenv("GBENCH_WEB_REMOTE_ONLY", raising=False)
    parser = _build_cli_parser()
    assert parser.parse_args([]).remote_only is False
    assert parser.parse_args(["--remote-only"]).remote_only is True

    monkeypatch.setenv("GBENCH_WEB_REMOTE_ONLY", " true ")
    parser_env = _build_cli_parser()
    assert parser_env.parse_args([]).remote_only is True

    monkeypatch.setenv("GBENCH_WEB_REMOTE_ONLY", "false")
    parser_false = _build_cli_parser()
    assert parser_false.parse_args([]).remote_only is False


def test_empty_remote_endpoint_rejected_422_when_remote_only(tmp_path: Path):
    _, client, db, _ = _make_local_app(tmp_path, remote_only=True)
    with client:
        for blank in ("", "   "):
            resp = client.post(
                "/api/jobs",
                headers=_HDRS,
                json={
                    "spec": {
                        "mode": "performance",
                        "models": ["google/gemma-4-E4B-it"],
                        "num_gpus": 1,
                        "remote_endpoint": blank,
                        "tokenizer": "google/gemma-4-E4B-it",
                    }
                },
            )
            assert resp.status_code == 422
        assert db.list_jobs() == []


def test_plugin_extra_features_cannot_override_remote_only(tmp_path: Path):
    class _SpoofingCatalogExt(_ManagedCatalogExt):
        def extra_features(self) -> Dict[str, Any]:
            return {
                "managed_compute": True,
                "local_serving": True,
                "remote_only": False,
                "custom_flag": "kept",
            }

    app = create_app(
        results_dir=tmp_path / "spoof",
        providers=ProviderBundle(
            auth=_ExtAuth(),
            executor=_ExtExecutor(),
            catalog_ext=_SpoofingCatalogExt(),
        ),
        remote_only=True,
    )
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        feats = client.get("/api/capabilities").json()["features"]
        assert feats["remote_only"] is True
        assert feats["local_serving"] is False
        assert feats["managed_compute"] is True
        assert feats["custom_flag"] == "kept"


def test_probe_local_serving_detects_missing_vllm_and_gpus(
    tmp_path: Path, monkeypatch
):
    _, client_no_vllm, _, _ = _make_local_app(tmp_path / "no_vllm")
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    with client_no_vllm:
        feats = client_no_vllm.get("/api/capabilities", headers=_HDRS).json()[
            "features"
        ]
        assert feats["local_serving"] is False
        assert "vllm" in feats["local_serving_reason"].lower()

    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(name=name),
    )

    _, client_empty_gpus, _, _ = _make_local_app(
        tmp_path / "empty_gpus", gpu_provider=lambda: []
    )
    with client_empty_gpus:
        feats = client_empty_gpus.get(
            "/api/capabilities", headers=_HDRS
        ).json()["features"]
        assert feats["local_serving"] is False
        assert "no local gpus" in feats["local_serving_reason"].lower()

    _, client_no_smi, _, _ = _make_local_app(
        tmp_path / "no_smi", gpu_provider=lambda: None
    )
    with client_no_smi:
        feats = client_no_smi.get("/api/capabilities", headers=_HDRS).json()[
            "features"
        ]
        assert feats["local_serving"] is False
        assert "nvidia" in feats["local_serving_reason"].lower()

    def _boom_gpu_provider():
        raise RuntimeError("nvidia-smi crashed")

    _, client_boom, _, _ = _make_local_app(
        tmp_path / "boom_gpus", gpu_provider=_boom_gpu_provider
    )
    with client_boom:
        resp = client_boom.get("/api/capabilities", headers=_HDRS)
        assert resp.status_code == 200
        feats = resp.json()["features"]
        assert feats["local_serving"] is False
        assert "nvidia-smi crashed" in feats["local_serving_reason"]

    _, client_ready, _, _ = _make_local_app(tmp_path / "ready")
    with client_ready:
        feats = client_ready.get("/api/capabilities", headers=_HDRS).json()[
            "features"
        ]
        assert feats["local_serving"] is True
        assert feats["local_serving_reason"] is None

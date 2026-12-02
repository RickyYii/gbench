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

"""Unit and integration tests for hosted local_token mode in gbench.web."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional, Sequence

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from gbench.utils.redaction import redact_text
from gbench.web.app import _build_cli_parser, cli_main, create_app
from gbench.web.cli_contract import build_subprocess_env
from gbench.web.protocols import Principal, ProviderBundle
from gbench.web.security import (
    MIN_HOSTED_AUTH_TOKEN_LEN,
    SessionManager,
    SlidingWindowRateLimiter,
    is_allowed_host_header,
    parse_allowed_hosts_csv,
    parse_allowed_origins_csv,
    redact_log_line,
    validate_hosted_auth_token,
)

_VALID_TOKEN = "hosted-secret-token-with-32-plus-characters-012345"


def test_validate_hosted_auth_token_accepts_and_rejects_without_echo():
    assert validate_hosted_auth_token(_VALID_TOKEN) == _VALID_TOKEN
    exact_min = "a" * MIN_HOSTED_AUTH_TOKEN_LEN
    assert validate_hosted_auth_token(exact_min) == exact_min

    for bad in (
        "",
        "short-secret-value",
        "   ",
        " " + "a" * 32,
        "a" * 32 + " ",
        "a" * 16 + "\n" + "b" * 20,
        "a" * 16 + "\t" + "b" * 20,
        "a" * 16 + "\x00" + "b" * 20,
        "a" * 16 + "\x7f" + "b" * 20,
    ):
        with pytest.raises(ValueError) as exc_info:
            validate_hosted_auth_token(bad)
        if bad.strip():
            assert bad not in str(exc_info.value)

    with pytest.raises(ValueError):
        validate_hosted_auth_token(None)  # type: ignore[arg-type]


def test_parse_allowed_hosts_csv_validation_and_normalization():
    assert parse_allowed_hosts_csv(None) == ()
    assert parse_allowed_hosts_csv("") == ()
    assert parse_allowed_hosts_csv(" , , ") == ()

    parsed = parse_allowed_hosts_csv(
        " *.RUN.APP , 127.0.0.1 , localhost , [::1] , *.a.run.app , 127.0.0.1 "
    )
    assert parsed == (
        "*.run.app",
        "127.0.0.1",
        "localhost",
        "::1",
        "*.a.run.app",
    )

    assert is_allowed_host_header("127.0.0.1", parsed) is True
    assert is_allowed_host_header("localhost:8080", parsed) is True
    assert is_allowed_host_header("my-svc.a.run.app", parsed) is True
    assert is_allowed_host_header("evil.example.com", parsed) is False
    assert is_allowed_host_header("notrun.app", parsed) is False

    for bad in (
        "*",
        "*.",
        "*.com",
        "*.app",
        "foo*.run.app",
        "*.*.run.app",
        "my-svc.a.run.app:8080",
        "127.0.0.1:8080",
        "[::1]:8080",
        "my-svc.a.run.app/path",
        "user@my-svc.a.run.app",
        "my-svc.a.run.app?q=1",
        "my-svc.a.run.app\\x",
        "bad host.run.app",
        "bad\nhost.run.app",
        "[::1",
        "::1]",
    ):
        with pytest.raises(ValueError):
            parse_allowed_hosts_csv(bad)


def test_parse_allowed_origins_csv_validation_and_normalization():
    assert parse_allowed_origins_csv(None) == ()
    assert parse_allowed_origins_csv("") == ()

    parsed = parse_allowed_origins_csv(
        " https://My-Svc.a.run.app/ , http://127.0.0.1:8080/ , "
        "https://my-svc.a.run.app "
    )
    assert parsed == ("https://my-svc.a.run.app", "http://127.0.0.1:8080")

    for bad in (
        "*",
        "/",
        "https://my-svc.a.run.app/subpath",
        "https://my-svc.a.run.app?a=1",
        "https://my-svc.a.run.app#frag",
        "https://user:pass@my-svc.a.run.app",
        "https://@my-svc.a.run.app",
        "javascript:alert(1)",
        "ftp://my-svc.a.run.app",
        "https://*.run.app",
        "https://:8080",
        "https://my-svc\n.a.run.app",
        "https://my-svc.a.run.app\x00",
    ):
        with pytest.raises(ValueError):
            parse_allowed_origins_csv(bad)


def test_cli_parser_has_no_auth_token_flag_and_exposes_allow_flags():
    parser = _build_cli_parser()
    option_strings = {
        opt for action in parser._actions for opt in action.option_strings
    }
    assert "--auth-token" not in option_strings
    assert "--allowed-hosts" in option_strings
    assert "--allowed-origins" in option_strings


def test_cli_main_hosted_bind_guards_and_secret_hygiene(
    tmp_path: Path, monkeypatch, capsys
):
    monkeypatch.delenv("GBENCH_WEB_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("GBENCH_WEB_ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("GBENCH_WEB_ALLOWED_ORIGINS", raising=False)

    ran: Dict[str, Any] = {}
    monkeypatch.setattr(
        "gbench.web.app.uvicorn.run",
        lambda app, host, port, log_level: ran.update(
            {"app": app, "host": host, "port": port}
        ),
    )

    # 1. --host 0.0.0.0 with neither env var -> exit 2
    with pytest.raises(SystemExit) as exc1:
        cli_main(["--host", "0.0.0.0", "--results-dir", str(tmp_path)])
    assert exc1.value.code == 2

    # 2. --host 0.0.0.0 with only GBENCH_WEB_AUTH_TOKEN -> exit 2
    monkeypatch.setenv("GBENCH_WEB_AUTH_TOKEN", _VALID_TOKEN)
    with pytest.raises(SystemExit) as exc2:
        cli_main(["--host", "0.0.0.0", "--results-dir", str(tmp_path)])
    assert exc2.value.code == 2
    monkeypatch.delenv("GBENCH_WEB_AUTH_TOKEN")

    # 3. --host 0.0.0.0 with only GBENCH_WEB_ALLOWED_HOSTS -> exit 2
    monkeypatch.setenv("GBENCH_WEB_ALLOWED_HOSTS", "*.run.app")
    with pytest.raises(SystemExit) as exc3:
        cli_main(["--host", "0.0.0.0", "--results-dir", str(tmp_path)])
    assert exc3.value.code == 2
    monkeypatch.delenv("GBENCH_WEB_ALLOWED_HOSTS")

    # 4. --host 0.0.0.0 with short token -> exit 2 and never echoes token
    short_secret = "too-short-secret-value"
    monkeypatch.setenv("GBENCH_WEB_AUTH_TOKEN", short_secret)
    monkeypatch.setenv("GBENCH_WEB_ALLOWED_HOSTS", "*.run.app")
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc4:
        cli_main(["--host", "0.0.0.0", "--results-dir", str(tmp_path)])
    assert exc4.value.code == 2
    captured4 = capsys.readouterr()
    assert short_secret not in captured4.out
    assert short_secret not in captured4.err

    # 5. --host 127.0.0.1 with short token -> exit 2
    with pytest.raises(SystemExit) as exc5:
        cli_main(["--host", "127.0.0.1", "--results-dir", str(tmp_path)])
    assert exc5.value.code == 2

    # 6. --host 127.0.0.1 with whitespace-only token -> exit 2
    monkeypatch.setenv("GBENCH_WEB_AUTH_TOKEN", "   ")
    with pytest.raises(SystemExit) as exc6:
        cli_main(["--host", "127.0.0.1", "--results-dir", str(tmp_path)])
    assert exc6.value.code == 2

    # 7. --host 0.0.0.0 with valid token + allowed hosts -> succeeds, no leak
    monkeypatch.setenv("GBENCH_WEB_AUTH_TOKEN", _VALID_TOKEN)
    monkeypatch.setenv(
        "GBENCH_WEB_ALLOWED_HOSTS", "*.run.app,127.0.0.1,localhost"
    )
    capsys.readouterr()
    rc = cli_main(
        [
            "--host",
            "0.0.0.0",
            "--port",
            "8080",
            "--tls-enabled",
            "--results-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    assert ran["host"] == "0.0.0.0"
    assert ran["port"] == 8080
    captured7 = capsys.readouterr()
    assert _VALID_TOKEN not in captured7.out
    assert _VALID_TOKEN not in captured7.err
    assert "GBENCH_WEB_AUTH_TOKEN" in captured7.out


def test_create_app_rejects_invalid_allowed_hosts_or_origins(tmp_path: Path):
    with pytest.raises(ValueError):
        create_app(results_dir=tmp_path, allowed_hosts=["*"])
    with pytest.raises(ValueError):
        create_app(results_dir=tmp_path, allowed_hosts=["*.com"])
    with pytest.raises(ValueError):
        create_app(results_dir=tmp_path, allowed_origins=["*"])
    with pytest.raises(ValueError):
        create_app(
            results_dir=tmp_path,
            allowed_origins=["https://my-svc.a.run.app/badpath"],
        )


def test_hosted_token_mode_end_to_end_host_origin_cookie_and_redaction(
    tmp_path: Path, monkeypatch
):
    limiter = SlidingWindowRateLimiter(max_requests=20, window_seconds=60.0)
    app = create_app(
        results_dir=tmp_path / "results",
        auth_token=_VALID_TOKEN,
        allowed_hosts=["*.run.app", "127.0.0.1"],
        allowed_origins=["https://ui.example.com"],
        tls_enabled=True,
        rate_limiter=limiter,
    )
    client = TestClient(app, base_url="https://my-svc-123.a.run.app")

    with client:
        # Host header checks on /api/health
        ok_health = client.get(
            "/api/health", headers={"Host": "my-svc-123.a.run.app"}
        )
        assert ok_health.status_code == 200
        assert ok_health.json() == {"status": "ok"}

        bad_host = client.get(
            "/api/health", headers={"Host": "evil.example.com"}
        )
        assert bad_host.status_code == 403

        suffix_bypass = client.get(
            "/api/health", headers={"Host": "fakerun.app"}
        )
        assert suffix_bypass.status_code == 403

        # Unauthenticated /api/jobs -> 401
        assert client.get("/api/jobs").status_code == 401

        # Wrong token -> 401
        wrong_login = client.post(
            "/api/auth/session",
            headers={
                "Origin": "https://my-svc-123.a.run.app",
                "X-Forwarded-Proto": "https",
            },
            json={"token": "wrong-token"},
        )
        assert wrong_login.status_code == 401

        # Cross-origin POST /api/auth/session -> 403
        cross_origin = client.post(
            "/api/auth/session",
            headers={
                "Origin": "https://evil.example.com",
                "X-Forwarded-Proto": "https",
            },
            json={"token": _VALID_TOKEN},
        )
        assert cross_origin.status_code == 403

        # Sec-Fetch-Site: cross-site without Origin -> 403
        cross_site = client.post(
            "/api/auth/session",
            headers={
                "Sec-Fetch-Site": "cross-site",
                "X-Forwarded-Proto": "https",
            },
            json={"token": _VALID_TOKEN},
        )
        assert cross_site.status_code == 403

        # Valid token + same-origin HTTPS -> 200 + hardened __Host- cookie
        login = client.post(
            "/api/auth/session",
            headers={
                "Origin": "https://my-svc-123.a.run.app",
                "X-Forwarded-Proto": "https",
            },
            json={"token": _VALID_TOKEN},
        )
        assert login.status_code == 200
        body = login.json()
        assert body["authenticated"] is True
        csrf_token = body["csrf_token"]
        assert len(csrf_token) >= 32

        set_cookie = login.headers.get("set-cookie", "")
        assert "__Host-gbench_session=" in set_cookie
        assert "HttpOnly" in set_cookie
        assert "Secure" in set_cookie
        assert (
            "SameSite=strict" in set_cookie or "SameSite=Strict" in set_cookie
        )

        # Authenticated GET /api/jobs via cookie -> 200
        jobs = client.get("/api/jobs")
        assert jobs.status_code == 200

        # Mutating POST with untrusted Origin blocked -> 403
        bad_post = client.post(
            "/api/queue/pause",
            headers={
                "Origin": "https://evil.example.com",
                "X-GBench-CSRF": csrf_token,
            },
        )
        assert bad_post.status_code == 403

        # Mutating POST with explicit allowed_origin + CSRF -> 200
        ok_post = client.post(
            "/api/queue/pause",
            headers={
                "Origin": "https://ui.example.com",
                "X-GBench-CSRF": csrf_token,
            },
        )
        assert ok_post.status_code == 200
        assert ok_post.json()["paused"] is True

    # Redactor masks configured token
    redacted = redact_text(f"leak {_VALID_TOKEN}")
    assert _VALID_TOKEN not in redacted
    assert "[REDACTED]" in redacted

    monkeypatch.setenv("GBENCH_WEB_AUTH_TOKEN", _VALID_TOKEN)
    line_redacted = redact_log_line(f"env leak {_VALID_TOKEN}")
    assert _VALID_TOKEN not in line_redacted
    assert "[REDACTED]" in line_redacted


def test_hosted_token_mode_session_endpoint_rate_limited(tmp_path: Path):
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60.0)
    app = create_app(
        results_dir=tmp_path / "results",
        auth_token=_VALID_TOKEN,
        allowed_hosts=["*.run.app"],
        tls_enabled=True,
        rate_limiter=limiter,
    )
    client = TestClient(app, base_url="https://my-svc-123.a.run.app")
    hdrs = {
        "Origin": "https://my-svc-123.a.run.app",
        "X-Forwarded-Proto": "https",
    }
    with client:
        assert (
            client.post(
                "/api/auth/session", headers=hdrs, json={"token": "bad1"}
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/api/auth/session", headers=hdrs, json={"token": "bad2"}
            ).status_code
            == 401
        )
        blocked = client.post(
            "/api/auth/session", headers=hdrs, json={"token": _VALID_TOKEN}
        )
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers


def test_hosted_token_mode_x_forwarded_proto_https_proxy(tmp_path: Path):
    app = create_app(
        results_dir=tmp_path / "results",
        auth_token=_VALID_TOKEN,
        allowed_hosts=["*.run.app"],
        tls_enabled=False,
    )
    # Cloud Run terminates TLS and forwards plain HTTP with X-Forwarded-Proto
    client = TestClient(app, base_url="http://my-svc-123.a.run.app")
    with client:
        ok = client.post(
            "/api/auth/session",
            headers={
                "Origin": "https://my-svc-123.a.run.app",
                "X-Forwarded-Proto": "https",
            },
            json={"token": _VALID_TOKEN},
        )
        assert ok.status_code == 200
        bad = client.post(
            "/api/auth/session",
            headers={
                "Origin": "https://evil.example.com",
                "X-Forwarded-Proto": "https",
            },
            json={"token": _VALID_TOKEN},
        )
        assert bad.status_code == 403


def test_session_manager_and_create_app_token_validation(tmp_path: Path):
    for bad in ("", "   ", "a" * 15, "valid-16-chars!\n", "valid 16 chars!!"):
        with pytest.raises(ValueError) as exc_info:
            SessionManager(bootstrap_token=bad)
        if bad.strip():
            assert bad not in str(exc_info.value)

    with pytest.raises(ValueError):
        SessionManager(bootstrap_token=12345)  # type: ignore[arg-type]

    # 16-char token works for local loopback create_app (backwards compat)
    local_app = create_app(
        results_dir=tmp_path / "local", auth_token="local-16-char-ok"
    )
    assert local_app.state.sessions.bootstrap_token == "local-16-char-ok"

    # Hosted mode (allowed_hosts non-empty) requires >= 32 chars
    with pytest.raises(ValueError):
        create_app(
            results_dir=tmp_path / "hosted",
            auth_token="local-secret-token-12345",
            allowed_hosts=["*.run.app"],
        )


def test_build_subprocess_env_strips_web_auth_tokens(monkeypatch):
    monkeypatch.setenv("GBENCH_WEB_AUTH_TOKEN", _VALID_TOKEN)
    monkeypatch.setenv("GBENCH_WEB_TOKEN", "legacy-web-token-123456")
    monkeypatch.setenv("GBENCH_KEEP_ME", "preserved-value")

    env = build_subprocess_env()
    assert "GBENCH_WEB_AUTH_TOKEN" not in env
    assert "GBENCH_WEB_TOKEN" not in env
    assert env["GBENCH_KEEP_ME"] == "preserved-value"


def test_hosted_tls_omits_plain_http_loopback_cors_origins(tmp_path: Path):
    app = create_app(
        results_dir=tmp_path / "results",
        auth_token=_VALID_TOKEN,
        allowed_hosts=["*.run.app"],
        allowed_origins=["https://ui.example.com"],
        port=8765,
        tls_enabled=True,
    )
    client = TestClient(app, base_url="https://my-svc.a.run.app")
    with client:
        plain_loopback = client.get(
            "/api/health", headers={"Origin": "http://127.0.0.1:8765"}
        )
        assert "access-control-allow-origin" not in plain_loopback.headers

        blocked_post = client.post(
            "/api/auth/session",
            headers={"Origin": "http://127.0.0.1:8765"},
            json={"token": _VALID_TOKEN},
        )
        assert blocked_post.status_code == 403

        allowed_cors = client.get(
            "/api/health", headers={"Origin": "https://ui.example.com"}
        )
        assert (
            allowed_cors.headers.get("access-control-allow-origin")
            == "https://ui.example.com"
        )


def test_tls_enabled_env_strips_whitespace(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GBENCH_WEB_TLS_ENABLED", " true ")
    monkeypatch.setenv("GBENCH_WEB_AUTH_TOKEN", _VALID_TOKEN)
    monkeypatch.setenv("GBENCH_WEB_ALLOWED_HOSTS", "*.run.app")
    captured: Dict[str, Any] = {}

    def _fake_run(app, host, port, log_level):
        captured["app"] = app

    monkeypatch.setattr("gbench.web.app.uvicorn.run", _fake_run)
    rc = cli_main(
        ["--host", "0.0.0.0", "--results-dir", str(tmp_path / "results")]
    )
    assert rc == 0

    client = TestClient(captured["app"], base_url="https://my-svc.a.run.app")
    with client:
        res = client.post(
            "/api/auth/session",
            headers={"Origin": "https://my-svc.a.run.app"},
            json={"token": _VALID_TOKEN},
        )
        assert res.status_code == 200
        assert "__Host-gbench_session=" in res.headers.get("set-cookie", "")
        assert "Strict-Transport-Security" in res.headers


def test_dedicated_auth_session_limiter_isolation_and_xff_immunity(
    tmp_path: Path,
):
    app = create_app(
        results_dir=tmp_path / "results",
        auth_token=_VALID_TOKEN,
        allowed_hosts=["*.run.app"],
        tls_enabled=True,
    )
    client = TestClient(app, base_url="https://my-svc.a.run.app")
    hdrs = {"Origin": "https://my-svc.a.run.app"}
    with client:
        for i in range(20):
            r = client.post(
                "/api/auth/session",
                headers={
                    **hdrs,
                    "X-Forwarded-For": f"203.0.113.{i + 1}",
                },
                json={"token": "wrong-token"},
            )
            assert r.status_code == 401

        # 21st POST /api/auth/session is rate limited even with new XFF
        blocked = client.post(
            "/api/auth/session",
            headers={**hdrs, "X-Forwarded-For": "198.51.100.99"},
            json={"token": _VALID_TOKEN},
        )
        assert blocked.status_code == 429

        # General /api/* traffic stays isolated on general limiter
        jobs_resp = client.get(
            "/api/jobs", headers={"Authorization": f"Bearer {_VALID_TOKEN}"}
        )
        assert jobs_resp.status_code == 200


def test_rate_limiter_prunes_stale_buckets_over_4096():
    now = [100.0]
    limiter = SlidingWindowRateLimiter(
        max_requests=2, window_seconds=10.0, clock=lambda: now[0]
    )
    for i in range(4100):
        assert limiter.allow(f"ip-{i}")[0] is True
    assert len(limiter._hits) == 4100

    now[0] += 20.0
    assert limiter.allow("fresh-ip")[0] is True
    assert len(limiter._hits) == 1


def test_hosted_host_origin_and_bind_edge_cases(tmp_path: Path, monkeypatch):
    app = create_app(
        results_dir=tmp_path / "results",
        auth_token=_VALID_TOKEN,
        allowed_hosts=["*.run.app", "2001:db8::1"],
        tls_enabled=True,
    )
    client = TestClient(app, base_url="https://my-svc.a.run.app")
    with client:
        for bad_host in (
            "run.app",
            "evil.run.app.attacker.com",
            "my-svc.a.run.app.",
        ):
            r = client.get("/api/health", headers={"Host": bad_host})
            assert r.status_code == 403, bad_host

        for ok_host in (
            "MY-SVC.A.RUN.APP",
            "[::1]:8080",
            "[2001:db8::1]:8080",
        ):
            r = client.get("/api/health", headers={"Host": ok_host})
            assert r.status_code == 200, ok_host

        # Origin: null and Origin: "" rejected
        for bad_origin in ("null", ""):
            r = client.post(
                "/api/auth/session",
                headers={"Origin": bad_origin},
                json={"token": _VALID_TOKEN},
            )
            assert r.status_code == 403

        # Multi-value X-Forwarded-Proto uses leftmost hop ("https")
        ok_fwd = client.post(
            "/api/auth/session",
            headers={
                "Origin": "https://my-svc.a.run.app",
                "X-Forwarded-Proto": "https, http",
            },
            json={"token": _VALID_TOKEN},
        )
        assert ok_fwd.status_code == 200

        downgrade_fwd = client.post(
            "/api/auth/session",
            headers={
                "Origin": "http://my-svc.a.run.app",
                "X-Forwarded-Proto": "https, http",
            },
            json={"token": _VALID_TOKEN},
        )
        assert downgrade_fwd.status_code == 403

    # create_app(allowed_hosts=[]) stays loopback-only
    empty_hosts_app = create_app(
        results_dir=tmp_path / "empty_hosts",
        auth_token=_VALID_TOKEN,
        allowed_hosts=[],
    )
    empty_client = TestClient(empty_hosts_app, base_url="http://127.0.0.1:8765")
    with empty_client:
        assert empty_client.get("/api/health").status_code == 200
        assert (
            empty_client.get(
                "/api/health", headers={"Host": "my-svc.a.run.app"}
            ).status_code
            == 403
        )

    # CLI non-loopback bind edge cases
    monkeypatch.delenv("GBENCH_WEB_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("GBENCH_WEB_ALLOWED_HOSTS", raising=False)
    for bad_bind in ("::", "10.0.0.5"):
        with pytest.raises(SystemExit) as exc:
            cli_main(["--host", bad_bind, "--results-dir", str(tmp_path)])
        assert exc.value.code == 2

    monkeypatch.setenv("GBENCH_WEB_AUTH_TOKEN", _VALID_TOKEN)
    monkeypatch.setenv("GBENCH_WEB_ALLOWED_HOSTS", " , , ")
    with pytest.raises(SystemExit) as exc_csv:
        cli_main(["--host", "0.0.0.0", "--results-dir", str(tmp_path)])
    assert exc_csv.value.code == 2

    # local_token plugin refuses 0.0.0.0 even when hosted env vars are set
    class _LoopbackLocalPlugin:
        mode = "local_token"
        requires_loopback_bind = True

        def allowed_hosts(self) -> Optional[Sequence[str]]:
            return None

        def allowed_origins(self) -> Optional[Sequence[str]]:
            return None

        async def authenticate(self, request: Request) -> Principal:
            raise AssertionError("not used")

        def is_admin(self, principal: Principal) -> bool:
            return False

    ep = SimpleNamespace(
        name="local_plugin",
        load=lambda: (
            lambda _ctx: ProviderBundle(auth=_LoopbackLocalPlugin())
        ),
    )
    monkeypatch.setattr(
        importlib.metadata, "entry_points", lambda **_: [ep]
    )
    monkeypatch.setenv("GBENCH_WEB_ALLOWED_HOSTS", "*.run.app")
    with pytest.raises(SystemExit) as exc_plug:
        cli_main(
            [
                "--host",
                "0.0.0.0",
                "--plugin",
                "local_plugin",
                "--results-dir",
                str(tmp_path),
            ]
        )
    assert exc_plug.value.code == 2

"""WP5 Lium REST API client with dry-run default, price caps, and guaranteed pod teardown."""

from __future__ import annotations

import os
import re
import shlex
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx

from livecam.obs.logger import ObsLogger

LIUM_API_BASE = "https://lium.io/api"
LIUM_CLIENT_VERSION = "0.47.3"


class _RateLimiter:
    """Process-wide sliding-window limiter.

    Lium allows 3 requests per 5 s per client IP; every LiumClient in the process (prefetch threads, reaper,
    guard) shares one budget. Cross-process collisions are absorbed by the 429 retry with Retry-After in
    `LiumClient._request`.
    """

    def __init__(self, max_calls: int, per_s: float) -> None:
        self._max = max(1, max_calls)
        self._per = max(0.1, per_s)
        self._calls: list[float] = []
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                self._calls = [t for t in self._calls if now - t < self._per]
                if len(self._calls) < self._max:
                    self._calls.append(now)
                    return
                wait = self._per - (now - self._calls[0]) + 0.05
            time.sleep(wait)


_LIUM_LIMITER = _RateLimiter(
    int(os.environ.get("LIVECAM_LIUM_RATE_CALLS", "3")),
    float(os.environ.get("LIVECAM_LIUM_RATE_WINDOW_S", "5")),
)
_RETRY_STATUSES = {429, 502, 503, 504}
_MAX_ATTEMPTS = 6


class LiumApiError(RuntimeError):
    """Structured error raised from Lium REST API error envelopes."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        hint: str = "",
        request_id: str = "",
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        self.hint = hint
        self.request_id = request_id
        detail = f"Lium API HTTP {status_code} ({code}): {message}"
        if hint:
            detail += f" — {hint}"
        if request_id:
            detail += f" [req={request_id}]"
        super().__init__(detail)


@dataclass(frozen=True)
class SshTarget:
    user: str
    host: str
    port: int = 22
    raw_cmd: str = ""

    def ssh_args(self) -> list[str]:
        return [
            "ssh",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ConnectTimeout=15",
            "-p",
            str(self.port),
            f"{self.user}@{self.host}",
        ]

    def scp_args(self, local_path: str, remote_path: str) -> list[str]:
        return [
            "scp",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ConnectTimeout=15",
            "-P",
            str(self.port),
            local_path,
            f"{self.user}@{self.host}:{remote_path}",
        ]


def parse_ssh_connect_cmd(cmd: str) -> SshTarget | None:
    """Parse Lium's `ssh_connect_cmd` (e.g. 'ssh root@1.2.3.4 -p 22222') into SshTarget."""
    text = cmd.strip()
    if not text:
        return None
    tokens = shlex.split(text)
    port = 22
    target = ""
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "-p" and i + 1 < len(tokens):
            port = int(tokens[i + 1])
            i += 2
            continue
        if tok.startswith("-p") and len(tok) > 2 and tok[2:].isdigit():
            port = int(tok[2:])
            i += 1
            continue
        if "@" in tok and not tok.startswith("-"):
            target = tok
        i += 1
    if not target:
        m = re.search(r"([A-Za-z0-9._-]+)@([A-Za-z0-9._:-]+)", text)
        if not m:
            return None
        return SshTarget(user=m.group(1), host=m.group(2), port=port, raw_cmd=text)
    user, host = target.split("@", 1)
    return SshTarget(user=user, host=host, port=port, raw_cmd=text)


_DRY_RUN_PLACEHOLDER_PUBKEY = (
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIMockDryRunKeyOnlyForQuoteCheck000000000000 dryrun@livecam"
)


@dataclass(frozen=True)
class RentSpec:
    """Parameters for `POST /api/executors/rent-by-spec`."""

    gpu_type: str
    gpu_count: int = 1
    max_price_per_gpu_hour: float = 0.80
    pod_name: str = "livecam-eval"
    user_public_key: str = ""
    termination_hours: int = 1  # Server-side kill switch if orchestrator crashes
    docker_in_docker: bool = False
    country: str | None = None
    template_id: str | None = None
    min_vram_gb: int | None = None
    min_disk_gb: int | None = None  # floor on the pod's disk (model weights + recordings)
    min_ram_gb: int | None = None

    def to_payload(self, *, dry_run: bool) -> dict[str, Any]:
        if not (1 <= self.gpu_count <= 8):
            raise ValueError(f"gpu_count must be 1..8, got {self.gpu_count}")
        if not (1 <= self.termination_hours <= 720):
            raise ValueError(f"termination_hours must be 1..720, got {self.termination_hours}")
        if self.max_price_per_gpu_hour <= 0:
            raise ValueError("max_price_per_gpu_hour must be > 0")
        if not dry_run and not self.user_public_key.strip():
            raise ValueError("user_public_key is required for non-dry-run pod rentals")

        body: dict[str, Any] = {
            "gpu_type": self.gpu_type,
            "gpu_count": self.gpu_count,
            "max_price_per_gpu_hour": self.max_price_per_gpu_hour,
            "pod_name": self.pod_name,
            "user_public_key": self.user_public_key.strip() or _DRY_RUN_PLACEHOLDER_PUBKEY,
            "termination_hours": self.termination_hours,
            "dry_run": dry_run,
        }
        if self.docker_in_docker:
            body["docker_in_docker"] = True
        if self.country:
            body["country"] = self.country
        if self.template_id:
            body["template_id"] = self.template_id
        if self.min_vram_gb is not None:
            body["min_vram_gb"] = self.min_vram_gb
        if self.min_disk_gb is not None:
            body["min_disk_gb"] = self.min_disk_gb
        if self.min_ram_gb is not None:
            body["min_ram_gb"] = self.min_ram_gb
        return body


@dataclass(frozen=True)
class LiumPod:
    pod_id: str
    name: str
    status: str
    gpu_type: str = ""
    gpu_count: int = 1
    price_per_gpu_hour: float | None = None
    country: str = ""
    ssh_connect_cmd: str = ""
    ssh_target: SshTarget | None = None
    dry_run: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


def _extract_country(obj: dict[str, Any]) -> str:
    loc = obj.get("location")
    if isinstance(loc, dict):
        return str(loc.get("country") or loc.get("country_code") or "")
    if isinstance(loc, str) and loc:
        return loc
    return str(obj.get("country") or "")


def _parse_pod(data: dict[str, Any], *, fallback_gpu: str = "", dry_run: bool = False) -> LiumPod:
    exec_obj = data.get("selected_executor") or data.get("executor")
    ex = exec_obj if isinstance(exec_obj, dict) else {}

    pod_id = str(data.get("pod_id") or data.get("id") or data.get("executor_id") or ex.get("id") or "")
    name = str(data.get("pod_name") or data.get("name") or "")
    status = str(data.get("status") or ("DRY_RUN" if dry_run else "STARTING"))
    gpu_type = str(
        data.get("gpu_type")
        or data.get("gpu_name")
        or data.get("gpu_model")
        or ex.get("machine_name")
        or data.get("machine_name")
        or fallback_gpu
    )
    gpu_count = int(data.get("gpu_count") or ex.get("gpu_count") or 1)
    price_raw = (
        data.get("price_per_gpu_hour")
        or data.get("price_per_gpu")
        or ex.get("price_per_gpu")
        or data.get("price_per_hour")
        or data.get("price")
        or data.get("hourly_price_per_gpu")
    )
    price = float(price_raw) if isinstance(price_raw, (int, float)) else None
    country = _extract_country(data) or _extract_country(ex)
    ssh_cmd = str(data.get("ssh_connect_cmd") or data.get("ssh_cmd") or "")
    return LiumPod(
        pod_id=pod_id,
        name=name,
        status=status,
        gpu_type=gpu_type,
        gpu_count=gpu_count,
        price_per_gpu_hour=price,
        country=country,
        ssh_connect_cmd=ssh_cmd,
        ssh_target=parse_ssh_connect_cmd(ssh_cmd),
        dry_run=dry_run,
        raw=data,
    )


class LiumClient:
    """Minimal WP5 Lium REST API client with safe defaults and context-managed teardown."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = LIUM_API_BASE,
        timeout_s: float = 30.0,
        client: httpx.Client | None = None,
        logger: ObsLogger | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("LiumClient requires a non-empty LIUM_API_KEY")
        self._api_key = api_key.strip()
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s
        self._external_client = client
        self._own_client: httpx.Client | None = None
        self._logger = logger

    def _http(self) -> httpx.Client:
        if self._external_client is not None:
            return self._external_client
        if self._own_client is None:
            self._own_client = httpx.Client(
                base_url=self._base_url,
                headers={
                    "X-API-Key": self._api_key,
                    "X-Lium-Client-Version": LIUM_CLIENT_VERSION,
                },
                timeout=self._timeout_s,
            )
        return self._own_client

    def close(self) -> None:
        if self._own_client is not None:
            self._own_client.close()
            self._own_client = None

    def __enter__(self) -> LiumClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        allow_404: bool = False,
    ) -> Any:
        url = f"{self._base_url}{path}" if self._external_client is not None else path
        req_headers = {
            "X-API-Key": self._api_key,
            "X-Lium-Client-Version": LIUM_CLIENT_VERSION,
        }
        if headers:
            req_headers.update(headers)
        # rent-by-spec carries an Idempotency-Key, GET/DELETE are idempotent: retrying is safe
        for attempt in range(_MAX_ATTEMPTS):
            _LIUM_LIMITER.acquire()
            resp = self._http().request(method, url, json=json_body, headers=req_headers)
            if resp.status_code not in _RETRY_STATUSES or attempt == _MAX_ATTEMPTS - 1:
                break
            retry_after = resp.headers.get("Retry-After", "")
            try:
                delay = float(retry_after)
            except ValueError:
                delay = min(30.0, 2.0 ** (attempt + 1))
            time.sleep(min(60.0, max(1.0, delay)))
        if allow_404 and resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            code = f"http_{resp.status_code}"
            msg = resp.text[:300]
            hint = ""
            req_id = ""
            try:
                body = resp.json()
                if isinstance(body, dict):
                    err = body.get("error")
                    if isinstance(err, dict):
                        code = str(err.get("code") or code)
                        msg = str(err.get("message") or msg)
                        hint = str(err.get("hint") or "")
                        req_id = str(err.get("request_id") or body.get("request_id") or "")
                    elif body.get("message"):
                        msg = str(body["message"])
                    val_errs = body.get("validation_errors")
                    if isinstance(val_errs, list) and val_errs:
                        msg = f"{msg}: {val_errs[:3]}"
            except ValueError:
                pass
            raise LiumApiError(resp.status_code, code, msg, hint=hint, request_id=req_id)
        if not resp.content:
            return {}
        return resp.json()

    def get_account(self) -> dict[str, Any]:
        """Verify API key and inspect account balance (`GET /users/me`)."""
        data = self._request("GET", "/users/me")
        return dict(data) if isinstance(data, dict) else {"raw": data}

    def list_executors(self, *, reliable_only: bool = True) -> list[dict[str, Any]]:
        """List available executors (`GET /executors`)."""
        qs = "?reliable_only=true" if reliable_only else ""
        data = self._request("GET", f"/executors{qs}")
        if isinstance(data, list):
            return [d for d in data if isinstance(d, dict)]
        if isinstance(data, dict):
            items = data.get("executors") or data.get("data") or []
            return [d for d in items if isinstance(d, dict)]
        return []

    def list_pods(self) -> list[LiumPod]:
        """List active pods on the account (`GET /pods`)."""
        data = self._request("GET", "/pods")
        rows = data if isinstance(data, list) else (data.get("pods") or data.get("data") or [])
        return [_parse_pod(r) for r in rows if isinstance(r, dict)]

    def get_pod(self, pod_id: str) -> LiumPod:
        data = self._request("GET", f"/pods/{pod_id}")
        if not isinstance(data, dict):
            raise RuntimeError(f"Unexpected pod response for {pod_id}: {data!r}")
        return _parse_pod(data)

    def rent_by_spec(
        self,
        spec: RentSpec,
        *,
        dry_run: bool = True,
        idempotency_key: str | None = None,
    ) -> LiumPod:
        """Pick cheapest matching node and rent (or dry-run quote) via `POST /executors/rent-by-spec`."""
        idem = idempotency_key or f"lc-{uuid.uuid4().hex}"
        data = self._request(
            "POST",
            "/executors/rent-by-spec",
            json_body=spec.to_payload(dry_run=dry_run),
            headers={"Idempotency-Key": idem},
        )
        pod = _parse_pod(
            data if isinstance(data, dict) else {},
            fallback_gpu=spec.gpu_type,
            dry_run=dry_run,
        )
        if self._logger is not None:
            self._logger.log(
                "nodes",
                "nodes.pod.rented",
                node_id=pod.pod_id or None,
                reason=f"{'dry-run quote' if dry_run else 'rented'} {spec.gpu_count}x {spec.gpu_type}",
                inputs={
                    "pod_id": pod.pod_id,
                    "gpu_type": pod.gpu_type or spec.gpu_type,
                    "gpu_count": spec.gpu_count,
                    "price_per_gpu_hour": pod.price_per_gpu_hour,
                    "dry_run": dry_run,
                },
            )
        return pod

    def rent_executor(
        self,
        executor_id: str,
        *,
        pod_name: str,
        user_public_key: str,
        template_id: str,
        termination_hours: int = 1,
        gpu_count: int | None = None,
        expected_price_per_gpu_hour: float | None = None,
        idempotency_key: str | None = None,
    ) -> LiumPod:
        """Rent a named node (`POST /executors/{id}/rent`); `expected_price_per_gpu_hour` → 409 if it rose."""
        if not user_public_key.strip():
            raise ValueError("user_public_key is required to rent a node")
        if not (1 <= termination_hours <= 720):
            raise ValueError(f"termination_hours must be 1..720, got {termination_hours}")
        body: dict[str, Any] = {
            "pod_name": pod_name,
            "user_public_key": user_public_key.strip(),
            "template_id": template_id,
            "termination_hours": termination_hours,
        }
        if gpu_count is not None:
            body["gpu_count"] = gpu_count
        if expected_price_per_gpu_hour is not None:
            body["expected_price_per_gpu_hour"] = expected_price_per_gpu_hour
        data = self._request(
            "POST",
            f"/executors/{executor_id}/rent",
            json_body=body,
            headers={"Idempotency-Key": idempotency_key or f"lc-{uuid.uuid4().hex}"},
        )
        pod = _parse_pod(data if isinstance(data, dict) else {}, fallback_gpu="")
        if self._logger is not None:
            self._logger.log(
                "nodes",
                "nodes.pod.rented",
                node_id=pod.pod_id or None,
                reason=f"rented node {executor_id}",
                inputs={
                    "pod_id": pod.pod_id,
                    "executor_id": executor_id,
                    "gpu_count": gpu_count,
                    "dry_run": False,
                },
            )
        return pod

    def wait_until_running(
        self,
        pod_id: str,
        *,
        timeout_s: float = 300.0,
        poll_interval_s: float = 5.0,
    ) -> LiumPod:
        """Poll `GET /pods/{pod_id}` until status == RUNNING and ssh_connect_cmd is ready."""
        deadline = time.monotonic() + timeout_s
        last_status = "UNKNOWN"
        while time.monotonic() < deadline:
            pod = self.get_pod(pod_id)
            last_status = pod.status.upper()
            if last_status == "RUNNING" and pod.ssh_target is not None:
                return pod
            if last_status in {"FAILED", "TERMINATED", "ERROR", "STOPPED", "DELETED"}:
                raise RuntimeError(f"Lium pod {pod_id} entered terminal state {pod.status}")
            time.sleep(poll_interval_s)
        raise TimeoutError(
            f"Lium pod {pod_id} did not become RUNNING within {timeout_s}s (last={last_status})"
        )

    def terminate_pod(self, pod_id: str) -> bool:
        """Terminate pod (`DELETE /pods/{pod_id}`); returns True if deleted, False if already gone."""
        res = self._request("DELETE", f"/pods/{pod_id}", allow_404=True)
        already_gone = res is None
        if self._logger is not None:
            self._logger.log(
                "nodes",
                "nodes.pod.terminated",
                node_id=pod_id,
                reason="pod already terminated" if already_gone else "pod terminated",
                inputs={"pod_id": pod_id, "already_gone": already_gone},
            )
        return not already_gone

    @contextmanager
    def rented_pod(
        self,
        spec: RentSpec,
        *,
        wait_timeout_s: float = 300.0,
        poll_interval_s: float = 5.0,
    ) -> Iterator[LiumPod]:
        """Rent a pod and guarantee termination in `finally` even on exceptions/Ctrl+C."""
        pod = self.rent_by_spec(spec, dry_run=False)
        if not pod.pod_id:
            raise RuntimeError(f"Lium rent_by_spec returned no pod_id: {pod.raw}")
        try:
            running = self.wait_until_running(
                pod.pod_id,
                timeout_s=wait_timeout_s,
                poll_interval_s=poll_interval_s,
            )
            yield running
        finally:
            self.terminate_pod(pod.pod_id)

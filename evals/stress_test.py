"""Docker Cold Start, Eval-Exclusion & 10-Concurrent Load/RAM Stress Gate."""

from __future__ import annotations

import argparse
import asyncio
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

_MEM_PART_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGTP]?i?B)\b", re.IGNORECASE)
_UNIT_TO_MIB = {
    "B": 1.0 / (1024.0 * 1024.0),
    "KB": 1000.0 / (1024.0 * 1024.0),
    "KIB": 1.0 / 1024.0,
    "MB": 1000.0 * 1000.0 / (1024.0 * 1024.0),
    "MIB": 1.0,
    "GB": 1000.0 * 1000.0 * 1000.0 / (1024.0 * 1024.0),
    "GIB": 1024.0,
    "TB": 1000.0**4 / (1024.0 * 1024.0),
    "TIB": 1024.0 * 1024.0,
}

_CHAT_QUESTIONS = (
    "Diễn biến mới nhất về ngành bán dẫn và chip AI toàn cầu?",
    "Thị trường tài chính và lãi suất đang biến động như thế nào?",
    "So sánh góc nhìn báo Việt và báo quốc tế về doanh nghiệp công nghệ gần đây.",
    "Tổng hợp nhanh các sự kiện kinh tế nổi bật tuần qua.",
)


class StressTaskResult(BaseModel):
    task_id: int
    kind: str
    status_code: int
    latency_ms: float
    sse_events: int = 0
    error: str | None = None


class StressTestReport(BaseModel):
    generated_at_utc: str
    base_url: str
    container_name: str
    cold_start_measured: bool
    cold_start_sec: float | None = None
    cold_start_limit_sec: float = 25.0
    eval_disabled_verified: bool
    eval_benchmark_status: int
    eval_compare_status: int
    openapi_eval_paths: list[str] = Field(default_factory=list)
    concurrency: int
    total_wall_ms: float
    http_5xx_count: int
    failed_requests: int
    latency_p50_ms: float
    latency_p95_ms: float
    peak_ram_mib: float
    peak_ram_gb: float
    peak_ram_limit_gb: float = 6.0
    ram_samples_count: int
    gate_checks: dict[str, bool]
    all_passed: bool
    tasks: list[StressTaskResult] = Field(default_factory=list)


def _parse_docker_mem_mib(raw_mem_usage: str) -> float | None:
    used_part = raw_mem_usage.split("/", maxsplit=1)[0].strip()
    match = _MEM_PART_RE.match(used_part)
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2).upper()
    factor = _UNIT_TO_MIB.get(unit)
    if factor is None:
        return None
    return value * factor


async def _run_docker_cmd(*args: str) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(  # noqa: S607
        "docker",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out_bytes, err_bytes = await proc.communicate()
    combined = (out_bytes or b"").decode("utf-8", errors="replace").strip()
    if not combined and err_bytes:
        combined = err_bytes.decode("utf-8", errors="replace").strip()
    return int(proc.returncode or 0), combined


async def _measure_cold_start_sec(base_url: str, container_name: str, timeout_sec: float) -> float:
    t0 = time.perf_counter()
    rc, output = await _run_docker_cmd("restart", container_name)
    if rc != 0:
        raise RuntimeError(f"docker restart {container_name} failed: {output}")

    deadline = t0 + timeout_sec
    async with httpx.AsyncClient(base_url=base_url, timeout=3.0) as client:
        while time.perf_counter() < deadline:
            try:
                resp = await client.get("/api/v1/system/health")
                if resp.status_code == 200:
                    payload = resp.json()
                    if payload.get("postgres_connected") and payload.get("qdrant", {}).get(
                        "exists"
                    ):
                        return round(time.perf_counter() - t0, 2)
            except Exception:  # noqa: S110
                pass
            await asyncio.sleep(0.35)
    raise TimeoutError(
        f"Container {container_name} did not become healthy within {timeout_sec:.1f}s"
    )


async def _verify_eval_disabled(base_url: str) -> tuple[bool, int, int, list[str]]:
    async with httpx.AsyncClient(base_url=base_url, timeout=10.0) as client:
        bench_resp = await client.get("/api/v1/eval/benchmark")
        cmp_resp = await client.post("/api/v1/eval/compare", json={"question": "test"})
        openapi_resp = await client.get("/openapi.json")
        openapi_paths: list[str] = []
        if openapi_resp.status_code == 200:
            raw: dict[str, Any] = openapi_resp.json()
            openapi_paths = [
                p
                for p in raw.get("paths", {})
                if isinstance(p, str) and p.startswith("/api/v1/eval")
            ]
        verified = (
            bench_resp.status_code == 404
            and cmp_resp.status_code == 404
            and len(openapi_paths) == 0
        )
        return verified, bench_resp.status_code, cmp_resp.status_code, openapi_paths


async def _sample_ram_loop(
    container_name: str, stop_event: asyncio.Event, samples_mib: list[float]
) -> None:
    while not stop_event.is_set():
        rc, out = await _run_docker_cmd(
            "stats",
            container_name,
            "--no-stream",
            "--format",
            "{{.MemUsage}}",
        )
        if rc == 0 and out:
            mib = _parse_docker_mem_mib(out.splitlines()[0])
            if mib is not None:
                samples_mib.append(mib)
        await asyncio.sleep(0.5)


async def _run_single_stress_task(client: httpx.AsyncClient, task_id: int) -> StressTaskResult:
    t0 = time.perf_counter()
    if task_id < 4:
        question = _CHAT_QUESTIONS[task_id % len(_CHAT_QUESTIONS)]
        payload = {"question": question, "enable_corrective_loop": True}
        sse_count = 0
        try:
            async with client.stream(
                "POST", "/api/v1/chat/stream", json=payload, timeout=90.0
            ) as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("event:"):
                        sse_count += 1
                latency = (time.perf_counter() - t0) * 1000.0
                return StressTaskResult(
                    task_id=task_id,
                    kind="chat_stream",
                    status_code=resp.status_code,
                    latency_ms=round(latency, 2),
                    sse_events=sse_count,
                )
        except Exception as exc:
            return StressTaskResult(
                task_id=task_id,
                kind="chat_stream",
                status_code=599,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                sse_events=sse_count,
                error=f"{type(exc).__name__}: {exc}",
            )

    if task_id in (4, 5, 6):
        kind, path = "events", "/api/v1/events?limit=12&hours=168"
    elif task_id in (7, 8):
        kind, path = "analytics_pulse", "/api/v1/analytics/pulse?days=7"
    else:
        kind, path = "health", "/api/v1/system/health"

    try:
        resp = await client.get(path, timeout=20.0)
        return StressTaskResult(
            task_id=task_id,
            kind=kind,
            status_code=resp.status_code,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
    except Exception as exc:
        return StressTaskResult(
            task_id=task_id,
            kind=kind,
            status_code=599,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            error=f"{type(exc).__name__}: {exc}",
        )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 2)


async def run_stress_gate(args: argparse.Namespace) -> StressTestReport:
    cold_start_sec: float | None = None
    if args.measure_cold_start:
        cold_start_sec = await _measure_cold_start_sec(
            args.base_url, args.container, timeout_sec=args.cold_start_timeout
        )

    eval_ok, bench_status, cmp_status, openapi_eval_paths = await _verify_eval_disabled(
        args.base_url
    )

    samples_mib: list[float] = []
    stop_event = asyncio.Event()
    ram_task = asyncio.create_task(_sample_ram_loop(args.container, stop_event, samples_mib))

    # Capture an initial baseline RAM reading before firing the burst
    await asyncio.sleep(0.75)

    t_burst0 = time.perf_counter()
    limits = httpx.Limits(
        max_connections=max(20, args.concurrency * 2),
        max_keepalive_connections=10,
    )
    async with httpx.AsyncClient(base_url=args.base_url, limits=limits) as client:
        tasks = await asyncio.gather(
            *[_run_single_stress_task(client, idx) for idx in range(args.concurrency)]
        )
    wall_ms = round((time.perf_counter() - t_burst0) * 1000.0, 2)

    await asyncio.sleep(0.75)
    stop_event.set()
    await ram_task

    peak_mib = round(max(samples_mib) if samples_mib else 0.0, 2)
    peak_gb = round(peak_mib / 1024.0, 3)
    http_5xx_count = sum(1 for t in tasks if t.status_code >= 500)
    failed_requests = sum(1 for t in tasks if t.status_code >= 400 or t.error is not None)
    latencies = [t.latency_ms for t in tasks]

    checks = {
        "cold_start_lte_25s": True if cold_start_sec is None else cold_start_sec <= 25.0,
        "peak_ram_lte_6gb": 0.0 < peak_gb <= 6.0,
        "zero_http_5xx": http_5xx_count == 0,
        "zero_failed_requests": failed_requests == 0,
        "eval_system_disabled_in_deploy": eval_ok,
    }
    return StressTestReport(
        generated_at_utc=datetime.now(UTC).isoformat(),
        base_url=args.base_url,
        container_name=args.container,
        cold_start_measured=args.measure_cold_start,
        cold_start_sec=cold_start_sec,
        eval_disabled_verified=eval_ok,
        eval_benchmark_status=bench_status,
        eval_compare_status=cmp_status,
        openapi_eval_paths=openapi_eval_paths,
        concurrency=args.concurrency,
        total_wall_ms=wall_ms,
        http_5xx_count=http_5xx_count,
        failed_requests=failed_requests,
        latency_p50_ms=_percentile(latencies, 50.0),
        latency_p95_ms=_percentile(latencies, 95.0),
        peak_ram_mib=peak_mib,
        peak_ram_gb=peak_gb,
        ram_samples_count=len(samples_mib),
        gate_checks=checks,
        all_passed=all(checks.values()),
        tasks=tasks,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="OmniNews AI Docker & RAM Stress Gate")
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:7860")
    parser.add_argument("--container", type=str, default="omninews-api")
    parser.add_argument("--measure-cold-start", action="store_true")
    parser.add_argument("--cold-start-timeout", type=float, default=45.0)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--output", type=str, default="evals/reports/stress_test_report.json")
    args = parser.parse_args()

    report = asyncio.run(run_stress_gate(args))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    print("\n=== OMNINEWS AI DOCKER STRESS & DEPLOY GATE ===")
    print(f"Cold Start Ready:    {report.cold_start_sec}s (limit <= 25.0s)")
    print(
        f"Eval Deploy Hidden:  {report.eval_disabled_verified} "
        f"(bench={report.eval_benchmark_status}, cmp={report.eval_compare_status})"
    )
    print(f"Concurrency / Burst: {report.concurrency} tasks in {report.total_wall_ms}ms")
    print(f"Errors / 5xx:        {report.failed_requests} failed / {report.http_5xx_count} 5xx")
    print(f"Latency p50 / p95:   {report.latency_p50_ms}ms / {report.latency_p95_ms}ms")
    print(f"Peak RAM (docker):   {report.peak_ram_mib} MiB ({report.peak_ram_gb} GiB <= 6.0 GiB)")
    print(f"Gate Checks:         {report.gate_checks}")
    print(f"Report Saved:        {out_path}")
    print(f"=== OVERALL STRESS GATE: {'PASSED' if report.all_passed else 'FAILED'} ===\n")
    return 0 if report.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Shared helpers for Linux HTTP benchmark scripts."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import shutil
import socket
import statistics
import subprocess
import time
import urllib.request
from typing import Callable, Iterable, Sequence


def sha256_file(path: pathlib.Path) -> str:
    """Return the hex SHA-256 digest of a file without loading it all into memory."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def http_json(url: str, payload: object | None = None, timeout: int = 180) -> object:
    """Perform a JSON GET or POST request bypassing ambient HTTP proxies."""
    req = urllib.request.Request(
        url,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)


def free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral TCP port on host and return its port number."""
    with socket.socket() as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def proc_memory_mib(pid: int) -> dict[str, float]:
    """Read current RSS and peak HWM in MiB from /proc/<pid>/status."""
    status = pathlib.Path(f"/proc/{pid}/status").read_text()
    fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
    return {
        "rss_mib": int(fields["VmRSS"].split()[0]) / 1024,
        "peak_mib": int(fields["VmHWM"].split()[0]) / 1024,
    }


def proc_stats(pid: int) -> dict[str, object]:
    """Read CPU time, memory bytes, and CPU affinity list from /proc/<pid>."""
    status = pathlib.Path(f"/proc/{pid}/status").read_text()
    fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
    stat = pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return {
        "cpu_seconds": (int(stat[11]) + int(stat[12])) / os.sysconf("SC_CLK_TCK"),
        "rss_bytes": int(fields["VmRSS"].split()[0]) * 1024,
        "peak_rss_bytes": int(fields["VmHWM"].split()[0]) * 1024,
        "cpus_allowed_list": fields["Cpus_allowed_list"].strip(),
    }


def cpu_model_name() -> str:
    """Return the first model name reported by /proc/cpuinfo."""
    return next(
        line.split(":", 1)[1].strip()
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )


def wait_ready(
    proc: subprocess.Popen[bytes] | subprocess.Popen[str],
    url: str,
    *,
    attempts: int = 300,
    interval: float = 0.1,
    label: str = "service",
    log_name: str = "",
) -> object:
    """Poll url until JSON readiness succeeds or proc exits/times out."""
    for _ in range(attempts):
        if proc.poll() is not None:
            suffix = f": see {log_name}" if log_name else ""
            raise RuntimeError(f"{label} exited{suffix}")
        try:
            return http_json(url)
        except Exception:
            time.sleep(interval)
    suffix = f"; see {log_name}" if log_name else ""
    raise RuntimeError(f"{label} readiness timeout{suffix}")


def stop_process(proc: subprocess.Popen[bytes] | subprocess.Popen[str], timeout: int = 15) -> None:
    """Terminate a child process gracefully, falling back to SIGKILL."""
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def build_mtran_server_command(
    bundle: pathlib.Path,
    port: int,
    *,
    fast: bool,
    model_dir: pathlib.Path,
    config_dir: pathlib.Path,
    log_dir: pathlib.Path,
    api_token: str | None = None,
    worker_idle_timeout: int | None = None,
    log_level: str = "error",
) -> list[str]:
    """Build standard MTranServer CLI arguments for headless benchmark runs."""
    command = [
        "node",
        str(bundle),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--fast" if fast else "--no-fast",
        "--workers-per-language",
        "0",
        "--cache-size",
        "0",
    ]
    if worker_idle_timeout is not None:
        command.extend(["--worker-idle-timeout", str(worker_idle_timeout)])
    if api_token is not None:
        command.extend(["--api-token", api_token])
    command.extend([
        "--offline",
        "--no-ui",
        "--no-check-update",
        "--log-level",
        log_level,
        "--fullwidth-zh-punctuation=false",
        "--model-dir",
        str(model_dir),
        "--config-dir",
        str(config_dir),
        "--log-dir",
        str(log_dir),
    ])
    return command


def build_linguaspark_arg_parser(description: str, *, with_corpus: bool) -> argparse.ArgumentParser:
    """Create the common CLI parser for LinguaSpark comparison benchmarks."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--models", type=pathlib.Path, required=True)
    parser.add_argument("--records", type=pathlib.Path, required=True)
    parser.add_argument("--linguaspark", type=pathlib.Path, required=True)
    parser.add_argument("--linguaspark-revision", required=True)
    parser.add_argument("--work-dir", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    if with_corpus:
        parser.add_argument(
            "--corpus",
            type=pathlib.Path,
            default=pathlib.Path("docs/benchmarks/fast-corpus.json"),
        )
    default_cpus = (
        ",".join(map(str, sorted(os.sched_getaffinity(0))))
        if hasattr(os, "sched_getaffinity")
        else ""
    )
    parser.add_argument("--cpus", default=default_cpus)
    return parser


def prepare_isolated_models(
    work: pathlib.Path,
    models_dir: pathlib.Path,
    records_path: pathlib.Path,
    mtran_engines: Sequence[str],
    pairs: Iterable[str] = ("en_zh-Hans", "zh-Hans_en"),
) -> dict[str, dict[str, str]]:
    """Copy isolated models/records for MTran engines and symlink LinguaSpark models."""
    models: dict[str, dict[str, str]] = {}
    for pair in pairs:
        folder = models_dir / pair
        manifest = json.loads((folder / "manifest.json").read_text())
        models[pair] = {
            item["role"]: sha256_file(folder / item["path"])
            for item in manifest["files"]
            if item["role"].startswith("source-")
        }
    for name in mtran_engines:
        for pair in models:
            shutil.copytree(models_dir / pair, work / name / "models" / pair)
        (work / name / "config").mkdir()
        shutil.copyfile(records_path, work / name / "config/records.json")
    (work / "linguaspark-models").mkdir()
    for source, target in [("en_zh-Hans", "en-zh"), ("zh-Hans_en", "zh-en")]:
        (work / "linguaspark-models" / target).symlink_to(
            (models_dir / source).resolve(),
            target_is_directory=True,
        )
    return models


def summarize_engine_rounds(
    results: list[dict[str, object]],
    engine_order: Sequence[str],
    rounds: int = 3,
) -> list[dict[str, object]]:
    """Aggregate median latency and RPS per engine, corpus group, and concurrency."""
    summary: list[dict[str, object]] = []
    scenarios = sorted({(row["group"], row["concurrency"]) for row in results})
    for name in engine_order:
        for group, concurrency in scenarios:
            rows = [
                row
                for row in results
                if row["engine"] == name and row["group"] == group and row["concurrency"] == concurrency
            ]
            assert len(rows) == rounds
            summary.append({
                "engine": name,
                "group": group,
                "concurrency": concurrency,
                "mean_latency_ms": statistics.median(statistics.mean(row["latencies_ms"]) for row in rows),
                "requests_per_second": statistics.median(row["requests_per_second"] for row in rows),
                "requests_total": sum(row["requests"] for row in rows),
            })
    return summary


def run_linguaspark_suite(
    *,
    args: argparse.Namespace,
    root: pathlib.Path,
    corpus_path: pathlib.Path,
    engine_order: Sequence[str],
    expected_runtime: Callable[[str], str],
    env_for_engine: Callable[[str], dict[str, str]],
    fast_for_engine: Callable[[str], bool],
    scenarios_for_group: Callable[[str], list[tuple[int, int]]],
    measure_batch: Callable[[str, int, str, list[dict[str, str]]], tuple[list[tuple[float, str]], float]],
    record_first_use: bool = False,
    extra_report_fields: dict[str, object] | None = None,
) -> dict[str, object]:
    """Run rotated 3-round HTTP benchmarks for MTranServer engines vs LinguaSpark."""
    if not hasattr(os, "sched_getaffinity"):
        raise RuntimeError("Linux os.sched_getaffinity is required")
    work = args.work_dir.resolve()
    assert work.is_relative_to(root / ".tmp") and not work.exists(), "Use a new directory inside .tmp"
    assert not args.output.exists(), "Output already exists"
    cpus = [int(x) for x in args.cpus.split(",") if x]
    assert cpus and set(cpus).issubset(os.sched_getaffinity(0)), "Unavailable CPUs"
    assert set(cpus) == set(range(os.cpu_count() or 0)), (
        "Use all host CPUs: ORT automatic threads can override narrower affinity masks"
    )
    corpus = json.loads(corpus_path.read_text())
    work.mkdir(parents=True)
    mtran_engines = [name for name in engine_order if name != "linguaspark"]
    models = prepare_isolated_models(work, args.models, args.records, mtran_engines)

    results: list[dict[str, object]] = []
    outputs: dict[tuple[str, int], str] = {}
    runtime_selections: list[dict[str, object]] = []
    first_use: list[dict[str, object]] = []

    for round_index in range(3):
        order = list(engine_order[round_index:]) + list(engine_order[:round_index])
        for name in order:
            port = free_port()
            url = f"http://127.0.0.1:{port}"
            env = {
                **os.environ,
                "MT_CPU_ONLY": "true",
                "MT_CACHE_SIZE": "0",
                "MT_FAST": "false",
                "MT_LEXICAL_SHORTLIST": "false",
                **env_for_engine(name),
            }
            if name == "linguaspark":
                command = [str(args.linguaspark.resolve())]
                env.update(
                    MODELS_DIR=str(work / "linguaspark-models"),
                    PORT=str(port),
                    IP="127.0.0.1",
                    NUM_WORKERS=str(len(cpus)),
                    RUST_LOG="warn",
                )
            else:
                directory = work / name
                command = build_mtran_server_command(
                    root / "dist/main.js",
                    port,
                    fast=fast_for_engine(name),
                    model_dir=directory / "models",
                    config_dir=directory / "config",
                    log_dir=directory / "logs",
                )

            with (work / f"{round_index}-{name}.log").open("w") as log:
                started = time.perf_counter()
                proc = subprocess.Popen(["taskset", "-c", args.cpus, *command], env=env, stdout=log, stderr=log)
                try:
                    ready = wait_ready(
                        proc,
                        url + ("/health" if name == "linguaspark" else "/ui/api/settings"),
                        label=name,
                        log_name=log.name,
                    )
                    if name != "linguaspark":
                        assert ready["config"]["server"]["cacheSize"] == 0
                        assert ready["config"]["server"]["fast"] == fast_for_engine(name)

                    def translate(index: int) -> tuple[float, str]:
                        row = corpus[index]
                        t0 = time.perf_counter()
                        result = http_json(url + "/translate", {k: row[k] for k in ["from", "to", "text"]})
                        elapsed = (time.perf_counter() - t0) * 1000
                        text = result["text" if name == "linguaspark" else "result"]
                        assert isinstance(text, str) and text, (name, index, result)
                        return elapsed, text

                    ready_ms = (time.perf_counter() - started) * 1000
                    seen_pairs: set[tuple[str, str]] = set()
                    first_requests: list[dict[str, object]] = []
                    for index in range(len(corpus)):
                        elapsed, text = translate(index)
                        pair = (corpus[index]["from"], corpus[index]["to"])
                        if pair not in seen_pairs:
                            first_requests.append({"from": pair[0], "to": pair[1], "latency_ms": elapsed})
                            seen_pairs.add(pair)
                        key = (name, index)
                        if key in outputs:
                            assert outputs[key] == text, f"Non-deterministic warmup: {key}"
                        outputs[key] = text
                    if record_first_use:
                        first_use.append({
                            "round": round_index,
                            "engine": name,
                            "ready_ms": ready_ms,
                            "first_requests": first_requests,
                        })

                    field = "text" if name == "linguaspark" else "result"
                    for group in sorted({row["group"] for row in corpus}):
                        group_indices = [i for i, row in enumerate(corpus) if row["group"] == group]
                        for concurrency, repeat in scenarios_for_group(group):
                            indices = group_indices * repeat
                            payloads = [{k: corpus[i][k] for k in ["from", "to", "text"]} for i in indices]
                            measured, wall = measure_batch(url, concurrency, field, payloads)
                            assert all(
                                text == outputs[(name, index)] for index, (_, text) in zip(indices, measured)
                            ), "Non-deterministic measured output"
                            results.append({
                                "round": round_index,
                                "engine": name,
                                "group": group,
                                "concurrency": concurrency,
                                "requests": len(indices),
                                "wall_ms": wall * 1000,
                                "requests_per_second": len(indices) / wall,
                                "latencies_ms": [ms for ms, _ in measured],
                            })

                    if name != "linguaspark":
                        runtimes = http_json(url + "/ui/api/settings")["engines"]
                        target_runtime = expected_runtime(name)
                        assert all(engine.get("runtime") == target_runtime for engine in runtimes), runtimes
                        runtime_selections.append({
                            "round": round_index,
                            "engine": name,
                            "runtimes": [
                                {
                                    key: engine.get(key)
                                    for key in ["from", "to", "provider", "runtime", "cpuThreads", "maxConcurrentRuns", "tuning"]
                                }
                                for engine in runtimes
                            ],
                        })
                    print(round_index, name, "PASS", flush=True)
                    mem = proc_memory_mib(proc.pid)
                    for row in results:
                        if row["round"] == round_index and row["engine"] == name:
                            row["memory_after_all_scenarios"] = mem
                finally:
                    stop_process(proc)

    report: dict[str, object] = {
        **(extra_report_fields or {}),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": "Linux x64",
        "cpu": cpu_model_name(),
        "allowed_cpus": cpus,
        "cache_size": 0,
        "rounds": 3,
        "linguaspark_workers": len(cpus),
        "linguaspark_revision": args.linguaspark_revision,
        "linguaspark_binary_sha256": sha256_file(args.linguaspark.resolve()),
        "mtran_main_sha256": sha256_file(root / "dist/main.js"),
        "native_addon_sha256": sha256_file(root / "dist/onnx-async-linux-x64.node"),
        "uv_threadpool_size": os.environ.get("UV_THREADPOOL_SIZE", "4"),
        "mtran_worker_sha256": sha256_file(root / "dist/converter-worker.js"),
        "corpus_sha256": sha256_file(corpus_path),
        "runtime_selections": runtime_selections,
        **({"first_use": first_use} if record_first_use else {}),
        "node_version": subprocess.check_output(["node", "--version"], text=True).strip(),
        "onnxruntime_version": json.loads((root / "node_modules/onnxruntime-node/package.json").read_text())["version"],
        "models": models,
        "summary": summarize_engine_rounds(results, engine_order),
        "results": results,
        "translations": [
            {"engine": name, "corpus_index": index, "text": text}
            for (name, index), text in sorted(outputs.items())
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(args.output, flush=True)
    return report

"""Linux HTTP benchmark: run one engine at a time, with isolated model caches."""

import concurrent.futures
import pathlib
import time

from benchmark_common import build_linguaspark_arg_parser, http_json, run_linguaspark_suite


def main() -> None:
    parser = build_linguaspark_arg_parser(__doc__, with_corpus=False)
    args = parser.parse_args()
    root = pathlib.Path.cwd()

    def measure_batch(url: str, concurrency: int, field: str, payloads: list[dict[str, str]]) -> tuple[list[tuple[float, str]], float]:
        def send(payload: dict[str, str]) -> tuple[float, str]:
            start = time.perf_counter()
            result = http_json(url + "/translate", payload)
            elapsed = (time.perf_counter() - start) * 1000
            text = result[field]
            assert isinstance(text, str) and text, (field, result)
            return elapsed, text

        start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
            measured = list(pool.map(send, payloads))
        return measured, time.perf_counter() - start

    run_linguaspark_suite(
        args=args,
        root=root,
        corpus_path=root / "docs/benchmarks/fast-corpus.json",
        engine_order=["original", "fast", "linguaspark"],
        expected_runtime=lambda _name: "native-async",
        env_for_engine=lambda _name: {},
        fast_for_engine=lambda name: name == "fast",
        scenarios_for_group=lambda group: (
            [(1, 3), (8, 24)] if group.startswith("SHORT") else [(1, 3)]
        ),
        measure_batch=measure_batch,
    )


if __name__ == "__main__":
    main()

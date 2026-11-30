"""Linux HTTP benchmark: run one engine at a time, with isolated model caches."""

import json
import pathlib
import subprocess

from benchmark_common import build_linguaspark_arg_parser, run_linguaspark_suite, sha256_file


def main() -> None:
    parser = build_linguaspark_arg_parser(__doc__, with_corpus=True)
    args = parser.parse_args()
    root = pathlib.Path.cwd()
    script_sha256 = sha256_file(pathlib.Path(__file__))
    capability = json.loads(
        subprocess.check_output(
            [
                "node",
                "-e",
                "const a=require('./dist/onnx-async-'+process.platform+'-'+process.arch+'.node');"
                "console.log(JSON.stringify({version:a.ssruVersion,preferredHostBackend:a.ssruBackend}));",
            ],
            text=True,
        )
    )
    assert capability.get("version") == 1, "SSRU addon capability missing"
    client_path = root / "scripts/benchmark-http-client.mjs"

    def measure_batch(url: str, concurrency: int, field: str, payloads: list[dict[str, str]]) -> tuple[list[tuple[float, str]], float]:
        batch = {"url": url, "concurrency": concurrency, "field": field, "payloads": payloads}
        report = json.loads(
            subprocess.check_output(["node", str(client_path)], input=json.dumps(batch), text=True)
        )
        return report["measured"], report["wall"]

    run_linguaspark_suite(
        args=args,
        root=root,
        corpus_path=args.corpus.resolve(),
        engine_order=["candidate", "fast", "linguaspark"],
        expected_runtime=lambda name: "native-ssru" if name == "candidate" else "native-async",
        env_for_engine=lambda name: {"MT_NATIVE_SSRU": "1" if name == "candidate" else "0"},
        fast_for_engine=lambda name: name in ("fast", "candidate"),
        scenarios_for_group=lambda group: (
            [(1, 6), (4, 24), (8, 24)]
            if group.startswith("LONG")
            else [(1, 3), (2, 3), (4, 3), (8, 24)]
            if group.startswith("SHORT")
            else [(1, 3), (4, 3)]
        ),
        measure_batch=measure_batch,
        record_first_use=True,
        extra_report_fields={
            "ssru_capability": capability,
            "client_sha256": sha256_file(client_path),
            "script_sha256": script_sha256,
        },
    )


if __name__ == "__main__":
    main()

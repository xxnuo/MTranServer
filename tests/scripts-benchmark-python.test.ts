import { expect, test } from 'bun:test';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import path from 'node:path';

function findPythonRunner(): string[] | null {
  const candidates: string[][] = [];
  if (Bun.which('uv')) candidates.push(['uv', 'run', 'python']);
  if (Bun.which('python3')) candidates.push(['python3']);
  if (Bun.which('python')) candidates.push(['python']);

  for (const cmd of candidates) {
    const probe = Bun.spawnSync([...cmd, '-c', 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'], {
      stdout: 'ignore',
      stderr: 'ignore',
    });
    if (probe.exitCode === 0) return cmd;
  }
  return null;
}

const python = findPythonRunner();

test.if(python !== null)('Python benchmark_common helpers work and benchmark CLIs compile and validate args', async () => {
  if (!python) return;
  mkdirSync('.tmp', { recursive: true });
  const root = mkdtempSync(path.resolve('.tmp/py-bench-test-'));
  const server = createServer((req, res) => {
    res.setHeader('Content-Type', 'application/json');
    res.end(JSON.stringify({ ok: req.url, method: req.method }));
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address() as { port: number };
  try {
    const sampleFile = path.join(root, 'sample.txt');
    writeFileSync(sampleFile, 'abc');

    const pyTest = `
import pathlib, sys
sys.path.insert(0, ${JSON.stringify(path.resolve('scripts'))})
import benchmark_common as bc

assert bc.sha256_file(pathlib.Path(${JSON.stringify(sampleFile)})) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
port = bc.free_port()
assert isinstance(port, int) and port > 0
res = bc.http_json(f"http://127.0.0.1:${port}/ping", {"x": 1})
assert res == {"ok": "/ping", "method": "POST"}
summary = bc.summarize_engine_rounds([
    {"engine": "fast", "group": "SHORT_EN", "concurrency": 1, "requests": 2, "requests_per_second": 10.0, "latencies_ms": [10.0, 20.0]},
    {"engine": "fast", "group": "SHORT_EN", "concurrency": 1, "requests": 2, "requests_per_second": 30.0, "latencies_ms": [30.0, 40.0]},
    {"engine": "fast", "group": "SHORT_EN", "concurrency": 1, "requests": 2, "requests_per_second": 20.0, "latencies_ms": [20.0, 30.0]},
], ["fast"], rounds=3)
assert summary == [{"engine": "fast", "group": "SHORT_EN", "concurrency": 1, "mean_latency_ms": 25.0, "requests_per_second": 20.0, "requests_total": 6}]
print("OK")
`;
    const proc = Bun.spawn([...python, '-c', pyTest], { stdout: 'pipe', stderr: 'pipe' });
    const [out, err, exit] = await Promise.all([
      new Response(proc.stdout).text(),
      new Response(proc.stderr).text(),
      proc.exited,
    ]);
    expect(exit, err).toBe(0);
    expect(out.trim()).toBe('OK');

    for (const script of [
      'scripts/benchmark_common.py',
      'scripts/benchmark-engines.py',
      'scripts/benchmark-ssru.py',
      'scripts/benchmark-native.py',
    ]) {
      const compile = Bun.spawn([...python, '-m', 'py_compile', script], { stderr: 'pipe' });
      const compileErr = await new Response(compile.stderr).text();
      expect(await compile.exited, compileErr).toBe(0);
    }

    for (const script of [
      'scripts/benchmark-engines.py',
      'scripts/benchmark-ssru.py',
      'scripts/benchmark-native.py',
    ]) {
      const help = Bun.spawn([...python, script, '--help'], { stdout: 'pipe', stderr: 'pipe' });
      const [helpOut, helpErr, helpExit] = await Promise.all([
        new Response(help.stdout).text(),
        new Response(help.stderr).text(),
        help.exited,
      ]);
      expect(helpExit, helpErr).toBe(0);
      expect(helpOut).toContain('usage:');
    }
  } finally {
    server.closeAllConnections();
    await new Promise<void>((resolve) => server.close(() => resolve()));
    rmSync(root, { recursive: true, force: true });
  }
});

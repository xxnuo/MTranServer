import { expect, test } from 'bun:test';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import path from 'node:path';
import YAML from 'yaml';
import pkg from '../package.json';

for (const [file, job, name, key] of [
  ['build.yml', 'release', 'Determine Release Tag', 'tag_name'],
  ['docker.yml', 'docker', 'Get latest tag', 'tag'],
]) {
  test.each(['refs/heads/main', 'refs/tags/v9.8.7'])(`${file} publishes the built version: %s`, ref => {
    const workflow = YAML.parse(readFileSync(`.github/workflows/${file}`, 'utf8'));
    const script = workflow.jobs[job].steps.find((step: { name: string }) => step.name === name).run
      .replaceAll('${{ github.event_name }}', ref.startsWith('refs/tags/') ? 'push' : 'workflow_dispatch')
      .replaceAll('${{ github.ref_name }}', ref.split('/').at(-1));
    const directory = mkdtempSync(path.resolve('.tmp/release-workflow-'));
    const output = path.join(directory, 'output');
    try {
      execFileSync('bash', ['-e', '-c', script], {
        env: { ...process.env, GITHUB_REF: ref, GITHUB_OUTPUT: output }, stdio: 'pipe',
      });
      expect(readFileSync(output, 'utf8').trim()).toBe(`${key}=${ref.startsWith('refs/tags/') ? 'v9.8.7' : `v${pkg.version}`}`);
    } finally { rmSync(directory, { recursive: true, force: true }); }
  });
}

test.each(['refs/heads/main', 'refs/tags/v9.8.7'])('npm version follows the release tag: %s', ref => {
  const workflow = YAML.parse(readFileSync('.github/workflows/npm.yml', 'utf8'));
  const script = workflow.jobs.publish.steps.find((step: { name: string }) => step.name === 'Sync version from tag').run;
  const stdout = execFileSync('bash', ['-e', '-c', `bun() { printf '%s\\n' "$*"; }; ${script}`], {
    env: { ...process.env, GITHUB_REF: ref }, encoding: 'utf8',
  });
  expect(stdout.trim()).toBe(ref.startsWith('refs/tags/') ? 'run bump v9.8.7' : '');
});

test.skipIf(process.platform !== 'linux').each(['complete', 'truncated', 'missing'])(
  'release verifies downloaded desktop assets: %s', state => {
    const workflow = YAML.parse(readFileSync('.github/workflows/build.yml', 'utf8'));
    const script = workflow.jobs.release.steps.find((step: { name: string }) => step.name === 'Generate Checksums').run;
    const directory = mkdtempSync(path.resolve('.tmp/release-checksums-'));
    const assets = path.join(directory, 'release-assets');
    const data = 'complete installer';
    const digest = createHash('sha256').update(data).digest('hex');
    try {
      mkdirSync(assets);
      for (const platform of ['linux-x64', 'linux-arm64', 'win32-x64', 'win32-arm64', 'darwin-x64', 'darwin-arm64']) {
        const installer = `mtranserver-desktop-${platform}`;
        writeFileSync(path.join(assets, `SHA256SUMS-${platform}`), `${digest}  ${installer}\n`);
        writeFileSync(path.join(assets, installer), data);
      }
      const affected = path.join(assets, 'mtranserver-desktop-linux-x64');
      if (state === 'truncated') writeFileSync(affected, 'complete');
      if (state === 'missing') rmSync(affected);
      const verify = () => execFileSync('bash', ['-e', '-c', script], { cwd: directory, stdio: 'pipe' });
      if (state === 'complete') {
        verify();
        expect(readFileSync(path.join(assets, 'SHA256SUMS'), 'utf8').trim().split('\n')).toHaveLength(6);
      } else expect(verify).toThrow();
    } finally { rmSync(directory, { recursive: true, force: true }); }
  },
);

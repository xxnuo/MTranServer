import fs from 'node:fs/promises';
import path from 'node:path';
import { exec } from 'node:child_process';
import util from 'node:util';

const execAsync = util.promisify(exec);

const SERVER_URL = process.env.MT_STRESS_URL ?? 'http://localhost:8990/translate';
const PROCESS_NAME = 'mtranserver';
const LOOPS = Number(process.env.MT_STRESS_LOOPS ?? 2);

async function getPidByName(name: string): Promise<number | null> {
  try {
    const { stdout } = await execAsync(`pgrep -f "${name}"`);
    const pids = stdout
      .trim()
      .split('\n')
      .map(Number)
      .filter((p) => Number.isFinite(p) && p !== process.pid);
    if (pids.length > 0) {
      return Math.min(...pids);
    }
  } catch {
    // Fallback to ps aux scan when pgrep returns non-zero.
  }

  try {
    const { stdout } = await execAsync('ps aux');
    for (const line of stdout.split('\n')) {
      if (line.includes(name) && !line.includes('stress-test') && !line.includes(String(process.pid))) {
        const parts = line.trim().split(/\s+/);
        const pid = parseInt(parts[1], 10);
        if (!Number.isNaN(pid)) return pid;
      }
    }
  } catch (e) {
    console.error('Failed to find PID:', e);
  }
  return null;
}

async function getProcessMemory(pid: number): Promise<{ rssMB: string; vszMB: string }> {
  try {
    const { stdout } = await execAsync(`ps -o rss,vsz -p ${pid} | tail -n 1`);
    const [rss, vsz] = stdout.trim().split(/\s+/).map(Number);
    return {
      rssMB: (rss / 1024).toFixed(2),
      vszMB: (vsz / 1024).toFixed(2),
    };
  } catch {
    return { rssMB: '?', vszMB: '?' };
  }
}

async function main() {
  console.log(`Starting stress test against ${SERVER_URL}`);

  let serverPid = await getPidByName(PROCESS_NAME);
  if (!serverPid) {
    console.warn(`Could not find process named "${PROCESS_NAME}". Trying to find process listening on 8990...`);
    try {
      const { stdout } = await execAsync('lsof -t -i:8990');
      const pid = parseInt(stdout.trim(), 10);
      if (!Number.isNaN(pid)) serverPid = pid;
    } catch {
      console.error('Could not find any process on port 8990.');
    }
  }

  if (serverPid) {
    console.log(`Monitoring PID: ${serverPid}`);
  } else {
    console.warn('WARNING: Could not determine Server PID. Memory monitoring will be skipped.');
  }

  const corpusUrl = 'https://www.gutenberg.org/cache/epub/1661/pg1661.txt';
  const tempDir = path.resolve('.tmp/stress-test');
  await fs.mkdir(tempDir, { recursive: true });
  const corpusPath = path.join(tempDir, `corpus_${Date.now()}.txt`);

  try {
    console.log(`Downloading from ${corpusUrl} to ${corpusPath}...`);
    const res = await fetch(corpusUrl);
    if (!res.ok) throw new Error(`Failed to fetch corpus: ${res.statusText}`);
    const corpusText = await res.text();
    await fs.writeFile(corpusPath, corpusText);
    console.log(`Corpus loaded. Length: ${corpusText.length} chars.`);

    const rawSentences = corpusText.split(/[.!?]\s+/).filter((s) => s.trim().length > 0);
    const longChunks: string[] = [];
    let currentChunk = '';

    for (const s of rawSentences) {
      if (currentChunk.length + s.length < 2000) {
        currentChunk += `${s}. `;
      } else {
        longChunks.push(currentChunk);
        currentChunk = `${s}. `;
      }
    }
    if (currentChunk.length > 0) longChunks.push(currentChunk);

    console.log(`Prepared ${longChunks.length} large chunks (up to 2000 chars each) from ${rawSentences.length} sentences.`);

    let totalChars = 0;
    let iterations = 0;
    let errors = 0;
    const startTime = Date.now();

    let initialMem = { rssMB: '0', vszMB: '0' };
    if (serverPid) {
      initialMem = await getProcessMemory(serverPid);
      console.log(`[Start] Server Memory: RSS=${initialMem.rssMB}MB, VSZ=${initialMem.vszMB}MB`);
    }

    for (let l = 0; l < LOOPS; l++) {
      console.log(`Loop ${l + 1}/${LOOPS}`);
      for (const chunk of longChunks) {
        try {
          const response = await fetch(SERVER_URL, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ from: 'en', to: 'zh-Hans', text: chunk }),
          });
          if (!response.ok) {
            throw new Error(`HTTP ${response.status}: ${await response.text()}`);
          }
          const data = (await response.json()) as { result?: string };
          if (!data.result) throw new Error('No result in response');

          totalChars += chunk.length;
          iterations++;

          if (iterations % 10 === 0 && serverPid) {
            const mem = await getProcessMemory(serverPid);
            process.stdout.write(`\rIter: ${iterations}, TotalChars: ${totalChars}, Errors: ${errors}, ServerMem: RSS=${mem.rssMB}MB `);
          } else if (iterations % 10 === 0) {
            process.stdout.write(`\rIter: ${iterations}, TotalChars: ${totalChars}, Errors: ${errors} `);
          }
        } catch (e: unknown) {
          errors++;
          const message = e instanceof Error ? e.message : String(e);
          console.error(`\nTranslation error: ${message}`);
        }
      }
      console.log('\nLoop completed.');
    }

    const durationSec = (Date.now() - startTime) / 1000;
    console.log('\n--- Stress Test Finished ---');
    console.log(`Duration: ${durationSec.toFixed(2)}s`);
    console.log(`Total Requests: ${iterations}`);
    console.log(`Total Characters: ${totalChars}`);
    console.log(`Errors: ${errors}`);
    console.log(`Throughput: ${(iterations / durationSec).toFixed(2)} req/s`);
    console.log(`Throughput: ${(totalChars / durationSec).toFixed(2)} chars/s`);

    if (serverPid) {
      const finalMem = await getProcessMemory(serverPid);
      console.log(`Memory Change: RSS ${initialMem.rssMB}MB -> ${finalMem.rssMB}MB`);
    }
  } finally {
    await fs.rm(corpusPath, { force: true }).catch(() => {});
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});

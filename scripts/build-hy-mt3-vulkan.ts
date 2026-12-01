import { mkdirSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));

interface ShaderCompiler {
  cmd: string;
  kind: 'glslc' | 'glslangValidator';
}

function findShaderCompiler(): ShaderCompiler | null {
  const glslcCandidates = [process.env.GLSLC, '/usr/bin/glslc', 'glslc'].filter((c): c is string => !!c);
  for (const cmd of glslcCandidates) {
    const res = spawnSync(cmd, ['--version'], { stdio: 'ignore' });
    if (res.status === 0) return { cmd, kind: 'glslc' };
  }
  const glslangCandidates = [process.env.GLSLANG_VALIDATOR, '/usr/bin/glslangValidator', 'glslangValidator'].filter((c): c is string => !!c);
  for (const cmd of glslangCandidates) {
    const res = spawnSync(cmd, ['--version'], { stdio: 'ignore' });
    if (res.status === 0) return { cmd, kind: 'glslangValidator' };
  }
  return null;
}

function findCompiler(): string | null {
  const candidates = [process.env.CXX, 'g++', 'clang++', 'c++'].filter((c): c is string => !!c);
  for (const cmd of candidates) {
    const res = spawnSync(cmd, ['--version'], { stdio: 'ignore' });
    if (res.status === 0) return cmd;
  }
  return null;
}

function compileShadersToHeader(compiler: ShaderCompiler, shaderDir: string, outHeaderPath: string): void {
  const files = readdirSync(shaderDir)
    .filter(f => f.endsWith('.comp'))
    .sort();
  if (files.length === 0) {
    throw new Error(`No .comp shaders found in ${shaderDir}`);
  }

  const lines: string[] = [
    '#pragma once',
    '#include <cstdint>',
    '',
  ];

  const tmpSpvDir = path.join(path.dirname(outHeaderPath), 'spv');
  mkdirSync(tmpSpvDir, { recursive: true });

  const emitSpv = (name: string, spvPath: string) => {
    const buf = readFileSync(spvPath);
    if (buf.byteLength % 4 !== 0) {
      throw new Error(`Invalid SPIR-V byte length for ${name}`);
    }
    const words = new Uint32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
    lines.push(`static const std::uint32_t kSpv_${name}[${words.length}] = {`);
    for (let i = 0; i < words.length; i += 8) {
      const slice = Array.from(words.subarray(i, i + 8)).map(w => `0x${w.toString(16).padStart(8, '0')}u`);
      lines.push(`  ${slice.join(', ')},`);
    }
    lines.push('};');
    lines.push('');
  };

  const compileOne = (srcPath: string, spvPath: string, defs: string[] = []) => {
    const args = compiler.kind === 'glslc'
      ? ['--target-env=vulkan1.3', '-O', ...defs, srcPath, '-o', spvPath]
      : ['-V', '--target-env', 'vulkan1.3', ...defs, '-o', spvPath, srcPath];
    const comp = spawnSync(compiler.cmd, args, {
      encoding: 'utf8',
      timeout: 30_000,
    });
    if (comp.status !== 0) {
      throw new Error(`${compiler.kind} failed for ${path.basename(srcPath)}: ${comp.stderr || comp.stdout}`);
    }
  };

  for (const file of files) {
    const name = file.replace(/\.comp$/, '').replace(/[^a-zA-Z0-9_]/g, '_');
    const srcPath = path.join(shaderDir, file);
    if (name === 'q4_gemv_fp16') {
      for (const wg of [64, 128, 256]) {
        const vName = `${name}_wg${wg}`;
        const spvPath = path.join(tmpSpvDir, `${vName}.spv`);
        compileOne(srcPath, spvPath, [`-DWG_SZ=${wg}`]);
        emitSpv(vName, spvPath);
      }
      continue;
    }
    if (name === 'q4_gemv_fp16_splitk') {
      const cfgs: Array<[string, string[]]> = [
        ['sk2', ['-DSPLIT_K=2', '-DTILES_PER_WG=4']],
        ['sk4', ['-DSPLIT_K=4', '-DTILES_PER_WG=2']],
      ];
      for (const [suffix, defs] of cfgs) {
        const vName = `q4_gemv_fp16_${suffix}`;
        const spvPath = path.join(tmpSpvDir, `${vName}.spv`);
        compileOne(srcPath, spvPath, defs);
        emitSpv(vName, spvPath);
      }
      continue;
    }
    if (name === 'q4_gemm_fp16' || name === 'q4_gemm_dp4a' || name === 'lmhead_gemm_argmax') {
      for (const tm of [4, 8]) {
        const vName = `${name}_tm${tm}`;
        const spvPath = path.join(tmpSpvDir, `${vName}.spv`);
        compileOne(srcPath, spvPath, [`-DTM=${tm}`]);
        emitSpv(vName, spvPath);
      }
      continue;
    }
    if (name === 'lmhead_gemm_dp4a') {
      const vName = `${name}_tm8`;
      const spvPath = path.join(tmpSpvDir, `${vName}.spv`);
      compileOne(srcPath, spvPath, [`-DTM=8`]);
      emitSpv(vName, spvPath);
      continue;
    }
    const spvPath = path.join(tmpSpvDir, `${name}.spv`);
    compileOne(srcPath, spvPath);
    emitSpv(name, spvPath);
  }

  writeFileSync(outHeaderPath, lines.join('\n'), 'utf8');
}

export function buildHyMt3Vulkan(required = false): string | null {
  const outputDir = path.join(root, 'dist/vulkan');
  const workerName = process.platform === 'win32' ? 'hy-mt3-vulkan-worker.exe' : 'hy-mt3-vulkan-worker';
  const outputBin = path.join(outputDir, workerName);
  const stagingDir = `${outputDir}.hy-mt3-build-${process.pid}`;

  try {
    const shaderDir = path.join(root, 'native/hy-mt3/vulkan_shaders');
    const emitHeader = process.env.HY_MT3_VULKAN_EMIT_HEADER?.trim();
    if (emitHeader) {
      const shaderCompiler = findShaderCompiler();
      if (!shaderCompiler) {
        throw new Error('glslc / glslangValidator not found (install shaderc or glslang-tools)');
      }
      mkdirSync(path.dirname(emitHeader), { recursive: true });
      compileShadersToHeader(shaderCompiler, shaderDir, emitHeader);
      console.log(`[hy-mt3-vulkan] Emitted ${emitHeader}`);
      return emitHeader;
    }

    const cxx = findCompiler();
    if (!cxx) {
      throw new Error('C++ compiler (g++/clang++) not found');
    }

    mkdirSync(stagingDir, { recursive: true });
    const spvHeader = path.join(stagingDir, 'vulkan_shaders_spv.h');
    const prebuiltHeader = process.env.HY_MT3_VULKAN_PREBUILT_HEADER?.trim();
    if (prebuiltHeader) {
      writeFileSync(spvHeader, readFileSync(prebuiltHeader));
    } else {
      const shaderCompiler = findShaderCompiler();
      if (!shaderCompiler) {
        throw new Error('glslc / glslangValidator not found (install shaderc or glslang-tools)');
      }
      compileShadersToHeader(shaderCompiler, shaderDir, spvHeader);
    }

    const stagedBin = path.join(stagingDir, workerName);
    const source = path.join(root, 'native/hy-mt3/vulkan_llm.cc');
    const includeDir = path.join(root, 'native/hy-mt3');

    const compile = spawnSync(
      cxx,
      [
        '-O3',
        '-std=c++17',
        '-Wall',
        '-Wextra',
        `-I${stagingDir}`,
        `-I${includeDir}`,
        source,
        '-ldl',
        '-pthread',
        '-o',
        stagedBin,
      ],
      { encoding: 'utf8', timeout: 120_000 }
    );
    if (compile.status !== 0) {
      throw new Error(compile.error?.message || compile.stderr.trim() || compile.stdout.trim() || 'Vulkan worker compilation failed');
    }

    let checkOut = 'check skipped';
    if (process.env.HY_MT3_VULKAN_SKIP_CHECK !== '1') {
      const checkArgs = ['--check'];
      if (process.env.MTRAN_VULKAN_DEVICE) {
        checkArgs.push('--device', process.env.MTRAN_VULKAN_DEVICE);
      }
      const check = spawnSync(stagedBin, checkArgs, { encoding: 'utf8', timeout: 30_000 });
      if (check.status !== 0 || !check.stdout.trim().startsWith('GPU_RUNTIME_OK')) {
        throw new Error(check.error?.message || check.stderr.trim() || check.stdout.trim() || 'Vulkan self-check failed');
      }
      checkOut = check.stdout.trim();
    }

    mkdirSync(outputDir, { recursive: true });
    renameSync(stagedBin, outputBin);
    rmSync(stagingDir, { recursive: true, force: true });
    console.log(`[hy-mt3-vulkan] Built ${path.relative(root, outputBin)} (${checkOut})`);
    return outputBin;
  } catch (error) {
    rmSync(stagingDir, { recursive: true, force: true });
    if (required) throw error;
    console.warn(`[hy-mt3-vulkan] ${error}; CPU runtime remains available`);
    return null;
  }
}

if (import.meta.main) {
  buildHyMt3Vulkan(true);
}

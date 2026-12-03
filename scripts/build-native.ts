import { existsSync, mkdirSync, mkdtempSync, renameSync, rmSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { homedir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));

/** Optional native acceleration; standard ORT remains usable when compilation is unavailable. */
export function buildNative(): string | null {
  // Bun may run under x64 emulation while the installed Node is native ARM64.
  const node = spawnSync('node', ['-p', 'process.versions.node + " " + process.arch'], { encoding: 'utf8' });
  const [version, arch] = node.status === 0 ? node.stdout.trim().split(' ') : [process.versions.node, process.arch];
  const output = path.join(root, `dist/onnx-async-${process.platform}-${arch}.node`);
  const temporary = `${output}.build-${process.pid}`;
  const fallback = (reason: string) => {
    rmSync(temporary, { force: true });
    rmSync(output, { force: true });
    console.warn(`[native] ${reason}; using standard ORT fallback`);
    return null;
  };
  if (!['win32', 'linux', 'darwin'].includes(process.platform) || !['x64', 'arm64'].includes(arch)) {
    return fallback(`Unsupported platform ${process.platform}-${arch}`);
  }
  const windows = process.platform === 'win32';
  const candidates = process.env.CXX ? [process.env.CXX] : windows ? ['cl', 'clang-cl'] : ['c++', 'g++', 'clang++'];
  const compiler = candidates.find(command => spawnSync(command,
    windows && /^cl(?:\.exe)?$/i.test(path.basename(command)) ? ['/?'] : ['--version'], { stdio: 'ignore' }).status === 0);
  if (!compiler) return fallback('No C++ compiler found');
  const caches = [
    ...(process.env.npm_config_nodedir ? [process.env.npm_config_nodedir] : []),
    ...(process.env.LOCALAPPDATA ? [path.join(process.env.LOCALAPPDATA, 'node-gyp/Cache', version)] : []),
    path.join(homedir(), '.cache/node-gyp', version),
    path.join(homedir(), '.node-gyp', version),
  ];
  const includeCandidates = [
    process.env.NODE_INCLUDE_DIR,
    ...caches.map(directory => path.join(directory, 'include/node')),
    '/usr/include/node', '/usr/local/include/node',
    '/opt/homebrew/include/node',
    path.resolve(path.dirname(process.execPath), '../include/node'),
    path.join(path.dirname(process.execPath), 'include/node'),
  ].filter((directory): directory is string => !!directory);
  const include = includeCandidates.find(directory => existsSync(path.join(directory, 'node_api.h')));
  if (!include) return fallback('Node headers not found (set NODE_INCLUDE_DIR)');
  const nodeLibrary = windows ? [
    process.env.NODE_LIB_FILE,
    ...[...caches, path.resolve(include, '../..'), path.dirname(process.execPath)]
      .flatMap(directory => [path.join(directory, arch, 'node.lib'), path.join(directory, `win-${arch}/node.lib`), path.join(directory, 'node.lib')]),
  ].find((file): file is string => !!file && existsSync(file)) : undefined;
  if (windows && !nodeLibrary) return fallback('Node import library not found (set NODE_LIB_FILE for the target architecture)');
  mkdirSync(path.dirname(output), { recursive: true });
  const native = path.join(root, 'native/onnx-async');
  mkdirSync(path.join(root, '.tmp'), { recursive: true });
  const buildDirectory = mkdtempSync(path.join(root, '.tmp/native-build-'));
  try {
    const env = { ...process.env, TMPDIR: buildDirectory, ...(windows ? { TEMP: buildDirectory, TMP: buildDirectory } : {}) };
    const target = windows && /clang-cl(?:\.exe)?$/i.test(compiler)
      ? [`--target=${arch === 'arm64' ? 'aarch64' : 'x86_64'}-pc-windows-msvc`]
      : process.platform === 'darwin' ? ['-arch', arch === 'arm64' ? 'arm64' : 'x86_64'] : [];
    const baselineArchFlags = windows
      ? []
      : arch === 'x64'
        ? ['-march=x86-64']
        : arch === 'arm64' && process.platform === 'linux'
          ? ['-march=armv8-a']
          : [];
    const packed: string[] = [];
    {
      const vnni: string[] = [];
      const avx512: string[] = [];
      if (arch === 'x64' && (!windows || /clang-cl(?:\.exe)?$/i.test(compiler))) {
        {
          const object = path.join(buildDirectory, windows ? 'packed-vnni.obj' : 'packed-vnni.o');
          const source = path.join(root, 'native/ssru/packed_vnni.cc');
          // Preserve VNNI kernel in its own TU (no cross-TU LTO); failure keeps exact AVX2.
          const result = spawnSync(compiler, windows ? [
            '/nologo', '/std:c++20', '/O2', '/EHsc', '/MD', '/fp:precise', '/DNOMINMAX',
            ...target, '/clang:-mavx2', '/clang:-mavxvnni', '/clang:-mfma', '/c', source, `/Fo${object}`,
          ] : [
            '-std=c++20', '-O3', '-Wall', '-Wextra', '-fPIC', '-ffp-contract=off',
            ...target, '-mavx2', '-mavxvnni', '-mfma', '-c', source, '-o', object,
          ], { encoding: 'utf8', env });
          if (result.status === 0) vnni.push(object);
          else console.warn(`[native] VNNI compilation unavailable; retaining exact AVX2: ${result.error?.message || result.stderr.trim() || result.stdout.trim()}`);
        }
        {
          const object = path.join(buildDirectory, windows ? 'packed-avx512vnni.obj' : 'packed-avx512vnni.o');
          const source = path.join(root, 'native/ssru/packed_avx512vnni.cc');
          // Keep AVX-512 VNNI strictly isolated in its own TU with runtime CPUID gating.
          const result = spawnSync(compiler, windows ? [
            '/nologo', '/std:c++20', '/O2', '/EHsc', '/MD', '/fp:precise', '/DNOMINMAX',
            ...target, '/clang:-mavx512f', '/clang:-mavx512bw', '/clang:-mavx512dq', '/clang:-mavx512vl', '/clang:-mavx512vnni', '/clang:-mfma',
            '/c', source, `/Fo${object}`,
          ] : [
            '-std=c++20', '-O3', '-Wall', '-Wextra', '-fPIC', '-ffp-contract=off',
            ...target, '-mavx512f', '-mavx512bw', '-mavx512dq', '-mavx512vl', '-mavx512vnni', '-mfma',
            '-c', source, '-o', object,
          ], { encoding: 'utf8', env });
          if (result.status === 0) avx512.push(object);
          else console.warn(`[native] AVX-512 VNNI compilation unavailable: ${result.error?.message || result.stderr.trim() || result.stdout.trim()}`);
        }
      }
      // packed.cc dispatches optional ISA functions itself; keep this object baseline-safe.
      const object = path.join(buildDirectory, windows ? 'packed.obj' : 'packed.o');
      const isaDefines = [
        ...(vnni.length ? [windows ? '/DMTRAN_SSRU_HAVE_VNNI' : '-DMTRAN_SSRU_HAVE_VNNI'] : []),
        ...(avx512.length ? [windows ? '/DMTRAN_SSRU_HAVE_AVX512VNNI' : '-DMTRAN_SSRU_HAVE_AVX512VNNI'] : []),
      ];
      const result = spawnSync(compiler, windows ? [
        '/nologo', '/std:c++20', '/O2', '/EHsc', '/MD', '/utf-8', '/fp:precise', '/DNOMINMAX',
        ...target, ...isaDefines,
        '/c', path.join(root, 'native/ssru/packed.cc'), `/Fo${object}`,
      ] : [
        '-std=c++20', '-O3', '-Wall', '-Wextra', '-fPIC', '-ffp-contract=off',
        ...target, ...baselineArchFlags, ...isaDefines,
        '-c', path.join(root, 'native/ssru/packed.cc'), '-o', object,
      ], { encoding: 'utf8', env });
      if (result.status === 0) packed.push(windows ? '/DMTRAN_SSRU_PACKED' : '-DMTRAN_SSRU_PACKED', object, ...vnni, ...avx512);
      else console.warn(`[native] Packed compilation unavailable; retaining InvokeOp: ${result.error?.message || result.stderr.trim() || result.stdout.trim()}`);
    }
    const llm: string[] = [];
    {
      const llmAvx2: string[] = [];
      const llmVnni: string[] = [];
      const llmAvx512: string[] = [];
      const llmArm64: string[] = [];
      const llmArm64Dotprod: string[] = [];
      const llmArm64I8mm: string[] = [];
      const hyMt3Dir = path.join(root, 'native/hy-mt3');
      if (arch === 'x64') {
        {
          const object = path.join(buildDirectory, windows ? 'llm-ops-avx2.obj' : 'llm-ops-avx2.o');
          const source = path.join(hyMt3Dir, 'llm_ops_avx2.cc');
          const result = spawnSync(compiler, windows ? [
            '/nologo', '/std:c++20', '/O2', '/EHsc', '/MD', '/fp:precise', '/DNOMINMAX',
            '/DMTRAN_LLM_HAVE_AVX2',
            ...target,
            ...(/clang-cl(?:\.exe)?$/i.test(compiler) ? ['/clang:-mavx2', '/clang:-mfma', '/clang:-mf16c'] : ['/arch:AVX2']),
            '/c', source, `/Fo${object}`,
          ] : [
            '-std=c++20', '-O3', '-Wall', '-Wextra', '-fPIC', '-ffp-contract=off',
            '-DMTRAN_LLM_HAVE_AVX2', ...target, '-mavx2', '-mfma', '-mf16c', '-c', source, '-o', object,
          ], { encoding: 'utf8', env });
          if (result.status === 0) llmAvx2.push(object);
          else console.warn(`[native] LLM AVX2 compilation unavailable; retaining scalar/NEON: ${result.error?.message || result.stderr.trim() || result.stdout.trim()}`);
        }
        if (!windows || /clang-cl(?:\.exe)?$/i.test(compiler)) {
          const object = path.join(buildDirectory, windows ? 'llm-ops-vnni.obj' : 'llm-ops-vnni.o');
          const source = path.join(hyMt3Dir, 'llm_ops_vnni.cc');
          const result = spawnSync(compiler, windows ? [
            '/nologo', '/std:c++20', '/O2', '/EHsc', '/MD', '/fp:precise', '/DNOMINMAX',
            '/DMTRAN_LLM_HAVE_VNNI',
            ...target, '/clang:-mavx2', '/clang:-mavxvnni', '/clang:-mfma', '/clang:-mf16c', '/c', source, `/Fo${object}`,
          ] : [
            '-std=c++20', '-O3', '-Wall', '-Wextra', '-fPIC', '-ffp-contract=off',
            '-DMTRAN_LLM_HAVE_VNNI', ...target, '-mavx2', '-mavxvnni', '-mfma', '-mf16c', '-c', source, '-o', object,
          ], { encoding: 'utf8', env });
          if (result.status === 0) llmVnni.push(object);
          else console.warn(`[native] LLM VNNI compilation unavailable; retaining AVX2/scalar: ${result.error?.message || result.stderr.trim() || result.stdout.trim()}`);
        }
        if (!windows || /clang-cl(?:\.exe)?$/i.test(compiler)) {
          const object = path.join(buildDirectory, windows ? 'llm-ops-avx512.obj' : 'llm-ops-avx512.o');
          const source = path.join(hyMt3Dir, 'llm_ops_avx512.cc');
          // Keep AVX-512F/BW/DQ/VL/VNNI/VBMI strictly isolated in its own TU with runtime CPUID gating.
          const result = spawnSync(compiler, windows ? [
            '/nologo', '/std:c++20', '/O2', '/EHsc', '/MD', '/fp:precise', '/DNOMINMAX',
            '/DMTRAN_LLM_HAVE_AVX512',
            ...target,
            '/clang:-mavx512f', '/clang:-mavx512bw', '/clang:-mavx512dq', '/clang:-mavx512vl',
            '/clang:-mavx512vnni', '/clang:-mavx512vbmi', '/clang:-mfma', '/clang:-mf16c',
            '/c', source, `/Fo${object}`,
          ] : [
            '-std=c++20', '-O3', '-Wall', '-Wextra', '-fPIC', '-ffp-contract=off',
            '-DMTRAN_LLM_HAVE_AVX512', ...target,
            '-mavx512f', '-mavx512bw', '-mavx512dq', '-mavx512vl', '-mavx512vnni', '-mavx512vbmi', '-mfma', '-mf16c',
            '-c', source, '-o', object,
          ], { encoding: 'utf8', env });
          if (result.status === 0) llmAvx512.push(object);
          else console.warn(`[native] LLM AVX-512 compilation unavailable; retaining VNNI/AVX2/scalar: ${result.error?.message || result.stderr.trim() || result.stdout.trim()}`);
        }
      } else if (arch === 'arm64') {
        {
          const object = path.join(buildDirectory, windows ? 'llm-ops-arm64.obj' : 'llm-ops-arm64.o');
          const source = path.join(hyMt3Dir, 'llm_ops_arm64.cc');
          // Keep baseline ARMv8.0 NEON in its own TU so baseline Android/Linux devices never SIGILL.
          const result = spawnSync(compiler, windows ? [
            '/nologo', '/std:c++20', '/O2', '/EHsc', '/MD', '/fp:precise', '/DNOMINMAX',
            '/DMTRAN_LLM_HAVE_ARM64', ...target, '/c', source, `/Fo${object}`,
          ] : [
            '-std=c++20', '-O3', '-Wall', '-Wextra', '-fPIC', '-ffp-contract=off',
            '-DMTRAN_LLM_HAVE_ARM64', ...target,
            ...(process.platform === 'linux' ? ['-march=armv8-a'] : []),
            '-c', source, '-o', object,
          ], { encoding: 'utf8', env });
          if (result.status === 0) llmArm64.push(object);
          else console.warn(`[native] LLM ARM64 NEON compilation unavailable; retaining scalar: ${result.error?.message || result.stderr.trim() || result.stdout.trim()}`);
        }
        if (llmArm64.length && (!windows || /clang-cl(?:\.exe)?$/i.test(compiler))) {
          const object = path.join(buildDirectory, windows ? 'llm-ops-arm64-dotprod.obj' : 'llm-ops-arm64-dotprod.o');
          const source = path.join(hyMt3Dir, 'llm_ops_arm64_dotprod.cc');
          const result = spawnSync(compiler, windows ? [
            '/nologo', '/std:c++20', '/O2', '/EHsc', '/MD', '/fp:precise', '/DNOMINMAX',
            '/DMTRAN_LLM_HAVE_ARM64_DOTPROD', ...target, '/clang:-march=armv8.2-a+dotprod+fp16',
            '/c', source, `/Fo${object}`,
          ] : [
            '-std=c++20', '-O3', '-Wall', '-Wextra', '-fPIC', '-ffp-contract=off',
            '-DMTRAN_LLM_HAVE_ARM64_DOTPROD', ...target, '-march=armv8.2-a+dotprod+fp16',
            '-c', source, '-o', object,
          ], { encoding: 'utf8', env });
          if (result.status === 0) llmArm64Dotprod.push(object);
          else console.warn(`[native] LLM ARM64 DotProd+FP16 compilation unavailable; retaining ARMv8.0 NEON: ${result.error?.message || result.stderr.trim() || result.stdout.trim()}`);
        }
        if (llmArm64Dotprod.length && (!windows || /clang-cl(?:\.exe)?$/i.test(compiler))) {
          const object = path.join(buildDirectory, windows ? 'llm-ops-arm64-i8mm.obj' : 'llm-ops-arm64-i8mm.o');
          const source = path.join(hyMt3Dir, 'llm_ops_arm64_i8mm.cc');
          const result = spawnSync(compiler, windows ? [
            '/nologo', '/std:c++20', '/O2', '/EHsc', '/MD', '/fp:precise', '/DNOMINMAX',
            '/DMTRAN_LLM_HAVE_ARM64_I8MM', ...target, '/clang:-march=armv8.2-a+dotprod+fp16+i8mm',
            '/c', source, `/Fo${object}`,
          ] : [
            '-std=c++20', '-O3', '-Wall', '-Wextra', '-fPIC', '-ffp-contract=off',
            '-DMTRAN_LLM_HAVE_ARM64_I8MM', ...target, '-march=armv8.2-a+dotprod+fp16+i8mm',
            '-c', source, '-o', object,
          ], { encoding: 'utf8', env });
          if (result.status === 0) llmArm64I8mm.push(object);
          else console.warn(`[native] LLM ARM64 I8MM compilation unavailable; retaining DotProd+FP16: ${result.error?.message || result.stderr.trim() || result.stdout.trim()}`);
        }
      }
      const llmDefines = [
        windows ? '/DMTRAN_NATIVE_LLM' : '-DMTRAN_NATIVE_LLM',
        ...(llmAvx2.length ? [windows ? '/DMTRAN_LLM_HAVE_AVX2' : '-DMTRAN_LLM_HAVE_AVX2'] : []),
        ...(llmVnni.length ? [windows ? '/DMTRAN_LLM_HAVE_VNNI' : '-DMTRAN_LLM_HAVE_VNNI'] : []),
        ...(llmAvx512.length ? [windows ? '/DMTRAN_LLM_HAVE_AVX512' : '-DMTRAN_LLM_HAVE_AVX512'] : []),
        ...(llmArm64.length ? [windows ? '/DMTRAN_LLM_HAVE_ARM64' : '-DMTRAN_LLM_HAVE_ARM64'] : []),
        ...(llmArm64Dotprod.length ? [windows ? '/DMTRAN_LLM_HAVE_ARM64_DOTPROD' : '-DMTRAN_LLM_HAVE_ARM64_DOTPROD'] : []),
        ...(llmArm64I8mm.length ? [windows ? '/DMTRAN_LLM_HAVE_ARM64_I8MM' : '-DMTRAN_LLM_HAVE_ARM64_I8MM'] : []),
      ];
      llm.push(
        ...llmDefines,
        path.join(hyMt3Dir, 'llm_ops.cc'),
        path.join(hyMt3Dir, 'cpu_llm.cc'),
        path.join(hyMt3Dir, 'llm_session.cc'),
        ...llmAvx2,
        ...llmVnni,
        ...llmAvx512,
        ...llmArm64,
        ...llmArm64Dotprod,
        ...llmArm64I8mm,
      );
    }
    const sources = [
      path.join(native, 'addon.cc'),
      path.join(native, 'ssru_op.cc'),
      path.join(root, 'native/ssru/ssru.cc'),
      path.join(root, 'native/ssru/encoder.cc'),
      path.join(root, 'native/ssru/ops.cc'),
      path.join(root, 'native/ssru/pcore_pool.cc'),
    ];
    const result = spawnSync(compiler, windows ? [
      '/nologo', '/std:c++20', '/O2', '/W4', '/EHsc', '/MD', '/LD', '/utf-8', '/fp:precise',
      '/DNOMINMAX', '/DWIN32_LEAN_AND_MEAN', '/DBUILDING_NODE_EXTENSION', '/DMTRAN_NATIVE_SSRU',
      '/I', include, '/I', native,
      ...target, ...sources, ...packed, ...llm, `/Fo${buildDirectory}${path.sep}`,
      '/link', `/OUT:${temporary}`, `/IMPLIB:${path.join(buildDirectory, 'addon.lib')}`,
      `/MACHINE:${arch === 'arm64' ? 'ARM64' : 'X64'}`, nodeLibrary!, 'delayimp.lib', '/DELAYLOAD:node.exe',
    ] : [
      '-std=c++20', '-O3', '-Wall', '-Wextra', '-shared', '-fPIC', '-pthread', '-ffp-contract=off',
      ...target, ...baselineArchFlags,
      '-I', include, '-I', native, '-DMTRAN_NATIVE_SSRU', ...sources,
      ...packed, ...llm,
      ...(process.platform === 'darwin' ? ['-undefined', 'dynamic_lookup'] : ['-ldl']),
      '-o', temporary,
    ], { encoding: 'utf8', env });
    if (result.status !== 0) {
      const diagnostics = [result.stderr.trim(), result.stdout.trim()].filter(Boolean).join('\n');
      return fallback(`Compilation failed: ${result.error?.message || diagnostics || `exit ${result.status}`}`);
    }
    renameSync(temporary, output);
    console.log(`[native] Built ${path.relative(root, output)}`);
    if (process.platform === 'darwin' && arch === 'arm64') {
      const metalScript = path.join(root, 'scripts/build-hy-mt3-metal.ts');
      if (existsSync(metalScript)) {
        const metalBuild = spawnSync(process.execPath, [metalScript], { encoding: 'utf8', env });
        if (metalBuild.status !== 0) {
          console.warn(`[native] Hy-MT3 Metal worker build unavailable; CPU runtime remains available: ${metalBuild.stderr?.trim() || metalBuild.stdout?.trim() || 'skipped'}`);
        }
      }
    }
    return output;
  } finally {
    rmSync(buildDirectory, { recursive: true, force: true });
  }
}

if (import.meta.main) buildNative();

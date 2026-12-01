import { expect, test } from 'bun:test';
import { fileURLToPath } from 'node:url';
import { buildHyMt3PromptParts, bytesToGpt2String, HyMt3Tokenizer, type SerializedHyMt3Tokenizer } from '../src/hy-mt3/index.js';
import { HyMt3EngineImpl } from '../src/hy-mt3/engine.js';
import { extractTranslationIntent, resolveLlmModelSpec } from '../src/controllers/plugins/llm.controller.js';
import type { PreparedHyMt3Model } from '../src/hy-mt3/types.js';

function makeTokenizer(): HyMt3Tokenizer {
  const tokens: string[] = [
    '<｜hy_begin▁of▁sentence｜>',
    '<｜hy_end▁of▁sentence｜>',
    '<｜hy_▁pad▁｜>',
    '<｜hy_User｜>',
    '<｜hy_Assistant｜>',
    '<｜hy_place▁holder▁no▁2｜>',
    ' ',
    '\n',
    ':',
    '：',
  ];
  for (let b = 0; b < 256; b++) {
    const gptByte = bytesToGpt2String(Uint8Array.of(b));
    if (!tokens.includes(gptByte)) tokens.push(gptByte);
  }
  const extraStrings = [
    '将以下文本翻译为',
    '中文',
    '英语',
    '日语',
    '参考下面的翻译',
    '翻译成',
    '参考上面的信息，把下面的文本翻译成',
    'Translate',
    'the',
    'following',
    'into',
    'Japanese',
    'French',
    'Reference',
    'Referring',
    'AI',
    'agent',
    '智能体',
    'Hello',
    'world',
    '你',
    '好',
    '世',
    '界',
    '。',
  ];
  for (const s of extraStrings) {
    if (!tokens.includes(s)) tokens.push(s);
  }
  const serialized: SerializedHyMt3Tokenizer = {
    version: 1,
    preTokenizer: 'hunyuan-dense',
    tokens,
    tokenTypes: tokens.map((_, idx) => (idx <= 5 ? 3 : 1)),
    merges: [],
    bosTokenId: 0,
    eosTokenId: 1,
    padTokenId: 2,
    stopTokenIds: [1],
    arch: 'hunyuan-dense',
  };
  return new HyMt3Tokenizer(serialized);
}

function makeFakePrepared(): PreparedHyMt3Model {
  return {
    directory: '.tmp/fake-hy-mt3',
    identity: 'fake-hy-mt3-id',
    variant: '1.8b',
    modelPath: '.tmp/fake-hy-mt3/model.onnx',
    onnxPath: '.tmp/fake-hy-mt3/model.onnx',
    externalDataPath: '.tmp/fake-hy-mt3/model.onnx.data',
    tokenizerPath: '.tmp/fake-hy-mt3/tokenizer.json',
    manifestPath: '.tmp/fake-hy-mt3/manifest.json',
    customOps: true,
    config: {
      arch: 'hunyuan-dense',
      modelType: 'hunyuan_v1_dense',
      vocabSize: 256,
      hiddenSize: 256,
      intermediateSize: 512,
      numHiddenLayers: 2,
      numAttentionHeads: 4,
      numKeyValueHeads: 2,
      headDim: 64,
      rmsNormEps: 1e-6,
      ropeTheta: 10000,
      maxPositionEmbeddings: 2048,
      tieWordEmbeddings: true,
      bosTokenId: 0,
      eosTokenId: 1,
      stopTokenIds: [1],
      numExperts: 0,
      numExpertsPerTok: 0,
      moeIntermediateSize: 0,
      sharedExpertIntermediateSize: 0,
      firstMoeLayer: 0,
      routerScalingFactor: 1,
      numSharedExperts: 0,
      recommendedRepetitionPenalty: 1.05,
    },
    manifest: {} as any,
  };
}

async function isolated(script: string) {
  const child = Bun.spawn([process.execPath, '--eval', script], {
    cwd: fileURLToPath(new URL('..', import.meta.url)),
    stdout: 'pipe',
    stderr: 'pipe',
  });
  const [stdout, stderr, code] = await Promise.all([
    new Response(child.stdout).text(),
    new Response(child.stderr).text(),
    child.exited,
  ]);
  expect(code, stdout + stderr).toBe(0);
}

test('Hy-MT3 prompt templates support default, glossary, and context for ZH and EN pairs', () => {
  const defZh = buildHyMt3PromptParts('en', 'zh-Hans');
  expect(defZh.instruction).toBe('将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n');

  const defEn = buildHyMt3PromptParts('fr', 'ja');
  expect(defEn.instruction).toBe(
    'Translate the following text into Japanese. Note that you should only output the translated result without any additional explanation:\n\n'
  );

  const glossZh = buildHyMt3PromptParts('en', 'zh-Hans', {
    glossary: { Agent: '智能体', 'MTran': '轻译' },
  });
  expect(glossZh.instruction).toBe(
    '参考下面的翻译：\nAgent 翻译成 智能体\nMTran 翻译成 轻译\n将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n'
  );

  const glossEn = buildHyMt3PromptParts('fr', 'ja', {
    glossary: [{ source: 'kernel', target: 'カーネル' }],
  });
  expect(glossEn.instruction).toBe(
    'Reference the following translations:\nkernel translates to カーネル\nTranslate the following text into Japanese. Note that you should only output the translated result without any additional explanation:\n\n'
  );

  const ctxZh = buildHyMt3PromptParts('en', 'zh-Hans', { context: '这是技术白皮书段落。' });
  expect(ctxZh.instruction).toBe(
    '这是技术白皮书段落。\n参考上面的信息，把下面的文本翻译成中文，注意不需要翻译上文，也不要额外解释：\n\n'
  );

  const ctxEn = buildHyMt3PromptParts('en', 'de', { context: 'UI button label' });
  expect(ctxEn.instruction).toBe(
    'UI button label\nReferring to the above information, translate the following text into German. Do not translate the context, and output only the translated result without any additional explanation:\n\n'
  );

  const tok = makeTokenizer();
  const pGloss = tok.encodeTranslationPrompt('en', 'zh-Hans', 'Agent', undefined, {
    glossary: { Agent: '智能体' },
  });
  expect(tok.decode(pGloss.prefixIds, { skipSpecialTokens: false })).toContain('参考下面的翻译：');
  expect(tok.decode(pGloss.prefixIds, { skipSpecialTokens: false })).toContain('Agent 翻译成 智能体');

  const chat1 = tok.encodeChatPrompt([
    { role: 'system', content: 'You are a concise translator.' },
    { role: 'user', content: 'Hello world' },
  ]);
  expect(tok.decode(chat1.prefixIds, { skipSpecialTokens: false })).toBe(
    '<｜hy_begin▁of▁sentence｜><｜hy_User｜>You are a concise translator.\n\n'
  );
  expect(tok.decode(chat1.suffixIds, { skipSpecialTokens: false })).toBe('Hello world<｜hy_Assistant｜>');

  const chatMulti = tok.encodeChatPrompt([
    { role: 'system', content: 'Be brief.' },
    { role: 'user', content: 'Hi' },
    { role: 'assistant', content: 'Hello' },
    { role: 'user', content: 'world' },
  ]);
  expect(tok.decode(chatMulti.prefixIds, { skipSpecialTokens: false })).toBe(
    '<｜hy_begin▁of▁sentence｜><｜hy_User｜>Be brief.\n\nHi<｜hy_Assistant｜>Hello<｜hy_place▁holder▁no▁2｜><｜hy_User｜>'
  );
});

test('HyMt3EngineImpl coalesces 64 concurrent generateChatAsync requests and custom glossary translations', async () => {
  const tok = makeTokenizer();
  const batchSizes: number[] = [];
  const sharedPrefixes = new Set<string>();

  const session = {
    provider: 'cuda' as const,
    runtime: 'native-cuda' as const,
    async translate(req: any) {
      batchSizes.push(1);
      return Int32Array.from(tok.encodePlain(`S:${tok.decode(req.suffixIds, { skipSpecialTokens: true })}`));
    },
    async translateBatch(req: any) {
      batchSizes.push(req.items.length);
      sharedPrefixes.add(Array.from(req.sharedPrefixIds).join(','));
      return req.items.map((it: any) =>
        Int32Array.from(tok.encodePlain(`B:${tok.decode(it.suffixIds, { skipSpecialTokens: true })}`))
      );
    },
    async close() {},
  };

  const engine = new HyMt3EngineImpl(
    makeFakePrepared(),
    tok,
    session,
    {
      provider: 'cuda',
      runtime: 'native-cuda',
      cpuThreads: 1,
      variant: '1.8b',
      modelType: 'hunyuan_v1_dense',
      modelPath: '.tmp/fake-hy-mt3/model.onnx',
      memLimitMb: 0,
      customOps: true,
      numLayers: 2,
      vocabSize: tok.vocabSize,
    }
  );

  try {
    const calls = Array.from({ length: 64 }, (_, i) =>
      engine.generateChatAsync([
        { role: 'system', content: 'Translate concisely.' },
        { role: 'user', content: `item-${i}` },
      ])
    );
    const outs = await Promise.all(calls);
    expect(batchSizes).toEqual([64]);
    expect(sharedPrefixes.size).toBe(1);
    for (let i = 0; i < 64; i++) {
      expect(outs[i].text).toBe(`B:item-${i}`);
      expect(outs[i].promptTokens).toBeGreaterThan(0);
      expect(outs[i].completionTokens).toBeGreaterThan(0);
    }

    const htmlOut = await engine.translateAsync('en', 'zh-Hans', '<p>Hello <b>world</b></p>', {
      html: true,
      glossary: { world: '世界' },
      context: 'Greeting',
    });
    expect(htmlOut).toBe('<p>B:Hello <b>B:world</b></p>');
  } finally {
    await engine.destroy();
  }
});

test('LLM model routing and prompt intent parser handle Bergamot MT and Hy-MT3 prompts accurately', async () => {
  expect(resolveLlmModelSpec('fast', { hyMt3: '1.8b' })).toEqual({
    backend: 'bergamot',
    modelId: 'fast',
    modelFrom: undefined,
    modelTo: undefined,
  });
  expect(resolveLlmModelSpec('Fast', { hyMt3: '1.8b' })).toEqual({
    backend: 'bergamot',
    modelId: 'fast',
    modelFrom: undefined,
    modelTo: undefined,
  });
  expect(resolveLlmModelSpec('balanced', { hyMt3: false })).toEqual({
    backend: 'hy-mt3',
    variantSpec: '1.8b',
    modelId: 'balanced',
    modelFrom: undefined,
    modelTo: undefined,
  });
  expect(resolveLlmModelSpec('Balanced', { hyMt3: false })).toEqual({
    backend: 'hy-mt3',
    variantSpec: '1.8b',
    modelId: 'balanced',
    modelFrom: undefined,
    modelTo: undefined,
  });
  expect(resolveLlmModelSpec('accurate', { hyMt3: false })).toEqual({
    backend: 'hy-mt3',
    variantSpec: '30b-a3b',
    modelId: 'accurate',
    modelFrom: undefined,
    modelTo: undefined,
  });
  expect(resolveLlmModelSpec('Accurate', { hyMt3: false })).toEqual({
    backend: 'hy-mt3',
    variantSpec: '30b-a3b',
    modelId: 'accurate',
    modelFrom: undefined,
    modelTo: undefined,
  });
  expect(resolveLlmModelSpec('nmt/firefox', { hyMt3: '1.8b' })).toEqual({
    backend: 'bergamot',
    modelId: 'nmt/firefox',
    modelFrom: undefined,
    modelTo: undefined,
  });
  expect(resolveLlmModelSpec('mnt/firefox', { hyMt3: '1.8b' })).toEqual({
    backend: 'bergamot',
    modelId: 'mnt/firefox',
    modelFrom: undefined,
    modelTo: undefined,
  });
  expect(resolveLlmModelSpec('nmt/firefox:en->zh-Hans', { hyMt3: '1.8b' })).toEqual({
    backend: 'bergamot',
    modelId: 'nmt/firefox:en->zh-Hans',
    modelFrom: 'en',
    modelTo: 'zh-Hans',
  });
  expect(resolveLlmModelSpec('mtran', { hyMt3: '1.8b' })).toEqual({
    backend: 'bergamot',
    modelId: 'mtran',
    modelFrom: undefined,
    modelTo: undefined,
  });
  expect(resolveLlmModelSpec('mtran:en->zh-Hans', { hyMt3: '1.8b' })).toEqual({
    backend: 'bergamot',
    modelId: 'mtran:en->zh-Hans',
    modelFrom: 'en',
    modelTo: 'zh-Hans',
  });
  expect(resolveLlmModelSpec('bergamot/ja', { hyMt3: '1.8b' })).toEqual({
    backend: 'bergamot',
    modelId: 'bergamot/ja',
    modelFrom: undefined,
    modelTo: 'ja',
  });
  expect(resolveLlmModelSpec('llm/hy-mt3-1.8b', { hyMt3: false })).toEqual({
    backend: 'hy-mt3',
    variantSpec: '1.8b',
    modelId: 'llm/hy-mt3-1.8b',
    modelFrom: undefined,
    modelTo: undefined,
  });
  expect(resolveLlmModelSpec('llm/hy-mt3-30b-a3b', { hyMt3: false })).toEqual({
    backend: 'hy-mt3',
    variantSpec: '30b-a3b',
    modelId: 'llm/hy-mt3-30b-a3b',
    modelFrom: undefined,
    modelTo: undefined,
  });
  expect(resolveLlmModelSpec('llm/hy-mt3-30b-a3b:fr->de', { hyMt3: false })).toEqual({
    backend: 'hy-mt3',
    variantSpec: '30b-a3b',
    modelId: 'llm/hy-mt3-30b-a3b:fr->de',
    modelFrom: 'fr',
    modelTo: 'de',
  });
  expect(resolveLlmModelSpec('gpt-4o-mini', { hyMt3: false }).backend).toBe('bergamot');
  expect(resolveLlmModelSpec('gpt-4o-mini', { hyMt3: '1.8b' }).backend).toBe('hy-mt3');

  const intentHyZh = await extractTranslationIntent([
    {
      role: 'user',
      content: '参考下面的翻译：\nAgent 翻译成 智能体\n将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\nThe Agent works.',
    },
  ]);
  expect(intentHyZh.toLang).toBe('zh-Hans');
  expect(intentHyZh.cleanText).toBe('The Agent works.');
  expect(intentHyZh.glossary).toEqual({ Agent: '智能体' });

  const intentSys = await extractTranslationIntent([
    { role: 'system', content: 'Translate from English into Japanese without explanation.' },
    { role: 'user', content: 'Good morning' },
  ]);
  expect(intentSys.fromLang).toBe('en');
  expect(intentSys.toLang).toBe('ja');
  expect(intentSys.cleanText).toBe('Good morning');

  const intentRaw = await extractTranslationIntent(
    [{ role: 'user', content: '今天天气不错' }],
    { detectLanguage: async () => 'zh-Hans' }
  );
  expect(intentRaw.fromLang).toBe('zh-Hans');
  expect(intentRaw.toLang).toBe('en');
  expect(intentRaw.cleanText).toBe('今天天气不错');
});

test('HTTP server exposes OpenAI/Anthropic LLM endpoints for both Bergamot MT and Hy-MT3 alongside glossary/context', async () => {
  await isolated(`
    import { mock } from 'bun:test';
    import assert from 'node:assert/strict';
    import { createServer } from 'node:net';
    import { mkdir, mkdtemp, rm } from 'node:fs/promises';
    import path from 'node:path';
    import { setConfig } from './src/config/index.ts';

    await mkdir('.tmp', { recursive: true });
    const root = await mkdtemp(path.resolve('.tmp/llm-api-http-'));
    const freePort = await new Promise((resolve, reject) => {
      const s = createServer();
      s.listen(0, '127.0.0.1', () => {
        const addr = s.address();
        s.close(() => resolve(typeof addr === 'object' && addr ? addr.port : 0));
      });
      s.on('error', reject);
    });

    setConfig({
      host: '127.0.0.1',
      port: String(freePort),
      modelDir: root,
      configDir: root,
      logConsole: false,
      logToFile: false,
      checkUpdate: false,
      apiToken: 'llm-tok',
      hyMt3: '1.8b',
    });

    const serviceCalls = [];
    const chatCalls = [];

    mock.module('./src/models/index.ts', () => ({ initRecords: async () => {} }));
    mock.module('./src/assets/index.ts', () => ({ cleanupLegacyBin: async () => {} }));
    mock.module('./src/middleware/ui.ts', () => ({ uiStatic: (_req, _res, next) => next() }));
    mock.module('./src/middleware/swagger.ts', () => ({ swaggerStatic: (_req, _res, next) => next() }));
    mock.module('./src/services/detector.ts', () => ({
      detectLanguage: async (text) => /[一-龥]/.test(text) ? 'zh-Hans' : 'en',
      detectLanguageWithConfidence: async () => ({ language: 'en', confidence: 0.99 }),
    }));
    mock.module('./src/services/index.ts', () => ({
      warmupEngines: async () => {},
      cleanupAllEngines: async () => {},
      getEngineRuntimes: () => [],
      translateWithPivot: async (f, t, text, html, opts) => {
        serviceCalls.push({ kind: 'single', f, t, text, html, opts });
        const b = opts?.backend ?? 'auto';
        const v = opts?.variantSpec ?? '';
        const g = opts?.glossary ? JSON.stringify(opts.glossary) : '';
        const c = opts?.context ?? '';
        return '[' + b + (v ? ':' + v : '') + ':' + f + '->' + t + (g ? '|g=' + g : '') + (c ? '|c=' + c : '') + ']' + text;
      },
      translateBatchWithPivot: async (f, t, texts, html, opts) => {
        serviceCalls.push({ kind: 'batch', f, t, texts, html, opts });
        return texts.map(s => '[batch:' + f + '->' + t + '|' + (opts?.context ?? '') + ']' + s);
      },
      getHyMt3EngineForLlm: async (variantSpec) => ({
        identity: 'mock-hy',
        backend: { provider: 'cpu', runtime: 'native-llm', cpuThreads: 4, variant: variantSpec ?? '1.8b', modelType: 'hunyuan_v1_dense', modelPath: 'm', memLimitMb: 0, customOps: true, numLayers: 2, vocabSize: 100 },
        translateAsync: async (_f, _t, text) => 'hy:' + text,
        translateBatchAsync: async (_f, _t, texts) => texts.map(s => 'hy:' + s),
        generateChatAsync: async (messages, opts) => {
          chatCalls.push({ variantSpec, messages, opts });
          const last = messages[messages.length - 1]?.content ?? '';
          return {
            text: '[chat:' + (variantSpec ?? '1.8b') + ']' + last,
            promptTokens: 12,
            completionTokens: 6,
          };
        },
        destroy: async () => {},
      }),
    }));

    const { startServer } = await import('./src/server/index.ts');
    const server = await startServer({ handleSignals: false });
    const base = 'http://127.0.0.1:' + freePort;

    try {
      // 1. Auth enforcement
      assert.equal((await fetch(base + '/v1/models')).status, 401);
      const authHeaders = {
        'content-type': 'application/json',
        authorization: 'Bearer llm-tok',
      };

      const modelsRes = await fetch(base + '/v1/models', { headers: { 'x-api-key': 'llm-tok' } });
      assert.equal(modelsRes.status, 200);
      const modelsJson = await modelsRes.json();
      assert.equal(modelsJson.object, 'list');
      assert.deepEqual(
        modelsJson.data.map(m => ({ id: m.id, owned_by: m.owned_by })),
        [
          { id: 'fast', owned_by: 'mtran' },
          { id: 'balanced', owned_by: 'mtran' },
          { id: 'accurate', owned_by: 'mtran' },
        ]
      );
      for (const card of modelsJson.data) {
        assert.deepEqual(Object.keys(card).sort(), ['created', 'id', 'object', 'owned_by']);
      }

      // 2. /translate & /translate/batch with glossary + context
      const trRes = await fetch(base + '/translate', {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({
          from: 'en',
          to: 'zh-CN',
          text: 'Hello agent',
          glossary: { agent: '智能体' },
          context: 'tech doc',
        }),
      });
      assert.equal(trRes.status, 200);
      assert.equal((await trRes.json()).result, '[auto:en->zh-Hans|g={"agent":"智能体"}|c=tech doc]Hello agent');

      const badGloss = await fetch(base + '/translate', {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({ from: 'en', to: 'zh', text: 'hi', glossary: 'bad' }),
      });
      assert.equal(badGloss.status, 500);

      // 3. Bergamot traditional MT on OpenAI /v1/chat/completions while server has hyMt3='1.8b'
      const bergamotChat = await fetch(base + '/v1/chat/completions', {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({
          model: 'mtran',
          messages: [
            { role: 'system', content: 'Translate the text into Japanese.' },
            { role: 'user', content: 'Good night' },
          ],
        }),
      });
      assert.equal(bergamotChat.status, 200);
      const bergamotChatJson = await bergamotChat.json();
      assert.equal(bergamotChatJson.object, 'chat.completion');
      assert.equal(bergamotChatJson.choices[0].message.content, '[bergamot:auto->ja]Good night');

      // 4. Bergamot via explicit directional tag + Hy-MT3 built-in prompt stripping on /completions
      const bergamotCmpl = await fetch(base + '/v1/completions', {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({
          model: 'bergamot:en->zh-Hans',
          prompt: '将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\\n\\nBattery breakthrough',
        }),
      });
      assert.equal(bergamotCmpl.status, 200);
      const bergamotCmplJson = await bergamotCmpl.json();
      assert.equal(bergamotCmplJson.object, 'text_completion');
      assert.equal(bergamotCmplJson.choices[0].text, '[bergamot:en->zh-Hans]Battery breakthrough');

      // 5. OpenAI streaming SSE on /v1/chat/completions
      const sseRes = await fetch(base + '/chat/completions', {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({
          model: 'hy-mt3-30b-a3b',
          stream: true,
          stream_options: { include_usage: true },
          messages: [
            { role: 'system', content: 'Act as a bilingual editor.' },
            { role: 'user', content: 'Polish this sentence.' },
          ],
        }),
      });
      assert.equal(sseRes.status, 200);
      assert.ok(sseRes.headers.get('content-type')?.includes('text/event-stream'));
      const sseText = await sseRes.text();
      assert.ok(sseText.includes('"object":"chat.completion.chunk"'));
      assert.ok(sseText.includes('[chat:30b-a3b]Polish this sentence.'));
      assert.ok(sseText.includes('"completion_tokens":6'));
      assert.ok(sseText.includes('data: [DONE]'));

      // 6. Anthropic /v1/messages JSON + stream
      const claudeRes = await fetch(base + '/v1/messages', {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-api-key': 'llm-tok' },
        body: JSON.stringify({
          model: 'mtran',
          system: 'Translate from Chinese into English.',
          messages: [{ role: 'user', content: '你好世界' }],
        }),
      });
      assert.equal(claudeRes.status, 200);
      const claudeJson = await claudeRes.json();
      assert.equal(claudeJson.type, 'message');
      assert.equal(claudeJson.content[0].text, '[bergamot:zh-Hans->en]你好世界');

      const claudeStream = await fetch(base + '/v1/messages', {
        method: 'POST',
        headers: { 'content-type': 'application/json', 'x-api-key': 'llm-tok' },
        body: JSON.stringify({
          model: 'hy-mt3',
          stream: true,
          system: 'Custom assistant',
          messages: [{ role: 'user', content: 'Ping' }],
        }),
      });
      assert.equal(claudeStream.status, 200);
      const claudeSse = await claudeStream.text();
      assert.ok(claudeSse.includes('event: message_start'));
      assert.ok(claudeSse.includes('event: content_block_delta'));
      assert.ok(claudeSse.includes('[chat:1.8b]Ping'));
      assert.ok(claudeSse.includes('event: message_stop'));

      // 7. High-concurrency 32 simultaneous /v1/chat/completions requests
      const beforeChatCount = chatCalls.length;
      const burst = await Promise.all(
        Array.from({ length: 32 }, (_, i) =>
          fetch(base + '/v1/chat/completions', {
            method: 'POST',
            headers: authHeaders,
            body: JSON.stringify({
              model: 'hy-mt3',
              messages: [
                { role: 'system', content: 'Translate cleanly.' },
                { role: 'user', content: 'burst-' + i },
              ],
            }),
          }).then(async r => ({ status: r.status, json: await r.json() }))
        )
      );
      assert.equal(burst.filter(b => b.status === 200).length, 32);
      assert.equal(chatCalls.length - beforeChatCount, 32);
      assert.equal(burst[17].json.choices[0].message.content, '[chat:1.8b]burst-17');
    } finally {
      await server.stop();
      await rm(root, { recursive: true, force: true });
    }
  `);
});

test('multi-model pool keeps concurrent Hy-MT3 variants alive and supports idle eviction', async () => {
  await isolated(`
    import { mock } from 'bun:test';
    import assert from 'node:assert/strict';
    import { createHash } from 'node:crypto';
    import { mkdir, mkdtemp, writeFile, rm } from 'node:fs/promises';
    import path from 'node:path';
    import { setConfig } from './src/config/index.ts';

    await mkdir('.tmp', { recursive: true });
    const root = await mkdtemp(path.resolve('.tmp/llm-pool-'));
    const sha = (buf) => createHash('sha256').update(buf).digest('hex');

    const createPkg = async (dirName, variant) => {
      const dir = path.join(root, dirName);
      await mkdir(dir, { recursive: true });
      const { bytesToGpt2String } = await import('./src/hy-mt3/tokenizer.ts');
      const modelBuf = Buffer.from('onnx-' + variant);
      const dataBuf = Buffer.from('data-' + variant);
      const tokens = [
        '<｜hy_begin▁of▁sentence｜>',
        '<｜hy_end▁of▁sentence｜>',
        '<｜hy_▁pad▁｜>',
        '<｜hy_User｜>',
        '<｜hy_Assistant｜>',
        '<｜hy_place▁holder▁no▁2｜>',
        ' ',
        String.fromCharCode(10),
        ':',
        '：',
      ];
      for (let b = 0; b < 256; b++) {
        const g = bytesToGpt2String(Uint8Array.of(b));
        if (!tokens.includes(g)) tokens.push(g);
      }
      const tokBuf = Buffer.from(JSON.stringify({
        version: 1,
        preTokenizer: 'hunyuan-dense',
        tokens,
        tokenTypes: tokens.map((_, idx) => (idx <= 5 ? 3 : 1)),
        merges: [],
        bosTokenId: 0,
        eosTokenId: 1,
        padTokenId: 2,
        stopTokenIds: [1],
        arch: 'hunyuan-dense',
      }));
      await writeFile(path.join(dir, 'model.onnx'), modelBuf);
      await writeFile(path.join(dir, 'model.onnx.data'), dataBuf);
      await writeFile(path.join(dir, 'tokenizer.json'), tokBuf);
      await writeFile(path.join(dir, 'manifest.json'), JSON.stringify({
        schema: 1,
        identity: 'id-' + variant,
        variant,
        arch: 'hunyuan-dense',
        customOps: false,
        hasGpuOnnx: false,
        config: {
          arch: 'hunyuan-dense',
          modelType: 'hunyuan_v1_dense',
          vocabSize: tokens.length,
          hiddenSize: 64,
          intermediateSize: 128,
          numHiddenLayers: 1,
          numAttentionHeads: 2,
          numKeyValueHeads: 2,
          headDim: 32,
          rmsNormEps: 1e-5,
          ropeTheta: 10000,
          maxPositionEmbeddings: 256,
          tieWordEmbeddings: true,
          bosTokenId: 0,
          eosTokenId: 1,
          stopTokenIds: [1],
          numExperts: 0,
          numExpertsPerTok: 0,
          moeIntermediateSize: 0,
          sharedExpertIntermediateSize: 0,
          firstMoeLayer: 0,
          routerScalingFactor: 1,
          numSharedExperts: 0,
        },
        files: [
          { name: 'model.onnx', size: modelBuf.length, sha256: sha(modelBuf) },
          { name: 'model.onnx.data', size: dataBuf.length, sha256: sha(dataBuf) },
          { name: 'tokenizer.json', size: tokBuf.length, sha256: sha(tokBuf) },
        ],
        tensors: {},
      }));
      return tokens.length;
    };

    const vocabSize = await createPkg('hy-mt3-1.8b', '1.8b');
    await createPkg('hy-mt3-30b-a3b', '30b-a3b');
    await createPkg('hy-mt3-custom', 'custom');

    const { resolveHyMt3Variant } = await import('./src/hy-mt3/model-manager.ts');
    const customResolved = resolveHyMt3Variant('hy-mt3-custom', root);
    assert.equal(customResolved.localDir, path.join(root, 'hy-mt3-custom'));

    const createdSessions = [];
    const closedVariants = [];
    let releaseSlow = null;
    const slowGate = new Promise(resolve => releaseSlow = resolve);

    mock.module('onnxruntime-node', () => {
      const ortMock = {
        env: { wasm: {} },
        Tensor: class {
          constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
          dispose() {}
        },
        InferenceSession: {
          create: async (modelPath) => {
            const variant = path.basename(path.dirname(modelPath)).replace('hy-mt3-', '');
            createdSessions.push(variant);
            return {
              inputNames: ['input_ids', 'pos_ids', 'seqlens_k', 'total_seqlen'],
              outputNames: ['next_tokens'],
              async run(feeds) {
                if (variant === '1.8b') {
                  await slowGate;
                }
                const seqLen = feeds.input_ids.dims[1];
                const nextTokens = new BigInt64Array(seqLen);
                nextTokens[seqLen - 1] = 1n;
                return { next_tokens: { data: nextTokens, dispose() {} } };
              },
              async release() {
                closedVariants.push(variant);
              },
            };
          },
        },
      };
      return { ...ortMock, default: ortMock };
    });

    setConfig({ modelDir: root, enableOfflineMode: true, hyMt3: false, hyMt3Device: 'cpu', workerIdleTimeout: 60 });
    const hyMod = await import('./src/hy-mt3/engine.ts');

    try {
      const e1 = await hyMod.getSharedHyMt3Engine({ spec: '1.8b', modelDir: root, offline: true, device: 'cpu', idleTimeoutSec: 60 });
      const slowCall = e1.translateAsync('en', 'zh-Hans', 'aaa');
      await new Promise(resolve => setTimeout(resolve, 25));
      assert.equal(e1.busy, true);

      const e2 = await hyMod.getSharedHyMt3Engine({ spec: '30b-a3b', modelDir: root, offline: true, device: 'cpu', idleTimeoutSec: 60 });
      const fastOut = await e2.translateAsync('en', 'zh-Hans', 'a');
      assert.equal(fastOut, '');
      assert.equal(hyMod.getSharedHyMt3RuntimeInfos().length, 2);

      // Even a 3rd model load must NOT destroy busy e1
      const e3 = await hyMod.getSharedHyMt3Engine({ spec: 'hy-mt3-custom', modelDir: root, offline: true, device: 'cpu', idleTimeoutSec: 1 });
      const customOut = await e3.translateAsync('en', 'zh-Hans', 'a');
      assert.equal(customOut, '');
      assert.equal(closedVariants.includes('1.8b'), false, 'in-flight busy engine must stay alive');

      releaseSlow();
      assert.equal(await slowCall, '');
      await new Promise(resolve => setTimeout(resolve, 1150));
      assert.ok(closedVariants.includes('custom'), 'idle timeout reclaims unused custom engine');
    } finally {
      releaseSlow?.();
      await hyMod.cleanupSharedHyMt3Engine();
      await rm(root, { recursive: true, force: true });
    }
  `);
});

test('lazy startup, free model discovery (/v1/models), and dynamic switching on /translate and /v1/*', async () => {
  await isolated(`
    import { mock } from 'bun:test';
    import assert from 'node:assert/strict';
    import { createServer } from 'node:net';
    import { mkdir, mkdtemp, writeFile, rm } from 'node:fs/promises';
    import path from 'node:path';
    import { setConfig } from './src/config/index.ts';

    await mkdir('.tmp', { recursive: true });
    const root = await mkdtemp(path.resolve('.tmp/llm-discovery-e2e-'));

    // Place local Bergamot en_zh-Hans and local Hy-MT3 packages (1.8b + custom) without passing --hy-mt3
    await mkdir(path.join(root, 'en_zh-Hans'), { recursive: true });
    await writeFile(path.join(root, 'en_zh-Hans', 'manifest.json'), JSON.stringify({ identity: 'bergamot-en-zh' }));
    await mkdir(path.join(root, 'hy-mt3-1.8b'), { recursive: true });
    await writeFile(path.join(root, 'hy-mt3-1.8b', 'manifest.json'), JSON.stringify({
      schema: 1,
      variant: '1.8b',
      arch: 'hunyuan-dense',
      config: { modelType: 'hunyuan_v1_dense' },
      files: [],
    }));
    await mkdir(path.join(root, 'hy-mt3-custom'), { recursive: true });
    await writeFile(path.join(root, 'hy-mt3-custom', 'manifest.json'), JSON.stringify({
      schema: 1,
      variant: 'custom',
      arch: 'hunyuan-moe',
      config: { modelType: 'hy_v3' },
      files: [],
    }));

    const freePort = await new Promise((resolve, reject) => {
      const s = createServer();
      s.listen(0, '127.0.0.1', () => {
        const addr = s.address();
        s.close(() => resolve(typeof addr === 'object' && addr ? addr.port : 0));
      });
      s.on('error', reject);
    });

    const bergamotInits = [];
    mock.module('./src/core/engine.ts', () => ({
      TranslationEngine: class {
        identity = '';
        busy = false;
        backend = { provider: 'cpu', runtime: 'native-async' };
        constructor(opts) { this.from = opts.sourceLang; this.to = opts.targetLang; }
        async init(model) { bergamotInits.push(this.from + '->' + this.to); this.identity = model.identity; }
        async translateAsync(text) { return 'mt:' + this.from + '->' + this.to + ':' + text; }
        async translateBatchAsync(texts) { return texts.map(t => 'mt:' + this.from + '->' + this.to + ':' + t); }
        async destroy() {}
      },
    }));

    const loadedHy = new Map();
    const { setHyMt3AdapterForTests } = await import('./src/hy-mt3-bridge.ts');
    setHyMt3AdapterForTests({
      async prepareHyMt3Model(opts) { return { identity: 'prep:' + opts.spec }; },
      async getSharedHyMt3Engine(opts) {
        const spec = String(opts?.spec || '1.8b');
        const rt = {
          provider: 'cpu',
          runtime: 'native-llm',
          cpuThreads: 4,
          variant: spec,
          modelType: spec.includes('custom') ? 'hy_v3' : 'hunyuan_v1_dense',
          modelPath: path.join(root, spec.startsWith('hy-mt3-') ? spec : 'hy-mt3-' + spec, 'model.onnx'),
          memLimitMb: 0,
          customOps: true,
          numLayers: 24,
          vocabSize: 128000,
        };
        if (!loadedHy.has(spec)) {
          loadedHy.set(spec, rt);
        }
        return {
          identity: 'hy-' + spec,
          backend: rt,
          async translateAsync(f, t, text, o) {
            return 'hy:' + spec + ':' + f + '->' + t + (o?.glossary ? '|G' : '') + ':' + text;
          },
          async translateBatchAsync(f, t, texts) {
            return texts.map(s => 'hy:' + spec + ':' + f + '->' + t + ':' + s);
          },
          async generateChatAsync(msgs) {
            return { text: 'hy-chat:' + spec + ':' + (msgs.at(-1)?.content ?? ''), promptTokens: 5, completionTokens: 3 };
          },
          async destroy() {},
        };
      },
      async cleanupSharedHyMt3Engine() { loadedHy.clear(); },
      getSharedHyMt3RuntimeInfo() { return [...loadedHy.values()][0] ?? null; },
      getSharedHyMt3RuntimeInfos() { return [...loadedHy.values()]; },
    });

    mock.module('./src/core/factory.ts', () => ({
      createDownloader: () => ({ download: async () => { throw new Error('offline'); }, decompress: async () => {} }),
    }));
    mock.module('./src/models/index.ts', async () => {
      const actual = await import('./src/models/records.ts');
      return {
        ...actual,
        prepareModel: async (to, from) => ({ identity: 'bergamot-' + from + '-' + to }),
      };
    });
    mock.module('./src/services/detector.ts', () => ({
      detectLanguage: async () => 'en',
      detectMultipleLanguages: async (t) => [{ text: t, language: 'en', start: 0, end: t.length, confidence: 1 }],
      detectLanguageWithConfidence: async () => ({ language: 'en', confidence: 1 }),
    }));
    mock.module('./src/middleware/ui.ts', () => ({ uiStatic: (_req, _res, next) => next() }));
    mock.module('./src/middleware/swagger.ts', () => ({ swaggerStatic: (_req, _res, next) => next() }));

    setConfig({
      host: '127.0.0.1',
      port: String(freePort),
      modelDir: root,
      configDir: root,
      logDir: root,
      enableOfflineMode: true,
      logConsole: false,
      checkUpdate: false,
      apiToken: '',
      cacheSize: 100,
      hyMt3: false,
    });

    const { getEngineRuntimes } = await import('./src/services/engine.ts');
    const { startServer } = await import('./src/server/index.ts');
    const running = await startServer({ handleSignals: false });
    const base = 'http://127.0.0.1:' + freePort;

    try {
      // 1. Server started with 0 models loaded
      assert.deepEqual(getEngineRuntimes(), []);
      assert.equal(bergamotInits.length, 0);
      assert.equal(loadedHy.size, 0);

      // 2. Strict OpenAI model list reports only the 3 public tier IDs (fast, balanced, accurate)
      const m0 = await (await fetch(base + '/v1/models')).json();
      assert.equal(m0.object, 'list');
      assert.deepEqual(
        m0.data.map(c => ({ id: c.id, object: c.object, owned_by: c.owned_by })),
        [
          { id: 'fast', object: 'model', owned_by: 'mtran' },
          { id: 'balanced', object: 'model', owned_by: 'mtran' },
          { id: 'accurate', object: 'model', owned_by: 'mtran' },
        ]
      );
      for (const card of m0.data) {
        assert.deepEqual(Object.keys(card).sort(), ['created', 'id', 'object', 'owned_by']);
        assert.equal(typeof card.created, 'number');
      }

      const singleFast = await (await fetch(base + '/v1/models/fast')).json();
      assert.deepEqual(Object.keys(singleFast).sort(), ['created', 'id', 'object', 'owned_by']);
      assert.equal(singleFast.id, 'fast');
      assert.equal(singleFast.owned_by, 'mtran');
      assert.equal((await fetch(base + '/v1/models/Fast')).status, 200);
      assert.equal((await fetch(base + '/v1/models/balanced')).status, 200);
      assert.equal((await fetch(base + '/v1/models/accurate')).status, 200);
      assert.equal((await fetch(base + '/v1/models/nmt/firefox')).status, 200);
      assert.equal((await fetch(base + '/v1/models/' + encodeURIComponent('nmt/firefox'))).status, 200);
      assert.equal((await fetch(base + '/v1/models/llm/hy-mt3-1.8b')).status, 200);
      assert.equal((await fetch(base + '/v1/models/llm/hy-mt3-30b-a3b')).status, 200);
      assert.equal((await fetch(base + '/v1/models/llm/hy-mt3-custom')).status, 200);
      assert.equal((await fetch(base + '/v1/models/hy-mt3-7b')).status, 404);
      assert.equal((await fetch(base + '/v1/models/llm/hy-mt3-7b')).status, 404);
      assert.equal((await fetch(base + '/v1/models/nonexistent-unknown-model')).status, 404);

      // 3. /languages?model=balanced vs /languages?model=fast
      const hyLangs = await (await fetch(base + '/languages?model=balanced')).json();
      assert.equal(hyLangs.languages.length, 102);

      // 4. Per-request switching works with both public tier IDs and hidden debug IDs (nmt/*, llm/*)
      const tHy = await fetch(base + '/translate', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ from: 'ja', to: 'fr', text: 'こんにちは', model: 'balanced', glossary: { 'こんにちは': 'Bonjour' } }),
      });
      assert.equal(tHy.status, 200);
      assert.equal((await tHy.json()).result, 'hy:1.8b:ja->fr|G:こんにちは');

      const tDebugHy = await fetch(base + '/translate', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ from: 'ja', to: 'fr', text: 'debug', model: 'llm/hy-mt3-1.8b' }),
      });
      assert.equal(tDebugHy.status, 200);
      assert.equal((await tDebugHy.json()).result, 'hy:1.8b:ja->fr:debug');

      const tCustom = await fetch(base + '/translate/batch', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ from: 'en', to: 'de', texts: ['one', 'two'], model: 'llm/hy-mt3-custom' }),
      });
      assert.equal(tCustom.status, 200);
      assert.deepEqual((await tCustom.json()).results, ['hy:custom:en->de:one', 'hy:custom:en->de:two']);

      const tMt = await fetch(base + '/translate', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ from: 'en', to: 'zh-CN', text: 'Hello', model: 'fast' }),
      });
      assert.equal(tMt.status, 200);
      assert.equal((await tMt.json()).result, 'mt:en->zh-Hans:Hello');

      const tDebugMt = await fetch(base + '/translate', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ from: 'en', to: 'zh-CN', text: 'Debug', model: 'nmt/firefox' }),
      });
      assert.equal(tDebugMt.status, 200);
      assert.equal((await tDebugMt.json()).result, 'mt:en->zh-Hans:Debug');

      const deeplx = (model, source = 'en') => fetch(base + '/deeplx?mt_model=' + model, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ source_lang: source, target_lang: 'zh-CN', text: 'Hello' }),
      });
      for (const [model, expected] of [
        ['balanced', 'hy:1.8b:en->zh-Hans:Hello'],
        ['accurate', 'hy:30b-a3b:en->zh-Hans:Hello'],
        ['fast', 'mt:en->zh-Hans:Hello'],
      ]) {
        const response = await deeplx(model);
        assert.equal(response.status, 200);
        assert.equal((await response.json()).data, expected);
      }
      assert.equal((await deeplx('balanced', 'qaa')).status, 400);

      // 5. /models keeps returning only the 3 public tier models
      const m1 = await (await fetch(base + '/models')).json();
      assert.equal(m1.object, 'list');
      assert.deepEqual(
        m1.data.map(c => c.id),
        ['fast', 'balanced', 'accurate']
      );
      for (const card of m1.data) {
        assert.deepEqual(Object.keys(card).sort(), ['created', 'id', 'object', 'owned_by']);
      }
    } finally {
      await running.stop();
      await rm(root, { recursive: true, force: true });
    }
  `);
});

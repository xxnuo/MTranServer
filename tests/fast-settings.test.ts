import { expect, test } from 'bun:test';
import { fileURLToPath } from 'node:url';

test('settings omits fast/lexicalShortlist and ignores legacy fast fields on apply', async () => {
  const script = `
    import { mock } from 'bun:test';
    import assert from 'node:assert/strict';
    import { mkdir, mkdtemp, rm } from 'node:fs/promises';
    import path from 'node:path';
    import { once } from 'node:events';
    import { setConfig, getConfig } from './src/config/index.ts';
    mock.module('./src/models/index.ts', () => ({ initRecords:async()=>{} }));
    mock.module('./src/services/index.ts', () => ({ cleanupAllEngines:async()=>{}, getEngineRuntimes:()=>[], warmupEngines:async()=>{} }));
    mock.module('./src/generated/routes.ts', () => ({ RegisterRoutes:()=>{} }));
    mock.module('./src/middleware/ui.ts', () => ({ uiStatic:(_req,_res,next)=>next() }));
    mock.module('./src/middleware/swagger.ts', () => ({ swaggerStatic:(_req,_res,next)=>next() }));
    await mkdir('.tmp',{recursive:true});
    const root = await mkdtemp(path.resolve('.tmp/fast-settings-'));
    setConfig({homeDir:root, configDir:root, modelDir:root, host:'127.0.0.1', port:'0', checkUpdate:false, cacheSize:0});
    const { startServer } = await import('./src/server/index.ts');
    const { server, stop } = await startServer({handleSignals:false});
    try {
      if (!server.listening) await once(server, 'listening');
      const base = 'http://127.0.0.1:' + server.address().port;
      const settings = async () => (await (await fetch(base+'/ui/api/settings')).json()).config.server;
      assert.equal('fast' in (await settings()), false);
      assert.equal((await settings()).cacheSize, 0);
      const response = await fetch(base+'/ui/api/settings/apply', {
        method:'POST',
        headers:{'content-type':'application/json'},
        body:JSON.stringify({server:{fast:false,lexicalShortlist:false,cacheSize:128}})
      });
      assert.equal(response.status,200);
      const appliedServer = (await response.json()).config.server;
      assert.equal('fast' in appliedServer, false);
      assert.equal(appliedServer.cacheSize, 128);
      assert.equal('fast' in getConfig(), false);
      assert.equal('lexicalShortlist' in getConfig(), false);
      assert.equal(getConfig().cacheSize, 128);
    } finally { delete globalThis.mtranDesktopControl; await stop(); await rm(root,{recursive:true,force:true}); }
  `;
  const child = Bun.spawn([process.execPath, '--eval', script], { cwd: fileURLToPath(new URL('..', import.meta.url)), stdout: 'pipe', stderr: 'pipe' });
  const [, stderr, code] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
  expect(code, stderr).toBe(0);
});

test('desktop configuration strips legacy fast and does not set MT_FAST', async () => {
  const script = `
    import { mock, spyOn } from 'bun:test';
    import assert from 'node:assert/strict';
    import fs from 'node:fs/promises';
    let saved = '';
    spyOn(fs,'mkdir').mockResolvedValue(undefined);
    spyOn(fs,'writeFile').mockImplementation(async (_file,data)=>{saved=String(data);});
    spyOn(fs,'unlink').mockResolvedValue(undefined);
    const desktop = await import('./desktop/config.js');
    assert.equal('fast' in desktop.getDefaultDesktopConfig().server, false);
    const config = await desktop.saveDesktopConfig({server:{fast:false,cacheSize:64}});
    assert.equal('fast' in config.server, false);
    assert.equal(config.server.cacheSize, 64);
    assert.ok(!/\\bfast:/.test(saved));
    spyOn(fs,'readFile').mockResolvedValue('server:\\n  fast: true\\n  cacheSize: 64\\n');
    const loaded = await desktop.loadDesktopConfig();
    assert.equal('fast' in loaded.server, false);
    assert.equal(loaded.server.cacheSize, 64);
    let effectiveMtFast = 'unset';
    mock.module('./dist/desktop.js',()=>({resetConfig(){},startServer:async()=>{
      effectiveMtFast=process.env.MT_FAST;
      return {server:{},stop:async()=>{}};
    }}));
    const {startServerWithConfig,stopServerInstance}=await import('./desktop/server.js');
    delete process.env.MT_FAST;
    await startServerWithConfig({...desktop.getDefaultDesktopConfig().server, cacheSize:64});
    assert.equal(effectiveMtFast, undefined);
    await stopServerInstance();
  `;
  const child = Bun.spawn([process.execPath, '--eval', script], { cwd: fileURLToPath(new URL('..', import.meta.url)), stdout: 'pipe', stderr: 'pipe' });
  const [, stderr, code] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
  expect(code, stderr).toBe(0);
});

test('desktop HTTP settings apply preserves partial configuration and omits fast in desktop.yml', async () => {
  const script = `
    import { mock, spyOn } from 'bun:test';
    import assert from 'node:assert/strict';
    import fs from 'node:fs/promises';
    import path from 'node:path';
    import YAML from 'yaml';
    import { once } from 'node:events';
    import { getConfig, resetConfig, setConfig } from './src/config/index.ts';
    await fs.mkdir('.tmp',{recursive:true});
    const root = await fs.mkdtemp(path.resolve('.tmp/desktop-http-fast-'));
    const original = {locale:'ja',server:{host:'127.0.0.1',port:0,modelDir:root,configDir:root,logDir:root,apiToken:'keep-token',cacheSize:0,checkUpdate:false}};
    let saved = YAML.stringify(original), starts = 0, stops = 0, active;
    const readFile = fs.readFile.bind(fs), writeFile = fs.writeFile.bind(fs), mkdir = fs.mkdir.bind(fs), unlink = fs.unlink.bind(fs);
    spyOn(fs,'readFile').mockImplementation((file,...args)=>String(file).endsWith('desktop.yml') ? Promise.resolve(saved) : readFile(file,...args));
    spyOn(fs,'writeFile').mockImplementation((file,data,...args)=>{
      if (String(file).endsWith('desktop.yml')) { saved=String(data); return Promise.resolve(); }
      return writeFile(file,data,...args);
    });
    spyOn(fs,'mkdir').mockImplementation((file,...args)=>String(file).startsWith(root) ? mkdir(file,...args) : Promise.resolve());
    spyOn(fs,'unlink').mockImplementation((file,...args)=>String(file).endsWith('desktop.yml') ? Promise.resolve() : unlink(file,...args));
    mock.module('electron',()=>({
      app:{on(){},getVersion:()=> '5.1.1',getLocale:()=> 'ja',getLoginItemSettings:()=>({openAtLogin:false}),quit(){throw new Error('unexpected quit');}},
      dialog:{showMessageBox:async()=>({response:0})},
      nativeImage:{createFromPath:()=>({addRepresentation(){},setTemplateImage(){},toPNG(){return Buffer.alloc(0);}})},
      shell:{},Menu:{setApplicationMenu(){}},screen:{getPrimaryDisplay:()=>({scaleFactor:1})}
    }));
    mock.module('./desktop/tray.js',()=>({createTray:()=>({}),updateTrayMenu(){}}));
    mock.module('./desktop/ipc.js',()=>({registerIpcHandlers(){}}));
    mock.module('./desktop/ports.js',()=>({isPortAvailable:async()=>true,getFreePort:async()=>0}));
    mock.module('./src/models/index.ts',()=>({initRecords:async()=>{}}));
    mock.module('./src/services/index.ts',()=>({cleanupAllEngines:async()=>{},getEngineRuntimes:()=>[],warmupEngines:async()=>{}}));
    mock.module('./src/generated/routes.ts',()=>({RegisterRoutes(){}}));
    mock.module('./src/middleware/ui.ts',()=>({uiStatic:(_req,_res,next)=>next()}));
    mock.module('./src/middleware/swagger.ts',()=>({swaggerStatic:(_req,_res,next)=>next()}));
    const {startServer}=await import('./src/server/index.ts');
    mock.module('./dist/desktop.js',()=>({resetConfig,setConfig,startServer:async options=>{
      starts++;
      active=await startServer(options);
      return {server:active.server,stop:async()=>{stops++;await active.stop();}};
    }}));
    const originalFetch = globalThis.fetch;
    globalThis.fetch = (url,...args)=>String(url).startsWith('https://github.com/') ? Promise.resolve(new Response('',{status:503})) : originalFetch(url,...args);
    const {startDesktop}=await import('./desktop/app.js');
    const {stopServerInstance}=await import('./desktop/server.js');
    try {
      await startDesktop();
      assert.ok(globalThis.mtranDesktopControl);
      if (!active.server.listening) await once(active.server,'listening');
      const base='http://127.0.0.1:'+active.server.address().port;
      const response=await originalFetch(base+'/ui/api/settings/apply',{
        method:'POST',headers:{'content-type':'application/json', connection:'close'},body:JSON.stringify({server:{cacheSize:256,fast:false}}),signal:AbortSignal.timeout(5000)
      });
      assert.equal(response.status,200);
      const payload=await response.json();
      assert.equal(payload.config.locale,'ja');
      assert.equal(payload.config.server.cacheSize,256);
      assert.equal('fast' in payload.config.server, false);
      for (const key of ['port','modelDir','configDir','logDir','apiToken']) assert.equal(payload.config.server[key],original.server[key],key);
      assert.equal(YAML.parse(saved).server.fast, undefined);
      assert.equal(YAML.parse(saved).server.cacheSize, 256);
      const deadline = Date.now() + 5000;
      while (starts < 2 && Date.now() < deadline) await new Promise(resolve => setTimeout(resolve, 25));
      assert.equal(starts, 2);
      assert.equal('fast' in getConfig(), false);
      assert.equal(getConfig().cacheSize, 256);
    } finally {
      delete globalThis.mtranDesktopControl;
      globalThis.fetch=originalFetch;
      await stopServerInstance();
      mock.restore();
      await fs.rm(root,{recursive:true,force:true});
    }
  `;
  const child = Bun.spawn([process.execPath, '--eval', script], { cwd: fileURLToPath(new URL('..', import.meta.url)), stdout: 'pipe', stderr: 'pipe' });
  const [, stderr, code] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
  expect(code, stderr).toBe(0);
}, 15000);

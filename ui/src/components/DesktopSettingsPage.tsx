import { useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Switch } from '@/components/ui/switch'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Separator } from '@/components/ui/separator'
import { toast } from 'sonner'
import {
  applyDesktopConfig,
  getDesktopConfig,
  isDesktop,
  resetDesktopConfig,
  restartDesktopServer,
  applyWebConfig,
  getWebConfig,
  resetWebConfig,
  restartWebServer
} from '@/lib/desktop'
import type { DesktopConfig } from '@/lib/desktop'

type FormState = {
  locale: string
  server: {
    host: string
    port: string
    logLevel: string
    enableWebUI: boolean
    enableOfflineMode: boolean
    workerIdleTimeout: string
    apiToken: string
    logDir: string
    logToFile: boolean
    logConsole: boolean
    logRequests: boolean
    maxSentenceLength: string
    checkUpdate: boolean
    cacheSize: string
    fast: boolean
    hyMt3: string
    hyMt3Device: string
    hyMt3MemLimit: string
    modelDir: string
    configDir: string
  }
}

function normalizeHyMt3SelectValue(value: string | false | undefined): string {
  if (!value) return 'false'
  if (value === '30b') return '30b-a3b'
  return value
}

function toForm(config: DesktopConfig): FormState {
  return {
    locale: config.locale,
    server: {
      host: config.server.host,
      port: String(config.server.port),
      logLevel: config.server.logLevel,
      enableWebUI: config.server.enableWebUI,
      enableOfflineMode: config.server.enableOfflineMode,
      workerIdleTimeout: String(config.server.workerIdleTimeout),
      apiToken: config.server.apiToken,
      logDir: config.server.logDir,
      logToFile: config.server.logToFile,
      logConsole: config.server.logConsole,
      logRequests: config.server.logRequests,
      maxSentenceLength: String(config.server.maxSentenceLength),
      checkUpdate: config.server.checkUpdate,
      cacheSize: String(config.server.cacheSize),
      fast: Boolean(config.server.fast),
      hyMt3: normalizeHyMt3SelectValue(config.server.hyMt3),
      hyMt3Device: config.server.hyMt3Device || 'auto',
      hyMt3MemLimit: String(config.server.hyMt3MemLimit ?? 0),
      modelDir: config.server.modelDir,
      configDir: config.server.configDir
    }
  }
}

function toNumber(value: string, fallback: number) {
  const parsed = Number(value)
  return Number.isFinite(parsed) ? parsed : fallback
}

export function DesktopSettingsPage() {
  const { t } = useTranslation()
  const desktopAvailable = isDesktop()
  const getConfigData = desktopAvailable ? getDesktopConfig : getWebConfig
  const applyConfig = desktopAvailable ? applyDesktopConfig : applyWebConfig
  const resetConfig = desktopAvailable ? resetDesktopConfig : resetWebConfig
  const restartServer = desktopAvailable ? restartDesktopServer : restartWebServer
  const [config, setConfig] = useState<DesktopConfig | null>(null)
  const [form, setForm] = useState<FormState | null>(null)
  const [status, setStatus] = useState('')
  const [version, setVersion] = useState('')
  const [engines, setEngines] = useState<Array<Record<string, unknown>>>([])
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    getConfigData()
      .then((response) => {
        if (!response) return
        setConfig(response.config)
        setForm(toForm(response.config))
        setStatus(response.status)
        setVersion(response.version)
        setEngines(Array.isArray(response.engines) ? response.engines : [])
      })
      .catch(() => {
        toast.error(t('loadingConfigFailed'))
      })
      .finally(() => setLoading(false))
  }, [getConfigData, t])

  const serverStatusLabel = useMemo(() => {
    if (!status) return ''
    return status === 'running' ? t('serverStatusRunning') : t('serverStatusStopped')
  }, [status, t])

  const handleApply = async () => {
    if (!form || !config) return
    setSaving(true)
    const nextConfig: DesktopConfig = {
      locale: form.locale,
      server: {
        ...config.server,
        host: form.server.host,
        port: toNumber(form.server.port, config.server.port),
        logLevel: form.server.logLevel,
        enableWebUI: form.server.enableWebUI,
        enableOfflineMode: form.server.enableOfflineMode,
        workerIdleTimeout: toNumber(form.server.workerIdleTimeout, config.server.workerIdleTimeout),
        apiToken: form.server.apiToken,
        logDir: form.server.logDir,
        logToFile: form.server.logToFile,
        logConsole: form.server.logConsole,
        logRequests: form.server.logRequests,
        maxSentenceLength: toNumber(form.server.maxSentenceLength, config.server.maxSentenceLength),
        checkUpdate: form.server.checkUpdate,
        cacheSize: toNumber(form.server.cacheSize, config.server.cacheSize),
        fast: form.server.fast,
        hyMt3: form.server.hyMt3 === 'false' ? false : form.server.hyMt3,
        hyMt3Device: form.server.hyMt3Device,
        hyMt3MemLimit: toNumber(form.server.hyMt3MemLimit, config.server.hyMt3MemLimit ?? 0),
        modelDir: form.server.modelDir,
        configDir: form.server.configDir
      }
    }
    try {
      const response = await applyConfig(nextConfig)
      if (response) {
        setConfig(response.config)
        setForm(toForm(response.config))
        setStatus(response.status)
        setVersion(response.version)
        setEngines(Array.isArray(response.engines) ? response.engines : [])
        toast.success(t('settingsApplied'))
      }
    } catch {
      toast.error(t('settingsApplyFailed'))
    } finally {
      setSaving(false)
    }
  }

  const handleRestart = async () => {
    setSaving(true)
    try {
      const response = await restartServer()
      if (response) {
        setConfig(response.config)
        setForm(toForm(response.config))
        setStatus(response.status)
        setVersion(response.version)
        toast.success(t('serverRestarted'))
      }
    } catch {
      toast.error(t('serverRestartFailed'))
    } finally {
      setSaving(false)
    }
  }

  const handleReset = async () => {
    setSaving(true)
    try {
      const response = await resetConfig()
      if (response) {
        setConfig(response.config)
        setForm(toForm(response.config))
        setStatus(response.status)
        setVersion(response.version)
        toast.success(t('settingsReset'))
      }
    } catch {
      toast.error(t('settingsResetFailed'))
    } finally {
      setSaving(false)
    }
  }

  if (loading || !form || !config) {
    return (
      <div className="min-h-screen bg-background p-6">
        <div className="mx-auto max-w-3xl text-muted-foreground">{t('loadingConfig')}</div>
      </div>
    )
  }

  return (
    <div className="min-h-screen bg-background p-3 sm:p-4 md:p-6">
      <div className="mx-auto max-w-4xl space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-xl font-semibold text-foreground">{t('desktopSettings')}</h1>
            <p className="text-xs text-muted-foreground">{t('desktopSettingsDesc')}</p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
            <span>{t('serverStatus')}: {serverStatusLabel}</span>
            {version && <span>{t('version')}: v{version}</span>}
          </div>
        </div>

        <Card className="gap-4 py-4">
          <CardHeader className="px-4 pb-3">
            <CardTitle>{t('generalSettings')}</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3 px-4">
            <div className="grid gap-3 sm:grid-cols-2">
              <div className="space-y-2">
                <label className="text-sm font-medium">{t('host')}</label>
                <Input value={form.server.host} onChange={(e) => setForm({ ...form, server: { ...form.server, host: e.target.value } })} />
              </div>
              <div className="space-y-2">
                <label className="text-sm font-medium">{t('port')}</label>
                <Input value={form.server.port} onChange={(e) => setForm({ ...form, server: { ...form.server, port: e.target.value } })} />
              </div>
              <div className="space-y-2">
                <label className="text-sm font-medium">{t('logLevel')}</label>
                <Select value={form.server.logLevel} onValueChange={(value) => setForm({ ...form, server: { ...form.server, logLevel: value } })}>
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="debug">debug</SelectItem>
                    <SelectItem value="info">info</SelectItem>
                    <SelectItem value="warn">warn</SelectItem>
                    <SelectItem value="error">error</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              {desktopAvailable && (
                <div className="space-y-2">
                  <label className="text-sm font-medium">{t('locale')}</label>
                  <Select value={form.locale} onValueChange={(value) => setForm({ ...form, locale: value })}>
                    <SelectTrigger>
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="system">{t('system')}</SelectItem>
                      <SelectItem value="en">English</SelectItem>
                      <SelectItem value="zh">中文</SelectItem>
                      <SelectItem value="ja">日本語</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
              )}
            </div>
            <Separator />
            <div className="grid gap-3 sm:grid-cols-2">
              <div className="flex items-center justify-between gap-3 rounded-lg border p-3">
                <div>
                  <div className="text-sm font-medium">{t('enableWebUI')}</div>
                  <div className="text-xs text-muted-foreground">{t('enableWebUIDesc')}</div>
                </div>
                <Switch checked={form.server.enableWebUI} onCheckedChange={(checked) => setForm({ ...form, server: { ...form.server, enableWebUI: checked } })} />
              </div>
              <div className="flex items-center justify-between gap-3 rounded-lg border p-3">
                <div>
                  <div className="text-sm font-medium">{t('enableOfflineMode')}</div>
                  <div className="text-xs text-muted-foreground">{t('enableOfflineModeDesc')}</div>
                </div>
                <Switch checked={form.server.enableOfflineMode} onCheckedChange={(checked) => setForm({ ...form, server: { ...form.server, enableOfflineMode: checked } })} />
              </div>
              <div className="flex items-center justify-between gap-3 rounded-lg border p-3">
                <div>
                  <div className="text-sm font-medium">{t('checkUpdate')}</div>
                  <div className="text-xs text-muted-foreground">{t('checkUpdateDesc')}</div>
                </div>
                <Switch checked={form.server.checkUpdate} onCheckedChange={(checked) => setForm({ ...form, server: { ...form.server, checkUpdate: checked } })} />
              </div>
            </div>
          </CardContent>
        </Card>

        <Card className="gap-4 py-4">
          <CardHeader className="px-4 pb-3">
            <CardTitle>{t('modelSettings')}</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3 px-4">
            <div className="grid gap-3 sm:grid-cols-2">
              <div className="space-y-2">
                <label className="text-sm font-medium">{t('defaultBackendModel')}</label>
                <Select
                  value={form.server.hyMt3}
                  onValueChange={(value) => setForm({ ...form, server: { ...form.server, hyMt3: value } })}
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="false">{t('defaultModelAutoMt')}</SelectItem>
                    <SelectItem value="1.8b">Hy-MT3 1.8B</SelectItem>
                    <SelectItem value="7b">Hy-MT3 7B</SelectItem>
                    <SelectItem value="30b-a3b">Hy-MT3 30B-A3B</SelectItem>
                    {!['false', '1.8b', '7b', '30b-a3b', '30b-q4'].includes(form.server.hyMt3) && (
                      <SelectItem value={form.server.hyMt3}>{form.server.hyMt3}</SelectItem>
                    )}
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-2">
                <label className="text-sm font-medium">{t('hyMt3Device')}</label>
                <Select
                  value={form.server.hyMt3Device}
                  onValueChange={(value) => setForm({ ...form, server: { ...form.server, hyMt3Device: value } })}
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="auto">auto</SelectItem>
                    <SelectItem value="cpu">cpu</SelectItem>
                    <SelectItem value="gpu">gpu</SelectItem>
                    <SelectItem value="cuda">cuda</SelectItem>
                    <SelectItem value="metal">metal</SelectItem>
                    <SelectItem value="webgpu">webgpu</SelectItem>
                    <SelectItem value="dml">dml</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-2">
                <label className="text-sm font-medium">{t('hyMt3MemLimit')}</label>
                <Input
                  value={form.server.hyMt3MemLimit}
                  onChange={(e) => setForm({ ...form, server: { ...form.server, hyMt3MemLimit: e.target.value } })}
                />
              </div>
              <div className="flex items-center justify-between gap-3 rounded-lg border p-3">
                <div>
                  <div className="text-sm font-medium">{t('fastMode')}</div>
                  <div className="text-xs text-muted-foreground">{t('fastModeDesc')}</div>
                </div>
                <Switch
                  checked={form.server.fast}
                  onCheckedChange={(checked) => setForm({ ...form, server: { ...form.server, fast: checked } })}
                />
              </div>
            </div>
            <Separator />
            <div className="space-y-2">
              <div className="text-sm font-medium">{t('loadedEngines')}</div>
              {engines.length === 0 ? (
                <div className="text-xs text-muted-foreground">{t('noLoadedEngines')}</div>
              ) : (
                <div className="flex flex-wrap gap-2">
                  {engines.map((engine, index) => (
                    <Badge key={index} variant="secondary" className="text-xs">
                      {engine.engine === 'hy-mt3'
                        ? `Hy-MT3 ${String(engine.variant ?? '')}`
                        : `${String(engine.from ?? '')} -> ${String(engine.to ?? '')}`}{' '}
                      ({String(engine.runtime ?? engine.provider ?? 'cpu')})
                    </Badge>
                  ))}
                </div>
              )}
            </div>
          </CardContent>
        </Card>

        <Card className="gap-4 py-4">
          <CardHeader className="px-4 pb-3">
            <CardTitle>{t('storageSettings')}</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3 px-4">
            <div className="grid gap-3 sm:grid-cols-2">
              <div className="space-y-2">
                <label className="text-sm font-medium">{t('modelDir')}</label>
                <Input value={form.server.modelDir} onChange={(e) => setForm({ ...form, server: { ...form.server, modelDir: e.target.value } })} />
              </div>
              <div className="space-y-2">
                <label className="text-sm font-medium">{t('configDir')}</label>
                <Input value={form.server.configDir} onChange={(e) => setForm({ ...form, server: { ...form.server, configDir: e.target.value } })} />
              </div>
              <div className="space-y-2">
                <label className="text-sm font-medium">{t('logDir')}</label>
                <Input value={form.server.logDir} onChange={(e) => setForm({ ...form, server: { ...form.server, logDir: e.target.value } })} />
              </div>
            </div>
          </CardContent>
        </Card>

        <Card className="gap-4 py-4">
          <CardHeader className="px-4 pb-3">
            <CardTitle>{t('securitySettings')}</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3 px-4">
            <div className="space-y-2">
              <label className="text-sm font-medium">{t('apiToken')}</label>
              <Input value={form.server.apiToken} onChange={(e) => setForm({ ...form, server: { ...form.server, apiToken: e.target.value } })} />
            </div>
          </CardContent>
        </Card>

        <Card className="gap-4 py-4">
          <CardHeader className="px-4 pb-3">
            <CardTitle>{t('performanceSettings')}</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3 px-4">
            <div className="grid gap-3 sm:grid-cols-2">
              <div className="space-y-2">
                <label className="text-sm font-medium">{t('workerIdleTimeout')}</label>
                <Input value={form.server.workerIdleTimeout} onChange={(e) => setForm({ ...form, server: { ...form.server, workerIdleTimeout: e.target.value } })} />
              </div>
              <div className="space-y-2">
                <label className="text-sm font-medium">{t('maxSentenceLength')}</label>
                <Input value={form.server.maxSentenceLength} onChange={(e) => setForm({ ...form, server: { ...form.server, maxSentenceLength: e.target.value } })} />
              </div>
              <div className="space-y-2">
                <label className="text-sm font-medium">{t('cacheSize')}</label>
                <Input value={form.server.cacheSize} onChange={(e) => setForm({ ...form, server: { ...form.server, cacheSize: e.target.value } })} />
              </div>
            </div>
          </CardContent>
        </Card>

        <Card className="gap-4 py-4">
          <CardHeader className="px-4 pb-3">
            <CardTitle>{t('loggingSettings')}</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3 px-4">
            <div className="grid gap-3 sm:grid-cols-2">
              <div className="flex items-center justify-between gap-3 rounded-lg border p-3">
                <div>
                  <div className="text-sm font-medium">{t('logToFile')}</div>
                  <div className="text-xs text-muted-foreground">{t('logToFileDesc')}</div>
                </div>
                <Switch checked={form.server.logToFile} onCheckedChange={(checked) => setForm({ ...form, server: { ...form.server, logToFile: checked } })} />
              </div>
              <div className="flex items-center justify-between gap-3 rounded-lg border p-3">
                <div>
                  <div className="text-sm font-medium">{t('logConsole')}</div>
                  <div className="text-xs text-muted-foreground">{t('logConsoleDesc')}</div>
                </div>
                <Switch checked={form.server.logConsole} onCheckedChange={(checked) => setForm({ ...form, server: { ...form.server, logConsole: checked } })} />
              </div>
              <div className="flex items-center justify-between gap-3 rounded-lg border p-3">
                <div>
                  <div className="text-sm font-medium">{t('logRequests')}</div>
                  <div className="text-xs text-muted-foreground">{t('logRequestsDesc')}</div>
                </div>
                <Switch checked={form.server.logRequests} onCheckedChange={(checked) => setForm({ ...form, server: { ...form.server, logRequests: checked } })} />
              </div>
            </div>
          </CardContent>
        </Card>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <Button variant="outline" onClick={() => (window.location.href = '/ui/')}>
            {t('backToMain')}
          </Button>
          <div className="flex flex-wrap gap-2">
            <Button variant="outline" onClick={handleReset} disabled={saving}>
              {t('resetDefaults')}
            </Button>
            <Button variant="outline" onClick={handleRestart} disabled={saving}>
              {t('restart')}
            </Button>
            <Button onClick={handleApply} disabled={saving}>
              {saving ? t('saving') : t('apply')}
            </Button>
          </div>
        </div>
      </div>
    </div>
  )
}

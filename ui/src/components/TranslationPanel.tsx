import { useState, useEffect, useRef, useMemo, useCallback } from 'react'
import { useTranslation } from 'react-i18next'
import { Card, CardContent } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { Textarea } from '@/components/ui/textarea'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import {
  Command,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
} from '@/components/ui/command'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { Badge } from '@/components/ui/badge'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Spinner } from '@/components/ui/spinner'
import { Switch } from '@/components/ui/switch'
import { toast } from 'sonner'
import { ArrowRightLeft, Copy, Volume2, X, Upload, ChevronDown, Mic, MicOff, Cpu, Check, RefreshCw, SlidersHorizontal } from 'lucide-react'
import { useIsMobile } from '@/hooks/use-mobile'
import { getSortedLanguages } from '@/lib/languages'
import {
  buildSelectableModelOptions,
  parseGlossaryText,
  resolveEffectiveBackend,
  type ModelInfo,
} from '@/lib/models'

interface TranslateRequest {
  from: string
  to: string
  text: string
  html: boolean
  model?: string
  glossary?: Record<string, string>
  context?: string
}

interface TranslateResponse {
  result: string
}

interface TranslationPanelProps {
  id: string
  isPrimary: boolean
  languages: string[]
  languagesByBackend?: {
    bergamot?: string[]
    'hy-mt3'?: string[]
  }
  ensureBackendLanguages?: (backend: 'bergamot' | 'hy-mt3') => void
  loadingLanguages: boolean
  models: ModelInfo[]
  loadingModels: boolean
  onRefreshModels: () => void
  addToHistory: (item: any) => void
  onDelete: () => void
  canDelete: boolean
}

export function TranslationPanel({
  id,
  isPrimary,
  languages,
  languagesByBackend,
  ensureBackendLanguages,
  loadingLanguages,
  models,
  loadingModels,
  onRefreshModels,
  addToHistory,
  onDelete,
  canDelete
}: TranslationPanelProps) {
  const { t, i18n } = useTranslation()
  const isMobile = useIsMobile()

  const storageKey = (key: string) => `panel_${id}_${key}`

  const [sourceLang, setSourceLang] = useState(() => localStorage.getItem(storageKey('sourceLang')) || 'auto')
  const [targetLang, setTargetLang] = useState(() => localStorage.getItem(storageKey('targetLang')) || 'zh-Hans')
  const [model, setModel] = useState(() => localStorage.getItem(storageKey('model')) || '')
  const [contextText, setContextText] = useState(() => localStorage.getItem(storageKey('context')) || '')
  const [glossaryText, setGlossaryText] = useState(() => localStorage.getItem(storageKey('glossary')) || '')
  const [showPromptOptions, setShowPromptOptions] = useState(false)
  const [modelOpen, setModelOpen] = useState(false)
  const [sourceText, setSourceText] = useState('')
  const [translatedText, setTranslatedText] = useState('')
  const [loading, setLoading] = useState(false)
  const [autoTranslate, setAutoTranslate] = useState(() => localStorage.getItem(storageKey('autoTranslate')) === 'true')
  const [sourceOpen, setSourceOpen] = useState(false)
  const [targetOpen, setTargetOpen] = useState(false)
  const [isRecording, setIsRecording] = useState(false)
  const [speechSupported, setSpeechSupported] = useState(true)
  const [recentLanguages, setRecentLanguages] = useState<string[]>(() => {
    try {
      const stored = localStorage.getItem('recentTranslateLanguages')
      if (!stored) return []
      const parsed = JSON.parse(stored)
      return Array.isArray(parsed) ? parsed : []
    } catch {
      return []
    }
  })
  const firstTranslateTipKey = `firstTranslateTipShown:v5:${sourceLang}:${targetLang}:${model || 'default'}`
  const sourceTextareaRef = useRef<HTMLTextAreaElement | null>(null)
  const recognitionRef = useRef<any>(null)

  const translateTimeoutRef = useRef<number | null>(null)

  const modelOptions = useMemo(() => buildSelectableModelOptions(models, t), [models, t])
  const effectiveBackend = useMemo(() => resolveEffectiveBackend(model, models), [model, models])
  const selectedModelOption = useMemo(
    () => modelOptions.find(opt => opt.id === model) ?? modelOptions[0],
    [modelOptions, model]
  )

  useEffect(() => {
    if (model && ensureBackendLanguages) {
      ensureBackendLanguages(effectiveBackend)
    }
  }, [model, effectiveBackend, ensureBackendLanguages])

  const activeLanguages = useMemo(() => {
    if (model && languagesByBackend?.[effectiveBackend]?.length) {
      return languagesByBackend[effectiveBackend]!
    }
    return languages
  }, [model, effectiveBackend, languagesByBackend, languages])

  const sortedLanguages = useMemo(() => {
    return getSortedLanguages(activeLanguages, i18n.language)
  }, [activeLanguages, i18n.language])

  const commonLanguageCodes = useMemo(() => {
    const candidates = ['en', 'zh-Hans', 'ja']
    const available = new Set(sortedLanguages.map(lang => lang.code))
    return candidates.filter(code => available.has(code))
  }, [sortedLanguages])

  const recentOptions = useMemo(() => {
    const available = new Map(sortedLanguages.map(lang => [lang.code, lang]))
    return recentLanguages.flatMap(code => {
      const found = available.get(code)
      return found ? [found] : []
    })
  }, [recentLanguages, sortedLanguages])

  useEffect(() => {
    localStorage.setItem(storageKey('sourceLang'), sourceLang)
  }, [sourceLang, id])

  useEffect(() => {
    localStorage.setItem(storageKey('targetLang'), targetLang)
  }, [targetLang, id])

  useEffect(() => {
    localStorage.setItem(storageKey('autoTranslate'), String(autoTranslate))
  }, [autoTranslate, id])

  useEffect(() => {
    localStorage.setItem(storageKey('model'), model)
  }, [model, id])

  useEffect(() => {
    localStorage.setItem(storageKey('context'), contextText)
  }, [contextText, id])

  useEffect(() => {
    localStorage.setItem(storageKey('glossary'), glossaryText)
  }, [glossaryText, id])

  useEffect(() => {
    if (!isPrimary) return

    const handleLoadHistory = (event: Event) => {
      const customEvent = event as CustomEvent
      const item = customEvent.detail
      if (item) {
        setSourceLang(item.from)
        setTargetLang(item.to)
        if (typeof item.model === 'string') {
          setModel(item.model)
        }
        setSourceText(item.sourceText)
        setTranslatedText(item.translatedText)
      }
    }

    window.addEventListener('loadHistoryItem', handleLoadHistory)
    return () => {
      window.removeEventListener('loadHistoryItem', handleLoadHistory)
    }
  }, [isPrimary])

  const handleTranslate = useCallback(async (text?: string, showToast = true, overrideModel?: string) => {
    const textToTranslate = text ?? sourceText
    if (!textToTranslate.trim()) {
      if (showToast) {
        toast.error(t('enterTextError'))
      }
      return
    }

    if (localStorage.getItem(firstTranslateTipKey) !== 'true') {
      localStorage.setItem(firstTranslateTipKey, 'true')
      toast(t('firstTranslationTip'), { position: 'bottom-right' })
    }

    const activeModel = overrideModel !== undefined ? overrideModel : model
    const activeBackend = resolveEffectiveBackend(activeModel, models)
    const parsedGlossary = activeBackend === 'hy-mt3' ? parseGlossaryText(glossaryText) : undefined
    const trimmedContext = activeBackend === 'hy-mt3' ? contextText.trim() : ''

    setLoading(true)
    setTranslatedText('')

    try {
      const request: TranslateRequest = {
        from: sourceLang,
        to: targetLang,
        text: textToTranslate,
        html: false,
        ...(activeModel ? { model: activeModel } : {}),
        ...(parsedGlossary ? { glossary: parsedGlossary } : {}),
        ...(trimmedContext ? { context: trimmedContext } : {}),
      }

      const headers: HeadersInit = {
        'Content-Type': 'application/json'
      }

      const apiToken = localStorage.getItem('apiToken')
      if (apiToken) {
        headers['Authorization'] = `Bearer ${apiToken}`
      }

      const response = await fetch('/translate', {
        method: 'POST',
        headers,
        body: JSON.stringify(request)
      })

      if (!response.ok) {
        if (response.status === 401) {
          throw new Error(t('apiTokenPlaceholder'))
        }
        const error = await response.json().catch(() => ({}))
        throw new Error(error.message || error.error || t('translationFailed'))
      }

      const data: TranslateResponse = await response.json()
      setTranslatedText(data.result)

      addToHistory({
        from: sourceLang,
        to: targetLang,
        ...(activeModel ? { model: activeModel } : {}),
        sourceText: textToTranslate,
        translatedText: data.result
      })

      onRefreshModels()

      if (showToast) {
        toast.success(t('translationCompleted'))
      }
    } catch (error) {
      console.error('Translation error:', error)
      if (showToast) {
        toast.error(error instanceof Error ? error.message : t('translationFailed'))
      }
    } finally {
      setLoading(false)
      setTimeout(() => {
        sourceTextareaRef.current?.focus()
      }, 0)
    }
  }, [sourceLang, targetLang, sourceText, model, models, glossaryText, contextText, firstTranslateTipKey, t, addToHistory, onRefreshModels])

  const scheduleAutoTranslate = useCallback((text: string) => {
    if (autoTranslate && text.trim()) {
      if (translateTimeoutRef.current) {
        clearTimeout(translateTimeoutRef.current)
      }

      translateTimeoutRef.current = window.setTimeout(() => {
        handleTranslate(text, false)
      }, 800)
    }
  }, [autoTranslate, handleTranslate])

  const handleSourceTextChange = (text: string) => {
    setSourceText(text)
    scheduleAutoTranslate(text)
  }

  useEffect(() => {
    return () => {
      if (translateTimeoutRef.current) {
        window.clearTimeout(translateTimeoutRef.current)
      }
    }
  }, [])

  useEffect(() => {
    const ctor = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition
    if (!ctor) {
      setSpeechSupported(false)
      return
    }

    const recognition = new ctor()
    recognition.continuous = true
    recognition.interimResults = false
    recognition.onresult = (event: any) => {
      let finalText = ''
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const result = event.results[i]
        if (result.isFinal) {
          finalText += result[0].transcript
        }
      }
      if (!finalText.trim()) return
      setSourceText((prev) => {
        const normalized = finalText.trim()
        const next = prev ? `${prev}${prev.endsWith(' ') ? '' : ' '}${normalized}` : normalized
        scheduleAutoTranslate(next)
        return next
      })
    }
    recognition.onerror = () => {
      setIsRecording(false)
      toast.error(t('speechInputFailed'))
    }
    recognition.onend = () => {
      setIsRecording(false)
    }

    recognitionRef.current = recognition

    return () => {
      recognition.onresult = null
      recognition.onerror = null
      recognition.onend = null
      recognition.stop()
      recognitionRef.current = null
    }
  }, [scheduleAutoTranslate, t])

  const handleSwapLanguages = () => {
    setSourceLang(targetLang)
    setTargetLang(sourceLang)
    setSourceText(translatedText)
    setTranslatedText(sourceText)
  }

  const saveRecentLanguage = (code: string) => {
    if (code === 'auto') return
    const next = [code, ...recentLanguages.filter(item => item !== code)].slice(0, 5)
    setRecentLanguages(next)
    localStorage.setItem('recentTranslateLanguages', JSON.stringify(next))
  }

  const getLanguageLabel = (code: string) => {
    if (code === 'auto') return t('autoDetect')
    const found = sortedLanguages.find(lang => lang.code === code)
    return found?.name || code
  }

  const handleSourceLanguageChange = (code: string) => {
    setSourceLang(code)
    saveRecentLanguage(code)
    setSourceOpen(false)
  }

  const handleTargetLanguageChange = (code: string) => {
    setTargetLang(code)
    saveRecentLanguage(code)
    setTargetOpen(false)
  }

  const handleModelChange = (nextModel: string) => {
    setModel(nextModel)
    setModelOpen(false)
    if (autoTranslate && sourceText.trim()) {
      handleTranslate(sourceText, false, nextModel)
    }
  }

  const handleCopy = async (text: string) => {
    if (!text) return
    try {
      await navigator.clipboard.writeText(text)
      toast.success(t('copied'))
    } catch (err) {
      toast.error(t('copyFailed'))
    }
  }

  const handleSpeak = (text: string, lang: string) => {
    if (!text) return
    const utterance = new SpeechSynthesisUtterance(text)
    utterance.lang = lang === 'auto' ? 'en-US' : lang
    window.speechSynthesis.speak(utterance)
  }

  const handleClear = () => {
    setSourceText('')
    setTranslatedText('')
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault()
      handleTranslate()
    }
  }

  const handleFileUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (!file) return

    const reader = new FileReader()
    reader.onload = (e) => {
      const content = e.target?.result
      if (typeof content === 'string') {
        setSourceText(content)
      }
    }
    reader.readAsText(file)
  }

  const handleVoiceInput = () => {
    if (!speechSupported) {
      toast.error(t('speechNotSupported'))
      return
    }
    const recognition = recognitionRef.current
    if (!recognition) {
      toast.error(t('speechNotSupported'))
      return
    }
    if (isRecording) {
      recognition.stop()
      setIsRecording(false)
      return
    }
    recognition.lang = sourceLang === 'auto' ? i18n.language : sourceLang
    try {
      recognition.start()
      setIsRecording(true)
    } catch {
      setIsRecording(false)
      toast.error(t('speechInputFailed'))
    }
  }

  return (
    <Card className="shadow-lg h-full flex flex-col">
      <CardContent className="pt-1 sm:pt-1 space-y-3 sm:space-y-4 flex-1 flex flex-col">
        <div className="flex flex-wrap items-center gap-3 justify-between">
          <div className="flex items-center gap-2 flex-1 min-w-[280px]">
            <Popover open={sourceOpen} onOpenChange={setSourceOpen}>
              <PopoverTrigger asChild>
                <Button
                  variant="outline"
                  className="w-[110px] sm:w-[140px] justify-between"
                  disabled={loadingLanguages}
                  aria-label={t('sourceLanguage')}
                >
                  <span className="truncate">{getLanguageLabel(sourceLang)}</span>
                  <ChevronDown className="h-4 w-4 opacity-50" />
                </Button>
              </PopoverTrigger>
              <PopoverContent className="w-72 p-2" align="start">
                {commonLanguageCodes.length > 0 && (
                  <div className="mb-2">
                    <ToggleGroup
                      type="single"
                      value={sourceLang}
                      onValueChange={(value) => {
                        if (value) handleSourceLanguageChange(value)
                      }}
                      variant="outline"
                      size="sm"
                      className="w-full justify-between"
                    >
                      <ToggleGroupItem value="auto" className="flex-1">
                        {t('autoDetect')}
                      </ToggleGroupItem>
                      {commonLanguageCodes.map((code) => (
                        <ToggleGroupItem key={code} value={code} className="flex-1">
                          {getLanguageLabel(code)}
                        </ToggleGroupItem>
                      ))}
                    </ToggleGroup>
                  </div>
                )}
                <Command>
                  <CommandInput placeholder={t('languageSearchPlaceholder')} autoFocus />
                  <CommandList>
                    <CommandEmpty>{t('noResults')}</CommandEmpty>
                    <CommandGroup heading={t('autoDetect')}>
                      <CommandItem value="auto" onSelect={() => handleSourceLanguageChange('auto')}>
                        {t('autoDetect')}
                      </CommandItem>
                    </CommandGroup>
                    {recentOptions.length > 0 && (
                      <CommandGroup heading={t('languageRecent')}>
                        {recentOptions.map((lang) => (
                          <CommandItem
                            key={lang.code}
                            value={`${lang.name} ${lang.code}`}
                            onSelect={() => handleSourceLanguageChange(lang.code)}
                          >
                            {lang.name}
                          </CommandItem>
                        ))}
                      </CommandGroup>
                    )}
                    <CommandGroup heading={t('languageAll')}>
                      {sortedLanguages.map((lang) => (
                        <CommandItem
                          key={lang.code}
                          value={`${lang.name} ${lang.code}`}
                          onSelect={() => handleSourceLanguageChange(lang.code)}
                        >
                          {lang.name}
                        </CommandItem>
                      ))}
                    </CommandGroup>
                  </CommandList>
                </Command>
              </PopoverContent>
            </Popover>

            <Button
              variant="ghost"
              size="icon"
              onClick={handleSwapLanguages}
              disabled={loadingLanguages || sourceLang === 'auto'}
              className="h-9 w-9 flex-shrink-0"
            >
              <ArrowRightLeft className="h-4 w-4" />
            </Button>

            <Popover open={targetOpen} onOpenChange={setTargetOpen}>
              <PopoverTrigger asChild>
                <Button
                  variant="outline"
                  className="w-[110px] sm:w-[140px] justify-between"
                  disabled={loadingLanguages}
                  aria-label={t('targetLanguage')}
                >
                  <span className="truncate">{getLanguageLabel(targetLang)}</span>
                  <ChevronDown className="h-4 w-4 opacity-50" />
                </Button>
              </PopoverTrigger>
              <PopoverContent className="w-72 p-2" align="start">
                {commonLanguageCodes.length > 0 && (
                  <div className="mb-2">
                    <ToggleGroup
                      type="single"
                      value={targetLang}
                      onValueChange={(value) => {
                        if (value) handleTargetLanguageChange(value)
                      }}
                      variant="outline"
                      size="sm"
                      className="w-full justify-between"
                    >
                      {commonLanguageCodes.map((code) => (
                        <ToggleGroupItem key={code} value={code} className="flex-1">
                          {getLanguageLabel(code)}
                        </ToggleGroupItem>
                      ))}
                    </ToggleGroup>
                  </div>
                )}
                <Command>
                  <CommandInput placeholder={t('languageSearchPlaceholder')} autoFocus />
                  <CommandList>
                    <CommandEmpty>{t('noResults')}</CommandEmpty>
                    {recentOptions.length > 0 && (
                      <CommandGroup heading={t('languageRecent')}>
                        {recentOptions.map((lang) => (
                          <CommandItem
                            key={lang.code}
                            value={`${lang.name} ${lang.code}`}
                            onSelect={() => handleTargetLanguageChange(lang.code)}
                          >
                            {lang.name}
                          </CommandItem>
                        ))}
                      </CommandGroup>
                    )}
                    <CommandGroup heading={t('languageAll')}>
                      {sortedLanguages.map((lang) => (
                        <CommandItem
                          key={lang.code}
                          value={`${lang.name} ${lang.code}`}
                          onSelect={() => handleTargetLanguageChange(lang.code)}
                        >
                          {lang.name}
                        </CommandItem>
                      ))}
                    </CommandGroup>
                  </CommandList>
                </Command>
              </PopoverContent>
            </Popover>
          </div>

          <div className="flex items-center gap-2 justify-end flex-wrap flex-shrink-0 ml-auto sm:ml-0">
            <Popover
              open={modelOpen}
              onOpenChange={(open) => {
                setModelOpen(open)
                if (open) onRefreshModels()
              }}
            >
              <PopoverTrigger asChild>
                <Button
                  variant="outline"
                  className="h-9 max-w-[180px] sm:max-w-[210px] justify-between gap-1.5"
                  aria-label={t('translationModel')}
                  data-testid={`model-selector-${id}`}
                >
                  <span className="flex items-center gap-1.5 min-w-0">
                    <Cpu className="h-3.5 w-3.5 text-muted-foreground shrink-0" />
                    <span
                      className={`h-1.5 w-1.5 rounded-full shrink-0 ${
                        selectedModelOption?.loaded ? 'bg-emerald-500' : 'bg-muted-foreground/40'
                      }`}
                    />
                    <span className="truncate text-xs sm:text-sm">
                      {selectedModelOption?.shortLabel || t('modelAutoDefault')}
                    </span>
                  </span>
                  <ChevronDown className="h-3.5 w-3.5 opacity-50 shrink-0" />
                </Button>
              </PopoverTrigger>
              <PopoverContent className="w-80 p-2" align="end">
                <div className="flex items-center justify-between px-1 pb-2">
                  <span className="text-xs font-medium text-muted-foreground">
                    {t('translationModel')}
                  </span>
                  <Button
                    variant="ghost"
                    size="icon"
                    className="h-6 w-6"
                    onClick={onRefreshModels}
                    disabled={loadingModels}
                    aria-label={t('refreshModels')}
                  >
                    <RefreshCw className={`h-3.5 w-3.5 ${loadingModels ? 'animate-spin' : ''}`} />
                  </Button>
                </div>
                <Command>
                  <CommandInput placeholder={t('modelSearchPlaceholder')} autoFocus />
                  <CommandList>
                    <CommandEmpty>{t('noResults')}</CommandEmpty>
                    <CommandGroup>
                      {modelOptions.map((opt) => (
                        <CommandItem
                          key={opt.id || '__default__'}
                          value={`${opt.label} ${opt.id} ${opt.description}`}
                          onSelect={() => handleModelChange(opt.id)}
                          className="flex items-start justify-between gap-2 py-2"
                        >
                          <div className="flex items-start gap-2 min-w-0 flex-1">
                            <Check
                              className={`h-4 w-4 mt-0.5 shrink-0 ${
                                model === opt.id ? 'opacity-100' : 'opacity-0'
                              }`}
                            />
                            <div className="min-w-0 flex-1">
                              <div className="text-sm font-medium truncate">{opt.label}</div>
                              <div className="text-xs text-muted-foreground line-clamp-1">
                                {opt.description}
                              </div>
                            </div>
                          </div>
                          <Badge
                            variant={opt.loaded ? 'secondary' : 'outline'}
                            className="text-[10px] px-1.5 py-0 h-5 shrink-0"
                          >
                            {opt.loaded
                              ? t('modelStatusLoaded')
                              : opt.local
                                ? t('modelStatusLocal')
                                : t('modelStatusRemote')}
                          </Badge>
                        </CommandItem>
                      ))}
                    </CommandGroup>
                  </CommandList>
                </Command>
              </PopoverContent>
            </Popover>

            {effectiveBackend === 'hy-mt3' && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant={showPromptOptions || Boolean(contextText.trim() || glossaryText.trim()) ? 'secondary' : 'outline'}
                    size="icon"
                    className="h-9 w-9 shrink-0"
                    onClick={() => setShowPromptOptions(prev => !prev)}
                    aria-label={t('promptOptions')}
                    aria-expanded={showPromptOptions}
                  >
                    <SlidersHorizontal className="h-4 w-4" />
                  </Button>
                </TooltipTrigger>
                <TooltipContent>
                  <p>{t('promptOptions')}</p>
                </TooltipContent>
              </Tooltip>
            )}

            <Switch
              id={`auto-translate-${id}`}
              checked={autoTranslate}
              onCheckedChange={setAutoTranslate}
            />
            <Label htmlFor={`auto-translate-${id}`} className="text-xs cursor-pointer whitespace-nowrap">
              {t('autoTranslate')}
            </Label>
            {canDelete && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    variant="ghost"
                    size="icon"
                    onClick={onDelete}
                    className="text-muted-foreground hover:text-destructive h-8 w-8 ml-2 shrink-0"
                    aria-label={t('closePanel')}
                  >
                    <X className="h-4 w-4" />
                  </Button>
                </TooltipTrigger>
                <TooltipContent>
                  <p>{t('closePanel')}</p>
                </TooltipContent>
              </Tooltip>
            )}
          </div>
        </div>

        {effectiveBackend === 'hy-mt3' && showPromptOptions && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 rounded-lg border bg-muted/30 p-3">
            <div className="space-y-1.5">
              <Label htmlFor={`context-${id}`} className="text-xs text-muted-foreground">
                {t('contextLabel')}
              </Label>
              <Input
                id={`context-${id}`}
                placeholder={t('contextPlaceholder')}
                value={contextText}
                onChange={(e) => setContextText(e.target.value)}
                className="bg-background text-sm"
              />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor={`glossary-${id}`} className="text-xs text-muted-foreground">
                {t('glossaryLabel')}
              </Label>
              <Textarea
                id={`glossary-${id}`}
                placeholder={t('glossaryPlaceholder')}
                value={glossaryText}
                onChange={(e) => setGlossaryText(e.target.value)}
                rows={2}
                className="min-h-[60px] resize-y bg-background text-sm"
              />
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 sm:gap-4 flex-1">
          <div className="relative group h-full flex flex-col">
            <Textarea
              id={`source-text-${id}`}
              ref={sourceTextareaRef}
              placeholder={t('enterText')}
              value={sourceText}
              onChange={(e) => handleSourceTextChange(e.target.value)}
              onKeyDown={handleKeyDown}
              className={`${isMobile ? 'min-h-[200px]' : 'min-h-[300px]'} h-full resize-none text-base pr-10 pb-10 flex-1`}
              disabled={loading}
            />

            {sourceText && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <span className="inline-flex">
                    <Button
                      variant="ghost"
                      size="icon"
                      className="absolute top-2 right-2 h-8 w-8 opacity-0 group-hover:opacity-100 transition-opacity"
                      onClick={handleClear}
                      aria-label={t('clear')}
                    >
                      <X className="h-4 w-4" />
                    </Button>
                  </span>
                </TooltipTrigger>
                <TooltipContent>
                  <p>{t('clear')}</p>
                </TooltipContent>
              </Tooltip>
            )}

            <div className="absolute bottom-2 left-2 text-xs text-muted-foreground pointer-events-none">
              {sourceText.length}
            </div>

            <div className="absolute bottom-2 right-2 flex gap-1">
              <input
                type="file"
                id={`file-upload-${id}`}
                className="hidden"
                accept=".txt,.md,.json,.js,.ts,.go,.py,.java,.c,.cpp,.h,.hpp"
                onChange={handleFileUpload}
              />
              <Tooltip>
                <TooltipTrigger asChild>
                  <Label
                    htmlFor={`file-upload-${id}`}
                    className="inline-flex items-center justify-center whitespace-nowrap rounded-md text-sm font-medium ring-offset-background transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 disabled:pointer-events-none disabled:opacity-50 hover:bg-accent hover:text-accent-foreground h-8 w-8 cursor-pointer"
                    aria-label={t('uploadFile')}
                  >
                    <Upload className="h-4 w-4" />
                  </Label>
                </TooltipTrigger>
                <TooltipContent>
                  <p>{t('uploadFile')}</p>
                </TooltipContent>
              </Tooltip>

              <Tooltip>
                <TooltipTrigger asChild>
                  <span className="inline-flex">
                    <Button
                      variant="ghost"
                      size="icon"
                      className="h-8 w-8"
                      onClick={handleVoiceInput}
                      disabled={loading || !speechSupported}
                      aria-label={isRecording ? t('voiceInputStop') : t('voiceInputStart')}
                    >
                      {isRecording ? <MicOff className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
                    </Button>
                  </span>
                </TooltipTrigger>
                <TooltipContent>
                  <p>{isRecording ? t('voiceInputStop') : t('voiceInputStart')}</p>
                </TooltipContent>
              </Tooltip>

              <Tooltip>
                <TooltipTrigger asChild>
                  <span className="inline-flex">
                    <Button
                      variant="ghost"
                      size="icon"
                      className="h-8 w-8"
                      onClick={() => handleSpeak(sourceText, sourceLang)}
                      disabled={!sourceText}
                      aria-label={t('listen')}
                    >
                      <Volume2 className="h-4 w-4" />
                    </Button>
                  </span>
                </TooltipTrigger>
                <TooltipContent>
                  <p>{t('listen')}</p>
                </TooltipContent>
              </Tooltip>

              <Tooltip>
                <TooltipTrigger asChild>
                  <span className="inline-flex">
                    <Button
                      variant="ghost"
                      size="icon"
                      className="h-8 w-8"
                      onClick={() => handleCopy(sourceText)}
                      disabled={!sourceText}
                      aria-label={t('copy')}
                    >
                      <Copy className="h-4 w-4" />
                    </Button>
                  </span>
                </TooltipTrigger>
                <TooltipContent>
                  <p>{t('copy')}</p>
                </TooltipContent>
              </Tooltip>
            </div>
          </div>

          <div className="relative h-full flex flex-col">
            <Textarea
              id={`translated-text-${id}`}
              placeholder={t('translationWillAppear')}
              value={translatedText}
              readOnly
              className={`${isMobile ? 'min-h-[200px]' : 'min-h-[300px]'} h-full resize-none text-base bg-muted pb-10 flex-1`}
            />

            <div className="absolute bottom-2 left-2 text-xs text-muted-foreground pointer-events-none">
              {translatedText.length}
            </div>

            <div className="absolute bottom-2 right-2 flex gap-1">
              <Tooltip>
                <TooltipTrigger asChild>
                  <span className="inline-flex">
                    <Button
                      variant="ghost"
                      size="icon"
                      className="h-8 w-8"
                      onClick={() => handleSpeak(translatedText, targetLang)}
                      disabled={!translatedText}
                      aria-label={t('listen')}
                    >
                      <Volume2 className="h-4 w-4" />
                    </Button>
                  </span>
                </TooltipTrigger>
                <TooltipContent>
                  <p>{t('listen')}</p>
                </TooltipContent>
              </Tooltip>

              <Tooltip>
                <TooltipTrigger asChild>
                  <span className="inline-flex">
                    <Button
                      variant="ghost"
                      size="icon"
                      className="h-8 w-8"
                      onClick={() => handleCopy(translatedText)}
                      disabled={!translatedText}
                      aria-label={t('copy')}
                    >
                      <Copy className="h-4 w-4" />
                    </Button>
                  </span>
                </TooltipTrigger>
                <TooltipContent>
                  <p>{t('copy')}</p>
                </TooltipContent>
              </Tooltip>
            </div>
          </div>
        </div>

        {!autoTranslate && (
          <div className="flex justify-center mt-auto pt-2">
            <Tooltip>
              <TooltipTrigger asChild>
                <span className="inline-flex">
                  <Button
                    onClick={() => handleTranslate()}
                    disabled={loading || loadingLanguages || !sourceText.trim()}
                    className={isMobile ? "w-full" : "min-w-[200px]"}
                    size="lg"
                  >
                    {loading ? (
                      <>
                        <Spinner className="mr-2 h-4 w-4" />
                        {t('translating')}
                      </>
                    ) : (
                      t('translate')
                    )}
                  </Button>
                </span>
              </TooltipTrigger>
              <TooltipContent>
                <p>{t('translateShortcut')}</p>
              </TooltipContent>
            </Tooltip>
          </div>
        )}
      </CardContent>
    </Card>
  )
}

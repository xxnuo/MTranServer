export interface ModelInfo {
  id: string
  object?: string
  created?: number
  owned_by?: string
  type?: 'llm' | 'mt'
  backend?: 'hy-mt3' | 'bergamot'
  local?: boolean
  loaded?: boolean
  default?: boolean
  variant?: string
  arch?: string
  from?: string
  to?: string
}

export interface SelectableModelOption {
  id: string
  label: string
  shortLabel: string
  description: string
  backend: 'hy-mt3' | 'bergamot'
  local: boolean
  loaded: boolean
  isDefault: boolean
}

const KNOWN_DISPLAY_MODELS: Record<string, { label: string; shortLabel: string; descKey: string }> = {
  mtran: {
    label: 'MTran (Bergamot)',
    shortLabel: 'MTran',
    descKey: 'modelDescBergamot',
  },
  'hy-mt3-1.8b': {
    label: 'Hy-MT3 1.8B',
    shortLabel: 'Hy-MT3 1.8B',
    descKey: 'modelDescHy18b',
  },
  'hy-mt3-7b': {
    label: 'Hy-MT3 7B',
    shortLabel: 'Hy-MT3 7B',
    descKey: 'modelDescHy7b',
  },
  'hy-mt3-30b-a3b': {
    label: 'Hy-MT3 30B-A3B',
    shortLabel: 'Hy-MT3 30B',
    descKey: 'modelDescHy30b',
  },
}

const SKIPPED_ALIAS_IDS = new Set(['bergamot', 'hy-mt3'])

export async function fetchAvailableModels(apiToken?: string | null): Promise<ModelInfo[]> {
  const headers: HeadersInit = {}
  if (apiToken) {
    headers['Authorization'] = `Bearer ${apiToken}`
  }
  const response = await fetch('/v1/models', { headers })
  if (!response.ok) {
    throw new Error(`Failed to fetch models: ${response.status}`)
  }
  const data = await response.json()
  return Array.isArray(data?.data) ? (data.data as ModelInfo[]) : []
}

export function resolveEffectiveBackend(
  selectedModel: string,
  models: ModelInfo[]
): 'bergamot' | 'hy-mt3' {
  const trimmed = selectedModel.trim()
  if (!trimmed) {
    const defHy = models.find((m) => m.id === 'hy-mt3' && m.default)
      ?? models.find((m) => m.backend === 'hy-mt3' && m.default)
    return defHy ? 'hy-mt3' : 'bergamot'
  }
  const lower = trimmed.toLowerCase()
  if (lower === 'mtran' || lower.startsWith('mtran:') || lower === 'bergamot' || lower.startsWith('bergamot:')) {
    return 'bergamot'
  }
  const matched = models.find((m) => m.id.toLowerCase() === lower)
  if (matched?.backend) {
    return matched.backend
  }
  if (lower.startsWith('hy-mt3')) {
    return 'hy-mt3'
  }
  return 'bergamot'
}

export function buildSelectableModelOptions(
  models: ModelInfo[],
  t: (key: string) => string
): SelectableModelOption[] {
  const defaultModel = models.find((m) => m.default && m.id !== 'bergamot')
    ?? models.find((m) => m.id === 'mtran')
  const defaultBackend: 'bergamot' | 'hy-mt3' = defaultModel?.backend === 'hy-mt3' ? 'hy-mt3' : 'bergamot'
  const defaultShort = defaultBackend === 'hy-mt3'
    ? (defaultModel?.variant ? `Hy-MT3 ${defaultModel.variant}` : 'Hy-MT3')
    : 'MTran'

  const byId = new Map(models.map((m) => [m.id, m]))
  const options: SelectableModelOption[] = [
    {
      id: '',
      label: `${t('modelAutoDefault')} (${defaultShort})`,
      shortLabel: defaultShort,
      description: t('modelDescDefault'),
      backend: defaultBackend,
      local: Boolean(defaultModel?.local),
      loaded: Boolean(defaultModel?.loaded),
      isDefault: true,
    },
  ]

  const seen = new Set<string>([''])
  const pushCard = (card: ModelInfo) => {
    if (!card.id || seen.has(card.id) || SKIPPED_ALIAS_IDS.has(card.id)) return
    if (card.from && card.to) return
    seen.add(card.id)
    const preset = KNOWN_DISPLAY_MODELS[card.id]
    options.push({
      id: card.id,
      label: preset?.label ?? card.id,
      shortLabel: preset?.shortLabel ?? card.id,
      description: preset
        ? t(preset.descKey)
        : (card.arch ? `${t('modelDescCustom')} (${card.arch})` : t('modelDescCustom')),
      backend: card.backend ?? (card.id.startsWith('hy-mt3') ? 'hy-mt3' : 'bergamot'),
      local: Boolean(card.local),
      loaded: Boolean(card.loaded),
      isDefault: Boolean(card.default),
    })
  }

  for (const presetId of ['mtran', 'hy-mt3-1.8b', 'hy-mt3-7b', 'hy-mt3-30b-a3b']) {
    const existing = byId.get(presetId)
    if (existing) {
      pushCard(existing)
    } else {
      pushCard({
        id: presetId,
        backend: presetId === 'mtran' ? 'bergamot' : 'hy-mt3',
        local: false,
        loaded: false,
        default: false,
      })
    }
  }

  for (const card of models) {
    if (card.type === 'llm' || (card.id && !card.from && !card.to && !SKIPPED_ALIAS_IDS.has(card.id))) {
      pushCard(card)
    }
  }

  return options
}

export function parseGlossaryText(raw: string): Record<string, string> | undefined {
  const glossary: Record<string, string> = {}
  const lines = raw.split(/\r?\n/)
  for (const line of lines) {
    const trimmed = line.trim()
    if (!trimmed) continue
    const match = trimmed.match(/^(.+?)\s*(?:->|=>|=|\t|:|：)\s*(.+)$/)
    if (match) {
      const src = match[1].trim()
      const dst = match[2].trim()
      if (src && dst) {
        glossary[src] = dst
      }
    }
  }
  return Object.keys(glossary).length > 0 ? glossary : undefined
}

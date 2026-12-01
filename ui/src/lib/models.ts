export type CanonicalModelId = 'fast' | 'balanced' | 'accurate'
export type ModelBackend = 'bergamot' | 'hy-mt3'

export interface ModelInfo {
  id: string
  object: 'model'
  created: number
  owned_by: string
}

export interface SelectableModelOption {
  id: CanonicalModelId
  backend: ModelBackend
  ownedBy: string
  label: string
  shortLabel: string
  description: string
}

const CANONICAL_MODEL_SPECS: ReadonlyArray<{
  id: CanonicalModelId
  backend: ModelBackend
  defaultOwnedBy: string
  labelKey: string
  shortLabelKey: string
  descKey: string
}> = [
  {
    id: 'fast',
    backend: 'bergamot',
    defaultOwnedBy: 'mtran',
    labelKey: 'modelLabelFast',
    shortLabelKey: 'modelShortFast',
    descKey: 'modelDescFast',
  },
  {
    id: 'balanced',
    backend: 'hy-mt3',
    defaultOwnedBy: 'mtran',
    labelKey: 'modelLabelBalanced',
    shortLabelKey: 'modelShortBalanced',
    descKey: 'modelDescBalanced',
  },
  {
    id: 'accurate',
    backend: 'hy-mt3',
    defaultOwnedBy: 'mtran',
    labelKey: 'modelLabelAccurate',
    shortLabelKey: 'modelShortAccurate',
    descKey: 'modelDescAccurate',
  },
]

export function normalizeUiModelId(
  modelId?: string | null,
  fallback: CanonicalModelId = 'fast',
): CanonicalModelId {
  const normalized = (modelId || '').trim().toLowerCase()
  if (!normalized || normalized === 'auto' || normalized === 'default') {
    return fallback
  }
  if (
    normalized === 'fast' ||
    normalized === 'firefox-nmt' ||
    normalized === 'mtran' ||
    normalized === 'bergamot' ||
    normalized === 'nmt/firefox' ||
    normalized === 'mnt/firefox'
  ) {
    return 'fast'
  }
  if (
    normalized === 'balanced' ||
    normalized === 'hy-mt-1.8b' ||
    normalized === 'hy-mt3-1.8b' ||
    normalized === '1.8b' ||
    normalized === 'hy-mt' ||
    normalized === 'hy-mt3' ||
    normalized === 'hy-mt3-1.8b-q8' ||
    normalized === 'llm/hy-mt3-1.8b'
  ) {
    return 'balanced'
  }
  if (
    normalized === 'accurate' ||
    normalized === 'hy-mt-30b-a3b' ||
    normalized === 'hy-mt3-30b-a3b' ||
    normalized === '30b-a3b' ||
    normalized === '30b' ||
    normalized === '30b-q4' ||
    normalized === 'hy-mt3-30b' ||
    normalized === 'llm/hy-mt3-30b-a3b'
  ) {
    return 'accurate'
  }
  return fallback
}

export function resolveEffectiveBackend(modelId: string, _models?: ModelInfo[]): ModelBackend {
  return normalizeUiModelId(modelId) === 'fast' ? 'bergamot' : 'hy-mt3'
}

export function buildSelectableModelOptions(
  models: ModelInfo[],
  t: (key: string) => string,
): SelectableModelOption[] {
  const byId = new Map(models.map((item) => [item.id.trim().toLowerCase(), item]))
  return CANONICAL_MODEL_SPECS.map((spec) => {
    const matched = byId.get(spec.id)
    return {
      id: spec.id,
      backend: spec.backend,
      ownedBy: matched?.owned_by || spec.defaultOwnedBy,
      label: t(spec.labelKey),
      shortLabel: t(spec.shortLabelKey),
      description: t(spec.descKey),
    }
  })
}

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

export function parseGlossaryText(input: string): Record<string, string> | undefined {
  const result: Record<string, string> = {}
  for (const rawLine of input.split('\n')) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    let sepIndex = -1
    let sepLength = 0
    for (const sep of ['->', '=>', '=', '\t']) {
      const idx = line.indexOf(sep)
      if (idx > 0) {
        sepIndex = idx
        sepLength = sep.length
        break
      }
    }
    if (sepIndex <= 0) continue
    const source = line.slice(0, sepIndex).trim()
    const target = line.slice(sepIndex + sepLength).trim()
    if (source && target) {
      result[source] = target
    }
  }
  return Object.keys(result).length > 0 ? result : undefined
}

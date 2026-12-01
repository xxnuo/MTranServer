export type CanonicalModelId = 'firefox-nmt' | 'hy-mt-1.8b' | 'hy-mt-30b-a3b'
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
    id: 'firefox-nmt',
    backend: 'bergamot',
    defaultOwnedBy: 'mozilla',
    labelKey: 'modelLabelFirefoxNmt',
    shortLabelKey: 'modelShortFirefoxNmt',
    descKey: 'modelDescFirefoxNmt',
  },
  {
    id: 'hy-mt-1.8b',
    backend: 'hy-mt3',
    defaultOwnedBy: 'tencent',
    labelKey: 'modelLabelHy18b',
    shortLabelKey: 'modelShortHy18b',
    descKey: 'modelDescHy18b',
  },
  {
    id: 'hy-mt-30b-a3b',
    backend: 'hy-mt3',
    defaultOwnedBy: 'tencent',
    labelKey: 'modelLabelHy30b',
    shortLabelKey: 'modelShortHy30b',
    descKey: 'modelDescHy30b',
  },
]

export function normalizeUiModelId(
  modelId?: string | null,
  fallback: CanonicalModelId = 'firefox-nmt',
): CanonicalModelId {
  const normalized = (modelId || '').trim().toLowerCase()
  if (!normalized || normalized === 'auto' || normalized === 'default') {
    return fallback
  }
  if (normalized === 'firefox-nmt' || normalized === 'mtran' || normalized === 'bergamot') {
    return 'firefox-nmt'
  }
  if (
    normalized === 'hy-mt-1.8b' ||
    normalized === 'hy-mt3-1.8b' ||
    normalized === '1.8b' ||
    normalized === 'hy-mt' ||
    normalized === 'hy-mt3' ||
    normalized === 'hy-mt3-1.8b-q8'
  ) {
    return 'hy-mt-1.8b'
  }
  if (
    normalized === 'hy-mt-30b-a3b' ||
    normalized === 'hy-mt3-30b-a3b' ||
    normalized === '30b-a3b' ||
    normalized === '30b' ||
    normalized === '30b-q4' ||
    normalized === 'hy-mt3-30b'
  ) {
    return 'hy-mt-30b-a3b'
  }
  return fallback
}

export function resolveEffectiveBackend(modelId: string, _models?: ModelInfo[]): ModelBackend {
  return normalizeUiModelId(modelId) === 'firefox-nmt' ? 'bergamot' : 'hy-mt3'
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

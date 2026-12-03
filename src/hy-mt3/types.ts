export type HyMt3Arch = 'hunyuan-dense' | 'hunyuan-moe';

export type HyMt3ModelType = 'hunyuan_v1_dense' | 'hy_v3';

export type HyMt3DeviceMode = 'auto' | 'cpu' | 'gpu' | 'cuda' | 'metal' | 'vulkan' | 'webgpu' | 'dml';

export type HyMt3Provider = 'cuda' | 'metal' | 'vulkan' | 'webgpu' | 'dml' | 'cpu';

export type HyMt3RuntimeKind = 'native-cuda' | 'native-metal' | 'native-vulkan' | 'ort-gpu' | 'native-llm' | 'ort-cpu';

export type HyMt3ScriptFamily =
  | 'zh'
  | 'latn'
  | 'cyrl'
  | 'arab'
  | 'deva'
  | 'beng'
  | 'taml'
  | 'telu'
  | 'gujr'
  | 'guru'
  | 'knda'
  | 'mlym'
  | 'orya'
  | 'sinh'
  | 'thai'
  | 'laoo'
  | 'khmr'
  | 'mymr'
  | 'tibt'
  | 'mong'
  | 'hang'
  | 'jpan'
  | 'grek'
  | 'hebr'
  | 'armn'
  | 'geor'
  | 'ethi'
  | 'other';

export interface HyMt3LanguageEntry {
  code: string;
  hyMt3Code: string;
  enName: string;
  zhName: string;
  script: HyMt3ScriptFamily;
  tier: 'core33' | 'minority5' | 'extended64';
}

export type HyMt3QuantFormat = 'q2_b64' | 'q2_g16' | 'q3_b64' | 'q4_b64';

export type HyMt3QuantMode = 'q4' | 'q3' | 'mixed' | 'compact' | 'g16';

export type HyMt3ShortlistMode = 'safe' | 'tight' | 'lexical';

export interface HyMt3ModelSpec {
  variant: string;
  packageDirName: string;
  repoId?: string;
  ggufFilename?: string;
  localDir?: string;
  recommendedRepetitionPenalty: number;
  defaultExpertBits: 2 | 3 | 4;
}

export interface HyMt3ArchitectureConfig {
  arch: HyMt3Arch;
  modelType: HyMt3ModelType;
  modelName?: string;
  vocabSize: number;
  hiddenSize: number;
  intermediateSize: number;
  numHiddenLayers: number;
  numAttentionHeads: number;
  numKeyValueHeads: number;
  headDim: number;
  rmsNormEps: number;
  ropeTheta: number;
  ropeScalingAlpha?: number;
  maxPositionEmbeddings: number;
  tieWordEmbeddings: boolean;
  bosTokenId: number;
  eosTokenId: number;
  padTokenId?: number;
  stopTokenIds: number[];
  numExperts: number;
  numExpertsPerTok: number;
  moeIntermediateSize: number;
  sharedExpertIntermediateSize: number;
  firstMoeLayer: number;
  routerScalingFactor: number;
  numSharedExperts: number;
  qkNormBeforeRope?: boolean;
  chatTemplate?: string;
  recommendedRepetitionPenalty?: number;
}

export interface HyMt3TensorManifestEntry {
  offset: number;
  length: number;
  dims: number[];
  dtype: 'uint8' | 'float32' | 'float16';
  bits?: 2 | 3 | 4;
  qformat?: HyMt3QuantFormat;
}

export interface HyMt3ManifestFileEntry {
  name: string;
  size: number;
  sha256: string;
}

export interface HyMt3PackageManifest {
  schema: 1;
  identity: string;
  variant: string;
  arch: HyMt3Arch;
  config: HyMt3ArchitectureConfig;
  customOps: boolean;
  hasGpuOnnx: boolean;
  files: HyMt3ManifestFileEntry[];
  tensors: Record<string, HyMt3TensorManifestEntry>;
}

export const enum GgmlType {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q4_1 = 3,
  Q5_0 = 6,
  Q5_1 = 7,
  Q8_0 = 8,
  Q8_1 = 9,
  Q2_K = 10,
  Q3_K = 11,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  Q8_K = 15,
  IQ2_XXS = 16,
  IQ2_XS = 17,
  IQ3_XXS = 18,
  IQ1_S = 19,
  IQ4_NL = 20,
  IQ3_S = 21,
  IQ2_S = 22,
  IQ4_XS = 23,
  I8 = 24,
  I16 = 25,
  I32 = 26,
  I64 = 27,
  F64 = 28,
  IQ1_M = 29,
  BF16 = 30,
}

export const enum GgufValueType {
  UINT8 = 0,
  INT8 = 1,
  UINT16 = 2,
  INT16 = 3,
  UINT32 = 4,
  INT32 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  UINT64 = 10,
  INT64 = 11,
  FLOAT64 = 12,
}

export interface GgufTensorInfo {
  name: string;
  nDims: number;
  /** Dimensions in GGML order: dims[0] is contiguous inner/row element count (K), dims[1] is rows (N), dims[2] is experts (E). */
  dims: number[];
  type: GgmlType;
  /** Offset relative to start of GGUF tensor data section. */
  offset: bigint;
  /** Absolute byte offset in the GGUF file. */
  fileOffset: bigint;
  byteLength: bigint;
}

export interface GgufMetadata {
  version: number;
  tensorCount: number;
  kvCount: number;
  alignment: number;
  dataOffset: bigint;
  kv: Record<string, unknown>;
}

export interface HyMt3RuntimeInfo {
  provider: HyMt3Provider;
  runtime: HyMt3RuntimeKind;
  cpuThreads: number;
  variant: string;
  modelType: HyMt3ModelType;
  modelPath: string;
  memLimitMb: number;
  customOps: boolean;
  numLayers: number;
  vocabSize: number;
  deviceName?: string;
}

export type HyMt3DraftProvider = (
  fromLang: string,
  toLang: string,
  text: string
) => Promise<string | undefined> | string | undefined;

export type HyMt3DraftBatchProvider = (
  fromLang: string,
  toLang: string,
  texts: string[]
) => Promise<(string | undefined)[]>;

export interface HyMt3DraftTokenResult {
  tokenIds: Int32Array | null;
  text?: string;
  meanMaxProb?: number;
  minMaxProb?: number;
}

export type HyMt3DraftTokenBatchProvider = (
  fromLang: string,
  toLang: string,
  texts: string[]
) => Promise<(HyMt3DraftTokenResult | undefined)[]>;

export interface HyMt3GlossaryEntry {
  source: string;
  target: string;
}

export type HyMt3GlossaryInput = Record<string, string> | HyMt3GlossaryEntry[];

export interface HyMt3ChatMessage {
  role: 'system' | 'developer' | 'user' | 'assistant';
  content: string;
}

export interface HyMt3ChatOptions {
  maxTokens?: number;
  repetitionPenalty?: number;
  targetLangHint?: string;
}

export interface HyMt3ChatResult {
  text: string;
  promptTokens: number;
  completionTokens: number;
}

export interface HyMt3TranslateOptions {
  html?: boolean;
  glossary?: HyMt3GlossaryInput;
  context?: string;
  maxTokens?: number;
}

export interface PrepareHyMt3ModelOptions {
  spec?: string | false;
  modelDir: string;
  offline?: boolean;
  force?: boolean;
  customOps?: boolean;
  url?: string;
  device?: HyMt3DeviceMode;
}

export interface PreparedHyMt3Model {
  directory: string;
  identity: string;
  variant: string;
  modelPath: string;
  onnxPath: string;
  gpuOnnxPath?: string;
  externalDataPath: string;
  expertsPath?: string;
  tokenizerPath: string;
  manifestPath: string;
  customOps: boolean;
  config: HyMt3ArchitectureConfig;
  manifest: HyMt3PackageManifest;
}

export interface GetSharedHyMt3EngineOptions {
  spec?: string | false;
  modelDir?: string;
  offline?: boolean;
  memLimitMb?: number;
  intraOpThreads?: number;
  useLutGemm?: boolean;
  customOps?: boolean;
  device?: HyMt3DeviceMode;
  url?: string;
  idleTimeoutSec?: number;
  prefixCacheCapacity?: number;
  specJudgeMargin?: number;
  specJudgeStrictMargin?: number;
  specJudgeUncertainMargin?: number;
  specFullPassAccept?: boolean;
  moeTopKThreshold?: number;
  moeMinTopK?: number;
  kvQuant?: 'f16' | 'i8';
  shortlistMode?: HyMt3ShortlistMode;
  cascadeDraftSpec?: string | false;
  cascadeConfidenceThreshold?: number;
  draftProvider?: HyMt3DraftProvider;
  draftBatchProvider?: HyMt3DraftBatchProvider;
  draftTokenIdsBatchProvider?: HyMt3DraftTokenBatchProvider;
}

export interface HyMt3ServiceEngine {
  readonly identity: string;
  readonly backend: HyMt3RuntimeInfo;
  readonly busy?: boolean;
  translateAsync(
    fromLang: string,
    toLang: string,
    text: string,
    options?: HyMt3TranslateOptions
  ): Promise<string>;
  translateBatchAsync(
    fromLang: string,
    toLang: string,
    texts: string[],
    options?: HyMt3TranslateOptions
  ): Promise<string[]>;
  generateChatAsync?(
    messages: HyMt3ChatMessage[],
    options?: HyMt3ChatOptions
  ): Promise<HyMt3ChatResult>;
  translateTokenBatchForCascade?(
    fromLang: string,
    toLang: string,
    texts: readonly string[]
  ): Promise<(HyMt3DraftTokenResult | undefined)[]>;
  destroy(): Promise<void>;
}

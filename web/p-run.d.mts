export type SimdBuild = "simd128" | "relaxed-simd" | "relaxed-sdot";
export type ThreadCount = 1 | 2 | 4;
export type AutoTuneMode = "auto" | "force" | "off";
export type SelectionSource = "calibrated" | "cache" | "manual" | "fallback";
export type SynthesisMode = "float" | "w4a8-asym" | "w4a8-sym";
export type DenoisingSteps = 5 | 6 | 8;
export type ModelArchitecture = "supertonic-3" | "holos-v1";
export type ProfileId =
    | "small"
    | "compact"
    | "balanced"
    | "int8"
    | "fp32"
    | "holos-quality"
    | "holos-balanced"
    | "holos-compact"
    | "holos-small"
    | "holos-mini"
    | "holos-nano";
export type ModelSource = Blob | string | URL | { url: string | URL; byteLength?: number };
export type StreamTextInput = string | Iterable<string> | AsyncIterable<string>;
export type PlayerState = "idle" | "playing" | "paused";

export interface ModelProfile {
    readonly id: ProfileId;
    readonly arch: ModelArchitecture;
    readonly name: string;
    readonly file: string;
    readonly bytes: number;
    readonly sha256: string;
    readonly w4a8: boolean;
    readonly url: string;
    readonly cacheKey: string;
}

export interface RuntimeCapabilities {
    simd128: boolean;
    relaxedSimd: boolean;
    relaxedSdot: boolean;
    crossOriginIsolated: boolean;
    sharedMemory: boolean;
    hasWorker: boolean;
    hardwareConcurrency: number;
    deviceMemory: number | null;
    platform: string;
}

export interface CalibrationCandidate {
    simd: SimdBuild;
    threads: ThreadCount;
    ms: number;
    workUnits: number;
}

export interface AutoTuneResult {
    simd: SimdBuild;
    threads: number;
    source: SelectionSource;
    reason: string;
    durationMs: number;
    budgetMs: number;
    timedOut: boolean;
    cacheHit: boolean;
    cacheKey: string | null;
    candidates: CalibrationCandidate[];
    capabilities: RuntimeCapabilities;
}

export interface RuntimeMetrics {
    requests: number;
    streamRequests: number;
    firstTtfaMs: number | null;
    lastTtfaMs: number | null;
    avgTtfaMs: number | null;
    lastSynthesisMs: number | null;
    avgSynthesisMs: number | null;
    lastRtf: number | null;
    avgRtf: number | null;
    peakMemoryBytes: number;
    fallbacks: number;
}

export interface RuntimeDiagnostics {
    runtimeVersion: string;
    selected: {
        simd: SimdBuild | null;
        threads: number;
        requestedThreads: number;
        mode: SynthesisMode | null;
        source: SelectionSource;
        reason: string;
    };
    capabilities: RuntimeCapabilities;
    calibration: {
        durationMs: number;
        budgetMs: number;
        timedOut: boolean;
        cacheHit: boolean;
        cacheKey: string | null;
        candidates: CalibrationCandidate[];
    } | null;
    metrics: RuntimeMetrics;
    mainThreadHelpers: number;
}

export const MODEL_REPO: string;
export const MODEL_REVISION: string;
export const DEFAULT_MODEL_BASE_URL: string;
export const HOLOS_MODEL_REPO: string;
export const HOLOS_MODEL_REVISION: string;
export const DEFAULT_HOLOS_MODEL_BASE_URL: string;
export const DEFAULT_CACHE_NAME: string;
export const RUNTIME_VERSION: string;
export const AUTO_CACHE_PREFIX: string;
export const DEFAULT_CALIBRATION_BUDGET_MS: number;
export const PROFILES: Readonly<Record<ProfileId, ModelProfile>>;

export function resolveProfile(profileId: ProfileId, options?: { baseUrl?: string | URL }): ModelProfile;
export function isProfileCached(profileId: ProfileId, options?: { cacheName?: string }): Promise<boolean>;
export function clearModelCache(options?: { cacheName?: string }): Promise<boolean>;
export function detectCapabilities(overrides?: Partial<RuntimeCapabilities>): RuntimeCapabilities;
export function clearAutoCache(storage?: Storage | null): number;

export interface PRunOptions {
    /** WebAssembly SIMD build preference (default "auto" via Smart Auto Runtime; "relaxed-sdot" is opt-in only). */
    simd?: "auto" | SimdBuild;
    /** Number of WASM worker threads (default "auto" via Smart Auto Runtime; 1, 2, 4, or "auto"). Automatically falls back to 1 when crossOriginIsolated / SharedArrayBuffer is unavailable. */
    threads?: "auto" | ThreadCount;
    /** Smart Auto calibration mode: "auto" (use local cache or calibrate once), "force" (re-calibrate), or "off". */
    autoTune?: AutoTuneMode;
    /** Hard wall-clock budget in milliseconds for micro-probe calibration (default 1500, range 250..10000). */
    calibrationBudgetMs?: number;
    /** Initial synthesis session mode opened at load time to avoid session respawn on first request. */
    initialMode?: SynthesisMode;
    wasmBaseUrl?: string | URL;
    workerUrl?: string | URL;
    helperWorkerUrl?: string | URL;
}

export interface LoadProgress {
    loadedBytes: number;
    totalBytes: number;
}

export interface LoadOptions {
    onProgress?: (progress: LoadProgress) => void;
    signal?: AbortSignal;
    /** Cache URL-loaded models in browser Cache Storage (default false for load(), true for loadProfile()). */
    cache?: boolean;
    cacheKey?: string;
    cacheName?: string;
    /** Stable model identifier used to key the Smart Auto calibration cache. */
    modelId?: string;
    initialMode?: SynthesisMode;
    autoTune?: AutoTuneMode;
    calibrationBudgetMs?: number;
}

export interface LoadProfileOptions {
    onProgress?: (progress: LoadProgress) => void;
    signal?: AbortSignal;
    /** Cache the downloaded PRK profile in browser Cache Storage (default true). */
    cache?: boolean;
    cacheName?: string;
    /** Override the base URL for self-hosted PRK profiles. */
    baseUrl?: string | URL;
    initialMode?: SynthesisMode;
    autoTune?: AutoTuneMode;
    calibrationBudgetMs?: number;
}

export interface ModelCapabilities {
    sampleRate: number;
    supportedModes: SynthesisMode[];
    voices?: string[];
    architecture?: ModelArchitecture | string;
    author?: string;
    simd: SimdBuild;
    streaming: boolean;
}

export interface LoadResult {
    simd: SimdBuild;
    threads: number;
    loadMs: number;
    linearMemoryBytes: number;
    capabilities: ModelCapabilities;
    fromCache: boolean;
    autoTune?: AutoTuneResult;
}

export interface LoadProfileResult extends LoadResult {
    profile: ProfileId;
}

export interface SynthesisOptions {
    language?: string;
    voice?: string;
    mode?: SynthesisMode;
    steps?: DenoisingSteps;
    speed?: number;
    seed?: number | bigint;
}

export interface StreamSynthesisOptions extends SynthesisOptions {
    signal?: AbortSignal;
    /** Maximum number of synthesized PCM chunks buffered ahead of consumption (default 4). */
    maxQueuedChunks?: number;
}

export interface SynthesisResult {
    pcm: Float32Array;
    sampleRate: number;
    duration: number;
    mode: SynthesisMode;
    steps: DenoisingSteps;
    first: boolean;
    synthesisMs: number;
    rtf: number;
    linearMemoryBytes: number;
    requestMs: number;
    simd?: SimdBuild;
    threads?: number;
}

export interface StreamChunkResult {
    pcm: Float32Array;
    sampleRate: number;
    duration: number;
    chunkIndex: number;
    pauseMs: number;
    isLast: boolean;
    mode: SynthesisMode;
    steps: DenoisingSteps;
    first: boolean;
    synthesisMs: number;
    ttfaMs: number;
    rtf: number;
    linearMemoryBytes: number;
    simd?: SimdBuild;
    threads?: number;
}

export interface PlayableAudioChunk {
    pcm: Float32Array;
    sampleRate: number;
    duration?: number;
    pauseMs?: number;
}

export interface RetainedAudio {
    pcm: Float32Array;
    sampleRate: number;
}

export interface AudioStreamPlayerOptions {
    /** Maximum seconds of scheduled audio ahead of playhead before applying backpressure (default 12). */
    maxBufferedSeconds?: number;
    /** Minimum scheduling lead time in seconds (default 0.02). */
    leadTimeSeconds?: number;
    /** Optional caller-managed AudioContext. */
    audioContext?: AudioContext;
    onStateChange?: (state: PlayerState) => void;
}

export interface PlayOptions {
    signal?: AbortSignal;
    /** Keep merged PCM for replay (default false to keep memory flat in long sessions). */
    retainAudio?: boolean;
    onChunk?: (chunk: StreamChunkResult | PlayableAudioChunk) => void;
}

export interface PlayResult {
    chunks: number;
    duration: number;
    played: boolean;
    interrupted: boolean;
    audio: RetainedAudio | null;
}

export function joinAudioChunks(chunks: Array<{ pcm: Float32Array; pauseMs?: number }>, sampleRate: number): Float32Array;

export class AudioStreamPlayer {
    constructor(options?: AudioStreamPlayerOptions);
    readonly state: PlayerState;
    readonly bufferedSeconds: number;
    readonly retainedAudio: RetainedAudio | null;
    unlock(): Promise<boolean>;
    play(
        input: PlayableAudioChunk | Iterable<PlayableAudioChunk> | AsyncIterable<PlayableAudioChunk>,
        options?: PlayOptions,
    ): Promise<PlayResult>;
    pause(): Promise<void>;
    resume(): Promise<void>;
    stop(): void;
    clearRetainedAudio(): void;
    dispose(): void;
}

export class IncrementalSegmenter {
    constructor(options?: { language?: string });
    push(delta: string): string[];
    flush(): string[];
    reset(): void;
}

export class PRun {
    constructor(options?: PRunOptions);
    readonly activeHelperWorkerCount: number;
    load(source: ModelSource, options?: LoadOptions): Promise<LoadResult>;
    loadProfile(profileId: ProfileId, options?: LoadProfileOptions): Promise<LoadProfileResult>;
    synthesize(text: string, options?: SynthesisOptions): Promise<SynthesisResult>;
    synthesizeStream(input: StreamTextInput, options?: StreamSynthesisOptions): AsyncGenerator<StreamChunkResult, void, void>;
    getDiagnostics(): Promise<RuntimeDiagnostics>;
    dispose(): void;
}

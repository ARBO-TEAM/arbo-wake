import * as ort from 'onnxruntime-web/wasm';
import { MODEL_CONFIGS, type ModelId } from '../data/benchmarks';

export type EngineStatus = 'idle' | 'loading' | 'ready' | 'listening' | 'analyzing' | 'error';

export interface TelemetryFrame {
  score: number;
  rms: number;
  latencyMs: number;
  agcGain: number;
  peakScore: number;
  triggered: boolean;
  timestampMs: number;
}

export interface FileDetectionEvent {
  timeSec: number;
  score: number;
}

export interface FileAnalysisResult {
  modelId: ModelId;
  fileName: string;
  durationSec: number;
  chunksProcessed: number;
  peakScore: number;
  peakTimeSec: number;
  meanLatencyMs: number;
  totalInferenceMs: number;
  detections: FileDetectionEvent[];
  timeline: Array<{ score: number; rms: number; timeSec: number; triggered: boolean }>;
}

const TARGET_SAMPLE_RATE = 16000;
const CHUNK_SAMPLES = 1280; // 80 ms hop expected by openWakeWord
const MEL_CONTEXT_SAMPLES = 480; // 160 * 3 samples overlap
const MEL_WINDOW_SAMPLES = CHUNK_SAMPLES + MEL_CONTEXT_SAMPLES; // 1760 -> output [1, 1, 8, 32]
const MEL_BINS = 32;
const MEL_FRAMES_PER_EMBED = 76;
const MEL_MAX_FRAMES = 970; // 10 s history @ 97 frames/s
const EMBED_DIM = 96;
const TCN_FRAMES = 16;
const FEATURE_MAX_FRAMES = 120;

const AGC_TARGET_PEAK = 0.45;
const AGC_MAX_GAIN = 14.0;
const AGC_NOISE_FLOOR = 0.004;

const MELSPEC_URL = './models/melspectrogram.onnx';
const EMBED_URL = './models/embedding_model.onnx';

const COOLDOWN_MS = 2500;

interface StreamState {
  rawTail: Float32Array;
  melBuffer: Float32Array;
  melFrames: number;
  featureBuffer: Float32Array;
  featureFrames: number;
  agcGain: number;
  chunkQueue: number[];
}

function createInitialMelBuffer(): Float32Array {
  const buf = new Float32Array(MEL_FRAMES_PER_EMBED * MEL_BINS);
  buf.fill(1.0); // matches openWakeWord np.ones((76, 32))
  return buf;
}

function createInitialFeatureBuffer(silenceEmbedding: Float32Array): Float32Array {
  const buf = new Float32Array(TCN_FRAMES * EMBED_DIM);
  for (let i = 0; i < TCN_FRAMES; i++) {
    buf.set(silenceEmbedding, i * EMBED_DIM);
  }
  return buf;
}

function appendMelFrames(state: StreamState, newFrames: Float32Array, count: number): void {
  const incomingLen = count * MEL_BINS;
  const totalFrames = state.melFrames + count;

  if (totalFrames <= MEL_MAX_FRAMES) {
    const next = new Float32Array(totalFrames * MEL_BINS);
    next.set(state.melBuffer.subarray(0, state.melFrames * MEL_BINS), 0);
    next.set(newFrames.subarray(0, incomingLen), state.melFrames * MEL_BINS);
    state.melBuffer = next;
    state.melFrames = totalFrames;
    return;
  }

  const drop = totalFrames - MEL_MAX_FRAMES;
  const next = new Float32Array(MEL_MAX_FRAMES * MEL_BINS);
  if (drop < state.melFrames) {
    const keepOffset = drop * MEL_BINS;
    const keepLen = (state.melFrames - drop) * MEL_BINS;
    next.set(state.melBuffer.subarray(keepOffset, keepOffset + keepLen), 0);
    next.set(newFrames.subarray(0, incomingLen), keepLen);
  } else {
    const newStart = (drop - state.melFrames) * MEL_BINS;
    next.set(newFrames.subarray(newStart, newStart + MEL_MAX_FRAMES * MEL_BINS), 0);
  }
  state.melBuffer = next;
  state.melFrames = MEL_MAX_FRAMES;
}

function appendEmbedding(state: StreamState, emb: Float32Array): void {
  if (state.featureFrames < FEATURE_MAX_FRAMES) {
    const next = new Float32Array((state.featureFrames + 1) * EMBED_DIM);
    next.set(state.featureBuffer.subarray(0, state.featureFrames * EMBED_DIM), 0);
    next.set(emb.subarray(0, EMBED_DIM), state.featureFrames * EMBED_DIM);
    state.featureBuffer = next;
    state.featureFrames += 1;
    return;
  }

  state.featureBuffer.copyWithin(0, EMBED_DIM);
  state.featureBuffer.set(emb.subarray(0, EMBED_DIM), (FEATURE_MAX_FRAMES - 1) * EMBED_DIM);
}

/**
 * Triangle-weighted anti-aliased resampler from arbitrary browser rate to 16 kHz mono.
 */
class StreamingResampler {
  private readonly ratio: number;
  private carry: Float32Array = new Float32Array(0);
  private nextPos = 0;

  constructor(inputRate: number, targetRate = TARGET_SAMPLE_RATE) {
    this.ratio = inputRate / targetRate;
  }

  process(input: Float32Array): Float32Array {
    if (this.ratio === 1) return input;

    let buf: Float32Array;
    if (this.carry.length > 0) {
      buf = new Float32Array(this.carry.length + input.length);
      buf.set(this.carry, 0);
      buf.set(input, this.carry.length);
    } else {
      buf = input;
    }

    const halfWidth = this.ratio > 1 ? this.ratio : 1;
    const out: number[] = [];
    let pos = this.nextPos;

    while (pos + halfWidth < buf.length) {
      if (this.ratio > 1) {
        const start = Math.max(0, Math.floor(pos - halfWidth));
        const end = Math.min(buf.length - 1, Math.ceil(pos + halfWidth));
        let sum = 0;
        let wSum = 0;
        for (let i = start; i <= end; i++) {
          const w = 1 - Math.abs(i - pos) / halfWidth;
          if (w > 0) {
            sum += buf[i] * w;
            wSum += w;
          }
        }
        out.push(wSum > 0 ? sum / wSum : 0);
      } else {
        const idx = Math.floor(pos);
        const frac = pos - idx;
        const a = buf[idx] ?? 0;
        const b = buf[idx + 1] ?? a;
        out.push(a + (b - a) * frac);
      }
      pos += this.ratio;
    }

    const keepFrom = Math.max(0, Math.floor(pos - halfWidth));
    this.carry = buf.slice(keepFrom);
    this.nextPos = pos - keepFrom;

    return Float32Array.from(out);
  }

  reset(): void {
    this.carry = new Float32Array(0);
    this.nextPos = 0;
  }
}

async function decodeAndResampleFile(file: File): Promise<{ samples: Float32Array; durationSec: number }> {
  const arrayBuffer = await file.arrayBuffer();
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const decodeCtx = new AudioCtx();
  let decoded: AudioBuffer;
  try {
    decoded = await decodeCtx.decodeAudioData(arrayBuffer.slice(0));
  } finally {
    await decodeCtx.close().catch(() => {});
  }

  const durationSec = decoded.duration;
  const targetLen = Math.max(1, Math.ceil(decoded.duration * TARGET_SAMPLE_RATE));

  // Mix down to mono Float32 first
  const mono = new Float32Array(decoded.length);
  const channels = decoded.numberOfChannels;
  for (let c = 0; c < channels; c++) {
    const chData = decoded.getChannelData(c);
    for (let i = 0; i < decoded.length; i++) {
      mono[i] += chData[i] / channels;
    }
  }

  if (decoded.sampleRate === TARGET_SAMPLE_RATE) {
    return { samples: mono, durationSec };
  }

  // Prefer native OfflineAudioContext polyphase resampler
  try {
    const offline = new OfflineAudioContext(1, targetLen, TARGET_SAMPLE_RATE);
    const monoBuffer = offline.createBuffer(1, mono.length, decoded.sampleRate);
    monoBuffer.copyToChannel(mono, 0);
    const source = offline.createBufferSource();
    source.buffer = monoBuffer;
    source.connect(offline.destination);
    source.start(0);
    const rendered = await offline.startRendering();
    return { samples: rendered.getChannelData(0).slice(), durationSec };
  } catch {
    const resampler = new StreamingResampler(decoded.sampleRate, TARGET_SAMPLE_RATE);
    return { samples: resampler.process(mono), durationSec };
  }
}

const WORKLET_CODE = `
class PcmCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input[0] && input[0].length > 0) {
      this.port.postMessage(input[0].slice());
    }
    return true;
  }
}
registerProcessor('arbo-pcm-capture', PcmCaptureProcessor);
`;

export interface WakeEngineCallbacks {
  onFrame: (frame: TelemetryFrame) => void;
  onTrigger: (event: { score: number; modelId: ModelId; source: 'mic' }) => void;
  onStatus: (status: EngineStatus, message?: string) => void;
}

export class WakeEngine {
  private melspecSession: ort.InferenceSession | null = null;
  private embedSession: ort.InferenceSession | null = null;
  private classifierSessions = new Map<ModelId, ort.InferenceSession>();
  private silenceEmbedding: Float32Array | null = null;
  private activeModelId: ModelId = 'hai_arbo';

  private audioCtx: AudioContext | null = null;
  private mediaStream: MediaStream | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private processorNode: ScriptProcessorNode | null = null;
  private workletBlobUrl: string | null = null;
  private resampler: StreamingResampler | null = null;
  private streamState: StreamState | null = null;

  private isListening = false;
  private processingQueue = false;
  private threshold = 0.5;
  private agcEnabled = true;
  private peakScore = 0;
  private lastTriggerMs = 0;

  private readonly callbacks: WakeEngineCallbacks;
  private ortConfigured = false;
  private runChain: Promise<void> = Promise.resolve();

  constructor(callbacks: WakeEngineCallbacks) {
    this.callbacks = callbacks;
  }

  private configureOrt(): void {
    if (this.ortConfigured) return;
    // Absolute base URL derived from current page works for localhost and GitHub Pages subpaths
    ort.env.wasm.wasmPaths = new URL('./ort/', window.location.href).href;
    // Single-threaded WASM requires no COOP/COEP or SharedArrayBuffer headers
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    this.ortConfigured = true;
  }

  setThreshold(threshold: number): void {
    this.threshold = Math.min(0.99, Math.max(0.01, threshold));
  }

  setAgcEnabled(enabled: boolean): void {
    this.agcEnabled = enabled;
    if (!enabled && this.streamState) {
      this.streamState.agcGain = 1.0;
    }
  }

  resetPeak(): void {
    this.peakScore = 0;
  }

  private async ensureBackboneLoaded(): Promise<void> {
    this.configureOrt();
    const opts: ort.InferenceSession.SessionOptions = {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    };

    if (!this.melspecSession) {
      this.melspecSession = await ort.InferenceSession.create(MELSPEC_URL, opts);
    }
    if (!this.embedSession) {
      this.embedSession = await ort.InferenceSession.create(EMBED_URL, opts);
    }
    if (!this.silenceEmbedding) {
      // Warm up WASM and compute realistic silence baseline (matches Python np.ones((76, 32)))
      const initMel = createInitialMelBuffer();
      const inputTensor = new ort.Tensor('float32', initMel, [1, MEL_FRAMES_PER_EMBED, MEL_BINS, 1]);
      const inputName = this.embedSession.inputNames[0] ?? 'input_1';
      const out = await this.embedSession.run({ [inputName]: inputTensor });
      const outName = this.embedSession.outputNames[0] ?? 'conv2d_19';
      const data = out[outName].data as Float32Array;
      this.silenceEmbedding = Float32Array.from(data.subarray(0, EMBED_DIM));
    }
  }

  async loadModel(modelId: ModelId): Promise<void> {
    const prevListening = this.isListening;
    this.activeModelId = modelId;

    if (!prevListening) {
      this.callbacks.onStatus('loading', `Loading ${MODEL_CONFIGS[modelId].fileName}`);
    }

    try {
      await this.ensureBackboneLoaded();
      if (!this.classifierSessions.has(modelId)) {
        const cfg = MODEL_CONFIGS[modelId];
        const session = await ort.InferenceSession.create(cfg.url, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });
        this.classifierSessions.set(modelId, session);
        // Warm up classifier once
        const warmup = new ort.Tensor('float32', new Float32Array(TCN_FRAMES * EMBED_DIM), [1, TCN_FRAMES, EMBED_DIM]);
        await session.run({ [session.inputNames[0] ?? 'input']: warmup });
      }

      if (this.streamState && this.silenceEmbedding) {
        this.streamState = this.createFreshState();
      }
      this.peakScore = 0;

      if (prevListening) {
        this.callbacks.onStatus('listening');
      } else {
        this.callbacks.onStatus('ready');
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to load ONNX WebAssembly models.';
      this.callbacks.onStatus('error', `Model load failed: ${msg}`);
      throw err;
    }
  }

  private createFreshState(): StreamState {
    const sil = this.silenceEmbedding ?? new Float32Array(EMBED_DIM);
    return {
      rawTail: new Float32Array(MEL_CONTEXT_SAMPLES),
      melBuffer: createInitialMelBuffer(),
      melFrames: MEL_FRAMES_PER_EMBED,
      featureBuffer: createInitialFeatureBuffer(sil),
      featureFrames: TCN_FRAMES,
      agcGain: 1.0,
      chunkQueue: [],
    };
  }

  private applyAgcAndScale(chunkFloat: Float32Array, state: StreamState, agcEnabled: boolean): {
    pcmInt16Scale: Float32Array;
    rmsNorm: number;
  } {
    const out = new Float32Array(chunkFloat.length);
    let peak = 0;
    for (let i = 0; i < chunkFloat.length; i++) {
      const a = Math.abs(chunkFloat[i]);
      if (a > peak) peak = a;
    }

    if (agcEnabled) {
      if (peak > AGC_NOISE_FLOOR) {
        const desired = Math.min(AGC_MAX_GAIN, AGC_TARGET_PEAK / peak);
        const alpha = desired < state.agcGain ? 0.65 : 0.18;
        state.agcGain = state.agcGain + alpha * (desired - state.agcGain);
      } else {
        state.agcGain = Math.max(1.0, state.agcGain * 0.92);
      }
    } else {
      state.agcGain = 1.0;
    }

    let sumSq = 0;
    const gain = state.agcGain;
    for (let i = 0; i < chunkFloat.length; i++) {
      let scaled = chunkFloat[i] * gain * 32767.0;
      if (scaled > 32767.0) scaled = 32767.0;
      else if (scaled < -32768.0) scaled = -32768.0;
      out[i] = scaled;
      const norm = scaled / 32768.0;
      sumSq += norm * norm;
    }

    return {
      pcmInt16Scale: out,
      rmsNorm: Math.sqrt(sumSq / chunkFloat.length),
    };
  }

  private async runPipelineStep(
    pcmChunk: Float32Array,
    state: StreamState,
    modelId: ModelId,
  ): Promise<{ score: number; latencyMs: number }> {
    const melspec = this.melspecSession;
    const embed = this.embedSession;
    const classifier = this.classifierSessions.get(modelId);
    if (!melspec || !embed || !classifier) {
      throw new Error('ONNX sessions are not initialized.');
    }

    const t0 = performance.now();

    // 1. Build [1, 1760] = last 480 samples + new 1280 samples
    const melInput = new Float32Array(MEL_WINDOW_SAMPLES);
    melInput.set(state.rawTail, 0);
    melInput.set(pcmChunk, MEL_CONTEXT_SAMPLES);
    state.rawTail.set(pcmChunk.subarray(CHUNK_SAMPLES - MEL_CONTEXT_SAMPLES), 0);

    const melInName = melspec.inputNames[0] ?? 'input';
    const melOutName = melspec.outputNames[0] ?? 'output';
    const melOutMap = await melspec.run({
      [melInName]: new ort.Tensor('float32', melInput, [1, MEL_WINDOW_SAMPLES]),
    });
    const melTensor = melOutMap[melOutName];
    const melDims = melTensor.dims;
    const nBins = Number(melDims[melDims.length - 1] ?? MEL_BINS);
    const nFrames = Number(melDims[melDims.length - 2] ?? 8);
    const melRaw = melTensor.data as Float32Array;

    // 2. Apply openWakeWord transform: x / 10.0 + 2.0
    const takeFrames = Math.min(8, nFrames);
    const startFrame = nFrames - takeFrames;
    const transformed = new Float32Array(takeFrames * MEL_BINS);
    for (let f = 0; f < takeFrames; f++) {
      const srcBase = (startFrame + f) * nBins;
      const dstBase = f * MEL_BINS;
      for (let b = 0; b < MEL_BINS; b++) {
        transformed[dstBase + b] = melRaw[srcBase + b] / 10.0 + 2.0;
      }
    }
    appendMelFrames(state, transformed, takeFrames);

    // 3. Slice last 76 mel frames -> [1, 76, 32, 1] -> embedding_model.onnx
    const melSliceStart = (state.melFrames - MEL_FRAMES_PER_EMBED) * MEL_BINS;
    const embedInput = state.melBuffer.slice(melSliceStart, melSliceStart + MEL_FRAMES_PER_EMBED * MEL_BINS);
    const embInName = embed.inputNames[0] ?? 'input_1';
    const embOutName = embed.outputNames[0] ?? 'conv2d_19';
    const embOutMap = await embed.run({
      [embInName]: new ort.Tensor('float32', embedInput, [1, MEL_FRAMES_PER_EMBED, MEL_BINS, 1]),
    });
    const embRaw = embOutMap[embOutName].data as Float32Array;
    appendEmbedding(state, embRaw);

    // 4. Slice last 16 embedding frames -> [1, 16, 96] -> selected TCN classifier
    const featStart = (state.featureFrames - TCN_FRAMES) * EMBED_DIM;
    const tcnInput = state.featureBuffer.slice(featStart, featStart + TCN_FRAMES * EMBED_DIM);
    const tcnInName = classifier.inputNames[0] ?? 'input';
    const tcnOutName = classifier.outputNames[0] ?? 'output';
    const tcnOutMap = await classifier.run({
      [tcnInName]: new ort.Tensor('float32', tcnInput, [1, TCN_FRAMES, EMBED_DIM]),
    });
    const rawScore = Number((tcnOutMap[tcnOutName].data as Float32Array)[0] ?? 0);
    const score = Number.isFinite(rawScore) ? Math.min(1, Math.max(0, rawScore)) : 0;

    const latencyMs = performance.now() - t0;
    return { score, latencyMs };
  }

  private handleAudioBlock(block: Float32Array): void {
    if (!this.isListening || !this.resampler || !this.streamState) return;
    const resampled = this.resampler.process(block);
    const state = this.streamState;

    for (let i = 0; i < resampled.length; i++) {
      state.chunkQueue.push(resampled[i]);
    }

    if (this.processingQueue) return;
    this.processingQueue = true;

    this.runChain = this.runChain
      .then(async () => {
        while (this.isListening && this.streamState === state && state.chunkQueue.length >= CHUNK_SAMPLES) {
          const slice = state.chunkQueue.splice(0, CHUNK_SAMPLES);
          const floatChunk = Float32Array.from(slice);
          const { pcmInt16Scale, rmsNorm } = this.applyAgcAndScale(floatChunk, state, this.agcEnabled);
          const { score, latencyMs } = await this.runPipelineStep(pcmInt16Scale, state, this.activeModelId);

          if (!this.isListening || this.streamState !== state) break;

          if (score > this.peakScore) this.peakScore = score;
          const nowMs = performance.now();
          let triggered = false;
          if (score >= this.threshold && nowMs - this.lastTriggerMs >= COOLDOWN_MS) {
            triggered = true;
            this.lastTriggerMs = nowMs;
            this.callbacks.onTrigger({ score, modelId: this.activeModelId, source: 'mic' });
          }

          this.callbacks.onFrame({
            score,
            rms: rmsNorm,
            latencyMs,
            agcGain: state.agcGain,
            peakScore: this.peakScore,
            triggered,
            timestampMs: Date.now(),
          });
        }
      })
      .catch((err) => {
        if (!this.isListening) return;
        const msg = err instanceof Error ? err.message : 'Inference loop failed.';
        this.stopMicrophone();
        this.callbacks.onStatus('error', `Inference error: ${msg}`);
      })
      .finally(() => {
        this.processingQueue = false;
      });
  }

  async startMicrophone(modelId: ModelId): Promise<void> {
    if (this.isListening) return;
    this.callbacks.onStatus('loading', 'Preparing microphone and WASM models');

    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Microphone API is unavailable in this browser or context (HTTPS required).');
      }

      await this.loadModel(modelId);
      this.callbacks.onStatus('loading', 'Requesting microphone access');

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
        video: false,
      });

      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      if (ctx.state === 'suspended') {
        await ctx.resume();
      }

      const source = ctx.createMediaStreamSource(stream);
      const resampler = new StreamingResampler(ctx.sampleRate, TARGET_SAMPLE_RATE);

      this.mediaStream = stream;
      this.audioCtx = ctx;
      this.sourceNode = source;
      this.resampler = resampler;
      this.streamState = this.createFreshState();
      this.peakScore = 0;
      this.lastTriggerMs = 0;
      this.isListening = true;

      if (ctx.audioWorklet) {
        try {
          const blob = new Blob([WORKLET_CODE], { type: 'application/javascript' });
          const blobUrl = URL.createObjectURL(blob);
          this.workletBlobUrl = blobUrl;
          await ctx.audioWorklet.addModule(blobUrl);
          const worklet = new AudioWorkletNode(ctx, 'arbo-pcm-capture', {
            numberOfInputs: 1,
            numberOfOutputs: 0,
            channelCount: 1,
          });
          worklet.port.onmessage = (ev: MessageEvent<Float32Array>) => {
            if (ev.data) this.handleAudioBlock(ev.data);
          };
          source.connect(worklet);
          this.workletNode = worklet;
          this.callbacks.onStatus('listening');
          return;
        } catch {
          // Fall back gracefully to ScriptProcessorNode
          if (this.workletBlobUrl) {
            URL.revokeObjectURL(this.workletBlobUrl);
            this.workletBlobUrl = null;
          }
        }
      }

      const processor = ctx.createScriptProcessor(4096, 1, 1);
      const sink = ctx.createGain();
      sink.gain.value = 0;
      processor.onaudioprocess = (ev) => {
        const input = ev.inputBuffer.getChannelData(0);
        this.handleAudioBlock(input.slice());
      };
      source.connect(processor);
      processor.connect(sink);
      sink.connect(ctx.destination);
      this.processorNode = processor;
      this.callbacks.onStatus('listening');
    } catch (err) {
      this.stopMicrophone(false);
      let message = 'Unable to start microphone.';
      if (err instanceof DOMException) {
        if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
          message = 'Microphone permission denied. Allow mic access in your browser settings or test an audio file instead.';
        } else if (err.name === 'NotFoundError') {
          message = 'No microphone detected. Connect a mic or use Test Audio File to run inference on a clip.';
        } else {
          message = `Microphone error (${err.name}): ${err.message}`;
        }
      } else if (err instanceof Error) {
        message = err.message;
      }
      this.callbacks.onStatus('error', message);
    }
  }

  stopMicrophone(emitReady = true): void {
    this.isListening = false;

    if (this.workletNode) {
      try {
        this.workletNode.port.onmessage = null;
        this.workletNode.disconnect();
      } catch {
        // ignore disconnect errors
      }
      this.workletNode = null;
    }

    if (this.processorNode) {
      try {
        this.processorNode.onaudioprocess = null;
        this.processorNode.disconnect();
      } catch {
        // ignore disconnect errors
      }
      this.processorNode = null;
    }

    if (this.sourceNode) {
      try {
        this.sourceNode.disconnect();
      } catch {
        // ignore
      }
      this.sourceNode = null;
    }

    if (this.mediaStream) {
      for (const track of this.mediaStream.getTracks()) {
        track.stop();
      }
      this.mediaStream = null;
    }

    if (this.audioCtx) {
      this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }

    if (this.workletBlobUrl) {
      URL.revokeObjectURL(this.workletBlobUrl);
      this.workletBlobUrl = null;
    }

    this.resampler = null;
    this.streamState = null;

    if (emitReady) {
      this.callbacks.onStatus(this.classifierSessions.has(this.activeModelId) ? 'ready' : 'idle');
    }
  }

  async analyzeAudioFile(file: File, modelId: ModelId): Promise<FileAnalysisResult> {
    if (this.isListening) {
      this.stopMicrophone(false);
    }

    this.callbacks.onStatus('analyzing', `Decoding ${file.name}`);

    try {
      await this.loadModel(modelId);
      this.callbacks.onStatus('analyzing', `Running ONNX pipeline on ${file.name}`);

      const { samples, durationSec } = await decodeAndResampleFile(file);
      const state = this.createFreshState();

      const timeline: FileAnalysisResult['timeline'] = [];
      const detections: FileDetectionEvent[] = [];
      let peakScore = 0;
      let peakTimeSec = 0;
      let totalInferenceMs = 0;
      let lastTriggerTimeSec = -Infinity;

      const totalChunks = Math.max(1, Math.ceil(samples.length / CHUNK_SAMPLES));

      for (let c = 0; c < totalChunks; c++) {
        const start = c * CHUNK_SAMPLES;
        const chunk = new Float32Array(CHUNK_SAMPLES);
        const end = Math.min(samples.length, start + CHUNK_SAMPLES);
        chunk.set(samples.subarray(start, end), 0);

        const { pcmInt16Scale, rmsNorm } = this.applyAgcAndScale(chunk, state, this.agcEnabled);
        const { score, latencyMs } = await this.runPipelineStep(pcmInt16Scale, state, modelId);
        totalInferenceMs += latencyMs;

        const timeSec = ((c + 1) * CHUNK_SAMPLES) / TARGET_SAMPLE_RATE;
        if (score > peakScore) {
          peakScore = score;
          peakTimeSec = Math.min(durationSec, timeSec);
        }

        let triggered = false;
        if (score >= this.threshold && timeSec - lastTriggerTimeSec >= COOLDOWN_MS / 1000) {
          triggered = true;
          lastTriggerTimeSec = timeSec;
          detections.push({ timeSec: Math.min(durationSec, timeSec), score });
        }

        timeline.push({ score, rms: rmsNorm, timeSec: Math.min(durationSec, timeSec), triggered });

        // Yield periodically on longer clips so the UI stays responsive
        if (c > 0 && c % 10 === 0) {
          await new Promise((r) => setTimeout(r, 0));
        }
      }

      this.callbacks.onStatus('ready');
      return {
        modelId,
        fileName: file.name,
        durationSec,
        chunksProcessed: totalChunks,
        peakScore,
        peakTimeSec,
        meanLatencyMs: totalInferenceMs / totalChunks,
        totalInferenceMs,
        detections,
        timeline,
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to decode or analyze audio file.';
      this.callbacks.onStatus('error', `File analysis failed: ${msg}`);
      throw err;
    }
  }

  dispose(): void {
    this.stopMicrophone(false);
    this.melspecSession = null;
    this.embedSession = null;
    this.classifierSessions.clear();
  }
}

import React, { useCallback, useEffect, useRef, useState } from 'react';
import { ArchitectureSection } from './components/ArchitectureSection';
import { BenchmarksSection } from './components/BenchmarksSection';
import { Header } from './components/Header';
import { TelemetryChart, type ChartPoint } from './components/TelemetryChart';
import { MODEL_CONFIGS } from './data/benchmarks';
import { WakeEngine, type EngineStatus, type FileAnalysisResult } from './lib/wakeEngine';

const ACTIVE_MODEL = MODEL_CONFIGS.hai_arbo;

interface LogEntry {
  id: string;
  timeLabel: string;
  modelLabel: string;
  score: number;
  source: 'Mic' | 'File';
  detail?: string;
}

const CHART_HISTORY_LIMIT = 60;

function formatClock(date: Date): string {
  return date.toLocaleTimeString([], {
    hour12: false,
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

function getStatusMeta(
  status: EngineStatus,
  score: number,
  threshold: number,
  isTriggeredFlash: boolean,
): { label: string; dotColor: string; textColor: string; badgeBg: string; borderColor: string } {
  if (status === 'error') {
    return {
      label: 'Error',
      dotColor: 'bg-[#C84B28]',
      textColor: 'text-[#AB3D1E]',
      badgeBg: 'bg-[#FBF0EC]',
      borderColor: 'border-[#C84B28]/40',
    };
  }
  if (status === 'loading') {
    return {
      label: 'Loading WASM models',
      dotColor: 'bg-[#52554F]',
      textColor: 'text-[#52554F]',
      badgeBg: 'bg-[#F7F5F0]',
      borderColor: 'border-[#E2DDD2]',
    };
  }
  if (status === 'analyzing') {
    return {
      label: 'Analyzing file',
      dotColor: 'bg-[#1F6E5C]',
      textColor: 'text-[#1F6E5C]',
      badgeBg: 'bg-[#EDF5F3]',
      borderColor: 'border-[#1F6E5C]/30',
    };
  }
  if (isTriggeredFlash || (status === 'listening' && score >= threshold)) {
    return {
      label: 'Detected',
      dotColor: 'bg-[#C84B28]',
      textColor: 'text-[#AB3D1E]',
      badgeBg: 'bg-[#FBF0EC]',
      borderColor: 'border-[#C84B28]',
    };
  }
  if (status === 'listening') {
    return {
      label: 'Listening',
      dotColor: 'bg-[#1F6E5C]',
      textColor: 'text-[#1F6E5C]',
      badgeBg: 'bg-[#EDF5F3]',
      borderColor: 'border-[#1F6E5C]/40',
    };
  }
  if (status === 'ready') {
    return {
      label: 'Ready',
      dotColor: 'bg-[#181A18]',
      textColor: 'text-[#181A18]',
      badgeBg: 'bg-[#F7F5F0]',
      borderColor: 'border-[#CFC8B9]',
    };
  }
  return {
    label: 'Idle',
    dotColor: 'bg-[#52554F]',
    textColor: 'text-[#52554F]',
    badgeBg: 'bg-[#F7F5F0]',
    borderColor: 'border-[#E2DDD2]',
  };
}

export default function App() {
  const [threshold, setThreshold] = useState<number>(ACTIVE_MODEL.defaultThreshold);
  const [agcEnabled, setAgcEnabled] = useState<boolean>(true);
  const [status, setStatus] = useState<EngineStatus>('idle');
  const [statusMessage, setStatusMessage] = useState<string>('');
  const [errorMessage, setErrorMessage] = useState<string>('');

  const [score, setScore] = useState<number>(0);
  const [peakScore, setPeakScore] = useState<number>(0);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [agcGain, setAgcGain] = useState<number>(1.0);
  const [points, setPoints] = useState<ChartPoint[]>([]);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [detectionsCount, setDetectionsCount] = useState<number>(0);
  const [isTriggeredFlash, setIsTriggeredFlash] = useState<boolean>(false);
  const [lastFileSummary, setLastFileSummary] = useState<FileAnalysisResult | null>(null);

  const engineRef = useRef<WakeEngine | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const flashTimerRef = useRef<number | null>(null);

  const triggerFlash = useCallback(() => {
    setIsTriggeredFlash(true);
    if (flashTimerRef.current !== null) {
      window.clearTimeout(flashTimerRef.current);
    }
    flashTimerRef.current = window.setTimeout(() => {
      setIsTriggeredFlash(false);
      flashTimerRef.current = null;
    }, 1100);
  }, []);

  useEffect(() => {
    const engine = new WakeEngine({
      onFrame: (frame) => {
        setScore(frame.score);
        setPeakScore(frame.peakScore);
        setLatencyMs(frame.latencyMs);
        setAgcGain(frame.agcGain);
        setPoints((prev) => {
          const next = [...prev, { score: frame.score, rms: frame.rms, triggered: frame.triggered }];
          return next.length > CHART_HISTORY_LIMIT ? next.slice(next.length - CHART_HISTORY_LIMIT) : next;
        });
      },
      onTrigger: ({ score: trigScore, modelId: trigModel }) => {
        triggerFlash();
        setDetectionsCount((c) => c + 1);
        setLogs((prev) => [
          {
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            timeLabel: formatClock(new Date()),
            modelLabel: MODEL_CONFIGS[trigModel].label,
            score: trigScore,
            source: 'Mic',
          },
          ...prev.slice(0, 19),
        ]);
      },
      onStatus: (nextStatus, message) => {
        setStatus(nextStatus);
        if (nextStatus === 'error') {
          setErrorMessage(message ?? 'An unexpected error occurred.');
          setStatusMessage('');
        } else {
          setStatusMessage(message ?? '');
          if (nextStatus === 'listening' || nextStatus === 'ready' || nextStatus === 'analyzing') {
            setErrorMessage('');
          }
        }
      },
    });
    engineRef.current = engine;

    return () => {
      if (flashTimerRef.current !== null) {
        window.clearTimeout(flashTimerRef.current);
      }
      engine.dispose();
      engineRef.current = null;
    };
  }, [triggerFlash]);

  const handleThresholdChange = (value: number) => {
    setThreshold(value);
    engineRef.current?.setThreshold(value);
  };

  const handleAgcChange = (checked: boolean) => {
    setAgcEnabled(checked);
    engineRef.current?.setAgcEnabled(checked);
    if (!checked) setAgcGain(1.0);
  };

  const handleToggleMic = async () => {
    const engine = engineRef.current;
    if (!engine) return;

    if (status === 'listening') {
      engine.stopMicrophone();
      return;
    }

    setErrorMessage('');
    setLastFileSummary(null);
    setPoints([]);
    setScore(0);
    setPeakScore(0);
    engine.setThreshold(threshold);
    engine.setAgcEnabled(agcEnabled);
    await engine.startMicrophone(ACTIVE_MODEL.id);
  };

  const handleFileButtonClick = () => {
    fileInputRef.current?.click();
  };

  const handleFileSelected = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file || !engineRef.current) return;

    setErrorMessage('');
    setLastFileSummary(null);
    engineRef.current.setThreshold(threshold);
    engineRef.current.setAgcEnabled(agcEnabled);

    try {
      const result = await engineRef.current.analyzeAudioFile(file, ACTIVE_MODEL.id);
      setLastFileSummary(result);
      setScore(result.peakScore);
      setPeakScore(result.peakScore);
      setLatencyMs(result.meanLatencyMs);

      const sampledPoints: ChartPoint[] = result.timeline
        .slice(-CHART_HISTORY_LIMIT)
        .map((pt) => ({ score: pt.score, rms: pt.rms, triggered: pt.triggered }));
      setPoints(sampledPoints);

      if (result.detections.length > 0) {
        triggerFlash();
        setDetectionsCount((c) => c + result.detections.length);
        const nowStr = formatClock(new Date());
        setLogs((prev) => [
          ...result.detections.map((d, i) => ({
            id: `file-${Date.now()}-${i}`,
            timeLabel: nowStr,
            modelLabel: MODEL_CONFIGS[result.modelId].label,
            score: d.score,
            source: 'File' as const,
            detail: `${result.fileName} @ ${d.timeSec.toFixed(2)}s`,
          })),
          ...prev,
        ].slice(0, 20));
      } else {
        setLogs((prev) => [
          {
            id: `file-miss-${Date.now()}`,
            timeLabel: formatClock(new Date()),
            modelLabel: MODEL_CONFIGS[result.modelId].label,
            score: result.peakScore,
            source: 'File' as const,
            detail: `${result.fileName} (below ${threshold.toFixed(2)} thr)`,
          },
          ...prev,
        ].slice(0, 20));
      }
    } catch {
      // error already reported through onStatus callback
    }
  };

  const activeConfig = ACTIVE_MODEL;
  const isBusy = status === 'loading' || status === 'analyzing';
  const isListening = status === 'listening';
  const statusMeta = getStatusMeta(status, score, threshold, isTriggeredFlash);
  const scorePct = Math.min(100, Math.max(0, score * 100));
  const thrPct = Math.min(100, Math.max(0, threshold * 100));
  const isAboveThreshold = score >= threshold;

  const chartCaption = lastFileSummary
    ? `File trace: ${lastFileSummary.fileName} (${lastFileSummary.durationSec.toFixed(2)}s, ${lastFileSummary.chunksProcessed} chunks)`
    : 'Live rolling score trace (60 frames, 80 ms hop)';

  return (
    <div className="min-h-screen bg-[#F7F5F0] text-[#181A18]">
      <Header />

      <main>
        {/* Section 1: Interactive Live Demo (Hero IS the product) */}
        <section id="demo" className="py-10 sm:py-14 lg:py-16">
          <div className="mx-auto max-w-6xl px-4 sm:px-6 lg:px-8">
            <div className="grid items-start gap-10 lg:grid-cols-12 lg:gap-12">
              {/* Left column: headline & real controls */}
              <div className="lg:col-span-5">
                <h1 className="text-[32px] font-bold leading-[1.12] tracking-[-0.03em] text-[#181A18] sm:text-[42px]">
                  Hear how 101 KB of TCN detects &ldquo;hai arbo&rdquo; live.
                </h1>
                <p className="mt-4 text-[15px] leading-relaxed text-[#52554F]">
                  Runs entirely in your browser with ONNX Runtime Web and the frozen Google Speech
                  Embedding backbone. No audio leaves your device.
                </p>

                {/* Read-only model spec readout */}
                <div className="mt-7 rounded-[4px] border border-[#E2DDD2] bg-[#EFECE4]/70 px-3.5 py-3">
                  <div className="text-[11px] font-semibold uppercase tracking-[0.05em] text-[#52554F]">
                    Active wake-word model
                  </div>
                  <div className="mt-1 font-mono text-[12.5px] font-semibold text-[#181A18] tabular-nums">
                    {activeConfig.fileName} · {activeConfig.sizeKb.toFixed(1)} KB · opset {activeConfig.opset}
                  </div>
                  <div className="mt-1 text-[12px] text-[#52554F]">
                    {activeConfig.notes}
                  </div>
                </div>

                {/* Primary & Secondary CTAs */}
                <div className="mt-6 flex flex-col gap-3 sm:flex-row">
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={handleToggleMic}
                    className={`inline-flex min-h-[46px] flex-1 cursor-pointer items-center justify-center gap-2 rounded-[4px] px-5 text-[14px] font-semibold text-[#FFFFFF] transition-colors disabled:cursor-not-allowed disabled:opacity-60 ${
                      isListening
                        ? 'bg-[#C84B28] hover:bg-[#AB3D1E]'
                        : 'bg-[#181A18] hover:bg-[#2E312E]'
                    }`}
                  >
                    <span
                      className={`inline-block h-2 w-2 rounded-full ${
                        isListening ? 'bg-[#FFFFFF]' : 'bg-[#C84B28]'
                      }`}
                      aria-hidden="true"
                    />
                    <span>
                      {status === 'loading'
                        ? 'Loading models...'
                        : isListening
                          ? 'Stop Listening'
                          : 'Start Microphone'}
                    </span>
                  </button>

                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={handleFileButtonClick}
                    className="inline-flex min-h-[46px] cursor-pointer items-center justify-center rounded-[4px] border border-[#CFC8B9] bg-[#FFFFFF] px-4 text-[14px] font-semibold text-[#181A18] transition-colors hover:border-[#181A18] disabled:cursor-not-allowed disabled:opacity-60"
                  >
                    {status === 'analyzing' ? 'Analyzing...' : 'Test Audio File'}
                  </button>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="audio/*,.wav,.mp3,.m4a,.ogg"
                    onChange={handleFileSelected}
                    className="sr-only"
                    aria-label="Upload audio clip to test wake-word model"
                  />
                </div>

                {/* Threshold Slider */}
                <div className="mt-7 border-t border-[#E2DDD2] pt-5">
                  <div className="flex items-baseline justify-between gap-2">
                    <label htmlFor="threshold-slider" className="text-[13px] font-semibold text-[#181A18]">
                      Detection threshold
                    </label>
                    <span className="font-mono text-[14px] font-semibold text-[#181A18] tabular-nums">
                      {threshold.toFixed(2)}
                    </span>
                  </div>
                  <input
                    id="threshold-slider"
                    type="range"
                    min={0.1}
                    max={0.9}
                    step={0.01}
                    value={threshold}
                    onChange={(e) => handleThresholdChange(parseFloat(e.target.value))}
                    className="instrument-slider mt-1"
                  />
                  <div className="mt-1 flex items-center justify-between text-[11px] text-[#52554F] tabular-nums">
                    <span>0.10 (sensitive)</span>
                    <button
                      type="button"
                      onClick={() => handleThresholdChange(Number(activeConfig.calibratedThreshold05FpHr.toFixed(2)))}
                      className="cursor-pointer font-mono text-[#AB3D1E] underline decoration-[#C84B28]/50 underline-offset-2 hover:decoration-[#C84B28]"
                    >
                      0.5 FP/hr ref: {activeConfig.calibratedThreshold05FpHr.toFixed(2)}
                    </button>
                    <span>0.90 (strict)</span>
                  </div>
                </div>

                {/* AGC Checkbox */}
                <div className="mt-4 flex items-center justify-between gap-3">
                  <label className="inline-flex min-h-[40px] cursor-pointer items-center gap-2.5 text-[13px] font-medium text-[#181A18]">
                    <input
                      type="checkbox"
                      checked={agcEnabled}
                      onChange={(e) => handleAgcChange(e.target.checked)}
                      className="h-4 w-4 cursor-pointer rounded-[2px] border border-[#CFC8B9] accent-[#181A18]"
                    />
                    <span>Automatic gain control (target 0.45, max 14x)</span>
                  </label>
                  <span className="font-mono text-[11px] text-[#52554F] tabular-nums">
                    {agcEnabled ? `${agcGain.toFixed(1)}x` : '1.0x'}
                  </span>
                </div>

                {/* Privacy line */}
                <p className="mt-4 text-[12px] text-[#52554F]">
                  Local WASM execution only: single-threaded <code className="font-mono text-[11.5px] text-[#181A18]">onnxruntime-web</code>,
                  no server calls, no audio uploaded.
                </p>
              </div>

              {/* Right column: Instrument Panel */}
              <div className="lg:col-span-7">
                <div className="rounded-[6px] border border-[#E2DDD2] bg-[#FFFFFF]">
                  {/* Panel header strip */}
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E2DDD2] px-5 py-3.5 sm:px-6">
                    <div className="flex items-center gap-2.5">
                      <span
                        className={`inline-flex min-h-[26px] items-center gap-2 rounded-[3px] border px-2.5 text-[12px] font-semibold ${statusMeta.badgeBg} ${statusMeta.textColor} ${statusMeta.borderColor}`}
                        role="status"
                        aria-live="polite"
                      >
                        <span className={`inline-block h-2 w-2 rounded-full ${statusMeta.dotColor}`} aria-hidden="true" />
                        <span>{statusMeta.label}</span>
                      </span>
                      {statusMessage ? (
                        <span className="text-[12px] text-[#52554F]">{statusMessage}</span>
                      ) : null}
                    </div>
                    <span className="font-mono text-[11px] text-[#52554F] tabular-nums">
                      16 kHz / 80 ms / 101.3 KB
                    </span>
                  </div>

                  {/* Error banner */}
                  {errorMessage ? (
                    <div
                      role="alert"
                      className="flex flex-col gap-3 border-b border-[#C84B28]/30 bg-[#FBF0EC] px-5 py-3.5 text-[13px] text-[#AB3D1E] sm:flex-row sm:items-center sm:justify-between sm:px-6"
                    >
                      <span>{errorMessage}</span>
                      <button
                        type="button"
                        onClick={handleToggleMic}
                        className="min-h-[34px] shrink-0 cursor-pointer rounded-[3px] border border-[#C84B28]/50 bg-[#FFFFFF] px-3 text-[12px] font-semibold text-[#AB3D1E] hover:bg-[#FBF0EC]"
                      >
                        Retry
                      </button>
                    </div>
                  ) : null}

                  {/* Big Live Readout + Horizontal Probability Bar */}
                  <div className="px-5 pt-5 pb-4 sm:px-6">
                    <div className="flex flex-wrap items-baseline justify-between gap-4">
                      <div>
                        <div className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#52554F]">
                          Wake probability ({activeConfig.label})
                        </div>
                        <div
                          className={`mt-1 font-mono text-[48px] font-semibold leading-none tracking-[-0.03em] tabular-nums sm:text-[56px] ${
                            isAboveThreshold ? 'text-[#C84B28]' : 'text-[#181A18]'
                          }`}
                        >
                          {score.toFixed(3)}
                        </div>
                      </div>

                      <div className="grid grid-cols-3 gap-5 border-l border-[#EFECE4] pl-5 text-left">
                        <div>
                          <div className="text-[11px] font-medium text-[#52554F]">Peak</div>
                          <div className="mt-0.5 font-mono text-[16px] font-semibold text-[#181A18] tabular-nums">
                            {peakScore.toFixed(3)}
                          </div>
                        </div>
                        <div>
                          <div className="text-[11px] font-medium text-[#52554F]">Latency</div>
                          <div className="mt-0.5 font-mono text-[16px] font-semibold text-[#181A18] tabular-nums">
                            {latencyMs === null ? '--' : `${latencyMs.toFixed(1)} ms`}
                          </div>
                        </div>
                        <div>
                          <div className="text-[11px] font-medium text-[#52554F]">Detections</div>
                          <div className="mt-0.5 font-mono text-[16px] font-semibold text-[#181A18] tabular-nums">
                            {detectionsCount}
                          </div>
                        </div>
                      </div>
                    </div>

                    {/* Horizontal probability meter with vertical threshold needle */}
                    <div className="mt-5">
                      <div className="relative h-3 w-full overflow-visible rounded-[2px] border border-[#E2DDD2] bg-[#F7F5F0]">
                        <div
                          className={`h-full rounded-[1px] transition-[width] duration-75 ${
                            isAboveThreshold
                              ? 'bg-[#C84B28]'
                              : isListening
                                ? 'bg-[#1F6E5C]'
                                : 'bg-[#181A18]'
                          }`}
                          style={{ width: `${scorePct}%` }}
                        />
                        <div
                          aria-hidden="true"
                          className="absolute -top-1 -bottom-1 w-[2px] bg-[#C84B28]"
                          style={{ left: `${thrPct}%` }}
                        />
                      </div>
                      <div className="mt-1.5 flex justify-between font-mono text-[10.5px] text-[#52554F] tabular-nums">
                        <span>0.00</span>
                        <span>thr {threshold.toFixed(2)}</span>
                        <span>1.00</span>
                      </div>
                    </div>
                  </div>

                  {/* Rolling HTML Canvas Chart */}
                  <div className="px-5 pb-5 sm:px-6">
                    <TelemetryChart
                      points={points}
                      threshold={threshold}
                      isListening={isListening}
                      caption={chartCaption}
                    />
                  </div>

                  {/* Flat Detection Log */}
                  <div className="border-t border-[#E2DDD2] px-5 py-4 sm:px-6">
                    <div className="mb-2.5 flex items-center justify-between gap-2">
                      <h2 className="text-[12px] font-semibold uppercase tracking-[0.05em] text-[#52554F]">
                        Detection log
                      </h2>
                      {logs.length > 0 ? (
                        <button
                          type="button"
                          onClick={() => {
                            setLogs([]);
                            setDetectionsCount(0);
                          }}
                          className="cursor-pointer text-[11px] font-medium text-[#52554F] underline underline-offset-2 hover:text-[#181A18]"
                        >
                          Clear
                        </button>
                      ) : null}
                    </div>

                    {logs.length === 0 ? (
                      <p className="py-2 text-[13px] text-[#52554F]">
                        No detections yet. Start the microphone or load an audio clip to test.
                      </p>
                    ) : (
                      <ul className="divide-y divide-[#EFECE4]">
                        {logs.slice(0, 6).map((entry) => (
                          <li
                            key={entry.id}
                            className="flex flex-wrap items-center justify-between gap-2 py-2 text-[12.5px]"
                          >
                            <div className="flex items-center gap-2.5">
                              <span className="font-mono text-[11.5px] text-[#52554F] tabular-nums">
                                {entry.timeLabel}
                              </span>
                              <span className="font-semibold text-[#181A18]">{entry.modelLabel}</span>
                              <span className="rounded-[2px] border border-[#E2DDD2] bg-[#F7F5F0] px-1.5 py-0.5 text-[10.5px] font-medium text-[#52554F]">
                                {entry.source}
                              </span>
                              {entry.detail ? (
                                <span className="truncate text-[11.5px] text-[#52554F]">{entry.detail}</span>
                              ) : null}
                            </div>
                            <span
                              className={`font-mono text-[12px] font-semibold tabular-nums ${
                                entry.score >= threshold ? 'text-[#AB3D1E]' : 'text-[#52554F]'
                              }`}
                            >
                              {entry.score.toFixed(3)}
                            </span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Section 2: Measured Benchmarks */}
        <BenchmarksSection />

        {/* Section 3: Architecture & Reproduce */}
        <ArchitectureSection />
      </main>

      <footer className="border-t border-[#E2DDD2] bg-[#EFECE4]/60 py-7">
        <div className="mx-auto flex max-w-6xl flex-col items-start justify-between gap-3 px-4 text-[12.5px] text-[#52554F] sm:flex-row sm:items-center sm:px-6 lg:px-8">
          <div>
            <strong className="font-semibold text-[#181A18]">arbo-team</strong>: Indonesian
            wake-word model powered by ONNX Runtime Web.
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
            <span>
              Backbone:{' '}
              <a
                href="https://github.com/dscripka/openWakeWord"
                target="_blank"
                rel="noreferrer"
                className="text-[#181A18] underline decoration-[#CFC8B9] underline-offset-2 hover:decoration-[#181A18]"
              >
                openWakeWord
              </a>{' '}
              (Apache-2.0)
            </span>
            <span>MIT License</span>
          </div>
        </div>
      </footer>
    </div>
  );
}

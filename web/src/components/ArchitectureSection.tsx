import React, { useState } from 'react';

interface CommandBlockProps {
  id: string;
  label: string;
  command: string;
}

const CommandBlock: React.FC<CommandBlockProps> = ({ id, label, command }) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(command);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback for non-secure contexts
      const ta = document.createElement('textarea');
      ta.value = command;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand('copy');
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1800);
      } finally {
        document.body.removeChild(ta);
      }
    }
  };

  return (
    <div className="border-t border-[#EFECE4] py-3.5 first:border-t-0 first:pt-0 last:pb-0">
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <label htmlFor={id} className="text-[12px] font-semibold text-[#181A18]">
          {label}
        </label>
        <button
          type="button"
          onClick={handleCopy}
          className="min-h-[30px] cursor-pointer rounded-[3px] border border-[#CFC8B9] bg-[#FFFFFF] px-2.5 text-[11px] font-semibold text-[#181A18] transition-colors hover:border-[#181A18]"
          aria-live="polite"
        >
          {copied ? 'Copied' : 'Copy'}
        </button>
      </div>
      <pre
        id={id}
        className="overflow-x-auto whitespace-pre-wrap break-words rounded-[4px] border border-[#E2DDD2] bg-[#FBF9F5] px-3 py-2.5 font-mono text-[12px] leading-relaxed text-[#181A18]"
      >
        <code>{command}</code>
      </pre>
    </div>
  );
};

export const ArchitectureSection: React.FC = () => {
  return (
    <section
      id="architecture"
      aria-labelledby="architecture-heading"
      className="border-t border-[#E2DDD2] py-16 sm:py-20"
    >
      <div className="mx-auto max-w-6xl px-4 sm:px-6 lg:px-8">
        <div className="grid gap-10 lg:grid-cols-12 lg:gap-12">
          {/* Left column: GroupNorm design rationale + SVG block diagram */}
          <div className="lg:col-span-7">
            <h2
              id="architecture-heading"
              className="text-[26px] font-bold tracking-[-0.025em] text-[#181A18] sm:text-[32px]"
            >
              Why GroupNorm instead of BatchNorm1d
            </h2>
            <p className="mt-3 text-[15px] leading-relaxed text-[#52554F]">
              Under openWakeWord&apos;s imbalanced batches (1,024 ACAV100M negatives, 50 adversarial
              negatives, 50 positives), roughly 95.5% of each mini-batch is negative. With{' '}
              <code className="font-mono text-[13px] text-[#181A18]">BatchNorm1d</code>, running
              mean and variance skew toward dominant negative frames and away from sparse positive
              speech, while <code className="font-mono text-[13px] text-[#181A18]">dropout=0.2</code>{' '}
              further underfits a 23.7K-param network. Using{' '}
              <code className="font-mono text-[13px] text-[#181A18]">GroupNorm(1, C)</code> with{' '}
              <code className="font-mono text-[13px] text-[#181A18]">dropout=0.0</code> avoids
              batch-stat drift completely and removes integer tracking buffers during checkpoint
              averaging.
            </p>

            {/* Clean Editorial SVG Block Diagram */}
            <div className="mt-6 rounded-[6px] border border-[#E2DDD2] bg-[#FFFFFF] p-4 sm:p-5">
              <div className="mb-3 flex items-center justify-between text-[12px]">
                <span className="font-semibold text-[#181A18]">
                  TCNWakeWordClassifier block pipeline
                </span>
                <span className="font-mono text-[11px] text-[#52554F] tabular-nums">
                  23,681 params / 101.3 KB
                </span>
              </div>
              <svg
                viewBox="0 0 680 120"
                className="block w-full"
                role="img"
                aria-label="Architecture block diagram: Input 16 by 96 speech embeddings to Conv1d projection 64 channels, three dilated depthwise-separable conv blocks with dilation 1, 2, 4, concatenated global max and average pooling, linear head with sigmoid output 1"
              >
                <defs>
                  <marker
                    id="arrow-ink"
                    viewBox="0 0 8 8"
                    refX="7"
                    refY="4"
                    markerWidth="6"
                    markerHeight="6"
                    orient="auto"
                  >
                    <path d="M0 1 L7 4 L0 7 Z" fill="#52554F" />
                  </marker>
                </defs>

                {/* Input */}
                <rect x="6" y="28" width="76" height="58" rx="3" fill="#F7F5F0" stroke="#CFC8B9" strokeWidth="1" />
                <text x="44" y="51" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#181A18">
                  Input
                </text>
                <text
                  x="44"
                  y="68"
                  textAnchor="middle"
                  fontSize="9.5"
                  fill="#52554F"
                  style={{ fontFamily: '"IBM Plex Mono", monospace' }}
                >
                  [B,16,96]
                </text>

                <line x1="82" y1="57" x2="98" y2="57" stroke="#52554F" strokeWidth="1.2" markerEnd="url(#arrow-ink)" />

                {/* Proj */}
                <rect x="102" y="28" width="78" height="58" rx="3" fill="#FFFFFF" stroke="#181A18" strokeWidth="1" />
                <text x="141" y="48" textAnchor="middle" fontSize="10" fontWeight="700" fill="#181A18">
                  Conv1d k=1
                </text>
                <text x="141" y="62" textAnchor="middle" fontSize="9" fill="#52554F">
                  96 to 64
                </text>
                <text x="141" y="75" textAnchor="middle" fontSize="8.5" fill="#AB3D1E" fontWeight="600">
                  GN + SiLU
                </text>

                <line x1="180" y1="57" x2="196" y2="57" stroke="#52554F" strokeWidth="1.2" markerEnd="url(#arrow-ink)" />

                {/* DSConv d=1 */}
                <rect x="200" y="22" width="74" height="70" rx="3" fill="#FBF0EC" stroke="#C84B28" strokeWidth="1.2" />
                <text x="237" y="44" textAnchor="middle" fontSize="10" fontWeight="700" fill="#181A18">
                  DSConv
                </text>
                <text
                  x="237"
                  y="59"
                  textAnchor="middle"
                  fontSize="9.5"
                  fontWeight="600"
                  fill="#AB3D1E"
                  style={{ fontFamily: '"IBM Plex Mono", monospace' }}
                >
                  d=1, k=3
                </text>
                <text x="237" y="74" textAnchor="middle" fontSize="8.2" fill="#52554F">
                  GN + SiLU + res
                </text>

                <line x1="274" y1="57" x2="288" y2="57" stroke="#52554F" strokeWidth="1.2" markerEnd="url(#arrow-ink)" />

                {/* DSConv d=2 */}
                <rect x="292" y="22" width="74" height="70" rx="3" fill="#FBF0EC" stroke="#C84B28" strokeWidth="1.2" />
                <text x="329" y="44" textAnchor="middle" fontSize="10" fontWeight="700" fill="#181A18">
                  DSConv
                </text>
                <text
                  x="329"
                  y="59"
                  textAnchor="middle"
                  fontSize="9.5"
                  fontWeight="600"
                  fill="#AB3D1E"
                  style={{ fontFamily: '"IBM Plex Mono", monospace' }}
                >
                  d=2, k=3
                </text>
                <text x="329" y="74" textAnchor="middle" fontSize="8.2" fill="#52554F">
                  GN + SiLU + res
                </text>

                <line x1="366" y1="57" x2="380" y2="57" stroke="#52554F" strokeWidth="1.2" markerEnd="url(#arrow-ink)" />

                {/* DSConv d=4 */}
                <rect x="384" y="22" width="74" height="70" rx="3" fill="#FBF0EC" stroke="#C84B28" strokeWidth="1.2" />
                <text x="421" y="44" textAnchor="middle" fontSize="10" fontWeight="700" fill="#181A18">
                  DSConv
                </text>
                <text
                  x="421"
                  y="59"
                  textAnchor="middle"
                  fontSize="9.5"
                  fontWeight="600"
                  fill="#AB3D1E"
                  style={{ fontFamily: '"IBM Plex Mono", monospace' }}
                >
                  d=4, k=3
                </text>
                <text x="421" y="74" textAnchor="middle" fontSize="8.2" fill="#52554F">
                  GN + SiLU + res
                </text>

                <line x1="458" y1="57" x2="474" y2="57" stroke="#52554F" strokeWidth="1.2" markerEnd="url(#arrow-ink)" />

                {/* Pool */}
                <rect x="478" y="28" width="84" height="58" rx="3" fill="#FFFFFF" stroke="#181A18" strokeWidth="1" />
                <text x="520" y="49" textAnchor="middle" fontSize="9.8" fontWeight="700" fill="#181A18">
                  Max + Avg
                </text>
                <text x="520" y="63" textAnchor="middle" fontSize="9" fill="#52554F">
                  Time pool
                </text>
                <text
                  x="520"
                  y="76"
                  textAnchor="middle"
                  fontSize="8.5"
                  fill="#52554F"
                  style={{ fontFamily: '"IBM Plex Mono", monospace' }}
                >
                  dim=128
                </text>

                <line x1="562" y1="57" x2="578" y2="57" stroke="#52554F" strokeWidth="1.2" markerEnd="url(#arrow-ink)" />

                {/* Head */}
                <rect x="582" y="28" width="90" height="58" rx="3" fill="#181A18" />
                <text x="627" y="49" textAnchor="middle" fontSize="9.8" fontWeight="700" fill="#FFFFFF">
                  Linear+Sig
                </text>
                <text x="627" y="63" textAnchor="middle" fontSize="8.8" fill="#E2DDD2">
                  128 to 32 to 1
                </text>
                <text
                  x="627"
                  y="76"
                  textAnchor="middle"
                  fontSize="9"
                  fill="#F7F5F0"
                  style={{ fontFamily: '"IBM Plex Mono", monospace' }}
                >
                  [B,1]
                </text>

                {/* Receptive field note */}
                <text x="329" y="109" textAnchor="middle" fontSize="10" fill="#52554F">
                  Dilated stack spans 15 frames (1.20 s) at 80 ms hop with zero dropout
                </text>
              </svg>
            </div>
          </div>

          {/* Right column: ONNX contract + Quick start copy commands */}
          <div id="reproduce" className="lg:col-span-5">
            <h2 className="text-[22px] font-bold tracking-[-0.02em] text-[#181A18]">
              ONNX contract &amp; quick start
            </h2>
            <p className="mt-2 text-[14px] leading-relaxed text-[#52554F]">
              Drop-in replacement for openWakeWord heads. Runs identically in Python ONNX Runtime
              and single-threaded WebAssembly (no COOP/COEP headers required).
            </p>

            {/* Tensor Contract Table */}
            <div className="mt-5 overflow-hidden rounded-[6px] border border-[#E2DDD2] bg-[#FFFFFF]">
              <table className="w-full border-collapse text-left text-[13px]">
                <tbody className="divide-y divide-[#EFECE4]">
                  <tr>
                    <th className="w-[38%] bg-[#FBF9F5] px-4 py-2.5 text-[12px] font-semibold text-[#52554F]">
                      Opset
                    </th>
                    <td className="px-4 py-2.5 font-mono text-[12px] text-[#181A18]">
                      17 (dynamo=False, folded)
                    </td>
                  </tr>
                  <tr>
                    <th className="bg-[#FBF9F5] px-4 py-2.5 text-[12px] font-semibold text-[#52554F]">
                      input
                    </th>
                    <td className="px-4 py-2.5 font-mono text-[12px] text-[#181A18] tabular-nums">
                      float32 [batch_size, 16, 96]
                    </td>
                  </tr>
                  <tr>
                    <th className="bg-[#FBF9F5] px-4 py-2.5 text-[12px] font-semibold text-[#52554F]">
                      output
                    </th>
                    <td className="px-4 py-2.5 font-mono text-[12px] text-[#181A18] tabular-nums">
                      float32 [batch_size, 1]
                    </td>
                  </tr>
                  <tr>
                    <th className="bg-[#FBF9F5] px-4 py-2.5 text-[12px] font-semibold text-[#52554F]">
                      Model size
                    </th>
                    <td className="px-4 py-2.5 font-mono text-[12px] text-[#181A18] tabular-nums">
                      101.3 KB (23,681 params)
                    </td>
                  </tr>
                  <tr>
                    <th className="bg-[#FBF9F5] px-4 py-2.5 text-[12px] font-semibold text-[#52554F]">
                      CPU latency
                    </th>
                    <td className="px-4 py-2.5 font-mono text-[12px] text-[#181A18] tabular-nums">
                      0.052 ms mean / 0.053 ms p95
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>

            {/* Copy-to-clipboard quick start commands */}
            <div className="mt-6 rounded-[6px] border border-[#E2DDD2] bg-[#FFFFFF] p-4 sm:p-5">
              <CommandBlock
                id="cmd-run"
                label="Run local microphone listener (AGC enabled)"
                command="make run"
              />
              <CommandBlock
                id="cmd-record"
                label="Record 15 real positive clips for fine-tuning"
                command="make record-pos COUNT=15"
              />
              <CommandBlock
                id="cmd-train"
                label="Train and export hai_arbo_tcn_gn.onnx"
                command="python scripts/run_train.py --training_config configs/hai_arbo_tcn_gn.yaml"
              />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};

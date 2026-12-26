import React from 'react';
import { HAI_ARBO_BAR_METRICS, HAI_ARBO_BENCHMARK } from '../data/benchmarks';

export const BenchmarksSection: React.FC = () => {
  const { syntheticVal, valFp, at05FpPerHr, at1FpPerHr, liveSmokeTest } = HAI_ARBO_BENCHMARK;

  return (
    <section
      id="benchmarks"
      aria-labelledby="benchmarks-heading"
      className="border-t border-[#E2DDD2] py-16 sm:py-20"
    >
      <div className="mx-auto max-w-6xl px-4 sm:px-6 lg:px-8">
        <div className="max-w-2xl">
          <h2
            id="benchmarks-heading"
            className="text-[26px] font-bold tracking-[-0.025em] text-[#181A18] sm:text-[32px]"
          >
            Measured benchmarks
          </h2>
          <p className="mt-2 text-[15px] leading-relaxed text-[#52554F]">
            Metrics for <code className="font-mono text-[13px] text-[#181A18]">hai_arbo_tcn_gn.onnx</code>{' '}
            (9-voice Indonesian TTS set: 7 Piper + 2 Edge-TTS), read verbatim from single-thread ONNX
            Runtime CPU evaluation across 300 positive and 300 negative synthetic clips and 10.70
            hours of background audio (481,329 windows from{' '}
            <code className="font-mono text-[13px] text-[#181A18]">validation_set_features.npy</code>).
          </p>
        </div>

        <div className="mt-8 rounded-[6px] border border-[#E2DDD2] bg-[#FFFFFF]">
          {/* Horizontal SVG Bar Chart */}
          <div className="border-b border-[#E2DDD2] px-5 py-6 sm:px-7">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-[15px] font-semibold text-[#181A18]">
                Operating metrics for hai_arbo_tcn_gn.onnx (101.3 KB, 23,681 params, 0.052 ms mean CPU)
              </h3>
              <span className="font-mono text-[11px] text-[#52554F] tabular-nums">
                scale: 0.00 to 1.00
              </span>
            </div>

            <div className="mt-5">
              <svg
                viewBox="0 0 720 190"
                className="block w-full"
                role="img"
                aria-label="Horizontal bar chart of hai_arbo_tcn_gn.onnx metrics: ROC-AUC 0.9911, Precision at 0.5 0.988, F1 at 0.5 0.900, Recall at 1.0 FP/hr 0.873, Recall at 0.5 FP/hr 0.827"
              >
                {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => {
                  const x = 155 + tick * 490;
                  return (
                    <g key={tick}>
                      <line x1={x} y1={10} x2={x} y2={162} stroke="#EFECE4" strokeWidth={1} />
                      <text
                        x={x}
                        y={180}
                        textAnchor="middle"
                        fontSize={10.5}
                        fill="#52554F"
                        style={{ fontFamily: '"IBM Plex Mono", monospace' }}
                      >
                        {tick.toFixed(2)}
                      </text>
                    </g>
                  );
                })}
                {HAI_ARBO_BAR_METRICS.map((item, idx) => {
                  const y = 22 + idx * 29;
                  const barW = Math.max(2, item.value * 490);
                  return (
                    <g key={item.label}>
                      <text
                        x={145}
                        y={y + 11}
                        textAnchor="end"
                        fontSize={12}
                        fill="#181A18"
                        fontWeight={item.isAccent ? 600 : 500}
                      >
                        {item.label}
                      </text>
                      <rect x={155} y={y} width={490} height={16} rx={2} fill="#F7F5F0" />
                      <rect
                        x={155}
                        y={y}
                        width={barW}
                        height={16}
                        rx={2}
                        fill={item.isAccent ? '#C84B28' : '#181A18'}
                      />
                      <text
                        x={655}
                        y={y + 12}
                        fontSize={12}
                        fontWeight={600}
                        fill={item.isAccent ? '#AB3D1E' : '#181A18'}
                        style={{ fontFamily: '"IBM Plex Mono", monospace' }}
                      >
                        {item.detail}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>
          </div>

          {/* Operating-point table */}
          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] border-collapse text-left text-[13px]">
              <thead>
                <tr className="border-b border-[#E2DDD2] bg-[#FBF9F5] text-[11px] font-semibold uppercase tracking-[0.04em] text-[#52554F]">
                  <th className="px-5 py-3">Operating point</th>
                  <th className="px-4 py-3 text-right">Threshold</th>
                  <th className="px-4 py-3 text-right">Syn recall</th>
                  <th className="px-4 py-3 text-right">BG FP/hr</th>
                  <th className="px-4 py-3 text-right">BG FP count</th>
                  <th className="px-5 py-3 text-right">Notes</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#EFECE4] font-mono text-[12.5px] tabular-nums text-[#181A18]">
                <tr>
                  <td className="px-5 py-3 font-sans font-semibold">Default (@0.50)</td>
                  <td className="px-4 py-3 text-right">{syntheticVal.threshold.toFixed(3)}</td>
                  <td className="px-4 py-3 text-right">{syntheticVal.recall.toFixed(3)}</td>
                  <td className="px-4 py-3 text-right">{valFp.fpPerHr.toFixed(2)}</td>
                  <td className="px-4 py-3 text-right">{valFp.fpCount} / 10.70h</td>
                  <td className="px-5 py-3 text-right">
                    FPR {syntheticVal.fpr.toFixed(3)}, Prec {syntheticVal.precision.toFixed(3)}, F1 {syntheticVal.f1.toFixed(3)}
                  </td>
                </tr>
                <tr className="bg-[#FBF0EC]/60">
                  <td className="px-5 py-3 font-sans font-semibold text-[#AB3D1E]">Calibrated 0.5 FP/hr</td>
                  <td className="px-4 py-3 text-right font-semibold text-[#AB3D1E]">
                    {at05FpPerHr.threshold.toFixed(3)}
                  </td>
                  <td className="px-4 py-3 text-right">{at05FpPerHr.synRecall.toFixed(3)}</td>
                  <td className="px-4 py-3 text-right">{at05FpPerHr.bgFpPerHr.toFixed(2)}</td>
                  <td className="px-4 py-3 text-right">{at05FpPerHr.bgFpCount} / 10.70h</td>
                  <td className="px-5 py-3 text-right text-[#52554F]">
                    mean {HAI_ARBO_BENCHMARK.meanMs.toFixed(3)} ms / p95 {HAI_ARBO_BENCHMARK.p95Ms.toFixed(3)} ms
                  </td>
                </tr>
                <tr>
                  <td className="px-5 py-3 font-sans font-semibold">Calibrated 1.0 FP/hr</td>
                  <td className="px-4 py-3 text-right">{at1FpPerHr.threshold.toFixed(3)}</td>
                  <td className="px-4 py-3 text-right">{at1FpPerHr.synRecall.toFixed(3)}</td>
                  <td className="px-4 py-3 text-right">{at1FpPerHr.bgFpPerHr.toFixed(2)}</td>
                  <td className="px-4 py-3 text-right">{at1FpPerHr.bgFpCount} / 10.70h</td>
                  <td className="px-5 py-3 text-right text-[#52554F]">
                    p99 {HAI_ARBO_BENCHMARK.p99Ms.toFixed(3)} ms / {HAI_ARBO_BENCHMARK.sizeKb.toFixed(1)} KB
                  </td>
                </tr>
                <tr>
                  <td className="px-5 py-3 font-sans text-[#52554F]">Synthetic score separation</td>
                  <td className="px-4 py-3 text-right text-[#52554F]">pos / neg</td>
                  <td className="px-4 py-3 text-right">{syntheticVal.meanPosScore.toFixed(3)}</td>
                  <td className="px-4 py-3 text-right">{syntheticVal.meanNegScore.toFixed(3)}</td>
                  <td className="px-4 py-3 text-right text-[#52554F]">ROC-AUC</td>
                  <td className="px-5 py-3 text-right font-semibold">{HAI_ARBO_BENCHMARK.rocAuc.toFixed(4)}</td>
                </tr>
                <tr>
                  <td className="px-5 py-3 font-sans text-[#52554F]">Live USB mic smoke test</td>
                  <td className="px-4 py-3 text-right">0.500</td>
                  <td className="px-4 py-3 text-right">
                    {liveSmokeTest.detected}/{liveSmokeTest.total}
                  </td>
                  <td className="px-4 py-3 text-right text-[#52554F]">silence max</td>
                  <td className="px-4 py-3 text-right">{liveSmokeTest.silenceMaxScore.toFixed(3)}</td>
                  <td className="px-5 py-3 text-right">
                    {liveSmokeTest.minTriggerScore.toFixed(3)} to {liveSmokeTest.maxTriggerScore.toFixed(3)} (peak {liveSmokeTest.peakScore.toFixed(3)})
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* Honest methodology note */}
        <div className="mt-5 border-l-2 border-[#CFC8B9] pl-4 text-[13px] leading-relaxed text-[#52554F]">
          <strong className="font-semibold text-[#181A18]">Evaluation note:</strong>{' '}
          The synthetic validation split contains 300 positive and 300 negative clips for{' '}
          <code className="font-mono text-[12px] text-[#181A18]">hai arbo</code>, mixed with MIT
          room impulse responses and background noise. Background false-positive rates are measured
          over 481,329 sliding windows (10.70 hours) from{' '}
          <code className="font-mono text-[12px] text-[#181A18]">validation_set_features.npy</code>.
          Live USB microphone smoke test on{' '}
          <code className="font-mono text-[12px] text-[#181A18]">hai_arbo_tcn_gn.onnx</code>:
          7/7 spoken triggers detected (0.503 to 0.868, peak 0.983) and 0.001 max score on silence.
          Multi-speaker real-world field evaluation is pending.
        </div>
      </div>
    </section>
  );
};

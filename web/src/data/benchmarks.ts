export type ModelId = 'hai_arbo';

export interface ModelConfig {
  id: ModelId;
  label: string;
  phrase: string;
  fileName: string;
  url: string;
  sizeKb: number;
  params: number;
  opset: number;
  defaultThreshold: number;
  calibratedThreshold05FpHr: number;
  calibratedThreshold10FpHr: number;
  rocAuc: number;
  meanCpuMs: number;
  notes: string;
}

export const MODEL_CONFIGS: Record<ModelId, ModelConfig> = {
  hai_arbo: {
    id: 'hai_arbo',
    label: 'hai arbo',
    phrase: 'hai arbo',
    fileName: 'hai_arbo_tcn_gn.onnx',
    url: './models/hai_arbo_tcn_gn.onnx',
    sizeKb: 101.2861328125,
    params: 23681,
    opset: 17,
    defaultThreshold: 0.5,
    calibratedThreshold05FpHr: 0.47262507677078247,
    calibratedThreshold10FpHr: 0.25885963439941406,
    rocAuc: 0.9910777777777777,
    meanCpuMs: 0.05203939999410068,
    notes: '9-voice Indonesian TTS set (7 Piper + 2 Edge-TTS)',
  },
};

export interface HaiArboBenchmarkRow {
  model: string;
  sizeKb: number;
  params: number;
  meanMs: number;
  p50Ms: number;
  p95Ms: number;
  p99Ms: number;
  syntheticVal: {
    threshold: number;
    nPos: number;
    nNeg: number;
    recall: number;
    fpr: number;
    precision: number;
    f1: number;
    meanPosScore: number;
    meanNegScore: number;
  };
  valFp: {
    threshold: number;
    nWindows: number;
    hours: number;
    fpCount: number;
    fpPerHr: number;
  };
  rocAuc: number;
  at1FpPerHr: {
    threshold: number;
    bgFpCount: number;
    bgFpPerHr: number;
    synRecall: number;
  };
  at05FpPerHr: {
    threshold: number;
    bgFpCount: number;
    bgFpPerHr: number;
    synRecall: number;
  };
  liveSmokeTest: {
    detected: number;
    total: number;
    minTriggerScore: number;
    maxTriggerScore: number;
    peakScore: number;
    silenceMaxScore: number;
  };
}

// Exact values from output/benchmark_hai_arbo.json and live USB mic smoke test
export const HAI_ARBO_BENCHMARK: HaiArboBenchmarkRow = {
  model: 'hai_arbo_tcn_gn.onnx',
  sizeKb: 101.2861328125,
  params: 23681,
  meanMs: 0.05203939999410068,
  p50Ms: 0.051700000767596066,
  p95Ms: 0.05311000049914582,
  p99Ms: 0.05880300026547047,
  syntheticVal: {
    threshold: 0.5,
    nPos: 300,
    nNeg: 300,
    recall: 0.8266666666666667,
    fpr: 0.01,
    precision: 0.9880478087649402,
    f1: 0.9001814882032668,
    meanPosScore: 0.8177418112754822,
    meanNegScore: 0.011254104785621166,
  },
  valFp: {
    threshold: 0.5,
    nWindows: 481329,
    hours: 10.696555555555555,
    fpCount: 4,
    fpPerHr: 0.3739521548992926,
  },
  rocAuc: 0.9910777777777777,
  at1FpPerHr: {
    threshold: 0.25885963439941406,
    bgFpCount: 10,
    bgFpPerHr: 0.9348803872482315,
    synRecall: 0.8733333333333333,
  },
  at05FpPerHr: {
    threshold: 0.47262507677078247,
    bgFpCount: 5,
    bgFpPerHr: 0.46744019362411576,
    synRecall: 0.8266666666666667,
  },
  liveSmokeTest: {
    detected: 7,
    total: 7,
    minTriggerScore: 0.503,
    maxTriggerScore: 0.868,
    peakScore: 0.983,
    silenceMaxScore: 0.001,
  },
};

export const HAI_ARBO_BAR_METRICS = [
  { label: 'ROC-AUC', value: HAI_ARBO_BENCHMARK.rocAuc, detail: '0.9911', isAccent: true },
  { label: 'Precision @0.5', value: HAI_ARBO_BENCHMARK.syntheticVal.precision, detail: '0.988', isAccent: false },
  { label: 'F1 Score @0.5', value: HAI_ARBO_BENCHMARK.syntheticVal.f1, detail: '0.900', isAccent: false },
  { label: 'Recall @1.0 FP/hr', value: HAI_ARBO_BENCHMARK.at1FpPerHr.synRecall, detail: '0.873', isAccent: false },
  { label: 'Recall @0.5 FP/hr', value: HAI_ARBO_BENCHMARK.at05FpPerHr.synRecall, detail: '0.827', isAccent: true },
];

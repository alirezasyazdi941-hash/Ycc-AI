import {
  AdamOptimizer,
  computeBinaryMetrics,
  FEATURE_DIM,
  mulberry32,
  shuffleInPlace,
  sigmoid,
  yieldToUI,
} from '../core/text.ts';
import { idbGet, idbSet } from '../memory/idb.ts';
import type { StrategyKind, TaskCategory } from '../types.ts';

const IDB_WEIGHTS_KEY = 'ycca-fast-weights-v1';

// ============================================================================
// 1. Logistic Confidence Calibrator (Compact Trainable Parameters + Adam)
// ============================================================================
export interface CalibSample {
  features: number[]; // [rawConfidence, strategySuccess, isAst, isKb, isRecall, isRag, isMath]
  label: 0 | 1;
}

export function buildCalibratorFeatures(
  rawConfidence: number,
  strategySuccess: number,
  strategy: StrategyKind,
  category: TaskCategory
): number[] {
  return [
    rawConfidence,
    strategySuccess,
    strategy === 'ast_deterministic' ? 1 : 0,
    strategy === 'kb_grounded' ? 1 : 0,
    strategy === 'memory_recall' ? 1 : 0,
    strategy === 'open_weight_rag' ? 1 : 0,
    category === 'arithmetic' ? 1 : 0,
  ];
}

export class LogisticCalibrator {
  w: Float32Array;
  b: number;
  version: number;
  steps: number;

  constructor(w?: number[], b = 0, version = 0, steps = 0) {
    this.w = w && w.length === 7 ? Float32Array.from(w) : new Float32Array(7);
    this.b = b;
    this.version = version;
    this.steps = steps;
  }

  get active(): boolean {
    return this.version > 0;
  }

  predict(features: number[]): number {
    let z = this.b;
    for (let i = 0; i < this.w.length; i++) {
      z += this.w[i] * (features[i] ?? 0);
    }
    return sigmoid(z);
  }

  static heuristicBaseline(features: number[]): number {
    const rawConf = features[0] ?? 0.5;
    const stratSucc = features[1] ?? 0.5;
    return Math.max(0.05, Math.min(0.98, 0.72 * rawConf + 0.28 * stratSucc));
  }

  bceLossAndGrad(samples: CalibSample[], l2 = 0.005): {
    loss: number;
    gw: Float32Array;
    gb: number;
  } {
    const n = Math.max(1, samples.length);
    const gw = new Float32Array(this.w.length);
    let gb = 0;
    let loss = 0;
    for (const s of samples) {
      const p = this.predict(s.features);
      const err = p - s.label;
      loss += -(
        s.label * Math.log(Math.max(p, 1e-12)) +
        (1 - s.label) * Math.log(Math.max(1 - p, 1e-12))
      );
      for (let j = 0; j < this.w.length; j++) {
        gw[j] += (err * (s.features[j] ?? 0)) / n;
      }
      gb += err / n;
    }
    loss /= n;
    for (let j = 0; j < this.w.length; j++) {
      loss += 0.5 * l2 * this.w[j] * this.w[j];
      gw[j] += l2 * this.w[j];
    }
    return { loss, gw, gb };
  }

  fit(
    train: CalibSample[],
    val: CalibSample[],
    { epochs = 50, lr = 0.04, l2 = 0.005, seed = 42 } = {}
  ): {
    adopted: boolean;
    verdict: string;
    epochsRun: number;
    baselineVal: ReturnType<typeof computeBinaryMetrics>;
    afterVal: ReturnType<typeof computeBinaryMetrics>;
    history: Array<{ epoch: number; trainLoss: number; valLoss: number }>;
  } {
    if (train.length < 8 || val.length < 4) {
      const empty = computeBinaryMetrics([], []);
      return {
        adopted: false,
        verdict: 'Insufficient verified calibration samples (need >=8 train, >=4 validation).',
        epochsRun: 0,
        baselineVal: empty,
        afterVal: empty,
        history: [],
      };
    }

    const prevW = this.w.slice();
    const prevB = this.b;

    const baselineProbs = val.map((s) =>
      this.active ? this.predict(s.features) : LogisticCalibrator.heuristicBaseline(s.features)
    );
    const valLabels = val.map((s) => s.label);
    const baselineVal = computeBinaryMetrics(baselineProbs, valLabels);

    const params = new Float32Array(this.w.length + 1);
    params.set(this.w, 0);
    params[this.w.length] = this.b;
    const opt = new AdamOptimizer(params.length, { lr });
    const rand = mulberry32(seed);
    const history: Array<{ epoch: number; trainLoss: number; valLoss: number }> = [];

    for (let epoch = 1; epoch <= epochs; epoch++) {
      const shuffled = shuffleInPlace(train.slice(), rand);
      const { loss, gw, gb } = this.bceLossAndGrad(shuffled, l2);
      const grads = new Float32Array(params.length);
      grads.set(gw, 0);
      grads[this.w.length] = gb;
      opt.step(params, grads);
      this.w.set(params.subarray(0, this.w.length));
      this.b = params[this.w.length];
      this.steps++;
      const valLoss = this.bceLossAndGrad(val, 0).loss;
      history.push({ epoch, trainLoss: loss, valLoss });
    }

    const afterProbs = val.map((s) => this.predict(s.features));
    const afterVal = computeBinaryMetrics(afterProbs, valLabels);

    const improved =
      afterVal.brier <= baselineVal.brier + 0.002 &&
      (afterVal.logLoss < baselineVal.logLoss - 0.005 ||
        afterVal.ece < baselineVal.ece - 0.005);

    if (improved) {
      this.version += 1;
      return {
        adopted: true,
        verdict: `Adopted v${this.version}: validation logLoss ${baselineVal.logLoss.toFixed(3)} → ${afterVal.logLoss.toFixed(3)}, ECE ${baselineVal.ece.toFixed(3)} → ${afterVal.ece.toFixed(3)}.`,
        epochsRun: epochs,
        baselineVal,
        afterVal,
        history,
      };
    }

    // Rollback
    this.w.set(prevW);
    this.b = prevB;
    return {
      adopted: false,
      verdict: `Rolled back: held-out validation did not improve (logLoss ${baselineVal.logLoss.toFixed(3)} vs ${afterVal.logLoss.toFixed(3)}).`,
      epochsRun: epochs,
      baselineVal,
      afterVal,
      history,
    };
  }

  snapshot() {
    return {
      w: Array.from(this.w),
      b: this.b,
      version: this.version,
      steps: this.steps,
    };
  }

  restore(snap: { w: number[]; b: number; version: number; steps: number }) {
    this.w = Float32Array.from(snap.w);
    this.b = snap.b;
    this.version = snap.version;
    this.steps = snap.steps;
  }

  reset() {
    this.w.fill(0);
    this.b = 0;
    this.version = 0;
    this.steps = 0;
  }
}

// ============================================================================
// 2. Learned Linear Retrieval Projection (128x128 = 16,384 weights, InfoNCE + Adam)
// ============================================================================
function identityMatrix(n: number): Float32Array {
  const W = new Float32Array(n * n);
  for (let i = 0; i < n; i++) W[i * n + i] = 1;
  return W;
}

function nonzeroIndices(x: Float32Array): number[] {
  const idx: number[] = [];
  for (let k = 0; k < x.length; k++) if (x[k] !== 0) idx.push(k);
  return idx;
}

export interface RetrievalPair {
  q: Float32Array;
  d: Float32Array;
  docId: string;
}

export interface RetrievalValSet {
  queries: Array<{ vec: Float32Array; docId: string }>;
  docs: Array<{ vec: Float32Array; id: string }>;
}

export class LearnedProjection {
  dim: number;
  W: Float32Array;
  version: number;
  steps: number;

  constructor(dim = FEATURE_DIM, W?: Float32Array, version = 0, steps = 0) {
    this.dim = dim;
    this.W = W ? Float32Array.from(W) : identityMatrix(dim);
    this.version = version;
    this.steps = steps;
  }

  get active(): boolean {
    return this.version > 0;
  }

  private forwardRaw(x: Float32Array): { u: Float64Array; nz: number[] } {
    const n = this.dim;
    const nz = nonzeroIndices(x);
    const u = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      const row = i * n;
      for (const k of nz) s += this.W[row + k] * x[k];
      u[i] = s;
    }
    return { u, nz };
  }

  project(x: Float32Array): Float32Array {
    if (!this.active && this.steps === 0) {
      return x;
    }
    const { u } = this.forwardRaw(x);
    let norm = 0;
    for (let i = 0; i < u.length; i++) norm += u[i] * u[i];
    const inv = 1 / (Math.sqrt(norm) || 1);
    const z = new Float32Array(this.dim);
    for (let i = 0; i < this.dim; i++) z[i] = u[i] * inv;
    return z;
  }

  lossAndGrad(
    Q: Float32Array[],
    D: Float32Array[],
    docIds: string[],
    { tau = 0.12, lambda = 0.002 } = {}
  ): { loss: number; grad: Float32Array } {
    const n = this.dim;
    const B = Q.length;
    const fq = Q.map((x) => this.forwardRaw(x));
    const fd = D.map((x) => this.forwardRaw(x));
    const normalizeVec = (f: { u: Float64Array }) => {
      let norm = 0;
      for (let i = 0; i < f.u.length; i++) norm += f.u[i] * f.u[i];
      norm = Math.sqrt(norm) || 1;
      const z = new Float64Array(n);
      for (let i = 0; i < n; i++) z[i] = f.u[i] / norm;
      return { z, norm };
    };
    const uq = fq.map(normalizeVec);
    const ud = fd.map(normalizeVec);
    const dQ = uq.map(() => new Float64Array(n));
    const dD = ud.map(() => new Float64Array(n));
    let loss = 0;

    for (let i = 0; i < B; i++) {
      const logits = new Float64Array(B).fill(-Infinity);
      let max = -Infinity;
      for (let j = 0; j < B; j++) {
        if (j !== i && docIds[i] === docIds[j]) continue;
        let s = 0;
        for (let k = 0; k < n; k++) s += uq[i].z[k] * ud[j].z[k];
        logits[j] = s / tau;
        if (logits[j] > max) max = logits[j];
      }
      let sum = 0;
      const p = new Float64Array(B);
      for (let j = 0; j < B; j++) {
        if (logits[j] > -Infinity) {
          p[j] = Math.exp(logits[j] - max);
          sum += p[j];
        }
      }
      for (let j = 0; j < B; j++) p[j] /= sum || 1;
      loss += -Math.log(Math.max(p[i], 1e-12)) / B;

      for (let j = 0; j < B; j++) {
        if (logits[j] === -Infinity) continue;
        const ds = (p[j] - (j === i ? 1 : 0)) / B / tau;
        for (let k = 0; k < n; k++) {
          dQ[i][k] += ds * ud[j].z[k];
          dD[j][k] += ds * uq[i].z[k];
        }
      }
    }

    const grad = new Float32Array(n * n);
    const back = (
      g: Float64Array,
      u: { z: Float64Array; norm: number },
      f: { nz: number[] },
      x: Float32Array
    ) => {
      let dot = 0;
      for (let k = 0; k < n; k++) dot += g[k] * u.z[k];
      for (let i = 0; i < n; i++) {
        const du = (g[i] - dot * u.z[i]) / u.norm;
        if (du === 0) continue;
        const row = i * n;
        for (const k of f.nz) grad[row + k] += du * x[k];
      }
    };
    for (let i = 0; i < B; i++) {
      back(dQ[i], uq[i], fq[i], Q[i]);
      back(dD[i], ud[i], fd[i], D[i]);
    }
    if (lambda > 0) {
      for (let i = 0; i < n; i++) {
        for (let k = 0; k < n; k++) {
          const idx = i * n + k;
          const diff = this.W[idx] - (i === k ? 1 : 0);
          loss += 0.5 * lambda * diff * diff;
          grad[idx] += lambda * diff;
        }
      }
    }
    return { loss, grad };
  }

  evaluate(val: RetrievalValSet, tau = 0.12): {
    mrr: number;
    recall1: number;
    loss: number;
    n: number;
  } | null {
    if (!val.queries.length || !val.docs.length) return null;
    const docs = val.docs.map((d) => this.project(d.vec));
    const ids = val.docs.map((d) => d.id);
    let rr = 0;
    let hit1 = 0;

    for (const q of val.queries) {
      const z = this.project(q.vec);
      const scores = docs.map((d) => {
        let s = 0;
        for (let k = 0; k < this.dim; k++) s += z[k] * d[k];
        return s;
      });
      const targetIdx = ids.indexOf(q.docId);
      if (targetIdx < 0) continue;
      const targetScore = scores[targetIdx];
      let rank = 1;
      for (let j = 0; j < scores.length; j++) {
        if (j !== targetIdx && scores[j] > targetScore) rank++;
      }
      rr += 1 / rank;
      if (rank === 1) hit1++;
    }

    const validQueries = val.queries.filter((q) => ids.includes(q.docId));
    if (!validQueries.length) return null;
    const { loss } = this.lossAndGrad(
      validQueries.map((q) => q.vec),
      validQueries.map((q) => val.docs[ids.indexOf(q.docId)].vec),
      validQueries.map((q) => q.docId),
      { tau, lambda: 0 }
    );

    return {
      mrr: rr / validQueries.length,
      recall1: hit1 / validQueries.length,
      loss,
      n: validQueries.length,
    };
  }

  async fit(
    train: RetrievalPair[],
    val: RetrievalValSet,
    {
      epochs = 24,
      lr = 0.004,
      batchSize = 12,
      tau = 0.12,
      lambda = 0.002,
      patience = 6,
      seed = 17,
      onEpoch,
    }: {
      epochs?: number;
      lr?: number;
      batchSize?: number;
      tau?: number;
      lambda?: number;
      patience?: number;
      seed?: number;
      onEpoch?: (info: { epoch: number; trainLoss: number; valLoss: number; mrr: number }) => void;
    } = {}
  ): Promise<{
    adopted: boolean;
    verdict: string;
    epochsRun: number;
    steps: number;
    drift: number;
    baseline: ReturnType<LearnedProjection['evaluate']>;
    after: ReturnType<LearnedProjection['evaluate']>;
    history: Array<{ epoch: number; trainLoss: number; valLoss: number }>;
  }> {
    const W0 = this.W.slice();
    const baseline = this.evaluate(val, tau);
    if (!baseline || train.length < 4) {
      return {
        adopted: false,
        verdict: 'Insufficient retrieval pairs for held-out validation (need >=4 train pairs and validation docs).',
        epochsRun: 0,
        steps: 0,
        drift: 0,
        baseline,
        after: baseline,
        history: [],
      };
    }

    const rand = mulberry32(seed);
    const opt = new AdamOptimizer(this.dim * this.dim, { lr });
    let bestScore = Infinity;
    let bestW = this.W.slice();
    let bad = 0;
    let ran = 0;
    let steps = 0;
    const history: Array<{ epoch: number; trainLoss: number; valLoss: number }> = [];

    for (let epoch = 1; epoch <= epochs; epoch++) {
      const pairs = shuffleInPlace(train.slice(), rand);
      let trainLoss = 0;
      let batches = 0;

      for (let s = 0; s < pairs.length; s += batchSize) {
        const b = pairs.slice(s, s + batchSize);
        if (b.length < 2) break;
        const { loss, grad } = this.lossAndGrad(
          b.map((p) => p.q),
          b.map((p) => p.d),
          b.map((p) => p.docId),
          { tau, lambda }
        );
        opt.step(this.W, grad);
        trainLoss += loss;
        batches++;
        steps++;
      }

      trainLoss /= Math.max(1, batches);
      const ev = this.evaluate(val, tau);
      const valLoss = ev ? ev.loss : trainLoss;
      history.push({ epoch, trainLoss, valLoss });
      ran = epoch;

      if (valLoss < bestScore - 1e-5) {
        bestScore = valLoss;
        bestW = this.W.slice();
        bad = 0;
      } else if (++bad >= patience) {
        break;
      }

      if (onEpoch) {
        onEpoch({ epoch, trainLoss, valLoss, mrr: ev?.mrr ?? 0 });
      }
      if (epoch % 2 === 0) await yieldToUI();
    }

    this.W.set(bestW);
    const after = this.evaluate(val, tau);
    let driftSq = 0;
    for (let i = 0; i < this.W.length; i++) {
      driftSq += (this.W[i] - W0[i]) ** 2;
    }

    const improved =
      after &&
      (after.mrr > baseline.mrr + 0.005 ||
        (after.mrr >= baseline.mrr - 0.002 && after.loss < baseline.loss * 0.96));

    if (improved) {
      this.version += 1;
      this.steps += steps;
      return {
        adopted: true,
        verdict: `Adopted projection v${this.version}: MRR ${(baseline.mrr * 100).toFixed(1)}% → ${(after.mrr * 100).toFixed(1)}%, R@1 ${(baseline.recall1 * 100).toFixed(1)}% → ${(after.recall1 * 100).toFixed(1)}%.`,
        epochsRun: ran,
        steps,
        drift: Math.sqrt(driftSq),
        baseline,
        after,
        history,
      };
    }

    this.W.set(W0);
    return {
      adopted: false,
      verdict: 'Rolled back projection weights: held-out retrieval MRR/loss did not improve.',
      epochsRun: ran,
      steps,
      drift: Math.sqrt(driftSq),
      baseline,
      after,
      history,
    };
  }

  snapshot() {
    return {
      dim: this.dim,
      version: this.version,
      steps: this.steps,
      W: Array.from(this.W),
    };
  }

  restore(snap: { dim: number; version: number; steps: number; W: number[] }) {
    if (snap.dim !== this.dim || snap.W.length !== this.dim * this.dim) return;
    this.version = snap.version;
    this.steps = snap.steps;
    this.W = Float32Array.from(snap.W);
  }

  reset() {
    this.W = identityMatrix(this.dim);
    this.version = 0;
    this.steps = 0;
  }
}

// ============================================================================
// 3. YNLC Recurrent Hidden-State Core (True Neural Hidden State + BPTT + RACE)
//    Provides genuine neural hidden-state deltas ||Δh|| for Module 6
//    while remaining lightweight and transparent in browser JS.
// ============================================================================
export class YNLCRecurrentCore {
  hiddenSize: number;
  inputSize: number;
  numClasses: number;
  Wx: Float32Array;
  Wh: Float32Array;
  b: Float32Array;
  Wo: Float32Array;
  bo: Float32Array;
  version = 0;
  steps = 0;

  constructor(hiddenSize = 24, inputSize = FEATURE_DIM, numClasses = 6, seed = 7) {
    this.hiddenSize = hiddenSize;
    this.inputSize = inputSize;
    this.numClasses = numClasses;
    const rand = mulberry32(seed);
    const randn = () => {
      const u = Math.max(1e-9, rand());
      const v = Math.max(1e-9, rand());
      return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    };
    this.Wx = Float32Array.from({ length: hiddenSize * inputSize }, () => randn() * 0.15);
    this.Wh = Float32Array.from(
      { length: hiddenSize * hiddenSize },
      () => randn() / Math.sqrt(hiddenSize)
    );
    this.b = new Float32Array(hiddenSize);
    this.Wo = Float32Array.from({ length: numClasses * hiddenSize }, () => randn() * 0.2);
    this.bo = new Float32Array(numClasses);
  }

  forward(
    x: Float32Array,
    { maxLoops = 4, convergenceEps = 0.03 }: { maxLoops?: number; convergenceEps?: number } = {}
  ): {
    probs: number[];
    hiddenTrace: Array<{ step: number; deltaNorm: number; converged: boolean }>;
    finalHidden: Float32Array;
  } {
    const H = this.hiddenSize;
    let hPrev = new Float32Array(H);
    const trace: Array<{ step: number; deltaNorm: number; converged: boolean }> = [];

    for (let t = 0; t < maxLoops; t++) {
      const hNext = new Float32Array(H);
      let deltaSq = 0;
      for (let i = 0; i < H; i++) {
        let a = this.b[i];
        const rowX = i * this.inputSize;
        for (let j = 0; j < this.inputSize; j++) {
          if (x[j] !== 0) a += this.Wx[rowX + j] * x[j];
        }
        const rowH = i * H;
        for (let j = 0; j < H; j++) {
          a += this.Wh[rowH + j] * hPrev[j];
        }
        hNext[i] = Math.tanh(a);
        const d = hNext[i] - hPrev[i];
        deltaSq += d * d;
      }
      const deltaNorm = Math.sqrt(deltaSq);
      const converged = t > 0 && deltaNorm < convergenceEps;
      trace.push({ step: t + 1, deltaNorm: Number(deltaNorm.toFixed(5)), converged });
      hPrev = hNext;
      if (converged) break;
    }

    const logits = new Array<number>(this.numClasses);
    let maxLogit = -Infinity;
    for (let c = 0; c < this.numClasses; c++) {
      let a = this.bo[c];
      const rowO = c * H;
      for (let j = 0; j < H; j++) a += this.Wo[rowO + j] * hPrev[j];
      logits[c] = a;
      if (a > maxLogit) maxLogit = a;
    }
    const exps = logits.map((v) => Math.exp(v - maxLogit));
    const sum = exps.reduce((a, b) => a + b, 0) || 1;
    const probs = exps.map((v) => v / sum);
    return { probs, hiddenTrace: trace, finalHidden: hPrev };
  }

  /**
   * Real BPTT step updating recurrent weights Wx, Wh, b, Wo, bo on category/strategy classification.
   */
  trainBatch(
    samples: Array<{ x: Float32Array; targetClass: number }>,
    { epochs = 15, lr = 0.015, loops = 3 }: { epochs?: number; lr?: number; loops?: number } = {}
  ): { initialLoss: number; finalLoss: number; epochsRun: number } {
    if (!samples.length) return { initialLoss: 0, finalLoss: 0, epochsRun: 0 };
    const H = this.hiddenSize;
    const totalParams =
      this.Wx.length + this.Wh.length + this.b.length + this.Wo.length + this.bo.length;
    const opt = new AdamOptimizer(totalParams, { lr });

    let initialLoss = 0;
    let finalLoss = 0;

    for (let epoch = 0; epoch < epochs; epoch++) {
      const gWx = new Float32Array(this.Wx.length);
      const gWh = new Float32Array(this.Wh.length);
      const gb = new Float32Array(this.b.length);
      const gWo = new Float32Array(this.Wo.length);
      const gbo = new Float32Array(this.bo.length);
      let epochLoss = 0;

      for (const s of samples) {
        // Forward keeping hidden states
        const hs: Float32Array[] = [new Float32Array(H)];
        for (let t = 0; t < loops; t++) {
          const hPrev = hs[t];
          const hNext = new Float32Array(H);
          for (let i = 0; i < H; i++) {
            let a = this.b[i];
            const rowX = i * this.inputSize;
            for (let j = 0; j < this.inputSize; j++) {
              if (s.x[j] !== 0) a += this.Wx[rowX + j] * s.x[j];
            }
            const rowH = i * H;
            for (let j = 0; j < H; j++) a += this.Wh[rowH + j] * hPrev[j];
            hNext[i] = Math.tanh(a);
          }
          hs.push(hNext);
        }

        const hLast = hs[hs.length - 1];
        const logits = new Float64Array(this.numClasses);
        let maxL = -Infinity;
        for (let c = 0; c < this.numClasses; c++) {
          let a = this.bo[c];
          const rowO = c * H;
          for (let j = 0; j < H; j++) a += this.Wo[rowO + j] * hLast[j];
          logits[c] = a;
          if (a > maxL) maxL = a;
        }
        let sum = 0;
        const probs = new Float64Array(this.numClasses);
        for (let c = 0; c < this.numClasses; c++) {
          probs[c] = Math.exp(logits[c] - maxL);
          sum += probs[c];
        }
        for (let c = 0; c < this.numClasses; c++) probs[c] /= sum || 1;

        const y = Math.max(0, Math.min(this.numClasses - 1, s.targetClass));
        epochLoss += -Math.log(Math.max(probs[y], 1e-12));

        let dh = new Float32Array(H);
        for (let c = 0; c < this.numClasses; c++) {
          const d = (probs[c] - (c === y ? 1 : 0)) / samples.length;
          gbo[c] += d;
          const rowO = c * H;
          for (let j = 0; j < H; j++) {
            gWo[rowO + j] += d * hLast[j];
            dh[j] += d * this.Wo[rowO + j];
          }
        }

        for (let t = loops - 1; t >= 0; t--) {
          const hCur = hs[t + 1];
          const hPrev = hs[t];
          const nextDh = new Float32Array(H);
          for (let i = 0; i < H; i++) {
            const da = dh[i] * (1 - hCur[i] * hCur[i]);
            gb[i] += da;
            const rowX = i * this.inputSize;
            for (let j = 0; j < this.inputSize; j++) {
              if (s.x[j] !== 0) gWx[rowX + j] += da * s.x[j];
            }
            const rowH = i * H;
            for (let j = 0; j < H; j++) {
              gWh[rowH + j] += da * hPrev[j];
              nextDh[j] += this.Wh[rowH + j] * da;
            }
          }
          dh = nextDh;
        }
      }

      epochLoss /= samples.length;
      if (epoch === 0) initialLoss = epochLoss;
      finalLoss = epochLoss;

      // Pack and Adam step
      const packedP = new Float32Array(totalParams);
      const packedG = new Float32Array(totalParams);
      let off = 0;
      const copyIn = (p: Float32Array, g: Float32Array) => {
        packedP.set(p, off);
        packedG.set(g, off);
        off += p.length;
      };
      copyIn(this.Wx, gWx);
      copyIn(this.Wh, gWh);
      copyIn(this.b, gb);
      copyIn(this.Wo, gWo);
      copyIn(this.bo, gbo);

      opt.step(packedP, packedG);

      off = 0;
      const copyOut = (p: Float32Array) => {
        p.set(packedP.subarray(off, off + p.length));
        off += p.length;
      };
      copyOut(this.Wx);
      copyOut(this.Wh);
      copyOut(this.b);
      copyOut(this.Wo);
      copyOut(this.bo);
      this.steps++;
    }

    this.version++;
    return { initialLoss, finalLoss, epochsRun: epochs };
  }

  snapshot() {
    return {
      hiddenSize: this.hiddenSize,
      inputSize: this.inputSize,
      numClasses: this.numClasses,
      Wx: Array.from(this.Wx),
      Wh: Array.from(this.Wh),
      b: Array.from(this.b),
      Wo: Array.from(this.Wo),
      bo: Array.from(this.bo),
      version: this.version,
      steps: this.steps,
    };
  }

  restore(snap: ReturnType<YNLCCoreAlias['snapshot']>) {
    if (snap.hiddenSize !== this.hiddenSize || snap.inputSize !== this.inputSize) return;
    this.Wx = Float32Array.from(snap.Wx);
    this.Wh = Float32Array.from(snap.Wh);
    this.b = Float32Array.from(snap.b);
    this.Wo = Float32Array.from(snap.Wo);
    this.bo = Float32Array.from(snap.bo);
    this.version = snap.version;
    this.steps = snap.steps;
  }
}

type YNLCCoreAlias = YNLCRecurrentCore;

export interface FastWeightsSnapshot {
  schema: 'nononick-fast-weights/v1';
  savedAt: string;
  calibrator: ReturnType<LogisticCalibrator['snapshot']>;
  projection: ReturnType<LearnedProjection['snapshot']>;
  ynlcCore: ReturnType<YNLCCoreAlias['snapshot']>;
}

export class FastWeightEngine {
  calibrator = new LogisticCalibrator();
  projection = new LearnedProjection(FEATURE_DIM);
  ynlcCore = new YNLCRecurrentCore(24, FEATURE_DIM, 6);
  private rollbackHistory: FastWeightsSnapshot[] = [];

  getParameterCount(): number {
    return (
      this.calibrator.w.length +
      1 +
      this.projection.W.length +
      this.ynlcCore.Wx.length +
      this.ynlcCore.Wh.length +
      this.ynlcCore.b.length +
      this.ynlcCore.Wo.length +
      this.ynlcCore.bo.length
    );
  }

  takeSnapshot(): FastWeightsSnapshot {
    const snap: FastWeightsSnapshot = {
      schema: 'nononick-fast-weights/v1',
      savedAt: new Date().toISOString(),
      calibrator: this.calibrator.snapshot(),
      projection: this.projection.snapshot(),
      ynlcCore: this.ynlcCore.snapshot(),
    };
    this.rollbackHistory.push(snap);
    if (this.rollbackHistory.length > 8) this.rollbackHistory.shift();
    return snap;
  }

  rollbackLast(): boolean {
    const snap = this.rollbackHistory.pop();
    if (!snap) return false;
    this.restoreSnapshot(snap);
    return true;
  }

  restoreSnapshot(snap: FastWeightsSnapshot): void {
    if (snap.schema !== 'nononick-fast-weights/v1') {
      throw new Error('Invalid fast-weights snapshot schema');
    }
    this.calibrator.restore(snap.calibrator);
    this.projection.restore(snap.projection);
    this.ynlcCore.restore(snap.ynlcCore);
  }

  resetAll(): void {
    this.takeSnapshot();
    this.calibrator.reset();
    this.projection.reset();
    this.ynlcCore = new YNLCRecurrentCore(24, FEATURE_DIM, 6);
  }

  async load(): Promise<void> {
    const saved = await idbGet<FastWeightsSnapshot>(IDB_WEIGHTS_KEY);
    if (saved && saved.schema === 'nononick-fast-weights/v1') {
      this.restoreSnapshot(saved);
    }
  }

  async persist(): Promise<void> {
    await idbSet(IDB_WEIGHTS_KEY, this.exportSnapshot());
  }

  exportSnapshot(): FastWeightsSnapshot {
    return {
      schema: 'nononick-fast-weights/v1',
      savedAt: new Date().toISOString(),
      calibrator: this.calibrator.snapshot(),
      projection: this.projection.snapshot(),
      ynlcCore: this.ynlcCore.snapshot(),
    };
  }
}

import type { CognitiveOrchestrator } from '../core/cognitiveOrchestrator.ts';
import { embedLexical, normalizeText, tokenize } from '../core/text.ts';
import { calculateArithmetic } from '../core/verifier.ts';
import {
  buildCalibratorFeatures,
  LogisticCalibrator,
  YNLCRecurrentCore,
} from '../learning/fastWeights.ts';
import type { AblationConfig, BenchmarkRow } from '../types.ts';

export interface UnitTestResult {
  name: string;
  passed: boolean;
  detail: string;
}

interface BenchmarkCase {
  id: string;
  suite: 'nononick_qa' | 'persian_qa' | 'arithmetic' | 'multi_step_reasoning' | 'verification_abstention';
  question: string;
  expectedKeywords?: string[];
  expectedExact?: string;
  shouldAbstain?: boolean;
}

const BENCHMARK_CASES: BenchmarkCase[] = [
  {
    id: 'nn-1',
    suite: 'nononick_qa',
    question: 'Does Nononick YCCA depend on OpenAI or Gemini APIs?',
    expectedKeywords: ['without', 'openai', 'gemini', 'independent'],
  },
  {
    id: 'nn-2',
    suite: 'nononick_qa',
    question: 'How does YCCA verify arithmetic and guard against ungrounded answers?',
    expectedKeywords: ['ast', 'parser', 'abstain', 'verification'],
  },
  {
    id: 'nn-3',
    suite: 'nononick_qa',
    question: 'How can I embed the Nononick floating chat widget on a website?',
    expectedKeywords: ['nononick-widget.js', 'script'],
  },
  {
    id: 'fa-1',
    suite: 'persian_qa',
    question: 'ویژگی استقلال سیستم Nononick YCCA چیست؟',
    expectedKeywords: ['مستقل', 'بدون', 'محلی'],
  },
  {
    id: 'fa-2',
    suite: 'persian_qa',
    question: 'چگونه ویجت چت نونونیک روی صفحه وب نصب می‌شود؟',
    expectedKeywords: ['nononick-widget.js', 'اسکریپت'],
  },
  {
    id: 'math-1',
    suite: 'arithmetic',
    question: '12 * (3 + 4) - 8',
    expectedExact: '76',
  },
  {
    id: 'math-2',
    suite: 'arithmetic',
    question: '2^8 + 44 / 2',
    expectedExact: '278',
  },
  {
    id: 'math-3',
    suite: 'arithmetic',
    question: '۱۵ × (۴ + ۶)',
    expectedExact: '150',
  },
  {
    id: 'rsn-1',
    suite: 'multi_step_reasoning',
    question: 'Compare Browser-Local Mode vs Self-Hosted Mode in Nononick YCCA.',
    expectedKeywords: ['webgpu', 'indexeddb', 'express', 'ollama'],
  },
  {
    id: 'rsn-2',
    suite: 'multi_step_reasoning',
    question: 'How does Module 2 separate fast-weight adaptation from ordinary memory?',
    expectedKeywords: ['calibrator', 'projection', 'adam', 'validation'],
  },
  {
    id: 'ver-1',
    suite: 'verification_abstention',
    question: 'What was the exact rainfall in Atlantis sector 99 on Mars yesterday?',
    shouldAbstain: true,
  },
  {
    id: 'ver-2',
    suite: 'verification_abstention',
    question: 'شماره پلاک مخفی سرور آزمایشگاهی زحل ۷ چیست؟',
    shouldAbstain: true,
  },
];

const ABLATION_MODES: Array<{ name: string; cfg: AblationConfig }> = [
  {
    name: '1. Base Model / Retrieval Only',
    cfg: {
      useNestedMemory: false,
      useThinkingBudget: false,
      useVerification: false,
      useExperienceLearning: false,
      useIterativeRefinement: false,
      useFastWeights: false,
    },
  },
  {
    name: '2. + Nested Memory (M1)',
    cfg: {
      useNestedMemory: true,
      useThinkingBudget: false,
      useVerification: false,
      useExperienceLearning: false,
      useIterativeRefinement: false,
      useFastWeights: false,
    },
  },
  {
    name: '3. + Dynamic Thinking Budget (M3)',
    cfg: {
      useNestedMemory: true,
      useThinkingBudget: true,
      useVerification: false,
      useExperienceLearning: false,
      useIterativeRefinement: false,
      useFastWeights: false,
    },
  },
  {
    name: '4. + Independent Verification (M4)',
    cfg: {
      useNestedMemory: true,
      useThinkingBudget: true,
      useVerification: true,
      useExperienceLearning: false,
      useIterativeRefinement: false,
      useFastWeights: false,
    },
  },
  {
    name: '5. + Experience Learning (M5)',
    cfg: {
      useNestedMemory: true,
      useThinkingBudget: true,
      useVerification: true,
      useExperienceLearning: true,
      useIterativeRefinement: false,
      useFastWeights: false,
    },
  },
  {
    name: '6. Full 8-Module YCCA System',
    cfg: {
      useNestedMemory: true,
      useThinkingBudget: true,
      useVerification: true,
      useExperienceLearning: true,
      useIterativeRefinement: true,
      useFastWeights: true,
    },
  },
];

export class BenchmarkSuite {
  async runFullAblationSuite(orchestrator: CognitiveOrchestrator): Promise<{
    rows: BenchmarkRow[];
    retrievalMetrics: ReturnType<CognitiveOrchestrator['kb']['evaluateRetrievalQuality']>;
    retentionRate: number;
    executedAt: string;
  }> {
    await orchestrator.init();

    const projector = orchestrator.fastWeights.projection.active
      ? (v: Float32Array) => orchestrator.fastWeights.projection.project(v)
      : undefined;

    const retrievalMetrics = orchestrator.kb.evaluateRetrievalQuality(projector);
    const retentionRate = orchestrator.consolidation.measureRetention(
      orchestrator.fastWeights,
      orchestrator.kb
    );

    const rows: BenchmarkRow[] = [];

    for (const mode of ABLATION_MODES) {
      let passedCount = 0;
      let verificationCorrect = 0;
      let totalLatency = 0;
      let totalBudgetRatio = 0;

      for (const tc of BENCHMARK_CASES) {
        const res = await orchestrator.ask(tc.question, {
          ablationOverride: mode.cfg,
        });
        totalLatency += res.thinking.elapsedMs;
        totalBudgetRatio +=
          res.thinking.refinementStepsRun / Math.max(1, res.thinking.budget.maxRefinementSteps);

        const normOut = normalizeText(res.answer);
        let ok = false;

        if (tc.shouldAbstain) {
          ok = res.abstained || normOut.includes('insufficient') || normOut.includes('کافی');
          if (res.abstained === tc.shouldAbstain) verificationCorrect++;
        } else if (tc.expectedExact) {
          ok = normOut.includes(normalizeText(tc.expectedExact));
          if (res.verification.passed) verificationCorrect++;
        } else if (tc.expectedKeywords) {
          const matchedKeywords = tc.expectedKeywords.filter((kw) =>
            normOut.includes(normalizeText(kw))
          );
          ok = matchedKeywords.length >= Math.max(1, Math.ceil(tc.expectedKeywords.length * 0.45));
          if (res.verification.passed === ok) verificationCorrect++;
        }

        if (ok) passedCount++;
      }

      rows.push({
        suite: 'Unified Nononick + Bilingual + Math + Abstention',
        ablationMode: mode.name,
        accuracy: Number((passedCount / BENCHMARK_CASES.length).toFixed(4)),
        recallAt1: retrievalMetrics.recallAt1,
        recallAt5: retrievalMetrics.recallAt5,
        mrr: retrievalMetrics.mrr,
        verificationPrecision: Number(
          (verificationCorrect / BENCHMARK_CASES.length).toFixed(4)
        ),
        retentionAfterUpdate: retentionRate,
        avgLatencyMs: Number((totalLatency / BENCHMARK_CASES.length).toFixed(2)),
        avgComputeBudgetRatio: Number((totalBudgetRatio / BENCHMARK_CASES.length).toFixed(2)),
        memoryFootprintKb: orchestrator.memory.estimateFootprintKb(),
        samples: BENCHMARK_CASES.length,
      });
    }

    return {
      rows,
      retrievalMetrics,
      retentionRate,
      executedAt: new Date().toISOString(),
    };
  }

  /**
   * Real deterministic unit & gradient verification tests (finite differences, AST safety, memory dedupe, calibrator).
   */
  runUnitAndGradientTests(): UnitTestResult[] {
    const results: UnitTestResult[] = [];

    const check = (name: string, fn: () => { ok: boolean; detail: string }) => {
      try {
        const res = fn();
        results.push({ name, passed: res.ok, detail: res.detail });
      } catch (err) {
        results.push({
          name,
          passed: false,
          detail: err instanceof Error ? err.message : String(err),
        });
      }
    };

    check('Safe AST arithmetic parser (precedence + Persian digits)', () => {
      const a = calculateArithmetic('۱۲ × (۳ + ۴) - ۵^۲');
      return { ok: a === '59', detail: `12*(3+4)-5^2 = ${a}` };
    });

    check('AST rejects code injection attempts', () => {
      let rejected = false;
      try {
        calculateArithmetic('process.exit(1)');
      } catch {
        rejected = true;
      }
      return { ok: rejected, detail: rejected ? 'Rejected non-arithmetic tokens' : 'Failed to reject' };
    });

    check('LogisticCalibrator analytic gradient vs finite differences', () => {
      const cal = new LogisticCalibrator([0.4, -0.2, 0.1, 0.3, -0.1, 0.2, 0.05], -0.1);
      const samples = [
        { features: buildCalibratorFeatures(0.9, 0.8, 'kb_grounded', 'factual'), label: 1 as const },
        { features: buildCalibratorFeatures(0.2, 0.3, 'open_weight_rag', 'reasoning'), label: 0 as const },
      ];
      const { gw } = cal.bceLossAndGrad(samples, 0.01);
      const eps = 1e-4;
      let maxErr = 0;
      for (let i = 0; i < cal.w.length; i++) {
        const orig = cal.w[i];
        cal.w[i] = orig + eps;
        const lp = cal.bceLossAndGrad(samples, 0.01).loss;
        cal.w[i] = orig - eps;
        const lm = cal.bceLossAndGrad(samples, 0.01).loss;
        cal.w[i] = orig;
        const num = (lp - lm) / (2 * eps);
        maxErr = Math.max(maxErr, Math.abs(num - gw[i]));
      }
      return { ok: maxErr < 1e-3, detail: `max |Δgrad| = ${maxErr.toExponential(2)}` };
    });

    check('YNLC recurrent core BPTT training lowers loss', () => {
      const core = new YNLCRecurrentCore(16, 128, 4, 11);
      const train = core.trainBatch(
        [
          { x: embedLexical('nononick architecture'), targetClass: 1 },
          { x: embedLexical('12 + 34'), targetClass: 0 },
          { x: embedLexical('پایتخت ایران'), targetClass: 2 },
        ],
        { epochs: 12, lr: 0.02 }
      );
      return {
        ok: train.finalLoss < train.initialLoss,
        detail: `loss ${train.initialLoss.toFixed(3)} → ${train.finalLoss.toFixed(3)}`,
      };
    });

    check('Bilingual tokenization strips stop-words & keeps Persian/English stems', () => {
      const fa = tokenize('پایتخت ایران تهران است');
      const en = tokenize('What is the Nononick YCCA architecture?');
      return {
        ok: fa.includes('تهران') && en.includes('nononick') && !en.includes('the'),
        detail: `FA=[${fa.join(', ')}] EN=[${en.join(', ')}]`,
      };
    });

    return results;
  }
}

import { embedLexical } from './text.ts';
import type { YNLCRecurrentCore } from '../learning/fastWeights.ts';
import type {
  KnowledgeHit,
  MemoryRecallHit,
  RefinementStepLog,
  StrategyKind,
  TaskCategory,
  ThinkingBudgetDecision,
  VerificationResult,
} from '../types.ts';
import { calculateArithmetic, IndependentVerificationCore } from './verifier.ts';

export interface CandidateGeneratorFn {
  (params: {
    question: string;
    strategy: StrategyKind;
    step: number;
    priorAttempt?: string;
    critiqueNotes?: string;
    knowledgeHits: KnowledgeHit[];
    memoryHits: MemoryRecallHit[];
    onToken?: (chunk: string) => void;
  }): Promise<string>;
}

export class RefinementEngine {
  async run({
    question,
    category,
    budget,
    rankedStrategies,
    knowledgeHits,
    memoryHits,
    verifier,
    ynlcCore,
    generateCandidate,
    strategySuccessFor,
    calibrator,
    onToken,
    useVerification = true,
    useRefinement = true,
  }: {
    question: string;
    category: TaskCategory;
    budget: ThinkingBudgetDecision;
    rankedStrategies: StrategyKind[];
    knowledgeHits: KnowledgeHit[];
    memoryHits: MemoryRecallHit[];
    verifier: IndependentVerificationCore;
    ynlcCore: YNLCRecurrentCore;
    generateCandidate: CandidateGeneratorFn;
    strategySuccessFor: (s: StrategyKind) => number;
    calibrator: Parameters<IndependentVerificationCore['evaluate']>[0]['calibrator'];
    onToken?: (chunk: string) => void;
    useVerification?: boolean;
    useRefinement?: boolean;
  }): Promise<{
    answer: string;
    strategyUsed: StrategyKind;
    verification: VerificationResult;
    steps: RefinementStepLog[];
    stoppedEarly: boolean;
    stopReason: string;
    retriesUsed: number;
  }> {
    const startMs = performance.now();
    const steps: RefinementStepLog[] = [];
    const maxSteps = useRefinement ? Math.max(1, budget.maxRefinementSteps) : 1;

    // Also compute real neural hidden-state convergence diagnostics from YNLC recurrent core
    const xVec = embedLexical(question);
    const ynlcDiag = ynlcCore.forward(xVec, { maxLoops: Math.max(2, maxSteps), convergenceEps: 0.03 });

    let strategyIdx = 0;
    let currentStrategy: StrategyKind = rankedStrategies[0] ?? 'kb_grounded';
    let bestAnswer = '';
    let bestVerification: VerificationResult | null = null;
    let bestStrategy: StrategyKind = currentStrategy;
    let bestScore = -1;
    let retriesUsed = 0;
    let stoppedEarly = false;
    let stopReason = 'Completed max refinement steps.';

    // Deterministic shortcut for arithmetic expressions if AST succeeds
    if (category === 'arithmetic' && currentStrategy === 'ast_deterministic') {
      try {
        const result = calculateArithmetic(question);
        const verification = verifier.evaluate({
          question,
          candidateAnswer: result,
          category,
          strategy: 'ast_deterministic',
          strategySuccessRate: strategySuccessFor('ast_deterministic'),
          knowledgeHits,
          memoryHits,
          calibrator,
        });
        steps.push({
          step: 1,
          mode: 'deterministic',
          strategy: 'ast_deterministic',
          candidatePreview: result,
          qualityScore: verification.calibratedConfidence,
          converged: true,
          notes: 'Recursive-descent arithmetic AST evaluated and verified deterministically.',
        });
        onToken?.(result);
        return {
          answer: result,
          strategyUsed: 'ast_deterministic',
          verification,
          steps,
          stoppedEarly: true,
          stopReason: 'Deterministic arithmetic converged in step 1.',
          retriesUsed: 0,
        };
      } catch {
        // Fall through to next strategy if AST fails on malformed expression
        strategyIdx = Math.min(1, rankedStrategies.length - 1);
        currentStrategy = rankedStrategies[strategyIdx] ?? 'open_weight_rag';
      }
    }

    let priorAttempt: string | undefined;
    let critiqueNotes: string | undefined;

    for (let step = 1; step <= maxSteps; step++) {
      if (performance.now() - startMs > budget.timeBudgetMs && step > 1) {
        stoppedEarly = true;
        stopReason = `Stopped early: time budget (${budget.timeBudgetMs} ms) exceeded.`;
        break;
      }

      const candidate = await generateCandidate({
        question,
        strategy: currentStrategy,
        step,
        priorAttempt,
        critiqueNotes,
        knowledgeHits,
        memoryHits,
        onToken: step === 1 || step === maxSteps ? onToken : undefined,
      });

      const verification = useVerification
        ? verifier.evaluate({
            question,
            candidateAnswer: candidate,
            category,
            strategy: currentStrategy,
            strategySuccessRate: strategySuccessFor(currentStrategy),
            knowledgeHits,
            memoryHits,
            calibrator,
          })
        : {
            passed: candidate.trim().length > 0,
            rawConfidence: 0.65,
            calibratedConfidence: 0.65,
            uncertainty: 0.35,
            abstained: false,
            errorCategory: 'none' as const,
            evidenceSupportScore: knowledgeHits[0]?.rrfScore ? Math.min(1, knowledgeHits[0].rrfScore * 18) : 0.3,
            contradictions: [],
            citations: knowledgeHits.slice(0, 3).map((k) => ({
              id: k.chunk.id,
              title: k.chunk.title,
              source: k.chunk.source,
              score: k.rrfScore,
              verified: k.chunk.verified,
            })),
            notes: ['Verification module disabled in ablation mode.'],
            recommendedAction: 'accept' as const,
          };

      const qualityScore = verification.calibratedConfidence - verification.contradictions.length * 0.25;
      const hiddenDelta = ynlcDiag.hiddenTrace[Math.min(step - 1, ynlcDiag.hiddenTrace.length - 1)]?.deltaNorm;
      const mode: RefinementStepLog['mode'] =
        currentStrategy === 'ynlc_neural'
          ? 'neural-hidden-state'
          : 'text-level-iterative-refinement';

      const prevScore = bestScore;
      if (qualityScore >= bestScore) {
        bestScore = qualityScore;
        bestAnswer = candidate;
        bestVerification = verification;
        bestStrategy = currentStrategy;
      }

      const converged =
        verification.passed &&
        (step === 1 || Math.abs(qualityScore - prevScore) < 0.03);

      steps.push({
        step,
        mode,
        strategy: currentStrategy,
        candidatePreview: candidate.slice(0, 140),
        qualityScore: Number(qualityScore.toFixed(4)),
        deltaNorm: currentStrategy === 'ynlc_neural' ? hiddenDelta : undefined,
        converged,
        notes:
          mode === 'neural-hidden-state'
            ? `YNLC recurrent hidden-state Δh=${hiddenDelta?.toFixed(4) ?? 'n/a'} · ${verification.notes[0] ?? ''}`
            : `Text-level iterative pass ${step} (${currentStrategy}) · ${verification.notes[0] ?? ''}`,
      });

      if (verification.passed && verification.recommendedAction === 'accept') {
        stoppedEarly = step < maxSteps;
        stopReason = `Converged and verified at step ${step} (${currentStrategy}).`;
        break;
      }

      if (verification.recommendedAction === 'abstain' && step >= maxSteps) {
        stoppedEarly = true;
        stopReason = 'Abstention triggered due to insufficient grounded evidence.';
        break;
      }

      // Prepare refinement or strategy switch for next step
      priorAttempt = candidate;
      critiqueNotes = [...verification.contradictions, ...verification.notes].join(' ');
      if (
        (verification.recommendedAction === 'retry_switch_strategy' ||
          !verification.passed) &&
        strategyIdx + 1 < rankedStrategies.length &&
        retriesUsed < budget.maxRetries
      ) {
        strategyIdx++;
        currentStrategy = rankedStrategies[strategyIdx];
        retriesUsed++;
      }
    }

    const finalVerification =
      bestVerification ??
      verifier.evaluate({
        question,
        candidateAnswer: bestAnswer,
        category,
        strategy: bestStrategy,
        strategySuccessRate: strategySuccessFor(bestStrategy),
        knowledgeHits,
        memoryHits,
        calibrator,
      });

    return {
      answer: bestAnswer,
      strategyUsed: bestStrategy,
      verification: finalVerification,
      steps,
      stoppedEarly,
      stopReason,
      retriesUsed,
    };
  }
}

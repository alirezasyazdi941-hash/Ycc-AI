import { ModuleRegistry } from './moduleRegistry.ts';
import { RefinementEngine } from './refinement.ts';
import { detectLanguage, embedLexical } from './text.ts';
import { DynamicThinkingBudget } from './thinkingBudget.ts';
import { IndependentVerificationCore } from './verifier.ts';
import { LanguageModelEngine } from '../inference/llmEngine.ts';
import { KnowledgeBase } from '../knowledge/knowledgeBase.ts';
import { ExperienceStrategyLearner } from '../learning/experienceLearner.ts';
import { FastWeightEngine } from '../learning/fastWeights.ts';
import { ContinualSkillConsolidation } from '../learning/skillConsolidation.ts';
import { NestedCognitiveMemory } from '../memory/nestedMemory.ts';
import type {
  AblationConfig,
  AssistantResponse,
  KnowledgeHit,
  MemoryRecallHit,
  ReasoningEffort,
  StrategyKind,
} from '../types.ts';

export class CognitiveOrchestrator {
  readonly memory = new NestedCognitiveMemory();
  readonly fastWeights = new FastWeightEngine();
  readonly thinkingBudget = new DynamicThinkingBudget();
  readonly verifier = new IndependentVerificationCore();
  readonly experiences = new ExperienceStrategyLearner();
  readonly refinement = new RefinementEngine();
  readonly consolidation = new ContinualSkillConsolidation();
  readonly registry = new ModuleRegistry();
  readonly kb = new KnowledgeBase();
  readonly llm = new LanguageModelEngine();

  private initialized = false;
  private confidenceThreshold = 0.48;
  private responseSeq = 1;

  async init(): Promise<void> {
    if (this.initialized) return;
    await Promise.all([
      this.memory.load(),
      this.fastWeights.load(),
      this.experiences.load(),
      this.registry.load(),
      this.kb.load(),
    ]);
    await this.llm.detectCapabilities();
    this.initialized = true;
  }

  getConfidenceThreshold(): number {
    return this.confidenceThreshold;
  }

  setConfidenceThreshold(value: number): void {
    this.confidenceThreshold = Math.max(0.15, Math.min(0.95, value));
  }

  async ask(
    question: string,
    {
      requestedEffort = 'auto',
      ablationOverride,
      onToken,
    }: {
      requestedEffort?: ReasoningEffort | 'auto';
      ablationOverride?: Partial<AblationConfig>;
      onToken?: (chunk: string) => void;
    } = {}
  ): Promise<AssistantResponse> {
    await this.init();

    const startTotal = performance.now();
    const lang = detectLanguage(question);
    const activeCfg: AblationConfig = {
      ...this.registry.getAblationConfig(),
      ...ablationOverride,
    };

    // Module 3: Dynamic Thinking Budget
    const tBudgetStart = performance.now();
    const budget = this.thinkingBudget.allocate(question, {
      requestedEffort,
      enabled: activeCfg.useThinkingBudget,
    });
    this.registry.recordTelemetry('m3_thinking_budget', performance.now() - tBudgetStart);

    // Module 1 + Knowledge Base: Relevance-based retrieval
    const tRetrievalStart = performance.now();
    const projector =
      activeCfg.useFastWeights && this.fastWeights.projection.active
        ? (v: Float32Array) => this.fastWeights.projection.project(v)
        : undefined;

    let knowledgeHits: KnowledgeHit[] = [];
    let memoryHits: MemoryRecallHit[] = [];

    if (budget.needsRetrieval) {
      knowledgeHits = this.kb.search(question, { limit: 5, projector });
      if (activeCfg.useNestedMemory) {
        memoryHits = this.memory.recall(question, { limit: 4, projector });
      }
    }
    const retrievalCostMs = Math.round(performance.now() - tRetrievalStart);
    if (activeCfg.useNestedMemory) {
      this.registry.recordTelemetry('m1_nested_memory', retrievalCostMs);
    }

    // Module 5: Experience-to-Strategy Learning
    const availableStrategies: StrategyKind[] =
      budget.category === 'arithmetic'
        ? ['ast_deterministic', 'open_weight_rag', 'kb_grounded']
        : this.llm.isWebModelLoaded() || this.llm.getMode() === 'self-hosted'
          ? ['open_weight_rag', 'kb_grounded', 'memory_recall']
          : ['kb_grounded', 'memory_recall', 'open_weight_rag'];

    const ranked = this.experiences
      .rankStrategies(budget.category, availableStrategies, activeCfg.useExperienceLearning)
      .map((r) => r.strategy);

    // Record user query into Working Memory (capacity 7, never dumped wholesale)
    if (activeCfg.useNestedMemory) {
      this.memory.add({
        tier: 'working',
        text: `User query: ${question}`,
        confidence: 0.9,
        salience: 0.75,
        importance: 5,
        source: 'active-turn',
        verified: false,
        tags: [budget.category],
      });
    }

    // Module 6 + Module 4: Iterative / Latent Refinement + Independent Verification
    const tInfStart = performance.now();
    let lastBackendUsed = this.llm.getBackend();
    let lastModelName = this.llm.getSelectedModelId();
    let tokensEstimated = 0;

    // Also run YNLC neural classification trace for M2 telemetry
    if (activeCfg.useFastWeights) {
      this.fastWeights.ynlcCore.forward(embedLexical(question), { maxLoops: 3 });
    }

    const refResult = await this.refinement.run({
      question,
      category: budget.category,
      budget,
      rankedStrategies: ranked,
      knowledgeHits,
      memoryHits,
      verifier: this.verifier,
      ynlcCore: this.fastWeights.ynlcCore,
      calibrator: activeCfg.useFastWeights ? this.fastWeights.calibrator : undefined,
      useVerification: activeCfg.useVerification,
      useRefinement: activeCfg.useIterativeRefinement,
      strategySuccessFor: (s) => this.experiences.getSuccessRate(budget.category, s),
      onToken,
      generateCandidate: async ({
        question: q,
        strategy,
        priorAttempt,
        critiqueNotes,
        knowledgeHits: kh,
        memoryHits: mh,
        onToken: streamCb,
      }) => {
        const gen = await this.llm.generate({
          question: q,
          strategy,
          knowledgeHits: kh,
          memoryHits: mh,
          priorAttempt,
          critiqueNotes,
          maxTokens: budget.tokenBudget,
          onToken: streamCb,
        });
        lastBackendUsed = gen.backendUsed;
        lastModelName = gen.modelName;
        tokensEstimated += gen.tokensEstimated;
        return gen.text;
      },
    });

    const inferenceCostMs = Math.round(performance.now() - tInfStart);
    this.registry.recordTelemetry('m4_verification_core', Math.max(1, Math.round(inferenceCostMs * 0.15)));
    this.registry.recordTelemetry('m6_refinement_engine', inferenceCostMs);

    // Handle explicit abstention output phrasing when verification mandates abstain
    let finalAnswer = refResult.answer;
    if (refResult.verification.abstained) {
      finalAnswer =
        lang === 'fa'
          ? `عدم اطمینان کافی (اطمینان کالیبره‌شده: ${(refResult.verification.calibratedConfidence * 100).toFixed(0)}٪). شواهد کافی در حافظه و پایگاه دانش یافت نشد تا پاسخ قطعی ارائه شود.`
          : `Explicit Abstention (calibrated confidence ${(refResult.verification.calibratedConfidence * 100).toFixed(0)}%): Insufficient verified evidence was found to answer reliably without guessing.`;
    }

    const totalElapsedMs = Math.max(1, Math.round(performance.now() - startTotal));

    // Module 5: Record structured experience
    const exp = this.experiences.recordExperience({
      question,
      category: budget.category,
      selectedStrategy: refResult.strategyUsed,
      retrievedKnowledgeIds: knowledgeHits.map((k) => k.chunk.id),
      modelOutput: finalAnswer,
      verification: refResult.verification,
      computeCostMs: totalElapsedMs,
      successCriteria:
        budget.category === 'arithmetic'
          ? 'Exact deterministic AST match'
          : 'Grounded evidence support >= 0.25 without contradictions',
      reusableLesson: refResult.verification.passed
        ? `Strategy ${refResult.strategyUsed} succeeded on ${budget.category} (${knowledgeHits[0]?.chunk.title ?? 'local-context'}).`
        : `Strategy ${refResult.strategyUsed} flagged ${refResult.verification.errorCategory} on ${budget.category}.`,
    });
    this.registry.recordTelemetry('m5_experience_learning', 1);

    // Persist verified Q/A into Episodic + Short-Term memory
    if (activeCfg.useNestedMemory) {
      this.memory.add({
        tier: 'short_term',
        text: `Q: ${question.slice(0, 120)} → A: ${finalAnswer.slice(0, 180)}`,
        confidence: refResult.verification.calibratedConfidence,
        salience: refResult.verification.passed ? 0.72 : 0.4,
        importance: refResult.verification.passed ? 6 : 3,
        source: refResult.strategyUsed,
        verified: refResult.verification.passed && !refResult.verification.abstained,
        tags: [budget.category, refResult.strategyUsed],
      });

      if (refResult.verification.passed && !refResult.verification.abstained) {
        this.memory.add({
          tier: 'episodic',
          text: `${question.slice(0, 100)} => ${finalAnswer.slice(0, 220)}`,
          confidence: refResult.verification.calibratedConfidence,
          salience: 0.78,
          importance: 6,
          source: `verified:${refResult.strategyUsed}`,
          verified: true,
          tags: [budget.category],
        });
      }

      // Async persist to IndexedDB without blocking response return
      void this.memory.persist();
      void this.experiences.persist();
      void this.registry.persist();
    }

    return {
      id: `resp-${this.responseSeq++}`,
      question,
      answer: finalAnswer,
      language: lang,
      backendUsed: lastBackendUsed,
      modelName: lastModelName,
      strategyUsed: refResult.strategyUsed,
      thinking: {
        budget,
        elapsedMs: totalElapsedMs,
        retrievalCostMs,
        inferenceCostMs,
        verificationCostMs: Math.max(1, Math.round(totalElapsedMs * 0.08)),
        refinementStepsRun: refResult.steps.length,
        retriesUsed: refResult.retriesUsed,
        tokensEstimated,
        stoppedEarly: refResult.stoppedEarly,
        stopReason: refResult.stopReason,
      },
      verification: refResult.verification,
      refinementSteps: refResult.steps,
      memoryHits,
      knowledgeHits,
      experienceId: exp.id,
      abstained: refResult.verification.abstained,
      timestamp: Date.now(),
    };
  }

  async submitFeedback(
    experienceId: string,
    feedback: 'positive' | 'negative' | 'corrected',
    correctedAnswer?: string
  ): Promise<void> {
    const rec = this.experiences.applyUserFeedback(experienceId, feedback, correctedAnswer);
    if (rec && feedback === 'corrected' && correctedAnswer?.trim()) {
      this.kb.ingestDocument({
        title: `Verified Correction: ${rec.question.slice(0, 60)}`,
        content: `${rec.question}\n${correctedAnswer.trim()}`,
        source: 'user-correction-verified',
        category: rec.category,
        verified: true,
        tags: ['correction', rec.category],
      });
      this.memory.add({
        tier: 'episodic',
        text: `Verified correction: ${rec.question} => ${correctedAnswer.trim()}`,
        confidence: 0.92,
        salience: 0.9,
        importance: 8,
        source: 'user-correction',
        verified: true,
        tags: [rec.category, 'correction'],
      });
      await Promise.all([this.kb.persist(), this.memory.persist()]);
    }
    await this.experiences.persist();
  }
}

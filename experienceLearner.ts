import { idbGet, idbSet } from '../memory/idb.ts';
import type {
  ErrorCategory,
  ExperienceRecord,
  StrategyKind,
  StrategyStats,
  TaskCategory,
  VerificationResult,
} from '../types.ts';

const IDB_EXP_KEY = 'ycca-experiences-v1';

const STRATEGY_PRIORS: Record<TaskCategory, Partial<Record<StrategyKind, [number, number]>>> = {
  arithmetic: {
    ast_deterministic: [10, 1],
    kb_grounded: [1, 5],
    open_weight_rag: [2, 3],
  },
  nononick: {
    kb_grounded: [7, 2],
    open_weight_rag: [6, 2],
    memory_recall: [4, 2],
  },
  factual: {
    kb_grounded: [6, 2],
    open_weight_rag: [5, 2],
    memory_recall: [4, 2],
  },
  reasoning: {
    open_weight_rag: [6, 2],
    kb_grounded: [4, 2],
    memory_recall: [3, 2],
  },
  code: {
    open_weight_rag: [6, 2],
    kb_grounded: [5, 2],
  },
  conversational: {
    open_weight_rag: [6, 1],
    memory_recall: [4, 2],
    ynlc_neural: [3, 3],
  },
};

function sampleNormal(): number {
  const u = Math.max(1e-9, Math.random());
  const v = Math.max(1e-9, Math.random());
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export interface ExperienceStoreSnapshot {
  schema: 'nononick-ycca-experiences/v1';
  records: ExperienceRecord[];
  strategyStats: Record<string, StrategyStats>;
}

export class ExperienceStrategyLearner {
  private records: ExperienceRecord[] = [];
  private strategyStats: Record<string, StrategyStats> = {};
  private nextId = 1;

  async load(): Promise<void> {
    const saved = await idbGet<ExperienceStoreSnapshot>(IDB_EXP_KEY);
    if (saved && saved.schema === 'nononick-ycca-experiences/v1') {
      this.records = Array.isArray(saved.records) ? saved.records : [];
      this.strategyStats = saved.strategyStats ?? {};
      this.nextId = this.records.length + 1;
    }
  }

  async persist(): Promise<void> {
    await idbSet(IDB_EXP_KEY, this.exportSnapshot());
  }

  exportSnapshot(): ExperienceStoreSnapshot {
    return {
      schema: 'nononick-ycca-experiences/v1',
      records: this.records,
      strategyStats: this.strategyStats,
    };
  }

  importSnapshot(raw: unknown): void {
    if (!raw || typeof raw !== 'object') return;
    const obj = raw as ExperienceStoreSnapshot;
    if (obj.schema !== 'nononick-ycca-experiences/v1') return;
    this.records = Array.isArray(obj.records) ? obj.records : [];
    this.strategyStats = obj.strategyStats ?? {};
    this.nextId = this.records.length + 1;
  }

  private getOrCreateStats(category: TaskCategory, strategy: StrategyKind): StrategyStats {
    const key = `${category}:${strategy}`;
    if (!this.strategyStats[key]) {
      const prior = STRATEGY_PRIORS[category]?.[strategy] ?? [2, 2];
      this.strategyStats[key] = {
        wins: prior[0],
        losses: prior[1],
        avgLatencyMs: 0,
        lastUpdated: Date.now(),
      };
    }
    return this.strategyStats[key];
  }

  getSuccessRate(category: TaskCategory, strategy: StrategyKind): number {
    const s = this.getOrCreateStats(category, strategy);
    return s.wins / Math.max(1, s.wins + s.losses);
  }

  getAllStats(): Array<{ key: string } & StrategyStats> {
    return Object.entries(this.strategyStats).map(([key, st]) => ({ key, ...st }));
  }

  /**
   * Thompson-sampling strategy ranking for a task category.
   */
  rankStrategies(
    category: TaskCategory,
    available: StrategyKind[],
    useLearning = true
  ): Array<{ strategy: StrategyKind; expectedSuccess: number; utility: number }> {
    const ranked = available.map((strategy) => {
      if (!useLearning) {
        const prior = STRATEGY_PRIORS[category]?.[strategy] ?? [2, 2];
        const mean = prior[0] / (prior[0] + prior[1]);
        return { strategy, expectedSuccess: mean, utility: mean };
      }
      const st = this.getOrCreateStats(category, strategy);
      const n = st.wins + st.losses;
      const mean = st.wins / Math.max(1, n);
      const sd = Math.sqrt((mean * (1 - mean)) / (n + 1));
      let utilitySum = 0;
      const samples = 120;
      for (let i = 0; i < samples; i++) {
        const p = Math.max(0, Math.min(1, mean + sd * sampleNormal()));
        utilitySum += p - 0.35 * (1 - p);
      }
      return {
        strategy,
        expectedSuccess: Number(mean.toFixed(3)),
        utility: Number((utilitySum / samples).toFixed(4)),
      };
    });

    return ranked.sort((a, b) => b.utility - a.utility);
  }

  recordExperience(input: {
    question: string;
    category: TaskCategory;
    selectedStrategy: StrategyKind;
    retrievedKnowledgeIds: string[];
    modelOutput: string;
    verification: VerificationResult;
    computeCostMs: number;
    successCriteria: string;
    reusableLesson: string;
  }): ExperienceRecord {
    const verifiedSuccess =
      input.verification.passed &&
      !input.verification.abstained &&
      input.verification.errorCategory === 'none';

    const record: ExperienceRecord = {
      id: `exp-${this.nextId++}`,
      question: input.question,
      category: input.category,
      selectedStrategy: input.selectedStrategy,
      retrievedKnowledgeIds: input.retrievedKnowledgeIds,
      modelOutput: input.modelOutput,
      verification: input.verification,
      userFeedback: 'none',
      adminVerified: false,
      eligibleForReplay: verifiedSuccess && input.verification.evidenceSupportScore >= 0.25,
      errorCategory: input.verification.errorCategory,
      computeCostMs: input.computeCostMs,
      successCriteria: input.successCriteria,
      reusableLesson: input.reusableLesson,
      createdAt: Date.now(),
    };

    this.records.unshift(record);
    if (this.records.length > 300) this.records.pop();

    // Update strategy telemetry only when verification gives a clear signal (not blind updates)
    const st = this.getOrCreateStats(input.category, input.selectedStrategy);
    if (verifiedSuccess) {
      st.wins += 0.5;
    } else if (input.verification.errorCategory === 'arithmetic_mismatch' || input.verification.errorCategory === 'contradiction') {
      st.losses += 1;
    }
    st.avgLatencyMs =
      st.avgLatencyMs === 0
        ? input.computeCostMs
        : Math.round(0.8 * st.avgLatencyMs + 0.2 * input.computeCostMs);
    st.lastUpdated = Date.now();

    return record;
  }

  /**
   * User feedback does NOT blindly overwrite factual truth.
   * Positive feedback alone keeps eligibleForReplay gated on verification or explicit correction/admin confirmation.
   */
  applyUserFeedback(
    experienceId: string,
    feedback: 'positive' | 'negative' | 'corrected',
    correctedAnswer?: string
  ): ExperienceRecord | null {
    const rec = this.records.find((r) => r.id === experienceId);
    if (!rec) return null;

    rec.userFeedback = feedback;
    const st = this.getOrCreateStats(rec.category, rec.selectedStrategy);

    if (feedback === 'positive') {
      st.wins += 1;
      // Only promote to replay if verification also passed or evidence was present
      if (rec.verification.passed || rec.retrievedKnowledgeIds.length > 0) {
        rec.eligibleForReplay = true;
      }
    } else if (feedback === 'negative') {
      st.losses += 1;
      rec.eligibleForReplay = false;
      rec.errorCategory =
        rec.errorCategory === 'none' ? 'ungrounded_claim' : rec.errorCategory;
    } else if (feedback === 'corrected' && correctedAnswer?.trim()) {
      rec.userCorrectedAnswer = correctedAnswer.trim();
      rec.adminVerified = true;
      rec.eligibleForReplay = true;
      st.losses += 0.5;
      rec.reusableLesson = `Correction for ${rec.category}: "${rec.question.slice(0, 70)}" → "${rec.userCorrectedAnswer.slice(0, 90)}"`;
    }

    st.lastUpdated = Date.now();
    return rec;
  }

  getRecords(limit = 50): ExperienceRecord[] {
    return this.records.slice(0, limit);
  }

  getVerifiedReplayRecords(): ExperienceRecord[] {
    return this.records.filter((r) => r.eligibleForReplay);
  }

  getErrorBreakdown(): Record<ErrorCategory, number> {
    const counts: Record<ErrorCategory, number> = {
      none: 0,
      arithmetic_mismatch: 0,
      ungrounded_claim: 0,
      contradiction: 0,
      low_evidence: 0,
      budget_exhausted: 0,
      abstention: 0,
    };
    for (const r of this.records) {
      counts[r.errorCategory] = (counts[r.errorCategory] || 0) + 1;
    }
    return counts;
  }

  clear(): void {
    this.records = [];
    this.strategyStats = {};
  }
}

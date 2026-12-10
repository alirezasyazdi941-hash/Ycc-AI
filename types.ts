export type LanguageCode = 'en' | 'fa';
export type ExecutionMode = 'browser-local' | 'self-hosted';
export type ModelBackendId = 'ynlc-local' | 'webgpu-wasm' | 'self-hosted-server';

export type MemoryTier =
  | 'working'
  | 'short_term'
  | 'episodic'
  | 'skill'
  | 'knowledge'
  | 'long_term';

export type TaskCategory =
  | 'arithmetic'
  | 'nononick'
  | 'factual'
  | 'reasoning'
  | 'code'
  | 'conversational';

export type StrategyKind =
  | 'ast_deterministic'
  | 'kb_grounded'
  | 'memory_recall'
  | 'open_weight_rag'
  | 'ynlc_neural'
  | 'abstain';

export type ReasoningEffort = 'fast' | 'standard' | 'deep' | 'abstain';

export type ErrorCategory =
  | 'none'
  | 'arithmetic_mismatch'
  | 'ungrounded_claim'
  | 'contradiction'
  | 'low_evidence'
  | 'budget_exhausted'
  | 'abstention';

export interface MemoryItem {
  id: string;
  tier: MemoryTier;
  text: string;
  summary?: string;
  normalizedHash: string;
  vector: number[];
  confidence: number;
  salience: number;
  importance: number;
  source: string;
  verified: boolean;
  version: number;
  accessCount: number;
  members?: string[];
  tags?: string[];
  createdAt: number;
  updatedAt: number;
}

export interface MemoryRecallHit {
  item: MemoryItem;
  score: number;
  lexicalScore: number;
  projectedScore: number;
}

export interface KnowledgeChunk {
  id: string;
  docId: string;
  title: string;
  text: string;
  source: string;
  category: string;
  chunkIndex: number;
  verified: boolean;
  confidence: number;
  tags: string[];
  createdAt: number;
  updatedAt: number;
}

export interface KnowledgeHit {
  chunk: KnowledgeChunk;
  bm25Score: number;
  vectorScore: number;
  rrfScore: number;
}

export interface ThinkingBudgetDecision {
  complexity: 'trivial' | 'simple' | 'moderate' | 'complex' | 'ambiguous';
  category: TaskCategory;
  effort: ReasoningEffort;
  needsRetrieval: boolean;
  needsVerification: boolean;
  maxRefinementSteps: number;
  maxRetries: number;
  tokenBudget: number;
  timeBudgetMs: number;
  rationale: string;
}

export interface ThinkingTelemetry {
  budget: ThinkingBudgetDecision;
  elapsedMs: number;
  retrievalCostMs: number;
  inferenceCostMs: number;
  verificationCostMs: number;
  refinementStepsRun: number;
  retriesUsed: number;
  tokensEstimated: number;
  tokensGenerated?: number;
  stoppedEarly: boolean;
  stopReason: string;
}

export interface VerificationResult {
  passed: boolean;
  rawConfidence: number;
  calibratedConfidence: number;
  uncertainty: number;
  abstained: boolean;
  errorCategory: ErrorCategory;
  arithmeticCheck?: {
    applied: boolean;
    expression?: string;
    expected?: string;
    matched?: boolean;
  };
  evidenceSupportScore: number;
  contradictions: string[];
  citations: Array<{
    id: string;
    title: string;
    source: string;
    score: number;
    verified: boolean;
  }>;
  notes: string[];
  recommendedAction: 'accept' | 'retry_switch_strategy' | 'refine' | 'abstain';
}

export interface RefinementStepLog {
  step: number;
  mode: 'neural-hidden-state' | 'text-level-iterative-refinement' | 'deterministic';
  strategy: StrategyKind;
  candidatePreview: string;
  qualityScore: number;
  deltaNorm?: number;
  converged: boolean;
  notes: string;
}

export interface ExperienceRecord {
  id: string;
  question: string;
  category: TaskCategory;
  selectedStrategy: StrategyKind;
  retrievedKnowledgeIds: string[];
  modelOutput: string;
  verification: VerificationResult;
  userFeedback: 'positive' | 'negative' | 'corrected' | 'none';
  userCorrectedAnswer?: string;
  adminVerified: boolean;
  eligibleForReplay: boolean;
  errorCategory: ErrorCategory;
  computeCostMs: number;
  successCriteria: string;
  reusableLesson: string;
  createdAt: number;
}

export interface StrategyStats {
  wins: number;
  losses: number;
  avgLatencyMs: number;
  lastUpdated: number;
}

export interface CognitiveModuleSpec {
  id: string;
  name: string;
  role: string;
  version: string;
  dependencies: string[];
  enabled: boolean;
  experimental: boolean;
  description: string;
  invocations: number;
  avgLatencyMs: number;
  failures: number;
}

export interface AblationConfig {
  useNestedMemory: boolean;
  useThinkingBudget: boolean;
  useVerification: boolean;
  useExperienceLearning: boolean;
  useIterativeRefinement: boolean;
  useFastWeights: boolean;
}

export interface AssistantResponse {
  id: string;
  question: string;
  answer: string;
  language: LanguageCode;
  backendUsed: ModelBackendId;
  modelName: string;
  strategyUsed: StrategyKind;
  thinking: ThinkingTelemetry;
  verification: VerificationResult;
  refinementSteps: RefinementStepLog[];
  memoryHits: MemoryRecallHit[];
  knowledgeHits: KnowledgeHit[];
  experienceId: string;
  abstained: boolean;
  timestamp: number;
}

export interface ModelSpec {
  id: string;
  backend: ModelBackendId;
  label: string;
  hfModelId?: string;
  paramsLabel: string;
  quantization: string;
  minRamGb: number;
  webgpuRecommended: boolean;
  persianSupport: 'Basic' | 'Moderate' | 'Strong';
  reasoningSupport: 'Narrow' | 'Moderate' | 'Strong';
  offlineCapable: boolean;
  notes: string;
}

export interface BenchmarkRow {
  suite: string;
  ablationMode: string;
  accuracy: number;
  recallAt1?: number;
  recallAt5?: number;
  mrr?: number;
  verificationPrecision?: number;
  retentionAfterUpdate?: number;
  avgLatencyMs: number;
  avgComputeBudgetRatio: number;
  memoryFootprintKb: number;
  samples: number;
}

export interface SecurityAuditItem {
  control: string;
  status: 'enforced' | 'advisory';
  detail: string;
}

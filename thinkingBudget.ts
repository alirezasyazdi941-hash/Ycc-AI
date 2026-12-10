import { normalizeText, tokenize } from './text.ts';
import { looksLikeMath } from './verifier.ts';
import type {
  ReasoningEffort,
  TaskCategory,
  ThinkingBudgetDecision,
} from '../types.ts';

export class DynamicThinkingBudget {
  classifyTask(query: string): TaskCategory {
    const norm = normalizeText(query);
    if (!norm) return 'conversational';
    if (looksLikeMath(norm)) return 'arithmetic';
    if (
      /\b(nononick|ycca|ynlc|neuromem|widget|webgpu|wasm|self-hosted|نونو|نونونیک|وای‌سی‌سی‌ای|حافظه)\b/i.test(
        norm
      )
    ) {
      return 'nononick';
    }
    if (
      /\b(code|typescript|javascript|python|sql|function|api|script|کد|اسکریپت|تابع)\b/i.test(
        norm
      )
    ) {
      return 'code';
    }
    if (
      /\b(why|compare|tradeoff|trade-off|how does|explain|reason|step|analyze|چرا|مقایسه|تفاوت|تحلیل|چگونه)\b/i.test(
        norm
      )
    ) {
      return 'reasoning';
    }
    if (norm.split(/\s+/).length <= 3 && /\b(hi|hello|hey|thanks|سلام|درود|ممنون|خوبی)\b/i.test(norm)) {
      return 'conversational';
    }
    return 'factual';
  }

  allocate(
    query: string,
    {
      requestedEffort = 'auto',
      enabled = true,
    }: { requestedEffort?: ReasoningEffort | 'auto'; enabled?: boolean } = {}
  ): ThinkingBudgetDecision {
    const category = this.classifyTask(query);
    const tokens = tokenize(query);
    const charLen = query.trim().length;

    if (!enabled) {
      return {
        complexity: 'moderate',
        category,
        effort: 'standard',
        needsRetrieval: category !== 'arithmetic' && category !== 'conversational',
        needsVerification: true,
        maxRefinementSteps: 1,
        maxRetries: 0,
        tokenBudget: 256,
        timeBudgetMs: 8000,
        rationale: 'Thinking budget module disabled (fixed baseline allocation).',
      };
    }

    if (charLen < 2) {
      return {
        complexity: 'ambiguous',
        category,
        effort: 'abstain',
        needsRetrieval: false,
        needsVerification: true,
        maxRefinementSteps: 0,
        maxRetries: 0,
        tokenBudget: 32,
        timeBudgetMs: 500,
        rationale: 'Query too short or underspecified; abstain before expensive inference.',
      };
    }

    if (category === 'arithmetic') {
      return {
        complexity: 'simple',
        category,
        effort: requestedEffort === 'auto' ? 'fast' : requestedEffort,
        needsRetrieval: false,
        needsVerification: true,
        maxRefinementSteps: 1,
        maxRetries: 0,
        tokenBudget: 64,
        timeBudgetMs: 1200,
        rationale: 'Deterministic arithmetic detected: skip heavy retrieval, enforce AST verification.',
      };
    }

    if (category === 'conversational') {
      return {
        complexity: 'trivial',
        category,
        effort: requestedEffort === 'auto' ? 'fast' : requestedEffort,
        needsRetrieval: false,
        needsVerification: false,
        maxRefinementSteps: 1,
        maxRetries: 0,
        tokenBudget: 96,
        timeBudgetMs: 2500,
        rationale: 'Conversational turn: fast budget without heavy verification overhead.',
      };
    }

    const isComplex =
      category === 'reasoning' ||
      category === 'code' ||
      tokens.length >= 10 ||
      requestedEffort === 'deep';

    if (isComplex) {
      return {
        complexity: 'complex',
        category,
        effort: requestedEffort === 'auto' ? 'deep' : requestedEffort,
        needsRetrieval: true,
        needsVerification: true,
        maxRefinementSteps: 3,
        maxRetries: 2,
        tokenBudget: 420,
        timeBudgetMs: 18000,
        rationale: `Multi-factor ${category} query (${tokens.length} content tokens): full retrieval, multi-step refinement, and strict verification.`,
      };
    }

    return {
      complexity: 'moderate',
      category,
      effort: requestedEffort === 'auto' ? 'standard' : requestedEffort,
      needsRetrieval: true,
      needsVerification: true,
      maxRefinementSteps: 2,
      maxRetries: 1,
      tokenBudget: 240,
      timeBudgetMs: 10000,
      rationale: `Standard ${category} query: hybrid retrieval + independent verification with up to 2 refinement passes.`,
    };
  }
}

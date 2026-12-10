import {
  buildCalibratorFeatures,
  LogisticCalibrator,
} from '../learning/fastWeights.ts';
import { normalizeText, tokenize } from './text.ts';
import type {
  ErrorCategory,
  KnowledgeHit,
  MemoryRecallHit,
  StrategyKind,
  TaskCategory,
  VerificationResult,
} from '../types.ts';

// ============================================================================
// Safe Recursive-Descent Arithmetic AST Parser (Zero eval / Function)
// ============================================================================
export function calculateArithmetic(expression: string): string {
  const source = normalizeText(expression)
    .replace(/[=؟?]/g, '')
    .replace(/×/g, '*')
    .replace(/÷/g, '/')
    .replace(/\s+/g, '');

  const tokens = source.match(/\d+(?:\.\d+)?|[()+\-*/^]/g) || [];
  if (!tokens.length || tokens.join('') !== source) {
    throw new Error('Invalid arithmetic expression.');
  }

  let index = 0;

  const primary = (): number => {
    const token = tokens[index++];
    if (token === '(') {
      const value = additive();
      if (tokens[index++] !== ')') {
        throw new Error('Unclosed parenthesis.');
      }
      return value;
    }
    if (token === '-') return -unary();
    if (token === '+') return unary();
    if (token === undefined || !Number.isFinite(Number(token))) {
      throw new Error('Expected numeric literal.');
    }
    return Number(token);
  };

  const power = (): number => {
    const base = primary();
    if (tokens[index] === '^') {
      index++;
      return Math.pow(base, power());
    }
    return base;
  };

  const unary = (): number => {
    if (tokens[index] === '-') {
      index++;
      return -unary();
    }
    if (tokens[index] === '+') {
      index++;
      return unary();
    }
    return power();
  };

  const multiplicative = (): number => {
    let value = unary();
    while (tokens[index] === '*' || tokens[index] === '/') {
      const op = tokens[index++];
      const right = unary();
      if (op === '/' && right === 0) throw new Error('Division by zero.');
      value = op === '*' ? value * right : value / right;
    }
    return value;
  };

  function additive(): number {
    let value = multiplicative();
    while (tokens[index] === '+' || tokens[index] === '-') {
      const op = tokens[index++];
      const right = multiplicative();
      value = op === '+' ? value + right : value - right;
    }
    return value;
  }

  const result = additive();
  if (index !== tokens.length || !Number.isFinite(result)) {
    throw new Error('Arithmetic result out of bounds.');
  }
  return Number.isInteger(result) ? String(result) : String(Number(result.toFixed(8)));
}

export function looksLikeMath(query: string): boolean {
  const s = normalizeText(query)
    .replace(/[=؟?]/g, '')
    .replace(/×/g, '*')
    .replace(/÷/g, '/');
  return /\d/.test(s) && /[+\-*/^]/.test(s) && /^[\d\s.+\-*/^()]+$/.test(s);
}

// ============================================================================
// Independent Verification Core
// ============================================================================
export class IndependentVerificationCore {
  evaluate({
    question,
    candidateAnswer,
    category,
    strategy,
    strategySuccessRate = 0.65,
    knowledgeHits,
    memoryHits,
    confidenceThreshold = 0.52,
    calibrator,
  }: {
    question: string;
    candidateAnswer: string;
    category: TaskCategory;
    strategy: StrategyKind;
    strategySuccessRate?: number;
    knowledgeHits: KnowledgeHit[];
    memoryHits: MemoryRecallHit[];
    confidenceThreshold?: number;
    calibrator?: LogisticCalibrator;
  }): VerificationResult {
    const notes: string[] = [];
    const contradictions: string[] = [];
    const citations: VerificationResult['citations'] = [];

    const answerNorm = normalizeText(candidateAnswer);
    const questionTokens = tokenize(question);
    const answerTokens = new Set(tokenize(candidateAnswer));

    // 1. Deterministic Arithmetic Verification
    let arithmeticCheck: VerificationResult['arithmeticCheck'] = { applied: false };
    if (category === 'arithmetic' || looksLikeMath(question)) {
      try {
        const expected = calculateArithmetic(question);
        const matched =
          answerNorm === normalizeText(expected) ||
          answerNorm.includes(normalizeText(expected));
        arithmeticCheck = {
          applied: true,
          expression: question.trim(),
          expected,
          matched,
        };
        if (matched) {
          notes.push(`Deterministic AST evaluator verified result = ${expected}.`);
        } else {
          contradictions.push(
            `Arithmetic mismatch: deterministic AST expected ${expected}, candidate stated "${candidateAnswer.slice(0, 60)}".`
          );
        }
      } catch (err) {
        notes.push(
          `Arithmetic parser rejected expression: ${err instanceof Error ? err.message : String(err)}`
        );
      }
    }

    // 2. Source & Fact Consistency Verification
    let bestEvidenceScore = 0;
    for (const kh of knowledgeHits.slice(0, 4)) {
      const evTokens = tokenize(kh.chunk.text);
      const overlap =
        evTokens.length > 0
          ? evTokens.filter((t) => answerTokens.has(t)).length /
            Math.max(1, Math.min(evTokens.length, 10))
          : 0;
      const weighted = Math.min(1, 0.5 * kh.rrfScore * 20 + 0.5 * overlap);
      if (weighted > bestEvidenceScore) bestEvidenceScore = weighted;
      citations.push({
        id: kh.chunk.id,
        title: kh.chunk.title,
        source: kh.chunk.source,
        score: Number(kh.rrfScore.toFixed(4)),
        verified: kh.chunk.verified,
      });
    }

    for (const mh of memoryHits.slice(0, 3)) {
      const memTokens = tokenize(mh.item.text);
      const overlap =
        memTokens.length > 0
          ? memTokens.filter((t) => answerTokens.has(t)).length /
            Math.max(1, Math.min(memTokens.length, 10))
          : 0;
      const weighted = Math.min(1, 0.55 * mh.score + 0.45 * overlap) * (mh.item.verified ? 1 : 0.85);
      if (weighted > bestEvidenceScore) bestEvidenceScore = weighted;
      citations.push({
        id: mh.item.id,
        title: `Memory (${mh.item.tier})`,
        source: mh.item.source,
        score: mh.score,
        verified: mh.item.verified,
      });
    }

    // 3. Contradiction checks (conflicting numbers or explicit abstention phrases)
    const answerNums = (answerNorm.match(/\b\d+(?:\.\d+)?\b/g) || []).filter(Boolean);
    const evidenceNums = new Set(
      knowledgeHits
        .slice(0, 2)
        .flatMap((k) => normalizeText(k.chunk.text).match(/\b\d+(?:\.\d+)?\b/g) || [])
    );
    if (
      category !== 'arithmetic' &&
      knowledgeHits.length > 0 &&
      knowledgeHits[0].rrfScore > 0.025 &&
      evidenceNums.size > 0 &&
      answerNums.length > 0
    ) {
      const unmatchedNum = answerNums.find((n) => !evidenceNums.has(n));
      if (unmatchedNum && strategy === 'open_weight_rag') {
        contradictions.push(
          `Numeric value "${unmatchedNum}" in candidate answer is not supported by top retrieved evidence.`
        );
      }
    }

    // Check explicit contradiction between top 2 verified KB chunks if opposite polarity
    if (knowledgeHits.length >= 2) {
      const t0 = normalizeText(knowledgeHits[0].chunk.text);
      const t1 = normalizeText(knowledgeHits[1].chunk.text);
      if (
        (t0.includes(' نیست ') && !t1.includes(' نیست ') && questionTokens.some((q) => t0.includes(q) && t1.includes(q))) ||
        (t0.includes(' not ') && !t1.includes(' not ') && questionTokens.some((q) => t0.includes(q) && t1.includes(q)))
      ) {
        notes.push('Potential polarity tension detected across top two retrieved documents.');
      }
    }

    // 4. Raw independent confidence (never copied blindly from an LLM)
    let rawConfidence = 0.25;
    if (arithmeticCheck.applied) {
      rawConfidence = arithmeticCheck.matched ? 0.99 : 0.08;
    } else if (category === 'conversational') {
      rawConfidence = candidateAnswer.trim().length > 2 ? 0.82 : 0.3;
    } else if (strategy === 'abstain' || !candidateAnswer.trim()) {
      rawConfidence = 0.1;
    } else {
      const hasVerifiedCitation = citations.some((c) => c.verified);
      rawConfidence = Math.min(
        0.95,
        0.18 +
          0.56 * bestEvidenceScore +
          (hasVerifiedCitation ? 0.14 : 0) +
          (contradictions.length === 0 ? 0.06 : -0.35)
      );
    }

    rawConfidence = Math.max(0.03, Math.min(0.99, rawConfidence));

    // 5. Confidence Calibration
    const features = buildCalibratorFeatures(
      rawConfidence,
      strategySuccessRate,
      strategy,
      category
    );
    const calibratedConfidence =
      calibrator && calibrator.active
        ? 0.5 * rawConfidence + 0.5 * calibrator.predict(features)
        : rawConfidence;

    const uncertainty = Number((1 - calibratedConfidence).toFixed(4));

    // 6. Error classification & recommended action
    let errorCategory: ErrorCategory = 'none';
    let passed = true;
    let abstained = false;
    let recommendedAction: VerificationResult['recommendedAction'] = 'accept';

    if (arithmeticCheck.applied && !arithmeticCheck.matched) {
      passed = false;
      errorCategory = 'arithmetic_mismatch';
      recommendedAction = 'retry_switch_strategy';
    } else if (contradictions.length > 0) {
      passed = false;
      errorCategory = 'contradiction';
      recommendedAction = 'refine';
    } else if (
      category !== 'conversational' &&
      category !== 'arithmetic' &&
      bestEvidenceScore < 0.18 &&
      calibratedConfidence < confidenceThreshold
    ) {
      passed = false;
      abstained = true;
      errorCategory = 'low_evidence';
      recommendedAction = 'abstain';
      notes.push(
        `Calibrated confidence (${(calibratedConfidence * 100).toFixed(1)}%) below threshold (${(confidenceThreshold * 100).toFixed(0)}%) with insufficient grounded evidence.`
      );
    } else if (calibratedConfidence < confidenceThreshold) {
      passed = false;
      errorCategory = 'ungrounded_claim';
      recommendedAction = 'refine';
    }

    if (passed) {
      notes.push(
        `Verification passed (evidence=${(bestEvidenceScore * 100).toFixed(0)}%, calibrated=${(calibratedConfidence * 100).toFixed(1)}%).`
      );
    }

    return {
      passed,
      rawConfidence: Number(rawConfidence.toFixed(4)),
      calibratedConfidence: Number(calibratedConfidence.toFixed(4)),
      uncertainty,
      abstained,
      errorCategory,
      arithmeticCheck: arithmeticCheck.applied ? arithmeticCheck : undefined,
      evidenceSupportScore: Number(bestEvidenceScore.toFixed(4)),
      contradictions,
      citations,
      notes,
      recommendedAction,
    };
  }
}

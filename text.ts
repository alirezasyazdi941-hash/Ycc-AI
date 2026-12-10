export const FEATURE_DIM = 128;

const PERSIAN_STOP_WORDS = new Set(
  (
    'و در به از که این را با است برای آن یک هم یا تا بر هر نیز می شد شده شود بود باشد دارد ' +
    'چه چی چیست کیست کجاست کجا کدام چرا چگونه چطور چند کن بگو درباره لطفا'
  ).split(' ')
);

const ENGLISH_STOP_WORDS = new Set(
  (
    'the a an and or but if then else when where why how what who which is are was were be been ' +
    'being have has had do does did will would could should can of in on at to for with by from as into about'
  ).split(' ')
);

export function normalizeText(value: string): string {
  return String(value ?? '')
    .replace(/[ي]/g, 'ی')
    .replace(/[ك]/g, 'ک')
    .replace(/[\u064B-\u065F\u0640]/g, '')
    .replace(/\u200c/g, ' ')
    .replace(/[۰-۹]/g, (d) => String('۰۱۲۳۴۵۶۷۸۹'.indexOf(d)))
    .replace(/[٠-٩]/g, (d) => String('٠١٢٣٤٥٦٧٨٩'.indexOf(d)))
    .toLowerCase()
    .trim();
}

export function detectLanguage(text: string): 'fa' | 'en' {
  const persianChars = (text.match(/[\u0600-\u06FF]/g) || []).length;
  return persianChars >= 2 ? 'fa' : 'en';
}

export function tokenize(value: string): string[] {
  return normalizeText(value)
    .replace(/[^\p{L}\p{N}\s]/gu, ' ')
    .split(/\s+/)
    .filter(
      (w) =>
        w.length > 1 &&
        !PERSIAN_STOP_WORDS.has(w) &&
        !ENGLISH_STOP_WORDS.has(w)
    );
}

export function termsWithCharTrigrams(value: string): string[] {
  const out: string[] = [];
  for (const w of tokenize(value)) {
    out.push(`w:${w}`);
    const padded = `#${w}#`;
    if (padded.length > 3) {
      for (let i = 0; i + 3 <= padded.length; i++) {
        out.push(`g:${padded.slice(i, i + 3)}`);
      }
    }
  }
  return out;
}

export function fnv1aHash(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

export function normalizedContentHash(text: string): string {
  const norm = normalizeText(text).replace(/\s+/g, ' ');
  return `${norm.length}:${fnv1aHash(norm).toString(16)}`;
}

/**
 * Deterministic 128-d lexical + char-trigram feature hashing vector.
 * Explicitly NOT a pretrained semantic embedding; used for fast local similarity and as input to LearnedProjection.
 */
export function embedLexical(text: string): Float32Array {
  const vector = new Float32Array(FEATURE_DIM);
  const words = tokenize(text);
  for (const word of words) {
    vector[fnv1aHash(`w:${word}`) % FEATURE_DIM] += 1;
    const padded = ` ${word} `;
    for (let i = 0; i < padded.length - 2; i++) {
      vector[fnv1aHash(`c:${padded.slice(i, i + 3)}`) % FEATURE_DIM] += 0.35;
    }
  }
  let norm = 0;
  for (let i = 0; i < vector.length; i++) norm += vector[i] * vector[i];
  const inv = 1 / (Math.sqrt(norm) || 1);
  for (let i = 0; i < vector.length; i++) vector[i] *= inv;
  return vector;
}

export function cosineSimilarity(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let sum = 0;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) sum += (a[i] || 0) * (b[i] || 0);
  return sum;
}

export function escapeHTML(value: string): string {
  return String(value ?? '').replace(/[&<>"']/g, (c) => {
    switch (c) {
      case '&':
        return '&amp;';
      case '<':
        return '&lt;';
      case '>':
        return '&gt;';
      case '"':
        return '&quot;';
      default:
        return '&#39;';
    }
  });
}

export function mulberry32(seed = 1): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffleInPlace<T>(items: T[], rand: () => number): T[] {
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
  return items;
}

export const yieldToUI = (): Promise<void> =>
  new Promise((resolve) => setTimeout(resolve, 0));

export class AdamOptimizer {
  lr: number;
  beta1: number;
  beta2: number;
  eps: number;
  t = 0;
  m: Float32Array;
  v: Float32Array;

  constructor(
    size: number,
    { lr = 0.01, beta1 = 0.9, beta2 = 0.999, eps = 1e-8 } = {}
  ) {
    this.lr = lr;
    this.beta1 = beta1;
    this.beta2 = beta2;
    this.eps = eps;
    this.m = new Float32Array(size);
    this.v = new Float32Array(size);
  }

  step(params: Float32Array, grads: ArrayLike<number>): void {
    this.t++;
    const c1 = 1 - Math.pow(this.beta1, this.t);
    const c2 = 1 - Math.pow(this.beta2, this.t);
    for (let i = 0; i < params.length; i++) {
      const g = grads[i];
      this.m[i] = this.beta1 * this.m[i] + (1 - this.beta1) * g;
      this.v[i] = this.beta2 * this.v[i] + (1 - this.beta2) * g * g;
      params[i] -=
        (this.lr * (this.m[i] / c1)) / (Math.sqrt(this.v[i] / c2) + this.eps);
    }
  }
}

export function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
}

export function computeBinaryMetrics(
  probs: number[],
  labels: number[],
  bins = 10
): { n: number; logLoss: number; brier: number; accuracy: number; ece: number } {
  const n = probs.length;
  if (!n) return { n: 0, logLoss: NaN, brier: NaN, accuracy: NaN, ece: NaN };
  const EPS = 1e-12;
  let logLoss = 0;
  let brier = 0;
  let correct = 0;
  const bucket = Array.from({ length: bins }, () => ({
    count: 0,
    conf: 0,
    hit: 0,
  }));
  for (let i = 0; i < n; i++) {
    const p = Math.min(1 - EPS, Math.max(EPS, probs[i]));
    const y = labels[i];
    logLoss += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
    brier += (p - y) ** 2;
    if ((p >= 0.5 ? 1 : 0) === y) correct++;
    const b = bucket[Math.min(bins - 1, Math.floor(p * bins))];
    b.count++;
    b.conf += p;
    b.hit += y;
  }
  let ece = 0;
  for (const b of bucket) {
    if (b.count) ece += (b.count / n) * Math.abs(b.conf / b.count - b.hit / b.count);
  }
  return {
    n,
    logLoss: logLoss / n,
    brier: brier / n,
    accuracy: correct / n,
    ece,
  };
}

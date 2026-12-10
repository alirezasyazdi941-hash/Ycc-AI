import {
  cosineSimilarity,
  embedLexical,
  normalizeText,
  termsWithCharTrigrams,
  tokenize,
} from '../core/text.ts';
import { idbGet, idbSet } from '../memory/idb.ts';
import type { KnowledgeChunk, KnowledgeHit } from '../types.ts';

const IDB_KB_KEY = 'nononick-ycca-kb-v1';

interface SeedEntry {
  title: string;
  text: string;
  source: string;
  category: string;
  tags: string[];
  verified: boolean;
}

const DEFAULT_NONONICK_DOCS: SeedEntry[] = [
  {
    title: 'Nononick YCCA Platform Overview',
    text: 'Nononick YCCA AI is an independent cognitive web intelligence assistant built for the Nononick website. It runs without OpenAI, Anthropic, Gemini, or any external commercial AI APIs, supporting both browser-local WebGPU/WASM execution and an optional self-hosted inference server.',
    source: 'nononick-docs/overview.md',
    category: 'nononick',
    tags: ['nononick', 'ycca', 'independence'],
    verified: true,
  },
  {
    title: 'معرفی پلتفرم نونونیک (Nononick YCCA)',
    text: 'هوش مصنوعی Nononick YCCA یک دستیار شناختی مستقل برای وب‌سایت نونونیک است که بدون نیاز به APIهای تجاری مثل OpenAI، Anthropic یا Gemini کار می‌کند. این سیستم هم در حالت کاملاً محلی داخل مرورگر (WebGPU/WASM و IndexedDB) و هم با سرور خودمیزبان (Self-Hosted) قابل اجراست.',
    source: 'nononick-docs/overview-fa.md',
    category: 'nononick',
    tags: ['nononick', 'persian', 'independence'],
    verified: true,
  },
  {
    title: 'Eight YCCA Cognitive Modules',
    text: 'YCCA coordinates eight modules: (1) Nested Cognitive Memory across 6 tiers, (2) Fast-Weight Adaptation with Adam and held-out rollback, (3) Dynamic Thinking Budget, (4) Independent Verification Core with AST math & contradiction checks, (5) Experience-to-Strategy Learning, (6) Iterative & Neural Refinement, (7) Continual Skill Consolidation with retention gating, and (8) Modular Architecture Evolution.',
    source: 'nononick-docs/architecture.md',
    category: 'architecture',
    tags: ['ycca', 'modules', 'cognitive'],
    verified: true,
  },
  {
    title: 'Nested Cognitive Memory Tiers',
    text: 'YCCA Nested Cognitive Memory separates Working Memory (7 active items), Short-Term Conversational Memory, Episodic Experience Memory, Consolidated Skill Memory, Explicit Knowledge Memory, and Long-Term Semantic Prototypes. Only top-k relevant items are retrieved per query rather than dumping entire memory into prompts.',
    source: 'nononick-docs/memory.md',
    category: 'architecture',
    tags: ['memory', 'nested', 'indexeddb'],
    verified: true,
  },
  {
    title: 'Fast-Weight Adaptation vs Memory Storage',
    text: 'YCCA strictly separates trainable parameters from memory text. Module 2 updates a 7-weight LogisticCalibrator, a 128x128 InfoNCE LearnedProjection (16,384 weights), and a compact YNLC recurrent core using analytic gradients and Adam, accepting updates only when held-out validation improves.',
    source: 'nononick-docs/fast-weights.md',
    category: 'architecture',
    tags: ['fast-weights', 'adam', 'calibration'],
    verified: true,
  },
  {
    title: 'Independent Verification & Abstention',
    text: 'The Verification Core never accepts raw language-model confidence as proof. It uses a recursive-descent arithmetic AST parser (never eval), checks evidence overlap and numeric consistency against retrieved sources, estimates calibrated uncertainty, and triggers retry, strategy switching, or explicit abstention when evidence is weak.',
    source: 'nononick-docs/verification.md',
    category: 'architecture',
    tags: ['verification', 'ast', 'abstention'],
    verified: true,
  },
  {
    title: 'Browser-Local vs Self-Hosted Modes',
    text: 'Browser-Local Mode runs open-weight quantized ONNX models via WebGPU/WASM or the built-in YNLC engine, storing state in IndexedDB with zero server calls. Self-Hosted Mode routes /api/infer through a private Express backend to your own Ollama, llama.cpp, or vLLM server without exposing private credentials in client JavaScript.',
    source: 'nononick-docs/deployment.md',
    category: 'deployment',
    tags: ['browser-local', 'self-hosted', 'webgpu', 'ollama'],
    verified: true,
  },
  {
    title: 'Nononick Floating Chat Widget Integration',
    text: 'Any Nononick website page can embed the floating cognitive assistant using a single script tag pointing to /nononick-widget.js with data-mode ("local" or "server"), data-lang ("en" or "fa"), and data-title attributes. It supports RTL Persian and LTR English, streaming, source citations, feedback, and diagnostics.',
    source: 'nononick-docs/widget.md',
    category: 'widget',
    tags: ['widget', 'embed', 'rtl', 'ltr'],
    verified: true,
  },
  {
    title: 'راهنمای نصب ویجت چت نونونیک',
    text: 'برای افزودن دستیار شناور نونونیک به هر صفحه وب کافی است تگ اسکریپت /nononick-widget.js را قرار دهید. این ویجت از زبان فارسی راست‌به‌چپ (RTL) و انگلیسی (LTR)، نمایش منابع، بودجه تفکر، ثبت بازخورد و پنل تشخیص شناختی پشتیبانی می‌کند.',
    source: 'nononick-docs/widget-fa.md',
    category: 'widget',
    tags: ['widget', 'persian', 'embed'],
    verified: true,
  },
  {
    title: 'Security & Privacy Architecture',
    text: 'Nononick YCCA enforces input validation, HTML escaping against XSS, SSRF checks on server inference endpoints, path-confined JSON data storage, rate-limited API routes, and HMAC-signed admin sessions without storing secrets in browser localStorage.',
    source: 'nononick-docs/security.md',
    category: 'security',
    tags: ['security', 'privacy', 'xss', 'ssrf'],
    verified: true,
  },
];

export interface KnowledgeSnapshot {
  schema: 'nononick-ycca-kb/v1';
  exportedAt: string;
  chunks: KnowledgeChunk[];
}

interface InvertedCache {
  df: Map<string, number>;
  avgLen: number;
  termSets: Array<{ id: string; tf: Map<string, number>; len: number; vec: Float32Array }>;
}

export class KnowledgeBase {
  private chunks: KnowledgeChunk[] = [];
  private cache: InvertedCache | null = null;
  private idCounter = 1;

  constructor() {
    this.seedDefaults();
  }

  seedDefaults(): void {
    if (this.chunks.length > 0) return;
    for (const doc of DEFAULT_NONONICK_DOCS) {
      this.addRawChunk({
        docId: `seed-${this.idCounter}`,
        title: doc.title,
        text: doc.text,
        source: doc.source,
        category: doc.category,
        chunkIndex: 0,
        verified: doc.verified,
        confidence: 0.96,
        tags: doc.tags,
      });
    }
  }

  async load(): Promise<void> {
    const saved = await idbGet<KnowledgeSnapshot>(IDB_KB_KEY);
    if (saved && saved.schema === 'nononick-ycca-kb/v1' && Array.isArray(saved.chunks) && saved.chunks.length > 0) {
      this.chunks = saved.chunks;
      this.idCounter =
        this.chunks.reduce((max, c) => {
          const n = parseInt(c.id.replace(/\D/g, ''), 10);
          return Number.isFinite(n) && n >= max ? n + 1 : max;
        }, 1) || 1;
      this.cache = null;
    }
  }

  async persist(): Promise<void> {
    await idbSet(IDB_KB_KEY, this.exportSnapshot());
  }

  getAllChunks(): KnowledgeChunk[] {
    return this.chunks.slice();
  }

  size(): number {
    return this.chunks.length;
  }

  private addRawChunk(
    input: Omit<KnowledgeChunk, 'id' | 'createdAt' | 'updatedAt'>
  ): KnowledgeChunk {
    const now = Date.now();
    const normNew = normalizeText(input.text);
    const existing = this.chunks.find((c) => normalizeText(c.text) === normNew);
    if (existing) return existing;

    const chunk: KnowledgeChunk = {
      ...input,
      id: `kb-${this.idCounter++}`,
      createdAt: now,
      updatedAt: now,
    };
    this.chunks.push(chunk);
    this.cache = null;
    return chunk;
  }

  /**
   * Structure-aware ingestion for Markdown, HTML text, JSON, FAQ pairs, or plain documents.
   */
  ingestDocument({
    title,
    content,
    source,
    category = 'custom',
    verified = false,
    tags = [],
    maxChunkChars = 480,
  }: {
    title: string;
    content: string;
    source: string;
    category?: string;
    verified?: boolean;
    tags?: string[];
    maxChunkChars?: number;
  }): { chunksAdded: number; chunks: KnowledgeChunk[] } {
    const cleaned = content
      .replace(/<script[\s\S]*?<\/script>/gi, ' ')
      .replace(/<style[\s\S]*?<\/style>/gi, ' ')
      .replace(/<[^>]+>/g, ' ')
      .replace(/\r\n/g, '\n')
      .trim();

    if (!cleaned) return { chunksAdded: 0, chunks: [] };

    const docId = `doc-${Date.now()}-${this.idCounter}`;
    const rawSections: Array<{ subTitle: string; body: string }> = [];

    // Try JSON structured array or ycca-neuromem-agent schema first
    if (cleaned.startsWith('{') || cleaned.startsWith('[')) {
      try {
        const parsed = JSON.parse(cleaned) as unknown;
        if (
          parsed &&
          typeof parsed === 'object' &&
          !Array.isArray(parsed) &&
          Array.isArray((parsed as { knowledge?: unknown }).knowledge)
        ) {
          const list = (parsed as { knowledge: unknown[] }).knowledge;
          const added: KnowledgeChunk[] = [];
          list.forEach((entry, idx) => {
            if (typeof entry === 'string' && entry.trim()) {
              added.push(
                this.addRawChunk({
                  docId,
                  title: `${title} #${idx + 1}`,
                  text: entry.trim(),
                  source,
                  category,
                  chunkIndex: idx,
                  verified,
                  confidence: verified ? 0.92 : 0.72,
                  tags,
                })
              );
            }
          });
          return { chunksAdded: added.length, chunks: added };
        }

        if (Array.isArray(parsed)) {
          const added: KnowledgeChunk[] = [];
          parsed.forEach((entry, idx) => {
            const text =
              typeof entry === 'string'
                ? entry
                : entry && typeof entry === 'object'
                  ? Object.entries(entry as Record<string, unknown>)
                      .map(([k, v]) => `${k}: ${String(v)}`)
                      .join(' · ')
                  : '';
            if (text.trim()) {
              added.push(
                this.addRawChunk({
                  docId,
                  title: `${title} #${idx + 1}`,
                  text: text.trim(),
                  source,
                  category,
                  chunkIndex: idx,
                  verified,
                  confidence: verified ? 0.9 : 0.7,
                  tags,
                })
              );
            }
          });
          return { chunksAdded: added.length, chunks: added };
        }
      } catch {
        // Not valid JSON, fall back to Markdown/paragraph chunking
      }
    }

    // Markdown heading & paragraph splitting
    const blocks = cleaned.split(/\n{2,}|(?=^#{1,3}\s)/m).map((b) => b.trim()).filter(Boolean);
    let currentHeading = title;
    for (const block of blocks) {
      if (/^#{1,3}\s+/.test(block)) {
        const lines = block.split('\n');
        currentHeading = lines[0].replace(/^#{1,3}\s+/, '').trim() || title;
        const rest = lines.slice(1).join(' ').trim();
        if (rest) rawSections.push({ subTitle: currentHeading, body: rest });
      } else if (block.length <= maxChunkChars) {
        rawSections.push({ subTitle: currentHeading, body: block });
      } else {
        // Sentence-boundary chunking
        const sentences = block.split(/(?<=[.!?؟۔])\s+/);
        let acc = '';
        for (const s of sentences) {
          if (acc && acc.length + s.length > maxChunkChars) {
            rawSections.push({ subTitle: currentHeading, body: acc.trim() });
            acc = s;
          } else {
            acc = acc ? `${acc} ${s}` : s;
          }
        }
        if (acc.trim()) rawSections.push({ subTitle: currentHeading, body: acc.trim() });
      }
    }

    const created: KnowledgeChunk[] = [];
    rawSections.forEach((sec, idx) => {
      created.push(
        this.addRawChunk({
          docId,
          title: sec.subTitle,
          text: sec.body,
          source,
          category,
          chunkIndex: idx,
          verified,
          confidence: verified ? 0.92 : 0.72,
          tags,
        })
      );
    });

    return { chunksAdded: created.length, chunks: created };
  }

  /**
   * Loads the bundled Persian enriched YCCA dataset (/assets/aistudio/ycca-scientist-enriched_3176c654.json).
   */
  async loadBundledPersianDataset(limit = 471): Promise<{ loaded: number; total: number }> {
    const resp = await fetch('/assets/aistudio/ycca-scientist-enriched_3176c654.json');
    if (!resp.ok) throw new Error(`HTTP ${resp.status} loading Persian dataset`);
    const data = (await resp.json()) as {
      schema?: string;
      knowledge?: string[];
    };
    const list = Array.isArray(data.knowledge) ? data.knowledge.slice(0, limit) : [];
    let added = 0;
    list.forEach((fact, idx) => {
      if (typeof fact !== 'string' || !fact.trim()) return;
      const before = this.chunks.length;
      this.addRawChunk({
        docId: 'ycca-scientist-enriched',
        title: `Persian Fact #${idx + 1}`,
        text: fact.trim(),
        source: 'ycca-scientist-enriched.json',
        category: 'persian-kb',
        chunkIndex: idx,
        verified: true,
        confidence: 0.9,
        tags: ['persian', 'knowledge', 'ycca-scientist'],
      });
      if (this.chunks.length > before) added++;
    });
    await this.persist();
    return { loaded: added, total: this.chunks.length };
  }

  private buildIndex(): InvertedCache {
    const df = new Map<string, number>();
    let totalLen = 0;
    const termSets: InvertedCache['termSets'] = [];

    for (const chunk of this.chunks) {
      const terms = termsWithCharTrigrams(`${chunk.title} ${chunk.text}`);
      const tf = new Map<string, number>();
      for (const t of terms) tf.set(t, (tf.get(t) ?? 0) + 1);
      totalLen += terms.length;
      for (const t of tf.keys()) df.set(t, (df.get(t) ?? 0) + 1);
      termSets.push({
        id: chunk.id,
        tf,
        len: terms.length || 1,
        vec: embedLexical(`${chunk.title} ${chunk.text}`),
      });
    }

    const cache: InvertedCache = {
      df,
      avgLen: totalLen / Math.max(1, this.chunks.length),
      termSets,
    };
    this.cache = cache;
    return cache;
  }

  /**
   * Hybrid BM25 + dense feature vector + Reciprocal Rank Fusion (RRF) search.
   */
  search(
    query: string,
    {
      limit = 5,
      projector,
    }: {
      limit?: number;
      projector?: (vec: Float32Array) => Float32Array;
    } = {}
  ): KnowledgeHit[] {
    if (!this.chunks.length || !query.trim()) return [];
    const idx = this.cache ?? this.buildIndex();
    const N = this.chunks.length;
    const k1 = 1.4;
    const b = 0.75;
    const qTerms = termsWithCharTrigrams(query);
    const qVecRaw = embedLexical(query);
    const qVec = projector ? projector(qVecRaw) : qVecRaw;
    const qWords = new Set(tokenize(query));

    // Score all docs with BM25 and Vector similarity
    const bm25Scores: Array<{ i: number; score: number }> = [];
    const vecScores: Array<{ i: number; score: number }> = [];

    for (let i = 0; i < N; i++) {
      const entry = idx.termSets[i];
      let bm25 = 0;
      for (const qt of qTerms) {
        const tf = entry.tf.get(qt);
        if (!tf) continue;
        const n = idx.df.get(qt) ?? 0;
        const idf = Math.log(1 + (N - n + 0.5) / (n + 0.5));
        const weight = qt.startsWith('w:') ? 1.0 : 0.35;
        bm25 +=
          (weight * idf * tf * (k1 + 1)) /
          (tf + k1 * (1 - b + (b * entry.len) / idx.avgLen));
      }

      const dVec = projector ? projector(entry.vec) : entry.vec;
      const vSim = cosineSimilarity(qVec, dVec);

      bm25Scores.push({ i, score: bm25 });
      vecScores.push({ i, score: vSim });
    }

    const bm25Sorted = bm25Scores.slice().sort((a, b2) => b2.score - a.score);
    const vecSorted = vecScores.slice().sort((a, b2) => b2.score - a.score);

    const bm25Rank = new Map<number, number>();
    const vecRank = new Map<number, number>();
    bm25Sorted.forEach((x, r) => bm25Rank.set(x.i, r + 1));
    vecSorted.forEach((x, r) => vecRank.set(x.i, r + 1));

    const K_RRF = 40;
    const hits: KnowledgeHit[] = [];

    for (let i = 0; i < N; i++) {
      const bm = bm25Scores[i].score;
      const vs = vecScores[i].score;
      const chunk = this.chunks[i];
      const exactTokenMatch = tokenize(`${chunk.title} ${chunk.text}`).some((t) => qWords.has(t));
      if (bm <= 0 && vs <= 0.12 && !exactTokenMatch) continue;

      const rB = bm > 0 ? 1 / (K_RRF + (bm25Rank.get(i) ?? N)) : 0;
      const rV = vs > 0.08 ? 1 / (K_RRF + (vecRank.get(i) ?? N)) : 0;
      const verifiedBoost = chunk.verified ? 0.003 : 0;
      const rrf = rB + rV + verifiedBoost;

      hits.push({
        chunk,
        bm25Score: Number(bm.toFixed(3)),
        vectorScore: Number(vs.toFixed(3)),
        rrfScore: Number(rrf.toFixed(4)),
      });
    }

    hits.sort((a, b2) => b2.rrfScore - a.rrfScore || b2.bm25Score - a.bm25Score);
    return hits.slice(0, limit);
  }

  updateChunk(id: string, patch: Partial<Pick<KnowledgeChunk, 'title' | 'text' | 'verified' | 'category'>>): KnowledgeChunk | null {
    const chunk = this.chunks.find((c) => c.id === id);
    if (!chunk) return null;
    if (typeof patch.title === 'string') chunk.title = patch.title.trim();
    if (typeof patch.text === 'string' && patch.text.trim()) chunk.text = patch.text.trim();
    if (typeof patch.verified === 'boolean') chunk.verified = patch.verified;
    if (typeof patch.category === 'string') chunk.category = patch.category.trim();
    chunk.updatedAt = Date.now();
    this.cache = null;
    return chunk;
  }

  deleteChunk(id: string): boolean {
    const before = this.chunks.length;
    this.chunks = this.chunks.filter((c) => c.id !== id);
    if (this.chunks.length !== before) {
      this.cache = null;
      return true;
    }
    return false;
  }

  exportSnapshot(): KnowledgeSnapshot {
    return {
      schema: 'nononick-ycca-kb/v1',
      exportedAt: new Date().toISOString(),
      chunks: this.chunks,
    };
  }

  importSnapshot(raw: unknown): { imported: number } {
    if (!raw || typeof raw !== 'object') throw new Error('Invalid knowledge JSON');
    const obj = raw as Record<string, unknown>;
    if (obj.schema === 'nononick-ycca-kb/v1' && Array.isArray(obj.chunks)) {
      let added = 0;
      for (const c of obj.chunks as KnowledgeChunk[]) {
        if (!c?.text) continue;
        const before = this.chunks.length;
        this.addRawChunk({
          docId: c.docId ?? 'imported',
          title: c.title ?? 'Imported Entry',
          text: c.text,
          source: c.source ?? 'imported-json',
          category: c.category ?? 'custom',
          chunkIndex: c.chunkIndex ?? 0,
          verified: Boolean(c.verified),
          confidence: c.confidence ?? 0.85,
          tags: c.tags ?? [],
        });
        if (this.chunks.length > before) added++;
      }
      return { imported: added };
    }
    if (obj.schema === 'ycca-neuromem-agent' && Array.isArray(obj.knowledge)) {
      let added = 0;
      (obj.knowledge as unknown[]).forEach((entry, idx) => {
        if (typeof entry === 'string' && entry.trim()) {
          const before = this.chunks.length;
          this.addRawChunk({
            docId: 'ycca-agent-import',
            title: `Imported Fact #${idx + 1}`,
            text: entry.trim(),
            source: 'imported-ycca-agent.json',
            category: 'persian-kb',
            chunkIndex: idx,
            verified: true,
            confidence: 0.9,
            tags: ['imported'],
          });
          if (this.chunks.length > before) added++;
        }
      });
      return { imported: added };
    }
    throw new Error('Unsupported knowledge JSON schema');
  }

  evaluateRetrievalQuality(
    projector?: (vec: Float32Array) => Float32Array
  ): { recallAt1: number; recallAt5: number; mrr: number; tested: number } {
    const testPool = this.chunks.slice(0, Math.min(25, this.chunks.length));
    if (!testPool.length) return { recallAt1: 0, recallAt5: 0, mrr: 0, tested: 0 };

    let hit1 = 0;
    let hit5 = 0;
    let rr = 0;

    for (const target of testPool) {
      const words = tokenize(target.text);
      const query = words.slice(0, Math.min(4, Math.max(2, words.length))).join(' ') || target.title;
      const results = this.search(query, { limit: 5, projector });
      const rankIdx = results.findIndex((r) => r.chunk.id === target.id);
      if (rankIdx >= 0) {
        const rank = rankIdx + 1;
        if (rank === 1) hit1++;
        hit5++;
        rr += 1 / rank;
      }
    }

    return {
      recallAt1: Number((hit1 / testPool.length).toFixed(4)),
      recallAt5: Number((hit5 / testPool.length).toFixed(4)),
      mrr: Number((rr / testPool.length).toFixed(4)),
      tested: testPool.length,
    };
  }
}

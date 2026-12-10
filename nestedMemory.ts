import {
  cosineSimilarity,
  embedLexical,
  normalizedContentHash,
  normalizeText,
  tokenize,
} from '../core/text.ts';
import type { MemoryItem, MemoryRecallHit, MemoryTier } from '../types.ts';
import { idbGet, idbSet } from './idb.ts';

const IDB_MEMORY_KEY = 'nested-memory-v1';
const WORKING_LIMIT = 7;
const SHORT_TERM_LIMIT = 24;
const DUPLICATE_COSINE_THRESHOLD = 0.93;

export interface NestedMemorySnapshot {
  schema: 'nononick-ycca-memory/v1';
  version: number;
  cycle: number;
  exportedAt: string;
  items: MemoryItem[];
}

export interface AddMemoryInput {
  tier: MemoryTier;
  text: string;
  summary?: string;
  confidence?: number;
  salience?: number;
  importance?: number;
  source?: string;
  verified?: boolean;
  tags?: string[];
  members?: string[];
}

export class NestedCognitiveMemory {
  private items: MemoryItem[] = [];
  private cycle = 0;
  private version = 1;
  private idCounter = 1;

  async load(): Promise<void> {
    const saved = await idbGet<NestedMemorySnapshot>(IDB_MEMORY_KEY);
    if (saved && saved.schema === 'nononick-ycca-memory/v1' && Array.isArray(saved.items)) {
      this.items = saved.items.map((item) => ({
        ...item,
        vector:
          Array.isArray(item.vector) && item.vector.length > 0
            ? item.vector
            : Array.from(embedLexical(item.text)),
      }));
      this.cycle = saved.cycle ?? 0;
      this.version = saved.version ?? 1;
      this.idCounter =
        this.items.reduce((max, it) => {
          const num = parseInt(it.id.replace(/\D/g, ''), 10);
          return Number.isFinite(num) && num >= max ? num + 1 : max;
        }, 1) || 1;
    }
  }

  async persist(serverSync?: (snap: NestedMemorySnapshot) => Promise<void>): Promise<void> {
    const snap = this.exportSnapshot();
    await idbSet(IDB_MEMORY_KEY, snap);
    if (serverSync) {
      await serverSync(snap);
    }
  }

  getCycle(): number {
    return this.cycle;
  }

  getVersion(): number {
    return this.version;
  }

  getAll(): MemoryItem[] {
    return this.items.slice();
  }

  getByTier(tier: MemoryTier): MemoryItem[] {
    return this.items.filter((i) => i.tier === tier);
  }

  getCountsByTier(): Record<MemoryTier, number> {
    const counts: Record<MemoryTier, number> = {
      working: 0,
      short_term: 0,
      episodic: 0,
      skill: 0,
      knowledge: 0,
      long_term: 0,
    };
    for (const item of this.items) {
      counts[item.tier] = (counts[item.tier] || 0) + 1;
    }
    return counts;
  }

  estimateFootprintKb(): number {
    const jsonBytes = JSON.stringify(this.items).length;
    return Number((jsonBytes / 1024).toFixed(2));
  }

  /**
   * Adds a memory trace with duplicate detection and capacity enforcement on working/short-term buffers.
   */
  add(input: AddMemoryInput): { item: MemoryItem; deduplicated: boolean } {
    const text = input.text.trim();
    const now = Date.now();
    const hash = normalizedContentHash(text);
    const vec = Array.from(embedLexical(text));

    // Check duplicate in same tier or across long_term/knowledge
    const existing = this.items.find((it) => {
      if (it.tier !== input.tier) return false;
      if (it.normalizedHash === hash) return true;
      return cosineSimilarity(it.vector, vec) >= DUPLICATE_COSINE_THRESHOLD;
    });

    if (existing) {
      existing.accessCount += 1;
      existing.salience = Math.min(1, existing.salience + 0.08);
      existing.confidence = Math.max(existing.confidence, input.confidence ?? existing.confidence);
      existing.verified = existing.verified || Boolean(input.verified);
      existing.version += 1;
      existing.updatedAt = now;
      if (input.tags?.length) {
        existing.tags = Array.from(new Set([...(existing.tags ?? []), ...input.tags]));
      }
      this.version += 1;
      return { item: existing, deduplicated: true };
    }

    const item: MemoryItem = {
      id: `mem-${this.idCounter++}`,
      tier: input.tier,
      text,
      summary: input.summary,
      normalizedHash: hash,
      vector: vec,
      confidence: Math.max(0.05, Math.min(1, input.confidence ?? 0.65)),
      salience: Math.max(0.05, Math.min(1, input.salience ?? 0.7)),
      importance: Math.max(1, Math.min(10, input.importance ?? 5)),
      source: input.source ?? 'user-session',
      verified: Boolean(input.verified),
      version: 1,
      accessCount: 1,
      members: input.members ? input.members.slice(0, 8) : undefined,
      tags: input.tags ?? [],
      createdAt: now,
      updatedAt: now,
    };

    this.items.push(item);
    this.enforceTierCapacities();
    this.version += 1;
    return { item, deduplicated: false };
  }

  private enforceTierCapacities(): void {
    const working = this.items.filter((i) => i.tier === 'working');
    if (working.length > WORKING_LIMIT) {
      working.sort((a, b) => a.updatedAt - b.updatedAt);
      const excess = working.slice(0, working.length - WORKING_LIMIT);
      for (const old of excess) {
        old.tier = 'short_term';
        old.updatedAt = Date.now();
      }
    }

    const shortTerm = this.items.filter((i) => i.tier === 'short_term');
    if (shortTerm.length > SHORT_TERM_LIMIT) {
      shortTerm.sort((a, b) => a.updatedAt - b.updatedAt);
      const excess = shortTerm.slice(0, shortTerm.length - SHORT_TERM_LIMIT);
      // Compress overflow short-term entries into an episodic summary trace rather than dumping raw turns
      const compressedText = excess
        .slice(0, 4)
        .map((e) => e.text.slice(0, 90))
        .join(' | ');
      if (compressedText) {
        this.items.push({
          id: `mem-${this.idCounter++}`,
          tier: 'episodic',
          text: `Session summary: ${compressedText}`,
          summary: compressedText.slice(0, 140),
          normalizedHash: normalizedContentHash(compressedText),
          vector: Array.from(embedLexical(compressedText)),
          confidence: 0.6,
          salience: 0.55,
          importance: 4,
          source: 'short-term-compression',
          verified: false,
          version: 1,
          accessCount: 1,
          createdAt: Date.now(),
          updatedAt: Date.now(),
        });
      }
      const excessIds = new Set(excess.map((e) => e.id));
      this.items = this.items.filter((i) => !excessIds.has(i.id));
    }
  }

  /**
   * Relevance-based retrieval across selected tiers. Never loads entire memory into prompts.
   */
  recall(
    query: string,
    {
      limit = 5,
      tiers,
      projector,
      minScore = 0.08,
    }: {
      limit?: number;
      tiers?: MemoryTier[];
      projector?: (vec: Float32Array) => Float32Array;
      minScore?: number;
    } = {}
  ): MemoryRecallHit[] {
    const qVec = embedLexical(query);
    const qProj = projector ? projector(qVec) : null;
    const qTokens = new Set(tokenize(query));
    const allowedTiers = tiers ? new Set(tiers) : null;

    const scored: MemoryRecallHit[] = [];
    for (const item of this.items) {
      if (allowedTiers && !allowedTiers.has(item.tier)) continue;
      const lexicalCos = cosineSimilarity(qVec, item.vector);
      const itemTokens = tokenize(item.text);
      const tokenOverlap =
        qTokens.size > 0
          ? itemTokens.filter((t) => qTokens.has(t)).length / Math.max(1, qTokens.size)
          : 0;
      const lexicalScore = 0.7 * lexicalCos + 0.3 * tokenOverlap;

      let projectedScore = lexicalScore;
      if (qProj && projector) {
        const iProj = projector(Float32Array.from(item.vector));
        projectedScore = cosineSimilarity(qProj, iProj);
      }

      const combinedSimilarity = qProj ? 0.5 * lexicalScore + 0.5 * projectedScore : lexicalScore;
      const tierBoost =
        item.tier === 'skill' || item.tier === 'long_term'
          ? 0.06
          : item.tier === 'knowledge'
            ? 0.05
            : 0;
      const verifiedBoost = item.verified ? 0.05 : 0;
      const finalScore =
        combinedSimilarity * (0.65 + 0.35 * item.salience) + tierBoost + verifiedBoost;

      if (combinedSimilarity >= minScore || tokenOverlap >= 0.4) {
        scored.push({
          item,
          score: Number(finalScore.toFixed(4)),
          lexicalScore: Number(lexicalScore.toFixed(4)),
          projectedScore: Number(projectedScore.toFixed(4)),
        });
      }
    }

    scored.sort((a, b) => b.score - a.score);
    const top = scored.slice(0, limit);
    const now = Date.now();
    for (const hit of top) {
      hit.item.accessCount += 1;
      hit.item.updatedAt = now;
    }
    return top;
  }

  /**
   * Controlled consolidation ("sleep cycle"):
   * 1. Decays unverified episodic traces.
   * 2. Clusters similar episodic traces into compressed long_term semantic prototypes.
   * 3. Moves working items into short_term/episodic cleanly.
   */
  consolidate(): {
    cycle: number;
    consolidatedClusters: number;
    prunedCount: number;
    compressedCount: number;
  } {
    this.cycle += 1;
    const now = Date.now();
    let prunedCount = 0;
    let consolidatedClusters = 0;
    let compressedCount = 0;

    // 1. Decay episodic salience slightly and prune weak unverified traces
    const kept: MemoryItem[] = [];
    for (const item of this.items) {
      if (item.tier === 'episodic') {
        item.salience = Math.max(0.05, item.salience * (item.verified ? 0.96 : 0.85));
        if (!item.verified && item.salience < 0.16 && item.importance < 4) {
          prunedCount++;
          continue;
        }
      }
      kept.push(item);
    }
    this.items = kept;

    // 2. Group similar episodic memories into Long-Term prototypes
    const episodic = this.items.filter((i) => i.tier === 'episodic');
    const visited = new Set<string>();
    const promotedIds = new Set<string>();

    for (let i = 0; i < episodic.length; i++) {
      const seed = episodic[i];
      if (visited.has(seed.id)) continue;
      const cluster = [seed];
      visited.add(seed.id);

      for (let j = i + 1; j < episodic.length; j++) {
        const other = episodic[j];
        if (visited.has(other.id)) continue;
        if (cosineSimilarity(seed.vector, other.vector) >= 0.48) {
          cluster.push(other);
          visited.add(other.id);
        }
      }

      if (cluster.length >= 2 || (seed.verified && seed.importance >= 7)) {
        // Choose most verified / highest importance representative text (no blind string concatenation)
        cluster.sort(
          (a, b) =>
            Number(b.verified) - Number(a.verified) ||
            b.importance - a.importance ||
            b.confidence - a.confidence
        );
        const rep = cluster[0];
        const memberSummaries = cluster.map((c) => c.text.slice(0, 100)).slice(0, 6);

        const existingLt = this.items.find(
          (lt) =>
            lt.tier === 'long_term' &&
            cosineSimilarity(lt.vector, rep.vector) >= 0.65
        );

        if (existingLt) {
          existingLt.members = Array.from(
            new Set([...(existingLt.members ?? []), ...memberSummaries])
          ).slice(0, 8);
          existingLt.confidence = Math.min(
            1,
            Math.max(existingLt.confidence, rep.confidence) + 0.04
          );
          existingLt.verified = existingLt.verified || rep.verified;
          existingLt.version += 1;
          existingLt.updatedAt = now;
        } else {
          this.items.push({
            id: `mem-${this.idCounter++}`,
            tier: 'long_term',
            text: rep.text,
            summary: `Consolidated concept (${cluster.length} traces)`,
            normalizedHash: rep.normalizedHash,
            vector: rep.vector.slice(),
            confidence: Math.min(1, rep.confidence + (cluster.length > 1 ? 0.08 : 0)),
            salience: Math.max(...cluster.map((c) => c.salience)),
            importance: Math.max(...cluster.map((c) => c.importance)),
            source: `sleep-cycle-${this.cycle}`,
            verified: cluster.some((c) => c.verified),
            version: 1,
            accessCount: cluster.reduce((s, c) => s + c.accessCount, 0),
            members: memberSummaries,
            tags: Array.from(new Set(cluster.flatMap((c) => c.tags ?? []))),
            createdAt: now,
            updatedAt: now,
          });
          consolidatedClusters++;
        }

        if (cluster.length >= 2) {
          for (const m of cluster.slice(1)) {
            promotedIds.add(m.id);
            compressedCount++;
          }
        }
      }
    }

    if (promotedIds.size > 0) {
      this.items = this.items.filter((i) => !promotedIds.has(i.id));
    }

    // 3. Compress stale working items to short_term
    for (const item of this.items) {
      if (item.tier === 'working' && now - item.updatedAt > 10 * 60 * 1000) {
        item.tier = 'short_term';
        item.updatedAt = now;
      }
    }

    this.version += 1;
    return {
      cycle: this.cycle,
      consolidatedClusters,
      prunedCount,
      compressedCount,
    };
  }

  updateItem(id: string, patch: Partial<Pick<MemoryItem, 'text' | 'tier' | 'verified' | 'importance' | 'confidence'>>): MemoryItem | null {
    const item = this.items.find((i) => i.id === id);
    if (!item) return null;
    if (typeof patch.text === 'string' && patch.text.trim()) {
      item.text = patch.text.trim();
      item.normalizedHash = normalizedContentHash(item.text);
      item.vector = Array.from(embedLexical(item.text));
    }
    if (patch.tier) item.tier = patch.tier;
    if (typeof patch.verified === 'boolean') item.verified = patch.verified;
    if (typeof patch.importance === 'number') item.importance = patch.importance;
    if (typeof patch.confidence === 'number') item.confidence = patch.confidence;
    item.version += 1;
    item.updatedAt = Date.now();
    this.version += 1;
    return item;
  }

  deleteItem(id: string): boolean {
    const before = this.items.length;
    this.items = this.items.filter((i) => i.id !== id);
    if (this.items.length !== before) {
      this.version += 1;
      return true;
    }
    return false;
  }

  forgetLowConfidence(maxConfidence = 0.45): number {
    const before = this.items.length;
    this.items = this.items.filter(
      (i) => i.verified || i.confidence > maxConfidence || i.tier === 'skill'
    );
    const removed = before - this.items.length;
    if (removed > 0) this.version += 1;
    return removed;
  }

  clearTier(tier?: MemoryTier): void {
    if (!tier) {
      this.items = [];
    } else {
      this.items = this.items.filter((i) => i.tier !== tier);
    }
    this.version += 1;
  }

  exportSnapshot(): NestedMemorySnapshot {
    return {
      schema: 'nononick-ycca-memory/v1',
      version: this.version,
      cycle: this.cycle,
      exportedAt: new Date().toISOString(),
      items: this.items,
    };
  }

  importSnapshot(raw: unknown): { imported: number } {
    if (!raw || typeof raw !== 'object') {
      throw new Error('Invalid memory snapshot JSON');
    }
    const obj = raw as Record<string, unknown>;

    // Support both native nononick-ycca-memory/v1 and legacy ycca-neuromem-agent exports
    if (obj.schema === 'nononick-ycca-memory/v1' && Array.isArray(obj.items)) {
      let count = 0;
      for (const item of obj.items as MemoryItem[]) {
        if (!item?.text) continue;
        this.add({
          tier: item.tier ?? 'episodic',
          text: item.text,
          summary: item.summary,
          confidence: item.confidence,
          salience: item.salience,
          importance: item.importance,
          source: item.source ?? 'imported-json',
          verified: item.verified,
          tags: item.tags,
          members: item.members,
        });
        count++;
      }
      return { imported: count };
    }

    if (obj.schema === 'ycca-neuromem-agent' && obj.memory && typeof obj.memory === 'object') {
      const mem = obj.memory as { episodic?: Array<{ text?: string; importance?: number }>; semantic?: Array<{ text?: string }> };
      let count = 0;
      for (const ep of mem.episodic ?? []) {
        if (!ep?.text) continue;
        this.add({
          tier: 'episodic',
          text: ep.text,
          importance: ep.importance ?? 5,
          source: 'imported-ycca-legacy',
        });
        count++;
      }
      for (const sem of mem.semantic ?? []) {
        if (!sem?.text) continue;
        this.add({
          tier: 'long_term',
          text: sem.text,
          importance: 7,
          verified: true,
          source: 'imported-ycca-legacy',
        });
        count++;
      }
      return { imported: count };
    }

    throw new Error('Unsupported memory export schema');
  }

  formatContextSummary(hits: MemoryRecallHit[], maxChars = 750): string {
    if (!hits.length) return '';
    const lines: string[] = [];
    let total = 0;
    for (const h of hits) {
      const tag = `[${h.item.tier}${h.item.verified ? ':verified' : ':unverified'}]`;
      const line = `${tag} ${h.item.text}`;
      if (total + line.length > maxChars) break;
      lines.push(line);
      total += line.length;
    }
    return lines.join('\n');
  }

  matchesNormalized(a: string, b: string): boolean {
    return normalizeText(a) === normalizeText(b);
  }
}

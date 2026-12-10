import { idbGet, idbSet } from '../memory/idb.ts';
import type { AblationConfig, CognitiveModuleSpec } from '../types.ts';

const IDB_REGISTRY_KEY = 'ycca-module-registry-v1';

export interface ModuleConfigSnapshot {
  schema: 'nononick-ycca-modules/v1';
  version: number;
  updatedAt: string;
  modules: Array<{ id: string; enabled: boolean; experimental: boolean; version: string }>;
}

const DEFAULT_MODULES: CognitiveModuleSpec[] = [
  {
    id: 'm1_nested_memory',
    name: 'M1 · Nested Cognitive Memory',
    role: '6-tier memory (working, short-term, episodic, skill, knowledge, long-term) with duplicate detection & sleep compression.',
    version: '1.2.0',
    dependencies: [],
    enabled: true,
    experimental: false,
    description: 'IndexedDB + self-hosted persistent memory with relevance retrieval.',
    invocations: 0,
    avgLatencyMs: 0,
    failures: 0,
  },
  {
    id: 'm2_fast_weights',
    name: 'M2 · Fast-Weight Adaptation Engine',
    role: 'Trainable LogisticCalibrator, 128×128 InfoNCE projection, and YNLC recurrent core with Adam + rollback.',
    version: '1.1.0',
    dependencies: ['m1_nested_memory'],
    enabled: true,
    experimental: false,
    description: 'Strictly separated neural parameter updates gated by held-out validation.',
    invocations: 0,
    avgLatencyMs: 0,
    failures: 0,
  },
  {
    id: 'm3_thinking_budget',
    name: 'M3 · Dynamic Thinking Budget',
    role: 'Adaptive complexity triage, effort scaling, loop limits, and compute/latency accounting.',
    version: '1.0.0',
    dependencies: [],
    enabled: true,
    experimental: false,
    description: 'Routes trivial/arithmetic vs complex reasoning tasks without wasted inference.',
    invocations: 0,
    avgLatencyMs: 0,
    failures: 0,
  },
  {
    id: 'm4_verification_core',
    name: 'M4 · Independent Verification Core',
    role: 'Recursive-descent arithmetic AST, evidence support, contradiction detection, and calibrated abstention.',
    version: '1.3.0',
    dependencies: ['m1_nested_memory'],
    enabled: true,
    experimental: false,
    description: 'Independent validation pipeline that never trusts raw LM confidence blindly.',
    invocations: 0,
    avgLatencyMs: 0,
    failures: 0,
  },
  {
    id: 'm5_experience_learning',
    name: 'M5 · Experience-to-Strategy Learning',
    role: 'Thompson-sampling strategy ranking and verified-only experience replay log.',
    version: '1.1.0',
    dependencies: ['m4_verification_core'],
    enabled: true,
    experimental: false,
    description: 'Learns task-category strategy utility from verified outcomes and corrections.',
    invocations: 0,
    avgLatencyMs: 0,
    failures: 0,
  },
  {
    id: 'm6_refinement_engine',
    name: 'M6 · Iterative / Latent Refinement',
    role: 'Multi-step candidate critique, strategy switching, convergence detection, and early stopping.',
    version: '1.1.0',
    dependencies: ['m3_thinking_budget', 'm4_verification_core'],
    enabled: true,
    experimental: false,
    description: 'Uses real Δh convergence on YNLC core and labels LLM passes as text-level iterative refinement.',
    invocations: 0,
    avgLatencyMs: 0,
    failures: 0,
  },
  {
    id: 'm7_skill_consolidation',
    name: 'M7 · Continual Skill Consolidation',
    role: 'Replay extraction, retention evaluation before/after updates, and catastrophic forgetting rollback.',
    version: '1.0.0',
    dependencies: ['m1_nested_memory', 'm2_fast_weights', 'm5_experience_learning'],
    enabled: true,
    experimental: false,
    description: 'Protects stable skills during continual adaptation.',
    invocations: 0,
    avgLatencyMs: 0,
    failures: 0,
  },
  {
    id: 'm8_module_evolution',
    name: 'M8 · Modular Architecture Evolution',
    role: 'Module contracts, dependency resolution, ablation presets, experimental isolation, and safe config rollback.',
    version: '1.0.0',
    dependencies: [],
    enabled: true,
    experimental: false,
    description: 'Propose → evaluate → approve workflow without unsafe self-modifying code execution.',
    invocations: 0,
    avgLatencyMs: 0,
    failures: 0,
  },
];

export class ModuleRegistry {
  private modules: CognitiveModuleSpec[] = DEFAULT_MODULES.map((m) => ({ ...m }));
  private configVersion = 1;
  private snapshots: ModuleConfigSnapshot[] = [];

  async load(): Promise<void> {
    const saved = await idbGet<ModuleConfigSnapshot>(IDB_REGISTRY_KEY);
    if (saved && saved.schema === 'nononick-ycca-modules/v1') {
      this.applySnapshot(saved);
    }
  }

  async persist(): Promise<void> {
    await idbSet(IDB_REGISTRY_KEY, this.exportSnapshot());
  }

  getAll(): CognitiveModuleSpec[] {
    return this.modules.map((m) => ({ ...m }));
  }

  isEnabled(id: string): boolean {
    return this.modules.find((m) => m.id === id)?.enabled ?? false;
  }

  getConfigVersion(): number {
    return this.configVersion;
  }

  getAblationConfig(): AblationConfig {
    return {
      useNestedMemory: this.isEnabled('m1_nested_memory'),
      useFastWeights: this.isEnabled('m2_fast_weights'),
      useThinkingBudget: this.isEnabled('m3_thinking_budget'),
      useVerification: this.isEnabled('m4_verification_core'),
      useExperienceLearning: this.isEnabled('m5_experience_learning'),
      useIterativeRefinement: this.isEnabled('m6_refinement_engine'),
    };
  }

  recordTelemetry(id: string, latencyMs: number, failed = false): void {
    const mod = this.modules.find((m) => m.id === id);
    if (!mod) return;
    mod.invocations += 1;
    if (failed) mod.failures += 1;
    mod.avgLatencyMs =
      mod.invocations === 1
        ? Number(latencyMs.toFixed(2))
        : Number((0.8 * mod.avgLatencyMs + 0.2 * latencyMs).toFixed(2));
  }

  setEnabled(id: string, enabled: boolean, forceAblation = true): { ok: boolean; message: string } {
    const mod = this.modules.find((m) => m.id === id);
    if (!mod) return { ok: false, message: `Unknown module: ${id}` };
    if (id === 'm8_module_evolution' && !enabled) {
      return { ok: false, message: 'Module Registry (M8) cannot disable itself.' };
    }

    if (enabled) {
      const missing = mod.dependencies.filter((dep) => !this.isEnabled(dep));
      if (missing.length > 0 && !forceAblation) {
        return {
          ok: false,
          message: `Cannot enable ${mod.name}; requires ${missing.join(', ')}.`,
        };
      }
      for (const dep of missing) {
        const depMod = this.modules.find((m) => m.id === dep);
        if (depMod) depMod.enabled = true;
      }
    }

    this.saveSnapshot();
    mod.enabled = enabled;
    this.configVersion += 1;
    return {
      ok: true,
      message: `${mod.name} ${enabled ? 'enabled' : 'disabled'} (config v${this.configVersion}).`,
    };
  }

  setExperimental(id: string, experimental: boolean): void {
    const mod = this.modules.find((m) => m.id === id);
    if (!mod) return;
    this.saveSnapshot();
    mod.experimental = experimental;
    this.configVersion += 1;
  }

  saveSnapshot(): void {
    this.snapshots.push(this.exportSnapshot());
    if (this.snapshots.length > 10) this.snapshots.shift();
  }

  rollback(): boolean {
    const prev = this.snapshots.pop();
    if (!prev) return false;
    this.applySnapshot(prev);
    return true;
  }

  resetAllEnabled(): void {
    this.saveSnapshot();
    for (const m of this.modules) {
      m.enabled = true;
      m.experimental = false;
    }
    this.configVersion += 1;
  }

  exportSnapshot(): ModuleConfigSnapshot {
    return {
      schema: 'nononick-ycca-modules/v1',
      version: this.configVersion,
      updatedAt: new Date().toISOString(),
      modules: this.modules.map((m) => ({
        id: m.id,
        enabled: m.enabled,
        experimental: m.experimental,
        version: m.version,
      })),
    };
  }

  applySnapshot(snap: ModuleConfigSnapshot): void {
    if (snap.schema !== 'nononick-ycca-modules/v1') return;
    this.configVersion = snap.version ?? this.configVersion;
    for (const saved of snap.modules ?? []) {
      const mod = this.modules.find((m) => m.id === saved.id);
      if (mod) {
        mod.enabled = Boolean(saved.enabled);
        mod.experimental = Boolean(saved.experimental);
      }
    }
  }
}

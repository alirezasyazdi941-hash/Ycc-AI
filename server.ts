import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import express, { type NextFunction, type Request, type Response } from 'express';

const PORT = Number(process.env.PORT || 3000);
const HOST = '0.0.0.0';
const IS_PROD = process.env.NODE_ENV === 'production';

const ROOT_DIR = process.cwd();
const DATA_DIR = path.resolve(ROOT_DIR, process.env.DATA_DIR || './data');
if (!fs.existsSync(DATA_DIR)) {
  fs.mkdirSync(DATA_DIR, { recursive: true });
}

const RUNTIME_SECRET =
  process.env.SESSION_SECRET && process.env.SESSION_SECRET.length >= 16
    ? process.env.SESSION_SECRET
    : crypto.randomBytes(32).toString('hex');

function resolveSafeDataFile(filename: string): string {
  const safeName = path.basename(filename).replace(/[^a-zA-Z0-9._-]/g, '_');
  const full = path.resolve(DATA_DIR, safeName);
  if (!full.startsWith(DATA_DIR + path.sep)) {
    throw new Error('Invalid storage path');
  }
  return full;
}

function readJsonFile<T>(filename: string, fallback: T): T {
  try {
    const file = resolveSafeDataFile(filename);
    if (!fs.existsSync(file)) return fallback;
    return JSON.parse(fs.readFileSync(file, 'utf8')) as T;
  } catch {
    return fallback;
  }
}

function writeJsonFile(filename: string, value: unknown): void {
  const file = resolveSafeDataFile(filename);
  fs.writeFileSync(file, JSON.stringify(value, null, 2), 'utf8');
}

// ============================================================================
// Admin Auth (scrypt + HMAC-SHA256 Bearer tokens, zero secrets in browser)
// ============================================================================
interface AdminStore {
  salt: string;
  hash: string;
  claimedAt: string;
}

const ADMIN_FILE = 'admin.json';

function hashPasscode(passcode: string, saltHex?: string): { salt: string; hash: string } {
  const salt = saltHex || crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(passcode, salt, 64).toString('hex');
  return { salt, hash: derived };
}

function verifyPasscode(passcode: string, stored: AdminStore): boolean {
  const candidate = crypto.scryptSync(passcode, stored.salt, 64);
  const expected = Buffer.from(stored.hash, 'hex');
  if (candidate.length !== expected.length) return false;
  return crypto.timingSafeEqual(candidate, expected);
}

function isAdminClaimed(): boolean {
  if (process.env.ADMIN_PASSCODE && process.env.ADMIN_PASSCODE.length >= 6) return true;
  const stored = readJsonFile<AdminStore | null>(ADMIN_FILE, null);
  return Boolean(stored?.hash);
}

function signSessionToken(role: 'admin'): string {
  const exp = Date.now() + 12 * 60 * 60 * 1000;
  const payload = Buffer.from(JSON.stringify({ role, exp })).toString('base64url');
  const sig = crypto.createHmac('sha256', RUNTIME_SECRET).update(payload).digest('base64url');
  return `${payload}.${sig}`;
}

function verifySessionToken(token: string): boolean {
  const parts = token.split('.');
  if (parts.length !== 2) return false;
  const [payload, sig] = parts;
  const expectedSig = crypto
    .createHmac('sha256', RUNTIME_SECRET)
    .update(payload)
    .digest('base64url');
  const a = Buffer.from(sig);
  const b = Buffer.from(expectedSig);
  if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) return false;
  try {
    const data = JSON.parse(Buffer.from(payload, 'base64url').toString('utf8')) as {
      role?: string;
      exp?: number;
    };
    return data.role === 'admin' && typeof data.exp === 'number' && data.exp > Date.now();
  } catch {
    return false;
  }
}

function requireAdmin(req: Request, res: Response, next: NextFunction): void {
  const auth = req.headers.authorization || '';
  const token = auth.startsWith('Bearer ') ? auth.slice(7).trim() : '';
  if (!token || !verifySessionToken(token)) {
    res.status(401).json({ error: 'Unauthorized: valid admin session token required.' });
    return;
  }
  next();
}

// ============================================================================
// Per-IP Sliding Window Rate Limiter
// ============================================================================
const rateWindow = new Map<string, number[]>();

function rateLimit(maxRequests = 90, windowMs = 60_000) {
  return (req: Request, res: Response, next: NextFunction): void => {
    const ip = req.ip || req.socket.remoteAddress || 'unknown';
    const now = Date.now();
    const history = (rateWindow.get(ip) || []).filter((t) => now - t < windowMs);
    if (history.length >= maxRequests) {
      res.status(429).json({ error: 'Rate limit exceeded. Try again shortly.' });
      return;
    }
    history.push(now);
    rateWindow.set(ip, history);
    next();
  };
}

// ============================================================================
// SSRF-Hardened Self-Hosted Inference Target Validation
// ============================================================================
function getConfiguredLlmTarget(): { url: string; model: string; apiKey: string } | null {
  const rawUrl = (process.env.SELF_HOSTED_LLM_URL || '').trim();
  if (!rawUrl) return null;
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
    const host = parsed.hostname.toLowerCase();
    // Block cloud metadata SSRF hosts
    if (
      host === '169.254.169.254' ||
      host === 'metadata.google.internal' ||
      host.startsWith('169.254.')
    ) {
      return null;
    }
    return {
      url: rawUrl.replace(/\/+$/, ''),
      model: (process.env.SELF_HOSTED_LLM_MODEL || 'qwen2.5:3b').trim(),
      apiKey: (process.env.SELF_HOSTED_LLM_API_KEY || '').trim(),
    };
  } catch {
    return null;
  }
}

// ============================================================================
// Express Application
// ============================================================================
const app = express();
app.disable('x-powered-by');
app.use(express.json({ limit: '2mb' }));

// Security headers
app.use((_req, res, next) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
  next();
});

app.use('/api', rateLimit(120, 60_000));

app.get('/api/health', (_req, res) => {
  res.json({
    ok: true,
    mode: 'self-hosted-capable',
    uptimeSec: Math.round(process.uptime()),
  });
});

app.get('/api/capabilities', (_req, res) => {
  const target = getConfiguredLlmTarget();
  res.json({
    selfHostedConfigured: Boolean(target),
    modelName: target ? target.model : null,
    persistenceEnabled: true,
    adminClaimed: isAdminClaimed(),
  });
});

app.get('/api/admin/status', (req, res) => {
  const auth = req.headers.authorization || '';
  const token = auth.startsWith('Bearer ') ? auth.slice(7).trim() : '';
  res.json({
    claimed: isAdminClaimed(),
    envManaged: Boolean(process.env.ADMIN_PASSCODE),
    authenticated: token ? verifySessionToken(token) : false,
  });
});

app.post('/api/admin/claim', (req, res) => {
  if (isAdminClaimed()) {
    res.status(409).json({ error: 'Admin account is already claimed.' });
    return;
  }
  const passcode = String((req.body as { passcode?: unknown })?.passcode || '');
  if (passcode.length < 8) {
    res.status(400).json({ error: 'Passcode must be at least 8 characters.' });
    return;
  }
  const { salt, hash } = hashPasscode(passcode);
  writeJsonFile(ADMIN_FILE, {
    salt,
    hash,
    claimedAt: new Date().toISOString(),
  } satisfies AdminStore);

  res.json({ token: signSessionToken('admin') });
});

app.post('/api/admin/login', (req, res) => {
  const passcode = String((req.body as { passcode?: unknown })?.passcode || '');
  if (!passcode) {
    res.status(400).json({ error: 'Passcode required.' });
    return;
  }

  if (process.env.ADMIN_PASSCODE) {
    const a = Buffer.from(passcode);
    const b = Buffer.from(process.env.ADMIN_PASSCODE);
    if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) {
      res.status(401).json({ error: 'Invalid admin passcode.' });
      return;
    }
    res.json({ token: signSessionToken('admin') });
    return;
  }

  const stored = readJsonFile<AdminStore | null>(ADMIN_FILE, null);
  if (!stored) {
    res.status(404).json({ error: 'Admin not claimed yet. Use claim setup first.' });
    return;
  }
  if (!verifyPasscode(passcode, stored)) {
    res.status(401).json({ error: 'Invalid admin passcode.' });
    return;
  }
  res.json({ token: signSessionToken('admin') });
});

// Persistent Memory & Knowledge Store (Server Mode)
app.get('/api/memory', (_req, res) => {
  res.json(readJsonFile('memory.json', { schema: 'nononick-ycca-memory/v1', items: [] }));
});

app.post('/api/memory', requireAdmin, (req, res) => {
  if (!req.body || typeof req.body !== 'object') {
    res.status(400).json({ error: 'Invalid memory payload' });
    return;
  }
  writeJsonFile('memory.json', req.body);
  res.json({ ok: true });
});

app.get('/api/knowledge', (_req, res) => {
  res.json(readJsonFile('knowledge.json', { schema: 'nononick-ycca-kb/v1', chunks: [] }));
});

app.post('/api/knowledge', requireAdmin, (req, res) => {
  if (!req.body || typeof req.body !== 'object') {
    res.status(400).json({ error: 'Invalid knowledge payload' });
    return;
  }
  writeJsonFile('knowledge.json', req.body);
  res.json({ ok: true });
});

// Private Self-Hosted LLM Streaming Proxy (never leaks SELF_HOSTED_LLM_API_KEY)
app.post('/api/infer', async (req, res) => {
  const target = getConfiguredLlmTarget();
  if (!target) {
    res.status(503).json({
      error:
        'Self-hosted LLM endpoint is not configured on this server. Set SELF_HOSTED_LLM_URL in server environment or use Browser-Local Mode.',
    });
    return;
  }

  const body = req.body as {
    messages?: Array<{ role: string; content: string }>;
    maxTokens?: number;
    stream?: boolean;
  };
  if (!Array.isArray(body?.messages) || body.messages.length === 0) {
    res.status(400).json({ error: 'messages array is required.' });
    return;
  }

  const sanitizedMessages = body.messages
    .slice(0, 12)
    .map((m) => ({
      role: m.role === 'system' || m.role === 'assistant' ? m.role : 'user',
      content: String(m.content || '').slice(0, 6000),
    }));
  const maxTokens = Math.max(16, Math.min(1024, Number(body.maxTokens || 256)));
  const wantStream = body.stream !== false;

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 30_000);

  try {
    const headers: Record<string, string> = {
      'Content-Type': 'application/json',
    };
    if (target.apiKey) {
      headers.Authorization = `Bearer ${target.apiKey}`;
    }

    const upstream = await fetch(`${target.url}/chat/completions`, {
      method: 'POST',
      headers,
      signal: controller.signal,
      body: JSON.stringify({
        model: target.model,
        messages: sanitizedMessages,
        max_tokens: maxTokens,
        temperature: 0.2,
        stream: wantStream,
      }),
    });

    if (!upstream.ok) {
      res.status(502).json({
        error: `Self-hosted LLM server returned HTTP ${upstream.status}. Verify local Ollama/vLLM is running.`,
      });
      return;
    }

    if (!wantStream || !upstream.body) {
      const json = (await upstream.json()) as {
        choices?: Array<{ message?: { content?: string } }>;
      };
      res.json({ text: json.choices?.[0]?.message?.content ?? '' });
      return;
    }

    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');

    const reader = upstream.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() ?? '';
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith('data:')) continue;
        const raw = trimmed.slice(5).trim();
        if (raw === '[DONE]') {
          res.write('data: [DONE]\n\n');
          continue;
        }
        try {
          const chunk = JSON.parse(raw) as {
            choices?: Array<{ delta?: { content?: string } }>;
          };
          const token = chunk.choices?.[0]?.delta?.content;
          if (token) {
            res.write(`data: ${JSON.stringify({ token })}\n\n`);
          }
        } catch {
          // Skip malformed chunk
        }
      }
    }
    res.write('data: [DONE]\n\n');
    res.end();
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    if (!res.headersSent) {
      res.status(502).json({
        error: `Self-hosted LLM unreachable (${msg}). Switch to Browser-Local Mode or start Ollama/vLLM.`,
      });
    } else {
      res.write(`data: ${JSON.stringify({ error: msg })}\n\n`);
      res.end();
    }
  } finally {
    clearTimeout(timeout);
  }
});

async function startServer(): Promise<void> {
  if (!IS_PROD) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(ROOT_DIR, 'dist');
    app.use(express.static(distDir));
    app.use((_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, HOST, () => {
    console.log(`Nononick YCCA Server listening on http://${HOST}:${PORT} (${IS_PROD ? 'production' : 'development'})`);
  });
}

void startServer();

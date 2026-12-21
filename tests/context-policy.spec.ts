/**
 * Regression coverage for the Antigravity context policy: model-specific
 * compaction budgets, the token estimate that mirrors DSH's meter, and the
 * bounded 429 → compaction recovery classification.
 */
import { describe, expect, it, vi } from 'vitest'
import { getAntigravityModelDefinitions } from '../src/model-definitions.ts'
import BasicCompactionEngine, {
  type BasicCompactionConfig,
  type ModelCompactPolicyConfig,
} from '@deepseek-ai/dsh-compaction-basic'
import { estimateMessage as dshEstimateMessage } from '@deepseek-ai/dsh-token-meter/estimate'
import type { GenerateOptions, Message } from '@deepseek-ai/dsh-llm'
import {
  ANTIGRAVITY_COMPACTION_RETAIN_TOKENS,
  ANTIGRAVITY_COMPACTION_TARGET_TOKENS,
  antigravityCompactionModelPolicies,
  antigravityCompactionPolicies,
  antigravityCompactionPolicy,
  estimateAntigravityInputTokens,
  isOversizedAntigravityRateLimit,
} from '../src/context-policy.ts'
import { AntigravityAdapter, ANTIGRAVITY_PROVIDER } from '../src/llm-adapter.ts'
import type { HostCredential } from '../src/credential-coordinator.ts'
import type { RateLimitDiagnostics } from '../src/rate-limit-diagnostics.ts'

const credential = (): HostCredential => ({
  accessToken: 'opaque-test-value',
  refreshToken: 'refresh',
  expiresAt: Date.parse('2030-01-01T00:00:00.000Z'),
  projectId: 'project-id',
})

const message = (text: string): Message => ({
  id: 'message-id' as never,
  role: 'user',
  source: { kind: 'user' },
  content: [{ type: 'text', text }],
})

const BIG_TEXT = 'x'.repeat(1_000_000)

async function collect(adapter: AntigravityAdapter, input: GenerateOptions) {
  const chunks = []
  for await (const chunk of adapter.stream(input)) chunks.push(chunk)
  return chunks
}

function fixture(status: number, body: string, headers?: HeadersInit) {
  const request = vi.fn(async () => new Response(body, { status, ...(headers === undefined ? {} : { headers }) }))
  const adapter = new AntigravityAdapter({
    auth: { credential: async () => credential() },
    transport: { request },
  })
  return { request, adapter }
}

describe('Antigravity model-specific compaction policy', () => {
  it('covers every large-context text model and leaves smaller/image models to DSH', () => {
    const definitions = getAntigravityModelDefinitions()
    const largeText = Object.values(definitions)
      .filter(definition => !definition.modalities.output.includes('image'))
      .filter(definition => definition.limit.context >= 512_000)
      .map(definition => definition.id)
      .sort()

    const policies = antigravityCompactionPolicies()
    expect(policies.map(policy => policy.model)).toEqual(largeText)
    expect(largeText).toContain('antigravity-gemini-4-neon')
    expect(largeText).toContain('antigravity-gemini-4-hydrogen')
    expect(largeText).toContain('antigravity-gemini-4-carbon')
    expect(largeText).toContain('antigravity-gemini-helium')
    expect(largeText).toContain('antigravity-gemini-pro-orchestrator')

    for (const policy of policies) {
      expect(policy.contextWindow).toBe(definitions[policy.model]?.limit.context)
      expect(policy.outputReservation).toBe(definitions[policy.model]?.limit.output)
      expect(policy.thresholdTokens).toBe(Math.floor(Math.min(
        policy.contextWindow * policy.thresholdRatio,
        policy.contextWindow - policy.outputReservation - 65_536,
      )))
      expect(policy.thresholdTokens).toBeLessThanOrEqual(ANTIGRAVITY_COMPACTION_TARGET_TOKENS)
      expect(policy.retainTokens).toBe(ANTIGRAVITY_COMPACTION_RETAIN_TOKENS)
      expect(policy.retainTokens).toBeLessThan(policy.thresholdTokens)
    }

    // Neon follows Google's documented 512K window (core 3.2.6). DSH's own
    // `contextWindow - output - headroom` term caps its default trigger at
    // 196,608, below our 230K ratio trigger.
    expect(antigravityCompactionPolicy('antigravity-gemini-4-neon')).toMatchObject({
      contextWindow: 524_288,
      outputReservation: 262_144,
      dshDefaultThresholdTokens: 196_608,
      thresholdTokens: 196_608,
      retainTokens: 40_000,
    })
    // Helium follows the same 512K product window, while Hydrogen/Carbon keep
    // the 1M window; default thresholds are derived per model, not copied.
    expect(antigravityCompactionPolicy('antigravity-gemini-helium')).toMatchObject({
      contextWindow: 524_288,
      outputReservation: 262_144,
      dshDefaultThresholdTokens: 196_608,
      thresholdTokens: 196_608,
    })
    expect(antigravityCompactionPolicy('antigravity-gemini-4-hydrogen')?.dshDefaultThresholdTokens).toBe(720_896)
    expect(antigravityCompactionPolicy('antigravity-gemini-4-hydrogen')?.thresholdTokens).toBe(230_000)
    expect(antigravityCompactionPolicy('antigravity-gemini-pro-orchestrator')?.thresholdTokens).toBe(230_000)
    expect(antigravityCompactionPolicy('antigravity-claude-opus-5-5')?.thresholdTokens).toBe(230_000)
    expect(antigravityCompactionPolicy('antigravity-claude-sonnet-5-5')?.dshDefaultThresholdTokens).toBe(800_000)

    // Retired routes and the image model are not in the text catalog.
    expect(antigravityCompactionPolicy('antigravity-gemini-4-argon')).toBeUndefined()
    expect(antigravityCompactionPolicy('antigravity-gemini-3.1-flash-image')).toBeUndefined()
    expect(antigravityCompactionPolicy('not-a-model')).toBeUndefined()
  })

  it('emits DSH modelPolicies for both owned provider aliases with per-model ratios', () => {
    const entries = antigravityCompactionModelPolicies()
    expect(entries).toHaveLength(16)
    expect(entries.filter(entry => entry.provider === 'google-antigravity')).toHaveLength(8)
    expect(entries.filter(entry => entry.provider === 'google')).toHaveLength(8)
    expect(new Set(entries.map(entry => `${entry.provider}/${entry.model}`)).size).toBe(16)

    const neon = entries.find(entry => entry.provider === 'google-antigravity' && entry.model === 'antigravity-gemini-4-neon')
    const claude = entries.find(entry => entry.provider === 'google-antigravity' && entry.model === 'antigravity-claude-opus-5-5')
    expect(neon?.thresholdRatio).toBeCloseTo(230_000 / 524_288, 15)
    expect(claude?.thresholdRatio).toBeCloseTo(0.23, 15)
    expect(neon?.thresholdRatio).not.toBe(claude?.thresholdRatio)
    for (const entry of entries) {
      expect(Object.keys(entry).sort()).toEqual(['model', 'provider', 'retainTokens', 'thresholdRatio'])
      expect(entry.retainTokens).toBe(40_000)
    }
    expect(JSON.parse(JSON.stringify(entries))).toEqual(entries)

    // The emitted objects must satisfy the real compaction-basic config type
    // and its Schemastery Config schema (the shared DSH seam, not a lookalike).
    const asDshConfig: readonly ModelCompactPolicyConfig[] = entries
    const config: BasicCompactionConfig = { modelPolicies: [...asDshConfig] }
    const checked = BasicCompactionEngine.Config(config)
    expect(checked.modelPolicies).toHaveLength(16)
  })
})

describe('Antigravity prompt token estimate', () => {
  it('mirrors the DSH token-meter chars/4 density and block/role overheads', () => {
    // 4 chars -> 1 token + 4 block overhead + 4 role overhead.
    const sample = message('abcd')
    expect(estimateAntigravityInputTokens({ messages: [sample] })).toBe(9)
    // The estimate must stay aligned with the real DSH meter that computed the
    // session's pressure reading (437,769), not just with a private formula.
    expect(estimateAntigravityInputTokens({ messages: [sample] })).toBe(dshEstimateMessage(sample))
    expect(estimateAntigravityInputTokens({ messages: [message('a'.repeat(40))] })).toBe(18)
    expect(estimateAntigravityInputTokens({ messages: [message(BIG_TEXT)] })).toBeGreaterThan(ANTIGRAVITY_COMPACTION_TARGET_TOKENS)

    const tools = [{ name: 't', description: 'abcd', parameters: { type: 'object', properties: {} } }]
    const toolTokens = Math.ceil(JSON.stringify(tools).length / 4) + 4
    expect(estimateAntigravityInputTokens({ messages: [message('abcd')], tools })).toBe(9 + toolTokens)
    expect(estimateAntigravityInputTokens({ messages: [message('abcd')], system: 'abcd' })).toBe(9 + 1 + 4)
  })

  it('prices the full prompt even when almost all of it was a cached read', () => {
    // Exact values from the 438K-token session: almost the whole prompt was a
    // provider cache hit. Cache hits are still sent and still count against
    // Antigravity's prompt-side ceiling, so they must not be treated as room.
    const usage = { inputTokens: 489, cacheReadTokens: 433_792, outputTokens: 3_488 }
    const totalPromptSide = usage.inputTokens + usage.cacheReadTokens + usage.outputTokens
    expect(totalPromptSide).toBe(437_769)
    expect(totalPromptSide).toBeGreaterThan(ANTIGRAVITY_COMPACTION_TARGET_TOKENS)
    // It crossed our 230K trigger, but not DSH's old 720,896 trigger — so the
    // old policy would never have compacted before the provider refused it.
    expect(totalPromptSide).toBeLessThan(antigravityCompactionPolicy('antigravity-gemini-4-hydrogen')!.dshDefaultThresholdTokens)

    const cachedText = message('x'.repeat(433_792 * 4))
    expect(estimateAntigravityInputTokens({ messages: [cachedText] })).toBeGreaterThan(ANTIGRAVITY_COMPACTION_TARGET_TOKENS)
  })
})

describe('oversized Antigravity 429 classification', () => {
  const large = { messages: [message(BIG_TEXT)] }
  const small = { messages: [message('hello')] }
  const bare: RateLimitDiagnostics = { status: 'RESOURCE_EXHAUSTED' }

  it('treats a bare RESOURCE_EXHAUSTED after a large prompt as a compaction candidate', () => {
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-4-neon', large, bare)).toBe(true)
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-4-hydrogen', large, bare)).toBe(true)
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-4-carbon', large, bare)).toBe(true)
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-helium', large, bare)).toBe(true)
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-pro-orchestrator', large, bare)).toBe(true)
  })

  it('does not trigger below the model threshold, for unknown models, or for small models', () => {
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-4-neon', small, bare)).toBe(false)
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-4-argon', large, bare)).toBe(false)
    expect(isOversizedAntigravityRateLimit('not-a-model', large, bare)).toBe(false)
    // Hydrogen's 1M window keeps the full 230,000-token ratio trigger.
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-4-hydrogen', { messages: [message('x'.repeat((230_000 - 9) * 4))] }, bare)).toBe(false)
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-4-hydrogen', { messages: [message('x'.repeat((230_000 - 8) * 4))] }, bare)).toBe(true)
    // The 512K Neon/Helium window caps the effective trigger at 196,608.
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-4-neon', { messages: [message('x'.repeat((196_608 - 9) * 4))] }, bare)).toBe(false)
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-4-neon', { messages: [message('x'.repeat((196_608 - 8) * 4))] }, bare)).toBe(true)
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-helium', { messages: [message('x'.repeat((196_608 - 8) * 4))] }, bare)).toBe(true)
  })

  it('keeps explicit quota, rate-limit and capacity verdicts as RATE_LIMIT', () => {
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-4-neon', large, { ...bare, quotaViolation: true })).toBe(false)
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-4-neon', large, { ...bare, reasons: ['QUOTA_EXCEEDED'] })).toBe(false)
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-4-neon', large, { ...bare, reasons: ['RATE_LIMIT_EXCEEDED'] })).toBe(false)
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-4-neon', large, { ...bare, reasons: ['MODEL_CAPACITY_EXHAUSTED'] })).toBe(false)
    expect(isOversizedAntigravityRateLimit('antigravity-gemini-4-neon', large, { ...bare, retryAfterSeconds: 60 })).toBe(false)
  })
})

describe('Antigravity adapter 429 recovery boundary', () => {
  const large: GenerateOptions = {
    provider: ANTIGRAVITY_PROVIDER,
    model: 'antigravity-gemini-4-neon',
    messages: [message(BIG_TEXT)],
  }
  const small: GenerateOptions = {
    provider: ANTIGRAVITY_PROVIDER,
    model: 'antigravity-gemini-4-neon',
    messages: [message('hello')],
  }

  it('turns a bare oversized 429 into CONTEXT_WINDOW_EXCEEDED without resending', async () => {
    const { request, adapter } = fixture(429, JSON.stringify({ error: { status: 'RESOURCE_EXHAUSTED' } }))
    await expect(collect(adapter, large)).rejects.toMatchObject({
      code: 'CONTEXT_WINDOW_EXCEEDED',
      failure: { status: 429 },
    })
    expect(request).toHaveBeenCalledOnce()
  })

  it('keeps a below-threshold bare 429 as an ordinary RATE_LIMIT verdict', async () => {
    const { request, adapter } = fixture(429, JSON.stringify({ error: { status: 'RESOURCE_EXHAUSTED' } }))
    await expect(collect(adapter, small)).rejects.toMatchObject({ code: 'RATE_LIMIT', failure: { status: 429 } })
    expect(request).toHaveBeenCalledOnce()
  })

  it.each([
    ['QUOTA_EXCEEDED', { '@type': 'type.googleapis.com/google.rpc.ErrorInfo', reason: 'QUOTA_EXCEEDED' }],
    ['MODEL_CAPACITY_EXHAUSTED', { '@type': 'type.googleapis.com/google.rpc.ErrorInfo', reason: 'MODEL_CAPACITY_EXHAUSTED' }],
    ['QuotaFailure', { '@type': 'type.googleapis.com/google.rpc.QuotaFailure', violations: [{ subject: 'quota' }] }],
  ])('does not convert a large-prompt 429 carrying %s', async (_name, detail) => {
    const { request, adapter } = fixture(429, JSON.stringify({
      error: { status: 'RESOURCE_EXHAUSTED', details: [detail] },
    }))
    await expect(collect(adapter, large)).rejects.toMatchObject({ code: 'RATE_LIMIT', failure: { status: 429 } })
    expect(request).toHaveBeenCalledOnce()
  })

  it('does not convert a large-prompt 429 that carries a provider retry delay', async () => {
    const { request, adapter } = fixture(429, JSON.stringify({ error: { status: 'RESOURCE_EXHAUSTED' } }), { 'retry-after': '120' })
    await expect(collect(adapter, large)).rejects.toMatchObject({
      code: 'RATE_LIMIT',
      failure: { status: 429, providerRetryAfterMs: 120_000 },
    })
    expect(request).toHaveBeenCalledOnce()
  })

  it('recovers after the caller compacts the oversized history and retries', async () => {
    const request = vi.fn(async () => {
      if (request.mock.calls.length === 1) {
        return new Response(JSON.stringify({ error: { status: 'RESOURCE_EXHAUSTED' } }), { status: 429 })
      }
      return new Response('data: {"response":{"parts":[{"text":"recovered"}],"finishReason":"STOP"}}\n\n')
    })
    const adapter = new AntigravityAdapter({ auth: { credential: async () => credential() }, transport: { request } })

    await expect(collect(adapter, large)).rejects.toMatchObject({ code: 'CONTEXT_WINDOW_EXCEEDED' })
    expect(request).toHaveBeenCalledOnce()

    // DSH's compaction replaces the old range with a summary, so the retried
    // request carries a much smaller surface. This second request must succeed.
    const chunks = await collect(adapter, small)
    expect(request).toHaveBeenCalledTimes(2)
    expect(chunks).toContainEqual(expect.objectContaining({ type: 'text-delta', text: 'recovered' }))
    expect(chunks.at(-1)).toMatchObject({ type: 'finish', reason: { kind: 'stop' } })
  })
})

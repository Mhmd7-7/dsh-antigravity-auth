/**
 * Model-specific context-compaction policy for the Antigravity provider.
 *
 * The public Antigravity catalog (and DSH's `LlmResolvedModelInfo.context`)
 * advertises up to 1,048,576 tokens for Gemini 4, but Antigravity's own agent
 * compacts much earlier through a server-controlled `max_context_tokens`
 * ceiling. That ceiling is not observable through the public integration:
 * reports measured 256,000 tokens, then 512,000 tokens for Argon, Carbon and
 * Hydrogen after a server-side change. DSH's default pressure trigger is
 *
 *   floor(min(contextWindow * 0.8, contextWindow - output - headroom))
 *
 * which is ~720K for a Neon request with a 262,144-token output reservation.
 * Requests therefore reach the wire far above the range where Antigravity
 * itself starts compacting, where an expensive prompt can surface as
 * `429 RESOURCE_EXHAUSTED`.
 *
 * This module turns the observed ceiling into an explicit, model-aware DSH
 * compaction policy. It only targets large-context Antigravity text models
 * from the plugin's model-definitions overlay (core snapshot plus Gemini
 * Helium/Orchestrator), never image-output routes.
 */

import type { GenerateOptions } from '@deepseek-ai/dsh-llm'
import type { RateLimitDiagnostics } from './rate-limit-diagnostics.ts'
import { getAntigravityModelDefinitions } from './model-definitions.ts'

/** Requested DSH compaction trigger for large-context Antigravity models. */
export const ANTIGRAVITY_COMPACTION_TARGET_TOKENS = 230_000
/** Recent conversation kept verbatim by the matching DSH compaction policy. */
export const ANTIGRAVITY_COMPACTION_RETAIN_TOKENS = 40_000
/** DSH's default `headroomTokens` used to contrast the old and new triggers. */
const DSH_DEFAULT_HEADROOM_TOKENS = 65_536
/** DSH's default `thresholdRatio` used to contrast the old and new triggers. */
const DSH_DEFAULT_THRESHOLD_RATIO = 0.8
/** Only models whose advertised window is large enough for a 230K budget. */
const MIN_POLICY_CONTEXT_WINDOW = 512_000
/** Every DSH route owned by the Antigravity adapter (the plugin registers both). */
export const ANTIGRAVITY_COMPACTION_PROVIDERS = ['google-antigravity', 'google'] as const

/** One model's advertised capacity and the recommended Antigravity budget. */
export interface AntigravityCompactionPolicy {
  readonly model: string
  /** Advertised context window from the audited `antigravity-auth-core` registry. */
  readonly contextWindow: number
  /** Output reservation the adapter materializes as the request's default maxTokens. */
  readonly outputReservation: number
  /** What DSH's default policy (0.8 ratio, 65,536 headroom) would trigger at. */
  readonly dshDefaultThresholdTokens: number
  /** Recommended DSH threshold ratio; computed from the model's real context window. */
  readonly thresholdRatio: number
  /**
   * The effective DSH trigger: `floor(min(contextWindow * thresholdRatio,
   * contextWindow - outputReservation - headroom))`. For the 512K models the
   * pressure-budget term is lower than the 230K ratio target.
   */
  readonly thresholdTokens: number
  /** Recent tail kept verbatim by the recommended policy. */
  readonly retainTokens: number
}

/**
 * Build the model-specific policy table from the same public definitions the
 * adapter advertises. Large-context text models get ~230K / 40K, capped by
 * DSH's own `contextWindow - output - headroom` rule for a 512K window.
 */
export function antigravityCompactionPolicies(): readonly AntigravityCompactionPolicy[] {
  const definitions = getAntigravityModelDefinitions()
  return Object.values(definitions)
    .filter(definition => !definition.modalities.output.includes('image'))
    .filter(definition => definition.limit.context >= MIN_POLICY_CONTEXT_WINDOW)
    .sort((left, right) => left.id.localeCompare(right.id))
    .map(definition => {
      const contextWindow = definition.limit.context
      const outputReservation = definition.limit.output
      const thresholdRatio = ANTIGRAVITY_COMPACTION_TARGET_TOKENS / contextWindow
      const pressureBudgetTokens = contextWindow - outputReservation - DSH_DEFAULT_HEADROOM_TOKENS
      return {
        model: definition.id,
        contextWindow,
        outputReservation,
        dshDefaultThresholdTokens: Math.floor(Math.min(
          contextWindow * DSH_DEFAULT_THRESHOLD_RATIO,
          contextWindow - outputReservation - DSH_DEFAULT_HEADROOM_TOKENS,
        )),
        thresholdRatio,
        thresholdTokens: Math.floor(Math.min(contextWindow * thresholdRatio, pressureBudgetTokens)),
        retainTokens: ANTIGRAVITY_COMPACTION_RETAIN_TOKENS,
      }
    })
}

/** Recommended policy for one model id, or undefined when DSH defaults apply. */
export function antigravityCompactionPolicy(model: string): AntigravityCompactionPolicy | undefined {
  return antigravityCompactionPolicies().find(policy => policy.model === model)
}

/**
 * A `dsh-compaction-basic` `modelPolicies` entry. The exact shape is accepted
 * by `resolveConfig()` / `resolveTargetPolicy()`: exact provider + model with
 * a partial policy. Both provider aliases the adapter owns are covered.
 */
export interface AntigravityCompactionModelPolicy {
  readonly provider: (typeof ANTIGRAVITY_COMPACTION_PROVIDERS)[number]
  readonly model: string
  readonly thresholdRatio: number
  readonly retainTokens: number
}

/** Ready-to-serialize `modelPolicies` array for `dsh-compaction-basic`. */
export function antigravityCompactionModelPolicies(): readonly AntigravityCompactionModelPolicy[] {
  return antigravityCompactionPolicies().flatMap(policy => ANTIGRAVITY_COMPACTION_PROVIDERS.map(provider => ({
    provider,
    model: policy.model,
    thresholdRatio: policy.thresholdRatio,
    retainTokens: policy.retainTokens,
  })))
}

/** Default height of the context estimator, matching DSH token-meter's density. */
const CHARS_PER_TOKEN = 4
const BLOCK_OVERHEAD = 4
const ROLE_OVERHEAD = 4

function textTokens(text: unknown): number {
  return typeof text === 'string' ? Math.ceil(text.length / CHARS_PER_TOKEN) : 0
}

function estimateBlockTokens(block: unknown): number {
  if (typeof block !== 'object' || block === null) return 0
  const candidate = block as { type?: unknown; text?: unknown; name?: unknown; arguments?: unknown }
  if (candidate.type === 'text' || candidate.type === 'reasoning') {
    return textTokens(candidate.text) + BLOCK_OVERHEAD
  }
  if (candidate.type === 'tool-call') {
    return textTokens(candidate.name) + textTokens(candidate.arguments) + BLOCK_OVERHEAD
  }
  // Image/file references and future merge-extended blocks use the same
  // conservative structural price as DSH token-meter's default branch.
  return Math.ceil(JSON.stringify(block).length / CHARS_PER_TOKEN) + BLOCK_OVERHEAD
}

function estimateMessageTokens(message: unknown): number {
  if (typeof message !== 'object' || message === null) return ROLE_OVERHEAD
  const candidate = message as { role?: unknown; content?: unknown }
  if (!Array.isArray(candidate.content)) return ROLE_OVERHEAD
  if (candidate.role === 'system') {
    // Mirrors token-meter's system message rule: trim text blocks, join with
    // two characters, then add the four-token role framing.
    let characters = 0
    for (const block of candidate.content) {
      const typed = block as { type?: unknown; text?: unknown }
      const text = typed.type === 'text' && typeof typed.text === 'string'
        ? typed.text.trim()
        : JSON.stringify(block)
      if (text.length === 0) continue
      if (characters > 0) characters += 2
      characters += text.length
    }
    return characters === 0 ? 0 : Math.ceil(characters / CHARS_PER_TOKEN) + ROLE_OVERHEAD
  }
  return candidate.content.reduce((sum: number, block: unknown) => sum + estimateBlockTokens(block), 0) + ROLE_OVERHEAD
}

/**
 * Estimate the prompt-side token count of one Antigravity `GenerateOptions`.
 *
 * Mirrors `@deepseek-ai/dsh-token-meter`'s fixed four-characters-per-token
 * heuristic. It intentionally uses `options.messages` — not the last request's
 * uncached `inputTokens` — because cached prompt tokens are still sent and
 * still count against the provider's prompt-side ceiling. Image tokens are
 * priced structurally (the DSH meter applies route-owned image pricing; this
 * estimate is only used as a conservative overflow-recovery gate).
 */
export function estimateAntigravityInputTokens(
  input: Pick<GenerateOptions, 'messages' | 'tools' | 'system'>,
): number {
  let total = 0
  for (const message of input.messages) total += estimateMessageTokens(message)
  if (typeof input.system === 'string' && input.system.length > 0) {
    total += Math.ceil(input.system.length / CHARS_PER_TOKEN) + ROLE_OVERHEAD
  }
  if (input.tools !== undefined && input.tools.length > 0) {
    total += Math.ceil(JSON.stringify(input.tools).length / CHARS_PER_TOKEN) + BLOCK_OVERHEAD
  }
  return total
}

/**
 * Decide whether a bare HTTP 429 from Antigravity is an oversized-request
 * candidate rather than a confirmed rate-limit/quota verdict.
 *
 * Recovery is offered only when ALL of these hold:
 * - the model has an explicit Antigravity compaction policy;
 * - the request's prompt-side estimate is at or above that model's trigger;
 * - the allowlisted diagnostics carry no quota/rate/capacity reason, no
 *   `QuotaFailure`, and no provider `Retry-After`/`RetryInfo` delay.
 *
 * A bare `status=RESOURCE_EXHAUSTED` after a >230K prompt is the exact shape
 * observed in the local session logs; a genuine quota or rate verdict has an
 * explicit hint and stays `RATE_LIMIT`, so DSH's own bounded overflow handler
 * does not retry it through compaction. The downstream caller still bounds
 * recovery (`maxOverflowRetries`, default 1) after a durable surface change.
 */
export function isOversizedAntigravityRateLimit(
  model: string,
  input: Pick<GenerateOptions, 'messages' | 'tools' | 'system'>,
  diagnostics: RateLimitDiagnostics,
): boolean {
  if (diagnostics.quotaViolation === true) return false
  if (diagnostics.reasons !== undefined && diagnostics.reasons.length > 0) return false
  if (diagnostics.retryAfterSeconds !== undefined) return false
  const policy = antigravityCompactionPolicy(model)
  if (policy === undefined) return false
  return estimateAntigravityInputTokens(input) >= policy.thresholdTokens
}

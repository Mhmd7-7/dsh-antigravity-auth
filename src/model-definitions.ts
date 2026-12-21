/**
 * Plugin-owned overlay on top of the audited core model registry.
 *
 * The pinned `@cortexkit/antigravity-auth-core` registry is only refreshed
 * when the dependency is republished. Google shipped Gemini Helium on
 * 2026-12-18 with the four live routes `gemini-helium-{low,medium,high,xhigh}`
 * (docs: thinking levels Low/Medium/High(default)/Extra, context up to
 * 512K tokens; the live `fetchAvailableModels` catalog reports a 262,144
 * output ceiling). The same live catalog exposes the Orchestrator routes.
 *
 * They are declared here so the DSH picker can offer them before core catches
 * up. Wire IDs are the exact `fetchAvailableModels` keys from the live
 * Antigravity catalog; context/output limits follow Google's model page.
 * Once core publishes the same ids, the overlay entry wins and stays
 * identical to this declaration.
 */

import { getPublicModelDefinitions, type OpencodeModelDefinition, type OpencodeModelDefinitions } from '@cortexkit/antigravity-auth-core'

export const ANTIGRAVITY_HELIUM_MODEL_ID = 'antigravity-gemini-helium' as const
export const ANTIGRAVITY_ORCHESTRATOR_MODEL_ID = 'antigravity-gemini-pro-orchestrator' as const
export const ANTIGRAVITY_ORCHESTRATOR_NEON_MODEL_ID = 'antigravity-gemini-pro-orchestrator-neon' as const
export const ANTIGRAVITY_HELIUM_TIERS = ['low', 'medium', 'high', 'xhigh'] as const

const TEXT_AND_MEDIA_MODALITIES: OpencodeModelDefinition['modalities'] = {
  input: ['text', 'image', 'pdf'],
  output: ['text'],
}

/** Gemini Helium: four live thinking tiers, 512K context per Google's model page. */
const HELIUM_DEFINITION: OpencodeModelDefinition = {
  id: ANTIGRAVITY_HELIUM_MODEL_ID,
  release_date: '',
  attachment: true,
  temperature: true,
  tool_call: true,
  cost: { input: 0, output: 0 },
  options: {},
  name: 'Gemini Helium (Antigravity)',
  reasoning: true,
  limit: { context: 524288, output: 262144 },
  modalities: TEXT_AND_MEDIA_MODALITIES,
  variants: {
    low: { thinkingLevel: 'low' },
    medium: { thinkingLevel: 'medium' },
    high: { thinkingLevel: 'high' },
    xhigh: { thinkingLevel: 'xhigh' },
  },
}

/**
 * Orchestrator: a server-side planner/executor pair. `/effort` does not apply
 * (the live `groupedModels` list omits it), so no variants are published.
 */
function orchestratorDefinition(id: typeof ANTIGRAVITY_ORCHESTRATOR_MODEL_ID | typeof ANTIGRAVITY_ORCHESTRATOR_NEON_MODEL_ID, name: string): OpencodeModelDefinition {
  return {
    id,
    release_date: '',
    attachment: true,
    temperature: true,
    tool_call: true,
    cost: { input: 0, output: 0 },
    options: {},
    name,
    reasoning: true,
    limit: { context: 1048576, output: 262144 },
    modalities: TEXT_AND_MEDIA_MODALITIES,
  }
}

const OVERLAY_DEFINITIONS: OpencodeModelDefinitions = {
  [ANTIGRAVITY_HELIUM_MODEL_ID]: HELIUM_DEFINITION,
  [ANTIGRAVITY_ORCHESTRATOR_MODEL_ID]: orchestratorDefinition(ANTIGRAVITY_ORCHESTRATOR_MODEL_ID, 'Orchestrator (Carbon) (Antigravity)'),
  [ANTIGRAVITY_ORCHESTRATOR_NEON_MODEL_ID]: orchestratorDefinition(ANTIGRAVITY_ORCHESTRATOR_NEON_MODEL_ID, 'Orchestrator (Neon) (Antigravity)'),
}

let cached: OpencodeModelDefinitions | undefined

/**
 * The full text/image model catalog this adapter advertises: the audited core
 * snapshot plus the plugin-owned overlay for routes core does not know yet.
 * The returned object is stable for the lifetime of the process.
 */
export function getAntigravityModelDefinitions(): OpencodeModelDefinitions {
  if (cached === undefined) {
    cached = { ...getPublicModelDefinitions(), ...OVERLAY_DEFINITIONS }
  }
  return cached
}

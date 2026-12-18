/** Host half of the private Antigravity bootstrap capability bundle. */

import Schema from '@deepseek-ai/schemastery'
import { mountPromptCompatibility } from './prompt-compatibility.ts'
import type { Context } from '@deepseek-ai/cordis'
import type { AttachmentStore } from '@deepseek-ai/dsh-attachment'
import type { ConnectionRpcHandler } from '@deepseek-ai/dsh-client-connection'
import type {} from '@deepseek-ai/dsh-commands'
import type {} from '@deepseek-ai/dsh-host-webserver'
import type {} from '@deepseek-ai/dsh-llm'
import { createAntigravityAuthService, fetchUserEmail } from './auth-service.ts'
import { createAntigravityAuthCommand } from './auth-command.ts'
import { AntigravityAdapter, ANTIGRAVITY_PROVIDER } from './llm-adapter.ts'
import { defaultAuthStorePath } from './auth-store.ts'
import { registerAccountRoutes } from './account-routes.ts'
import { ANTIGRAVITY_AUTH_RPC_NAMESPACE, handleAntigravityAuthRpc } from './rpc.ts'
import {
  commandAccountMode, createLoopbackRpcGuard, type LoopbackRpcMode,
} from './loopback-rpc.ts'
import { mountCapabilityLifecycle } from './capability-lifecycle.ts'

export const name = 'antigravity-auth'
export const inject = ['llm', 'attachments']

export interface Config {
  readonly promptCompatibility?: boolean
  readonly maxTools?: number
}
export const Config = Schema.object({
  promptCompatibility: Schema.boolean().default(true),
  maxTools: Schema.number().min(0).max(Number.MAX_SAFE_INTEGER).step(1).default(0),
})

/** Mount the Host-only OAuth service and its guarded account RPC channel. */
export function apply(ctx: Context, config: Config = {}): void {
  const ownedRoutes = new Set<string>()
  if (config.promptCompatibility !== false) mountPromptCompatibility(ctx, provider => ownedRoutes.has(provider))
  const service = createAntigravityAuthService({
    storePath: defaultAuthStorePath(),
    autoActivateGates: true,
    fetchEmail: fetchUserEmail,
  })
  // Account-control activation for the slash command. A terminal composition
  // composes no public WebServer, so the command starts enabled (local-only
  // dispatch); the connection inject below records the WebServer bind and
  // blocks every account operation when the commands seam is exposed beyond
  // loopback. The account RPC keeps its own ADR-0008 static loopback guard.
  let accountMode: LoopbackRpcMode = 'enabled'
  // The WebServer can arrive after this plugin's connection callback has
  // already run during a cold Host start. Re-read the bind whenever the
  // account command or RPC needs it instead of snapshotting it here.
  let refreshAccountMode = (): LoopbackRpcMode => accountMode
  const runtime = ctx as unknown as {
    llm?: {
      listProviders?: () => readonly { id: string }[]
      registerAdapter?: (providers: string[], adapter: AntigravityAdapter) => (() => void) & { replace?: (providers: string[]) => void }
    }
    attachments?: Pick<AttachmentStore, 'readImage'>
  }
  const adapter = new AntigravityAdapter({
    auth: service,
    ...(config.maxTools === undefined ? {} : { maxTools: config.maxTools }),
    warn: message => ctx.logger.warn(message),
    ...(runtime.attachments === undefined ? {} : { attachments: runtime.attachments }),
  })
  const contextWithProvide = ctx as Context & { provide?: (name: string, value: unknown) => () => Promise<void> | void }
  const unprovide = contextWithProvide.provide?.('antigravityAuth', service) ?? (() => {})
  ctx.inject(['connection'], (connectionCtx) => {
    // Resolve WebServer per request. On a cold Host start this plugin can
    // activate before WebServer is visible, and capturing undefined here
    // would permanently disable account controls after a restart.
    let warnedBlocked = false
    refreshAccountMode = () => {
      accountMode = commandAccountMode(connectionCtx.get('webServer'))
      return accountMode
    }
    refreshAccountMode()
    if (accountMode === 'blocked') {
      warnedBlocked = true
      connectionCtx.logger.warn('antigravity-auth: account RPC is disabled because the WebServer is not loopback-bound')
    }
    const dispatch = (endpoint: string, payload: unknown, signal: AbortSignal, peer: Parameters<ConnectionRpcHandler>[3]) => {
      const webServer = connectionCtx.get('webServer')
      accountMode = refreshAccountMode()
      const guard = createLoopbackRpcGuard(
        webServer?.host,
        (ep, pl, sig) => handleAntigravityAuthRpc(service, ep, pl, sig, adapter),
      )
      if (guard.mode === 'blocked' && !warnedBlocked) {
        warnedBlocked = true
        connectionCtx.logger.warn('antigravity-auth: account RPC is disabled because the WebServer is not loopback-bound')
      }
      return guard.handler(endpoint, payload, signal, peer)
    }
    return registerAccountRoutes(connectionCtx.connection, ANTIGRAVITY_AUTH_RPC_NAMESPACE, ['status', 'models', 'usage', 'acknowledge-risk', 'login', 'cancel', 'cancel-login', 'logout', 'revoke'], dispatch)
  })
  mountCapabilityLifecycle({
    ctx,
    auth: service,
    id: 'auth-llm',
    enabled: () => runtime.llm?.registerAdapter !== undefined,
    register: () => {
      if (runtime.llm?.registerAdapter === undefined) return undefined
      if (runtime.llm.listProviders?.().some(provider => provider.id === ANTIGRAVITY_PROVIDER)) return undefined
      const routes: string[] = [ANTIGRAVITY_PROVIDER]
      if (!runtime.llm.listProviders?.().some(provider => provider.id === 'google')) {
        routes.push('google')
      }
      const dispose = runtime.llm.registerAdapter(routes, adapter)
      for (const route of routes) ownedRoutes.add(route)
      return () => {
        try { dispose() } finally { ownedRoutes.clear(); adapter.invalidateModelCatalog() }
      }
    },
    ownsAuth: true,
    cleanup: unprovide,
    label: 'antigravity-auth: OAuth and LLM operations',
  })
  ctx.inject(['commands'], (commandCtx) => {
    const mainCommand = createAntigravityAuthCommand(service, () => refreshAccountMode())
    commandCtx.commands.register(mainCommand)
    commandCtx.commands.register({
      ...mainCommand,
      name: 'anti',
      description: 'Antigravity OAuth multi-account management and switching (/anti accounts | switch | login)',
    })
  })
}

export * from './auth-service.ts'
export * from './credential-coordinator.ts'
export * from './rpc-contract.ts'
export * from './status.ts'
export * from './project-context.ts'
export * from './wire-identity.ts'
export * from './llm-adapter.ts'
export * from './context-policy.ts'
export * from './private-transport.ts'
export * from './replay.ts'
export * from './quota.ts'
export * from './account-store.ts'
export * from './media-admission.ts'
export * from './model-catalog.ts'
export * from './capability-gates.ts'
export * from './live-gates.ts'

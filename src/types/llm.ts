
import { ZodType } from 'zod'
import { ChatModel } from './index'
import { PluginExecutionContext, PluginTool, ToolExecutionDelegate } from './plugin'

export type LlmRole = 'system'|'developer'|'user'|'assistant'

export type LlmToolChoiceAuto = { type: 'auto' }
export type LlmToolChoiceNone = { type: 'none' }
export type LlmToolChoiceRequired = { type: 'required' }
export type LlmToolChoiceNamed = {
  type: 'tool'
  name: string
}

export type LlmToolChoice = LlmToolChoiceNone | LlmToolChoiceAuto | LlmToolChoiceRequired | LlmToolChoiceNamed

export type LlmToolCallInfo = {
  name: string
  params: any
  result: any
}

export type LlmResponse = {
  type: 'text'
  content?: string
  toolCalls?: LlmToolCallInfo[]
  thoughtSignature?: string
  openAIResponseId?: string
  usage?: LlmUsage
  logprobs?: LlmLogprob[]
}

// an Anthropic thinking block, kept verbatim so a tool turn can be replayed
// in a later request (Anthropic checks the signature). Opaque to callers.
export type LlmThinkingBlock =
  { type: 'thinking', thinking: string, signature: string } |
  { type: 'redacted_thinking', data: string }

export type LlmToolCall = {
  id: string
  function: string
  args: any
  message?: any
  result?: any
  thoughtSignature?: string
  reasoningDetails?: any
}

export type NormalizedToolChunk = {
  type: 'start' | 'delta'

  // For 'start': create new tool call
  id?: string           // tool call ID
  name?: string         // function name
  args?: string         // initial args ('' for incremental, complete JSON for Google)
  message?: any         // Native message format for thread formatting (provider-specific)

  // For 'delta': append to current tool call
  argumentsDelta?: string

  // Common metadata
  metadata?: {
    index?: number              // Anthropic block tracking
    thoughtSignature?: string   // Google
    reasoningDetails?: any      // OpenAI
  }
}

export type LlmToolResponse = {
  type: 'tools'
  calls: LlmToolCall[]
}

export type LlmNonStreamingResponse = LlmResponse | LlmToolResponse

export type LlmStream = AsyncIterable<any> & {

  // this is the abort controller returned by the provider
  // we use this to cancel the streaming on the provider side
  controller?: AbortController;

}

//
// Streaming context
//

export type ToolHistoryEntry = {
  id: string
  name: string
  args: any
  result: any
  round: number
}

// Base streaming context - all providers have a thread
export type LlmStreamingContext<T = any> = {
  model: ChatModel
  opts: LlmCompletionOpts
  usage: LlmUsage
  thread: T[]
  toolCalls: LlmToolCall[]  // current round's tool calls (reset each round)
  toolHistory: ToolHistoryEntry[]  // all tool calls across all rounds
  currentRound: number
  startTime: number  // when the current LLM request started (for cooldown)
}

// Completed tool call info for batched execution
export type CompletedToolCall = {
  tc: LlmToolCall
  args: any
  result: any
}

export type LlmStreamingResponse<T extends LlmStreamingContext = LlmStreamingContext> = {
  stream: LlmStream
  context: T
}

//
// Engine hooks
//

export type EngineHookName = 'beforeToolCallsResponse'

export type EngineHookPayloads = {
  beforeToolCallsResponse: LlmStreamingContext
}

export type EngineHookCallback<T extends EngineHookName> = (payload: EngineHookPayloads[T]) => void | Promise<void>

// 'minimal', 'xhigh' and 'max' are only accepted by some models — OpenAI
// rejects an effort a model does not declare, so callers are expected to check
// support before sending one of those.
export type LlmReasoningEffort = 'minimal'|'low'|'medium'|'high'|'xhigh'|'max'

export type LlmVerbosity = 'low'|'medium'|'high'

export type LLmCustomModelOpts = Record<string, any>

export type LlmOpenAIServiceTier = 'auto' | 'default' | 'flex' | 'scale' | 'priority' | null

export type LlmOpenAIModelOpts = {
  useResponsesApi?: boolean
  responseId?: string
  // Responses API without server-side state: store:false, encrypted reasoning
  // items returned to the caller and replayed from Message.reasoningItems, the
  // whole input re-sent on every request, never previous_response_id (so
  // responseId is ignored). Implied by toolExecution 'external' and by
  // customOpts.store === false.
  responsesStateless?: boolean
  reasoningEffort?: LlmReasoningEffort
  verbosity?: LlmVerbosity
  serviceTier?: LlmOpenAIServiceTier
}

export type LlmAnthropicModelOpts = {
  reasoning?: boolean
  reasoningBudget?: number
}

export type LlmGoogleThinkingLevel = 'low' | 'medium' | 'high'

// 'budget': thinkingBudget (Gemini 2.5, 3). 'level': thinkingLevel only, a budget is refused (Gemini 4)
export type LlmGoogleThinkingStyle = 'budget' | 'level'

export type LlmGoogleModelOpts = {
  thinkingBudget?: number
  // level-only models: wins over thinkingBudget
  thinkingLevel?: LlmGoogleThinkingLevel
  // overrides the provider's detection (e.g. a proxy that knows its models)
  thinkingStyle?: LlmGoogleThinkingStyle
}

export type LlmOllamaThink = boolean | 'high' | 'medium' | 'low'

export type LlmOllamaModelOpts = {
  think?: LlmOllamaThink
  logprobs?: boolean
  top_logprobs?: number
}

export type LlmModelOpts = {
  timeout?: number
  contextWindowSize?: number
  maxTokens?: number
  temperature?: number
  top_k?: number
  top_p?: number
  customOpts?: LLmCustomModelOpts
} & LlmOpenAIModelOpts & LlmAnthropicModelOpts & LlmGoogleModelOpts & LlmOllamaModelOpts

export type LlmStructuredOutput = {
  name: string
  structure: ZodType
}

export type LlmToolExecutionValidationDecision = 'allow'|'deny'|'abort'

export type LlmToolExecutionValidationResponse = {
  decision: LlmToolExecutionValidationDecision
  extra?: any
}

export type LlmToolExecutionValidationCallback = (context: PluginExecutionContext, tool: string, args: any) => Promise<LlmToolExecutionValidationResponse>

/**
 * Inspects a tool call on its way in and its result on its way out, for every
 * provider and every kind of tool (plugin, multi-tool, delegate).
 * beforeExecute runs before toolExecutionValidation and may rewrite the arguments,
 * or refuse the call with an error the model sees as the tool's result.
 * afterExecute sees only the final result and returns what the model gets instead.
 * A hook that throws withholds the call or its result: the raw value never passes.
 */
export type LlmToolCallGuard = {
  beforeExecute?: (context: PluginExecutionContext, tool: string, args: any) => Promise<{ args: any } | { error: string }>
  afterExecute?: (context: PluginExecutionContext, tool: string, args: any, result: any) => Promise<any>
}

export type LlmCompletionOpts = {
  tools?: boolean
  toolChoice?: LlmToolChoice
  toolExecutionDelegate?: ToolExecutionDelegate
  toolExecutionValidation?: LlmToolExecutionValidationCallback
  toolCallGuard?: LlmToolCallGuard
  // 'external': generate() does not run tools. It streams the turn's text and
  // reasoning, emits one 'requested' tool chunk per call the model made (all
  // parallel calls, complete arguments), then ends. The caller runs the tools
  // and sends the results back in the thread of its next generate() call.
  // Default 'internal': the engine runs tools and continues the conversation.
  toolExecution?: 'internal' | 'external'
  toolCallsInThread?: boolean
  caching?: boolean
  visionFallbackModel?: ChatModel
  usage?: boolean
  citations?: boolean
  structuredOutput?: LlmStructuredOutput

  // this is provided by the caller
  // to cancel the request if needed
  abortSignal?: AbortSignal

} & LlmModelOpts

// an OpenAI Responses API reasoning item ({ type: 'reasoning', id, summary,
// encrypted_content }), kept verbatim so a turn can be replayed without
// server-side state. Opaque to callers.
export type LlmReasoningItem = { type: 'reasoning', [key: string]: any }

export type LlmCompletionPayloadContent = {
  role: LlmRole
  content: string|LlmContentPayload[]
  images?: string[]
  tool_calls?: any[]
  thinking_blocks?: LlmThinkingBlock[]
  reasoning_items?: LlmReasoningItem[]
}

export type LlmCompletionPayloadTool = {
  role: 'tool'
  tool_call_id: string
  name: string
  content: string
}

export type LlmCompletionPayload = LlmCompletionPayloadContent | LlmCompletionPayloadTool

export type LLmContentPayloadText = {
  type: 'text'
  text: string
  thoughtSignature?: string
}

export type LLmContentPayloadImageOpenai ={
  type: 'image_url'
  image_url: {
    url: string
  }
}

export type LLmContentPayloadDocumentAnthropic = {
  type: 'document'
  source?: {
    type: 'text'
    media_type: 'text/plain'
    data: string
  },
  title?: string,
  context?: string
  citations?: {
    enabled: boolean
  }
}

export type LLmContentPayloadImageAnthropic = {
  type: 'image'
  source?: {
    type: string
    media_type: 'image/jpeg' | 'image/png' | 'image/gif' | 'image/webp'
    data: string
  }
}

export type LlmContentPayloadMistralai ={
  type: 'image_url'
  imageUrl: {
    url: string
  }
}

export type LlmContentPayload =
  LLmContentPayloadText |
  LLmContentPayloadImageOpenai |
  LLmContentPayloadDocumentAnthropic |
  LLmContentPayloadImageAnthropic |
  LlmContentPayloadMistralai

export type LlmChunkToolAbort = {
  type: 'tool_abort'
  name: string
  params: any
  reason: LlmToolExecutionValidationResponse
}

export type LlmChunkContent = {
  type: 'content'|'reasoning'
  text: string
  thoughtSignature?: string
  // set on the empty reasoning chunk that closes an Anthropic thinking block
  thinkingBlock?: LlmThinkingBlock
  // set on the empty reasoning chunk that closes an OpenAI Responses API
  // reasoning item, when stateless (see responsesStateless)
  reasoningItem?: LlmReasoningItem
  done: boolean
}

export type LlmChunkStream ={
  type: 'stream'
  stream: LlmStream
}

// 'requested' is only emitted with toolExecution: 'external'
export type ToolExecutionState = 'preparing' | 'requested' | 'running' | 'completed' | 'canceled' | 'error'

export type LlmChunkTool = {
  type: 'tool'
  id: string
  name: string
  state: ToolExecutionState
  status?: string
  call?: {
    params: any
    result: any
  }
  thoughtSignature?: string
  reasoningDetails?: any
  // progress-only signal emitted per argument delta while a tool call is
  // being prepared (see EngineCreateOpts.toolCallHeartbeats); lets
  // consumers detect a stalled stream without treating the chunk as a
  // state change
  heartbeat?: boolean
  done: boolean
}

export type LlmChunkUsage = {
  type: 'usage'
  usage: LlmUsage
}

export type LlmOpenAIMessageId = {
  type: 'openai_message_id'
  id: string
}

export type LlmChunk = LlmChunkToolAbort | LlmChunkContent | LlmChunkStream | LlmChunkTool | LlmChunkUsage | LlmOpenAIMessageId

export type ToolParameterType = 'string' | 'number' | 'boolean' | 'object' | 'array'

export type LlmToolArrayItem = {
  name: string
  type: ToolParameterType
  description: string
  required?: boolean
}

export type LlmToolArrayItems = {
  type: string
  required?: boolean
  properties?: LlmToolArrayItem[]
}

export type LlmToolParameterOpenAI = {
  type: ToolParameterType
  description: string
  enum?: string[]
  items?: LlmToolArrayItems
}

export type LlmToolOpenAI = {
  type: 'function'
  function: {
    name: string
    description: string
    parameters: {
      type: 'object'
      properties: Record<string, LlmToolParameterOpenAI>
      required: string[]
    }
  }
}

/**
 * LlmTool accepts both the new PluginTool format and legacy OpenAI format.
 * Prefer using PluginTool for new code.
 */
export type LlmTool = PluginTool | LlmToolOpenAI

export type LlmUsage = {
  prompt_tokens: number
  completion_tokens: number
  /** total input tokens (including cache reads/writes) of the most recent
   * underlying API request — a point-in-time context-window snapshot, unlike
   * prompt_tokens which accumulates across tool-call round-trips */
  context_window_tokens?: number
  prompt_tokens_details?: {
    cached_tokens?: number
    cache_creation_tokens?: number
    cache_creation_5m_tokens?: number
    cache_creation_1h_tokens?: number
    audio_tokens?: number
  }
  completion_tokens_details?: {
    reasoning_tokens?: number
    audio_tokens?: number
  }
}

export type LlmTokenLogprob = {
  token: string
  logprob: number
}

export type LlmLogprob = LlmTokenLogprob & {
  top_logprobs?: LlmTokenLogprob[]
}

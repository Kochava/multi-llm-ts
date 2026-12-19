/* eslint-disable @typescript-eslint/no-unused-vars */

import { ChatModel, EngineCreateOpts, Model, ModelCapabilities, ModelMetadata, ModelsList } from './types/index'
import { LlmResponse, LlmCompletionOpts, LlmCompletionPayload, LlmCompletionPayloadContent, LlmCompletionPayloadTool, LlmChunk, LlmToolCall, LlmStreamingResponse, LlmStreamingContext, CompletedToolCall, LlmUsage, LlmStream, LlmToolExecutionValidationCallback, LlmToolExecutionValidationResponse, LlmToolCallGuard, LlmChunkToolAbort, EngineHookName, EngineHookCallback, EngineHookPayloads, NormalizedToolChunk } from './types/llm'
import { IPlugin, PluginExecutionContext, PluginExecutionUpdate, PluginParameter, PluginExecutionResult, PluginTool, ToolExecutionDelegate } from './types/plugin'
import { Plugin, ICustomPlugin, MultiToolPlugin } from './plugin'
import { normalizeToToolDefinition, stripUnsetOptionalArgs } from './tools'
import Attachment from './models/attachment'
import Message from './models/message'
import logger from './logger'
import { start } from 'node:repl'
import { parse as parsePartialJson } from 'partial-json'

export default abstract class LlmEngine {

  config: EngineCreateOpts
  plugins: IPlugin[]
  private hooks: Map<EngineHookName, EngineHookCallback<EngineHookName>[]> = new Map()
  private toolPreparationStatuses = new WeakMap<LlmToolCall, string>()

  static isConfigured = (opts: EngineCreateOpts): boolean => {
    return (opts?.apiKey != null && opts.apiKey.length > 0)
  }

  static isReady = (opts: EngineCreateOpts, models: ModelsList): boolean => {
    return LlmEngine.isConfigured(opts) && models?.chat?.length > 0
  }

  constructor(config: EngineCreateOpts) {
    this.config = config
    this.plugins = []
  }

  //
  // Hooks
  //

  addHook<T extends EngineHookName>(name: T, callback: EngineHookCallback<T>): () => void {
    const callbacks = this.hooks.get(name) || []
    callbacks.push(callback as EngineHookCallback<EngineHookName>)
    this.hooks.set(name, callbacks)
    return () => {
      const cbs = this.hooks.get(name) || []
      this.hooks.set(name, cbs.filter(cb => cb !== callback))
    }
  }

  protected async callHook<T extends EngineHookName>(name: T, payload: EngineHookPayloads[T]): Promise<void> {
    const callbacks = this.hooks.get(name) || []
    for (const cb of callbacks) {
      await cb(payload)
    }
  }

  protected abstract syncToolHistoryToThread(context: LlmStreamingContext): void

  abstract getId(): string
  
  getName(): string {
    return this.getId()
  }

  abstract getModelCapabilities(model: ModelMetadata): ModelCapabilities
  
  abstract getModels(): Promise<ModelMetadata[]>
  
  protected abstract chat(model: Model, thread: any[], opts?: LlmCompletionOpts): Promise<LlmResponse>

  protected abstract stream(model: Model, thread: Message[], opts?: LlmCompletionOpts): Promise<LlmStreamingResponse>

  /**
   * @deprecated This method is deprecated and may be removed in future versions. Use abortSignal in LlmCompletionOpts instead.
   */
  abstract stop(stream: any): Promise<void>

  // per-request options for SDKs whose timeout only covers the wait for response headers (Anthropic, OpenAI, Groq):
  // a lost request is retried fast. Loopback servers may hold headers while processing the prompt, so get no default.
  streamRequestOptions(opts: LlmCompletionOpts|undefined, baseURL: string|undefined): { signal?: AbortSignal, timeout?: number } {
    const timeout = opts?.timeout || (/^https?:\/\/(localhost|127\.|\[::1\])/i.test(baseURL ?? '') ? undefined : 90 * 1000)
    return { ...(opts?.abortSignal ? { signal: opts.abortSignal } : {}), ...(timeout ? { timeout } : {}) }
  }

  protected addTextToPayload(model: ChatModel, message: Message, attachment: Attachment, payload: LlmCompletionPayload, opts?: LlmCompletionOpts): void {

    if (Array.isArray(payload.content)) {
      
      // we may need to add to already existing content
      if (this.requiresFlatTextPayload(model, message)) {
        const existingText = payload.content.find((c) => c.type === 'text')
        if (existingText) {
          existingText.text = `${existingText.text}\n\n${attachment.content}`
          return
        }
      }

      // otherwise just add a new text content
      payload.content.push({
        type: 'text',
        text: attachment.content,
      })
    
    } else if (typeof payload.content === 'string') {
      payload.content = `${payload.content}\n\n${attachment.content}`
    }
  }

  protected addImageToPayload(model: ChatModel, attachment: Attachment, payload: LlmCompletionPayload, opts?: LlmCompletionOpts) {

    // if we have a string content, convert it to an array
    if (typeof payload.content === 'string') {
      payload.content = [{
        type: 'text',
        text: payload.content,
      }]
    }

    // now add the image
    if (Array.isArray(payload.content)) {
      payload.content.push({
        type: 'image_url',
        image_url: { url: `data:${attachment.mimeType};base64,${attachment.content}` }
      })
    }
  }

  protected abstract processNativeChunk(chunk: any, context: LlmStreamingContext): AsyncGenerator<LlmChunk>

  clearPlugins(): void {
    this.plugins = []
  }

  addPlugin(plugin: Plugin): void {
    this.plugins = this.plugins.filter((p) => p.getName() !== plugin.getName())
    this.plugins.push(plugin)
  }

  removePlugin(name: string): void {
    this.plugins = this.plugins.filter((p) => p.getName() !== name)
  }

  async complete(model: ChatModel|string, thread: Message[], opts?: LlmCompletionOpts): Promise<LlmResponse> {
    // each provider's chat() runs tools in its own loop: refuse rather than run
    // tools the caller asked to run itself
    if (opts?.toolExecution === 'external') {
      throw new Error(`[${this.getName()}] toolExecution 'external' is only supported by generate()`)
    }
    const chatModel = this.toModel(model)
    const messages = this.buildPayload(chatModel, thread, opts)
    return await this.chat(chatModel, messages, opts)
  }

  async *generate(model: ChatModel|string, thread: Message[], opts?: LlmCompletionOpts): AsyncIterable<LlmChunk> {

    try {

      // init the streaming
      const chatModel = this.toModel(model)
      const response: LlmStreamingResponse = await this.stream(chatModel, thread, opts)
      let currentStream: LlmStream = response.stream

      // toolExecution 'external': what followed the requested tool calls
      const handoff = { requested: false, done: false, usage: false }

      // now we iterate as when the model emits tool call tokens
      // we execute the tools and start a new stream with the results
      while (true) {

        // out next stream
        let nextStream: LlmStream | null = null

        // iterate the native stream (getting native = user-specific chunks)
        for await (const chunk of currentStream) {

          // Check if abort signal has been triggered
          if (opts?.abortSignal?.aborted) {
            currentStream.controller?.abort(opts?.abortSignal?.reason)
            return
          }

          // now we convert the native chunk to LlmChunks
          // we may have several llm chunks for one native chunk
          const llmChunkStream = this.processNativeChunk(chunk, response.context)

          try {
            for await (const msg of llmChunkStream) {

              // check message type
              if (msg.type === 'stream') {

                // stream switch!
                nextStream = msg.stream

              } else {

                // if we are switching to a new stream make sure we don't send a done message
                // (anthropic sends a 'message_stop' message when finishing current stream for example)
                if (nextStream !== null && msg.type === 'content' && msg.done) {
                  msg.done = false
                }

                // just forward the message
                yield msg

                // track the end of an external tool hand-off
                if (msg.type === 'tool' && msg.state === 'requested') {
                  handoff.requested = true
                } else if (handoff.requested && msg.type === 'content' && msg.done) {
                  handoff.done = true
                } else if (handoff.requested && msg.type === 'usage') {
                  handoff.usage = true
                }

              }

              // Check abort AFTER yielding (so canceled tool chunks go through)
              if (opts?.abortSignal?.aborted) {
                currentStream.controller?.abort(opts?.abortSignal?.reason)
                return
              }

            }
          } catch (error: any) {
            if (error.type === 'tool_abort') {
              yield error as LlmChunkToolAbort
            } else {
              throw error  // Re-throw non-tool-abort errors
            }
          }

        }

        // if no new stream we are done
        // else make the next stream the current one
        if (!nextStream) break
        currentStream = nextStream

      }

      // an external tool hand-off ends like any final turn, whatever the
      // provider sent after the tool calls: a done chunk, then usage
      if (handoff.requested) {
        if (!handoff.done) {
          yield { type: 'content', text: '', done: true }
        }
        if (opts?.usage && !handoff.usage && response.context.usage) {
          yield { type: 'usage', usage: response.context.usage }
        }
      }

    } catch (error) {
      // a request cancelled by the caller ends quietly, like the between-chunks abort
      if (opts?.abortSignal?.aborted) return
      // Re-throw the error to ensure it propagates to the caller
      // This is critical for async generators - errors need explicit handling
      throw error
    }

  }

  protected requiresVisionModelSwitch(thread: Message[], currentModel: ChatModel): boolean {
    
    // if we already have a vision
    if (currentModel.capabilities.vision) {
      return false
    }

    // check if amy of the messages in the thread have an attachment
    return thread.some((msg) => msg.attachments.some(a => a.isImage()))

  }

  protected selectModel(model: ChatModel, thread: Message[], opts?: LlmCompletionOpts): ChatModel {

    // init
    if (!opts) {
      return model
    }

    // if we need to switch to vision
    if (this.requiresVisionModelSwitch(thread, model)) {

      // check
      if (!opts.visionFallbackModel) {
        console.debug('Cannot switch to vision model as no models provided in LlmCompletionOpts')
        return model
      }

      // return the fallback model
      return opts.visionFallbackModel

    }

    // no need to switch
    return model

  }

  requiresFlatTextPayload(model: ChatModel, msg: Message) {
    return ['system', 'assistant'].includes(msg.role)
  }

  requiresReasoningContent(): boolean {
    // for deekseek
    return false
  }

  // thought signatures are a Gemini concept; other providers reject unknown fields
  supportsThoughtSignatures(): boolean {
    return false
  }

  // thinking blocks are an Anthropic concept; other providers reject unknown fields
  supportsThinkingBlocks(): boolean {
    return false
  }

  // reasoning items are an OpenAI Responses API concept; other payloads reject unknown fields
  supportsReasoningItems(_model: ChatModel, _opts?: LlmCompletionOpts): boolean {
    return false
  }

  buildPayload<T = LlmCompletionPayload>(model: ChatModel, thread: Message[] | string, opts?: LlmCompletionOpts): T[] {

    if (typeof thread === 'string') {

      return [{ role: 'user', content: [{ type: 'text', text: thread }] }] as T[]

    } else {

      const payloads: LlmCompletionPayload[] = []

      for (const msg of thread) {

        if (msg.contentForModel === null) {
          continue
        }

        // init the payload
        const payload: LlmCompletionPayloadContent = {
          role: msg.role as 'system'|'developer'|'user'|'assistant',
          content: this.requiresFlatTextPayload(model, msg) ? msg.contentForModel : [{
            type: 'text',
            text: msg.contentForModel,
            ...(this.requiresReasoningContent() && msg.reasoning ? { reasoning_content: msg.reasoning } : {}),
            ...(this.supportsThoughtSignatures() && msg.thoughtSignature ? { thoughtSignature: msg.thoughtSignature } : {}),
          }],
          ...(msg.reasoningDetails ? { reasoning_details: msg.reasoningDetails } : {}),
          ...(this.supportsThinkingBlocks() && msg.thinkingBlocks?.length ? { thinking_blocks: msg.thinkingBlocks } : {}),
          ...(msg.role === 'assistant' && msg.reasoningItems?.length && this.supportsReasoningItems(model, opts) ? { reasoning_items: msg.reasoningItems } : {}),
        }
        
        // Attachments array may be absent when Message-like objects are supplied.
        const atts = Array.isArray((msg as any).attachments) ? (msg as any).attachments as Attachment[] : [];
        for (const attachment of atts) {
        
          // this can be a loaded chat where contents is not present
          if (attachment.content === null || attachment.content === undefined) {
            console.warn('Attachment contents not available. Skipping attachment.')
            continue
          }

          // text formats
          if (attachment.isText()) {
            this.addTextToPayload(model, msg, attachment, payload, opts)
          }

          // image formats
          if (attachment.isImage() && model.capabilities.vision) {
            this.addImageToPayload(model, attachment, payload, opts)
          }

        }

        if (msg.role === 'assistant' && msg.toolCalls.length > 0 && opts?.toolCallsInThread !== false) {

          payload.tool_calls = msg.toolCalls.map((tc: LlmToolCall) => {
            return {
              type: 'function',
              id: tc.id,
              function: {
                name: tc.function,
                arguments: typeof tc.args === 'string' ? tc.args : JSON.stringify(tc.args ?? {}),
              },
              ...(this.supportsThoughtSignatures() && tc.thoughtSignature ? { thoughtSignature: tc.thoughtSignature } : {})
            }
          })

        }

        // main payload
        payloads.push(payload)

        // tool calls response
        if (opts?.toolCallsInThread !== false) {
        
          for (const toolCall of msg.toolCalls) {

            // a result may be missing if a previous generation failed mid-batch:
            // stub it so the tool call stays paired with a valid result
            const toolPayload: LlmCompletionPayloadTool = {
              role: 'tool',
              tool_call_id: toolCall.id,
              name: toolCall.function,
              content: typeof toolCall.result === 'string' ? toolCall.result : JSON.stringify(
                toolCall.result ?? { error: 'tool execution was interrupted before a result was recorded' }
              ),
            }
            payloads.push(toolPayload)

          }
        
        }

      }

      // done
      return payloads as T[]

    }
  }

  protected async getAvailableTools(delegate?: ToolExecutionDelegate): Promise<PluginTool[]> {

    // plugin tools first — they take priority in execution
    const tools: PluginTool[] = []
    for (const plugin of this.plugins) {

      // needs to be enabled
      if (!plugin.isEnabled()) {
        continue
      }

      // some plugins are vendor specific and are handled
      // inside the LlmEngine concrete class
      if (!plugin.serializeInTools()) {
        continue
      }

      // others
      if ('getTools' in plugin) {
        const pluginAsTool = await (plugin as ICustomPlugin).getTools()
        if (Array.isArray(pluginAsTool)) {
          // Normalize each tool to PluginTool format
          tools.push(...pluginAsTool.map(normalizeToToolDefinition))
        } else if (pluginAsTool) {
          tools.push(normalizeToToolDefinition(pluginAsTool))
        }
      } else {
        tools.push(this.getPluginAsTool(plugin as Plugin))
      }
    }

    // append delegate tools, skipping names already claimed by plugins
    if (delegate?.getTools) {
      const pluginNames = new Set(tools.map(t => t.name))
      const delegateTools = await delegate.getTools()
      tools.push(...delegateTools.filter(t => !pluginNames.has(t.name)))
    }

    return tools
  }

  // Returns plugin as a PluginTool
  // Standard plugins define parameters via getParameters()
  protected getPluginAsTool(plugin: Plugin): PluginTool {
    return {
      name: plugin.getName(),
      description: plugin.getDescription(),
      parameters: plugin.getParameters(),
    }
  }

  protected getPluginForTool(tool: string): Plugin|null {

    const plugin = this.plugins.find((plugin) => plugin.getName() === tool)
    if (plugin) {
      return plugin as Plugin
    }

    // try multi-tools
    for (const plugin of Object.values(this.plugins)) {
      if (plugin instanceof MultiToolPlugin) {
        const multiToolPlugin = plugin as MultiToolPlugin
        if (multiToolPlugin.handlesTool(tool)) {
          return plugin
        }
      }
    }

    // not found
    return null

  }

  protected getToolPreparationDescription(tool: string, partialArgs?: any): string {
    const plugin = this.getPluginForTool(tool)
    return plugin?.getPreparationDescription(tool, partialArgs) || ''
  }
  
  protected getToolRunningDescription(tool: string, args: any): string {
    const plugin = this.getPluginForTool(tool)
    return plugin?.getRunningDescription(tool, args) || ''
  }

  protected getToolCompletedDescription(tool: string, args: any, results: any): string|undefined {
    const plugin = this.getPluginForTool(tool)
    return plugin?.getCompletedDescription(tool, args, results)
  }

  protected getToolCanceledDescription(tool: string, args: any): string|undefined {
    const plugin = this.getPluginForTool(tool)
    return plugin?.getCanceledDescription(tool, args)
  }

  protected parsePartialToolArgs(args: string): any|undefined {
    if (!args) return undefined
    try {
      return parsePartialJson(args)
    } catch {
      return undefined
    }
  }

  protected processToolExecutionResult(
    providerId: string,
    toolName: string,
    params: any,
    lastUpdate: PluginExecutionResult|undefined
  ): { content: any, canceled: boolean } {

    // Validate we got a result
    if (!lastUpdate) {
      throw new Error(`[${providerId}] tool call ${toolName} did not return any result`)
    }

    // Extract content with fallback
    const content = lastUpdate.result || { error: 'No result from tool' }
    logger.log(`[${providerId}] tool call ${toolName} => ${JSON.stringify(content).substring(0, 128)}`)

    // Handle abort decision - throw immediately
    if (lastUpdate.validation?.decision === 'abort') {
      const toolAbort: LlmChunkToolAbort = {
        type: 'tool_abort',
        name: toolName,
        params: params,
        reason: lastUpdate.validation,
      }
      throw toolAbort
    }

    // Detect cancellation (deny or explicit cancel)
    const canceled = lastUpdate.canceled === true || lastUpdate.validation?.decision === 'deny'

    return { content, canceled }
  }

  /**
   * ============================================================================
   * Tool Call Normalization and Execution
   * ============================================================================
   *
   * Providers stream tool calls in different formats. This base class provides
   * shared infrastructure to normalize parsing and execution across all providers.
   *
   * ## Flow
   * 1. Provider parses native chunk → creates NormalizedToolChunk
   * 2. processToolCallChunk() accumulates into context.toolCalls[]
   * 3. On finish, provider calls executeToolCalls*() with formatting callbacks
   * 4. Base class executes tools, provider formats results for its thread format
   *
   * ## Two Execution Patterns
   *
   * **Sequential (OpenAI/Groq/Mistral)**
   * - Each tool call/result added to thread immediately after execution
   * - Thread: [assistant+tool1] [result1] [assistant+tool2] [result2] ...
   * - Use: executeToolCallsSequentially()
   *
   * **Batched (Anthropic/Google)**
   * - All tools execute first, then all added to thread at once
   * - Thread: [assistant with ALL tool calls] [user/tool with ALL results]
   * - Use: executeToolCallsBatched()
   *
   * ## Provider Implementation
   * Providers only need to:
   * 1. Parse native chunks into NormalizedToolChunk format
   * 2. Call processToolCallChunk() to accumulate
   * 3. Provide formatters for their native thread message format
   * 4. Call the appropriate execute*() method
   * ============================================================================
   */

  /**
   * Normalize and accumulate a tool call chunk.
   * Handles both 'start' (new tool) and 'delta' (argument append) types.
   * Yields 'preparing' notification for new tool calls.
   */
  protected *processToolCallChunk(
    normalized: NormalizedToolChunk,
    context: { toolCalls: LlmToolCall[] }
  ): Generator<LlmChunk> {

    if (normalized.type === 'start') {
      // Start new tool call
      const toolCall: LlmToolCall = {
        id: normalized.id!,
        function: normalized.name!,
        args: normalized.args || '',
        message: normalized.message,
        ...normalized.metadata
      }
      const partialArgs = this.parsePartialToolArgs(toolCall.args)
      const preparationStatus = this.getToolPreparationDescription(toolCall.function, partialArgs)
      this.toolPreparationStatuses.set(toolCall, preparationStatus)
      context.toolCalls.push(toolCall)

      // Yield preparation notification (include metadata like thoughtSignature)
      yield {
        type: 'tool',
        id: toolCall.id,
        name: toolCall.function,
        state: 'preparing',
        status: preparationStatus,
        ...(toolCall.thoughtSignature ? { thoughtSignature: toolCall.thoughtSignature } : {}),
        done: false
      } as LlmChunk

    } else if (normalized.type === 'delta') {
      // Find target tool call - by id if provided (parallel tool calls), otherwise last
      const currentTool = normalized.id
        ? context.toolCalls.find(tc => tc.id === normalized.id)
        : context.toolCalls[context.toolCalls.length - 1]
      if (currentTool) {
        currentTool.args += normalized.argumentsDelta || ''
        // Update message if it has OpenAI/Groq/Mistral format (array with function.arguments)
        if (Array.isArray(currentTool.message) && currentTool.message.length > 0) {
          const lastMessage = currentTool.message[currentTool.message.length - 1]
          if (lastMessage?.function?.arguments !== undefined) {
            lastMessage.function.arguments = currentTool.args
          }
        }
        const partialArgs = this.parsePartialToolArgs(currentTool.args)
        let statusYielded = false
        if (partialArgs !== undefined) {
          const status = this.getToolPreparationDescription(currentTool.function, partialArgs)
          if (status !== this.toolPreparationStatuses.get(currentTool)) {
            this.toolPreparationStatuses.set(currentTool, status)
            statusYielded = true
            yield {
              type: 'tool',
              id: currentTool.id,
              name: currentTool.function,
              state: 'preparing',
              status,
              ...(currentTool.thoughtSignature ? { thoughtSignature: currentTool.thoughtSignature } : {}),
              done: false
            } as LlmChunk
          }
        }
        // when enabled, deltas that produced no status update still emit a
        // marked heartbeat chunk so consumers can distinguish a healthy
        // long tool-argument stream from a dead connection
        if (this.config.toolCallHeartbeats && !statusYielded) {
          yield {
            type: 'tool',
            id: currentTool.id,
            name: currentTool.function,
            state: 'preparing',
            status: this.toolPreparationStatuses.get(currentTool) ?? this.getToolPreparationDescription(currentTool.function),
            heartbeat: true,
            done: false
          } as LlmChunk
        }
      }
    }
  }

  /**
   * Execute tool calls with per-tool thread formatting (OpenAI/Groq/Mistral style).
   * Each tool call and result is added to thread immediately after execution.
   */
  protected async *executeToolCallsSequentially<T>(
    toolCalls: LlmToolCall[],
    context: LlmStreamingContext<T>,
    options: {
      formatToolCallForThread: (tc: LlmToolCall, args: any) => T,
      formatToolResultForThread: (result: any, tc: LlmToolCall, args: any) => T,
      createNewStream: (context: LlmStreamingContext<T>) => Promise<LlmStream>
    }
  ): AsyncGenerator<LlmChunk> {

    // the caller runs the tools
    if (context.opts?.toolExecution === 'external') {
      yield* this.emitRequestedToolCalls(toolCalls, context)
      return
    }

    for (const toolCall of toolCalls) {
      const executed = yield* this.executeOneTool(toolCall, context)

      // Stop if aborted
      if (!executed) return

      // Add to thread immediately after each tool
      context.thread.push(options.formatToolCallForThread(toolCall, executed.args))
      context.thread.push(options.formatToolResultForThread(executed.result, toolCall, executed.args))
    }

    // Finalize: hook, sync, recurse
    yield* this.finalizeToolExecution(context, options.createNewStream)
  }

  /**
   * Execute tool calls with batched thread formatting (Anthropic/Google style).
   * All tool calls execute first, then all are added to thread at once.
   */
  protected async *executeToolCallsBatched<T>(
    toolCalls: LlmToolCall[],
    context: LlmStreamingContext<T>,
    options: {
      formatBatchForThread: (completed: CompletedToolCall[]) => T[],
      createNewStream: (context: LlmStreamingContext<T>) => Promise<LlmStream>
    }
  ): AsyncGenerator<LlmChunk> {

    // the caller runs the tools
    if (context.opts?.toolExecution === 'external') {
      yield* this.emitRequestedToolCalls(toolCalls, context)
      return
    }

    const completedTools: CompletedToolCall[] = []

    for (const toolCall of toolCalls) {
      const executed = yield* this.executeOneTool(toolCall, context)

      // Stop if aborted
      if (!executed) return

      completedTools.push({ tc: toolCall, args: executed.args, result: executed.result })
    }

    // Add all to thread at once
    const batchMessages = options.formatBatchForThread(completedTools)
    for (const msg of batchMessages) {
      context.thread.push(msg)
    }

    // Finalize: hook, sync, recurse
    yield* this.finalizeToolExecution(context, options.createNewStream)
  }

  /**
   * toolExecution: 'external' — hand every tool call of the turn to the caller
   * instead of running it. One 'requested' chunk per call, complete arguments,
   * then the generation ends: no tool runs and no follow-up request is made.
   * Arguments that are not valid JSON are passed through as the raw string.
   * The rest of the native stream is still read (stop and usage events), so
   * the round's calls are cleared to keep a trailing chunk from emitting them
   * again (xAI, for one, sends no tool finish reason).
   */
  protected *emitRequestedToolCalls(toolCalls: LlmToolCall[], context: LlmStreamingContext): Generator<LlmChunk> {

    for (const toolCall of toolCalls) {

      let params: any = toolCall.args
      if (typeof params === 'string') {
        try {
          params = params.trim() === '' ? {} : JSON.parse(params)
        } catch {
          logger.log(`[${this.getName()}] tool call ${toolCall.function} with invalid JSON args: "${toolCall.args}"`)
        }
      }

      yield {
        type: 'tool',
        id: toolCall.id,
        name: toolCall.function,
        state: 'requested',
        status: this.getToolPreparationDescription(toolCall.function, params),
        call: {
          params,
          result: undefined
        },
        ...(toolCall.thoughtSignature ? { thoughtSignature: toolCall.thoughtSignature } : {}),
        ...(toolCall.reasoningDetails ? { reasoningDetails: toolCall.reasoningDetails } : {}),
        done: true
      } as LlmChunk

    }

    context.toolCalls = []

  }

  /**
   * Execute a single tool call. Shared by both sequential and batched methods.
   * Returns null if aborted, otherwise returns { args, result }.
   */
  private async *executeOneTool(
    toolCall: LlmToolCall,
    context: LlmStreamingContext
  ): AsyncGenerator<LlmChunk, { args: any, result: any } | null> {

    // Log the tool call
    logger.log(`[${this.getName()}] tool call ${toolCall.function} with ${toolCall.args}`)

    let args = null
    try {

      // Parse arguments
      try {
        if (toolCall.args.trim() === '') {
          args = {}
        } else {
          args = JSON.parse(toolCall.args)
        }
      } catch (err) {
        throw new Error(`[${this.getName()}] tool call ${toolCall.function} with invalid JSON args: "${toolCall.args}"`, { cause: err })
      }
      // Yield running notification
      yield {
        type: 'tool',
        id: toolCall.id,
        name: toolCall.function,
        state: 'running',
        status: this.getToolRunningDescription(toolCall.function, args),
        ...(toolCall.reasoningDetails ? { reasoningDetails: toolCall.reasoningDetails } : {}),
        call: {
          params: args,
          result: undefined
        },
        done: false
      } as LlmChunk

      // Execute tool
      let lastUpdate: PluginExecutionResult | undefined = undefined
      for await (const update of this.callTool(
        { model: context.model.id, abortSignal: context.opts?.abortSignal },
        toolCall.function,
        args,
        context.opts?.toolExecutionDelegate,
        context.opts?.toolExecutionValidation,
        context.opts?.toolCallGuard,
      )) {

        // Check for abort
        if (context.opts?.abortSignal?.aborted) {
          yield {
            type: 'tool',
            id: toolCall.id,
            name: toolCall.function,
            state: 'canceled',
            status: this.getToolCanceledDescription(toolCall.function, args) || 'Tool execution was canceled',
            done: true,
            call: {
              params: args,
              result: undefined
            }
          } as LlmChunk
          return null
        }

        // Handle status updates
        if (update.type === 'status') {
          yield {
            type: 'tool',
            id: toolCall.id,
            name: toolCall.function,
            state: 'running',
            status: update.status,
            call: {
              params: args,
              result: undefined
            },
            done: false
          } as LlmChunk
        } else if (update.type === 'result') {
          lastUpdate = update
        }
      }

      // Process result
      const { content, canceled: toolCallCanceled } = this.processToolExecutionResult(
        this.getName(),
        toolCall.function,
        args,
        lastUpdate
      )

      // Yield completed notification
      yield {
        type: 'tool',
        id: toolCall.id,
        name: toolCall.function,
        state: toolCallCanceled ? 'canceled' : 'completed',
        status: toolCallCanceled
          ? this.getToolCanceledDescription(toolCall.function, args) || content.error || 'Tool execution was canceled'
          : this.getToolCompletedDescription(toolCall.function, args, content),
        done: true,
        call: {
          params: args,
          result: content
        }
      } as LlmChunk

      // Add to tool history
      context.toolHistory.push({
        id: toolCall.id,
        name: toolCall.function,
        args: args,
        result: content,
        round: context.currentRound,
      })

      return { args, result: content }

    } catch (error: any) {

      // Handle abort
      if (context.opts?.abortSignal?.aborted) {
        yield {
          type: 'tool',
          id: toolCall.id,
          name: toolCall.function,
          state: 'canceled',
          status: this.getToolCanceledDescription(toolCall.function, args) || 'Tool execution was canceled',
          done: true,
          call: {
            params: args,
            result: undefined
          }
        } as LlmChunk
        throw error
      }

      // tool_abort sentinels stop the whole generation on purpose
      if (error?.type === 'tool_abort') {
        throw error
      }

      // Isolate the failure: record an error result so sibling tool calls
      // still run and every tool call stays paired with a result
      const result = { error: error instanceof Error ? error.message : 'Tool execution failed' }

      yield {
        type: 'tool',
        id: toolCall.id,
        name: toolCall.function,
        state: 'error',
        status: result.error,
        done: true,
        call: {
          params: args,
          result: result
        }
      } as LlmChunk

      context.toolHistory.push({
        id: toolCall.id,
        name: toolCall.function,
        args: args,
        result: result,
        round: context.currentRound,
      })

      return { args: args ?? {}, result }
    }
  }

  /**
   * Finalize tool execution: call hook, sync, and recurse.
   */
  private async *finalizeToolExecution<T>(
    context: LlmStreamingContext<T>,
    createNewStream: (context: LlmStreamingContext<T>) => Promise<LlmStream>
  ): AsyncGenerator<LlmChunk> {
    // Call hook before continuing
    await this.callHook('beforeToolCallsResponse', context)

    // Sync tool history to thread
    this.syncToolHistoryToThread(context)

    // Apply cooldown before next request
    await this.applyCooldown(context.startTime)

    // Recurse: yield new stream to continue the conversation with tool results
    yield {
      type: 'stream',
      stream: await createNewStream(context)
    } as LlmChunk
  }

  /**
   * Apply cooldown delay if configured, based on elapsed time since startTime.
   */
  protected async applyCooldown(startTime: number): Promise<void> {
    if (this.config.requestCooldown && startTime > 0) {
      const elapsed = Date.now() - startTime
      const remaining = this.config.requestCooldown - elapsed
      if (remaining > 0) {
        await new Promise(resolve => setTimeout(resolve, remaining))
      }
    }
  }

  protected async *callTool(context: PluginExecutionContext, tool: string, args: any, delegate?: ToolExecutionDelegate, toolExecutionValidation?: LlmToolExecutionValidationCallback, toolCallGuard?: LlmToolCallGuard): AsyncGenerator<PluginExecutionUpdate> {

    if (!toolCallGuard) {
      yield* this.executeTool(context, tool, args, delegate, toolExecutionValidation)
      return
    }

    let guardedArgs = args
    if (toolCallGuard.beforeExecute) {
      let before: { args: any } | { error: string }
      try {
        before = await toolCallGuard.beforeExecute(context, tool, args)
      } catch {
        before = { error: `Tool ${tool} was not run: its arguments could not be checked.` }
      }
      if ('error' in before) {
        yield { type: 'result', result: { error: before.error } }
        return
      }
      guardedArgs = before.args
    }

    const guardResult = async (result: any): Promise<any> => {
      if (!toolCallGuard.afterExecute) return result
      try {
        return await toolCallGuard.afterExecute!(context, tool, guardedArgs, result)
      } catch {
        return { error: `Tool ${tool} result was withheld: it could not be checked.` }
      }
    }

    try {
      for await (const update of this.executeTool(context, tool, guardedArgs, delegate, toolExecutionValidation)) {
        // canceled results too: a plugin may cancel with partial data
        yield update.type === 'result' ? { ...update, result: await guardResult(update.result) } : update
      }
    } catch (error: any) {
      // a thrown error's message reaches the model as the tool's result, so it is checked like one
      const cancelled = context.abortSignal?.aborted || (error instanceof Error && error.message === 'Operation cancelled')
      if (!toolCallGuard.afterExecute || cancelled || error?.type === 'tool_abort') throw error
      const guarded = await guardResult({ error: error instanceof Error ? error.message : String(error) })
      throw new Error(typeof guarded?.error === 'string' ? guarded.error : JSON.stringify(guarded))
    }

  }

  // only a provider that forced the model to fill every property declares a coercion
  // contract; without one a null is a value the model chose and reaches the tool as is.
  // a provider that declares one calls this once, right after parsing the call, against
  // the declaration it built the request from, so the chunks, the history, the guard,
  // the validator and the tool all see the same arguments
  protected normalizeToolArgs(context: PluginExecutionContext, declared: PluginTool | undefined, args: any): any {
    if (context.coercion !== 'strict-all-required' || !declared) return args
    return stripUnsetOptionalArgs(declared, args)
  }

  private async *executeTool(context: PluginExecutionContext, tool: string, args: any, delegate?: ToolExecutionDelegate, toolExecutionValidation?: LlmToolExecutionValidationCallback): AsyncGenerator<PluginExecutionUpdate> {

    // get the plugin
    let payload = args
    let toolOwner = this.plugins.find((plugin) => plugin.getName() === tool)
    if (!toolOwner) {

      // try multi-tools
      for (const plugin of Object.values(this.plugins)) {
        if (plugin instanceof MultiToolPlugin) {
          const multiToolPlugin = plugin as MultiToolPlugin
          if (multiToolPlugin.handlesTool(tool)) {
            toolOwner = plugin
            payload = { tool: tool, parameters: args }
            break
          }
        }
      }

    }

    // Check abort before calling tool
    if (context.abortSignal?.aborted) {
      yield {
        type: 'result',
        result: { error: 'Operation cancelled' },

        canceled: true
      }
      return
    }

    // if we have validator, call it
    let validation: LlmToolExecutionValidationResponse | undefined = undefined
    if (toolExecutionValidation) {
      validation = await toolExecutionValidation(context, tool, args)
      if (validation.decision !== 'allow') {
        yield {
          type: 'result',
          result: { error: `Tool ${tool} execution denied by validation function.` },
          validation
        }
        return
      }
    }

    // try delegate if no plugin owns this tool
    if (!toolOwner && delegate) {
      try {
        const result = await delegate.execute(context, tool, args)
        yield {
          type: 'result',
          result: result,
          ...(validation !== undefined ? { validation } : {}),
        }
      } catch (error) {
        if (context.abortSignal?.aborted || (error instanceof Error && error.message === 'Operation cancelled')) {
          yield {
            type: 'result',
            result: { error: 'Operation cancelled' },
            canceled: true,
          ...(validation !== undefined ? { validation } : {}),
          }
        } else {
          throw error
        }
      }
      return
    }

    // check
    if (!toolOwner) {
      yield {
        type: 'result',
        result: { error: `Tool ${tool} does not exist. Check the tool list and try again.` }
      }
      return
    }

    // now we can run depending on plugin implementation
    if ('executeWithUpdates' in toolOwner) {

      for await (const update of toolOwner.executeWithUpdates!(context, payload)) {
        if (context.abortSignal?.aborted) {
          yield {
            type: 'result',
            result: { error: 'Operation cancelled' },
            canceled: true,
          ...(validation !== undefined ? { validation } : {}),
          }
          return
        }
        yield update
      }

    } else {

      // now we can run
      try {
        const result = await toolOwner.execute(context, payload)
        yield {
          type: 'result',
          result: result,
          ...(validation !== undefined ? { validation } : {}),
        }
      } catch (error) {
        // Check if this was a cancellation
        if (context.abortSignal?.aborted || (error instanceof Error && error.message === 'Operation cancelled')) {
          yield {
            type: 'result',
            result: { error: 'Operation cancelled' },
            canceled: true,
          ...(validation !== undefined ? { validation } : {}),
          }
        } else {
          throw error
        }
      }

    }

  }

  protected toModel(model: string|ChatModel): ChatModel {
    if (typeof model === 'object') {
      return model
    } else {
      return this.buildModel(model)
    }
  }

  buildModel(model: string): ChatModel {
    return {
      id: model,
      name: model,
      capabilities: this.getModelCapabilities({
        id: model,
        name: model,
      }),
    }
  }

}

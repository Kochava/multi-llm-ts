
import { ChatModel, EngineCreateOpts, ModelGoogle } from '../../src/types/index'
import { vi, beforeEach, expect, test } from 'vitest'
import { Plugin1, Plugin2, Plugin3 } from '../mocks/plugins'
import Message from '../../src/models/message'
import Attachment from '../../src/models/attachment'
import Google, { GoogleStreamingContext } from '../../src/providers/google'
import { loadGoogleModels, loadModels } from '../../src/llm'
import { GenerateContentResponse, FinishReason } from '@google/genai'
import * as _Google from '@google/genai'
import { LlmChunk, LlmChunkContent } from '../../src/types/llm'
import { z } from 'zod'
import { zeroUsage } from '../../src/usage'

Plugin1.prototype.execute = vi.fn((): Promise<string> => Promise.resolve('result1'))
Plugin2.prototype.execute = vi.fn((): Promise<string> => Promise.resolve('result2'))

vi.mock('@google/genai', async () => {
  const GoogleGenAI = vi.fn()
  GoogleGenAI.prototype.models = {
    list: vi.fn(() => ({
      async *[Symbol.asyncIterator]() {
        const models: ModelGoogle[] = [
          { name: 'models/embed-content', displayName: 'Non Generate Content', description: '', supportedActions: ['embedContent'] },
          { name: 'models/deprecated', displayName: 'Deprecated', description: 'was deprecated in', supportedActions: ['generateContent'] },
          { name: 'models/discontinued', displayName: 'Discontinued', description: 'was discontinued in', supportedActions: ['generateContent'] },
          { name: 'models/tuning', displayName: 'Tuning', description: 'can be used to tune', supportedActions: ['generateContent'] },
          // { name: 'models/gemini-001', displayName: 'Gemini 001', description: '', supportedActions: ['generateContent'] },
          { name: 'models/gemini-1.5', displayName: 'Gemini 1.5', description: '', version: '1-5', supportedActions: ['generateContent'] },
          { name: 'models/gemini-1.5-latest', displayName: 'Gemini 1.5', description: '', version: '1-5', supportedActions: ['generateContent'] },
          { name: 'models/gemini-2.0', displayName: 'Gemini 2.0', supportedActions: ['generateContent', 'bidiGenerateContent'] },
          { name: 'models/gemini-2.5-tts', displayName: 'Gemini 2.5 TTS', supportedActions: [ 'generateContent'] },
          { name: 'models/gemma-model', displayName: 'Gemma Model', description: '', supportedActions: ['generateContent'] },
          { name: 'models/image-model', displayName: 'Image Model', description: '', supportedActions: ['predict'] },
          { name: 'models/video-model', displayName: 'Video Model', description: '', supportedActions: ['predictLongRunning'] },
          { name: 'models/native-audio-dialog-model', displayName: 'Dialog Model', description: '', supportedActions: ['bidiGenerateContent'] },
          { name: 'gemini-2.5-computer-use-preview-10-2025', displayName: 'Computer Use', description: '', supportedActions: ['generateContent'] },
          { name: 'models/gemini-pro-latest', displayName: 'Gemini Pro Latest', description: '', supportedActions: ['generateContent'] },
        ]
        for (const model of models) {
          yield model
        }
      }
    })),
    generateContent: vi.fn(() => { return { text: 'response', functionCalls: [] } }),
    generateContentStream: vi.fn(() => {
      return {
        async *[Symbol.asyncIterator]() {

          // first chunk with plugin1 tool call
          yield { candidates: [{ content: { parts: [{
            functionCall: { name: 'plugin1', args: [] }
          }] } }], functionCalls: [{ name: 'plugin1', args: [] }] }

          // second chunk with plugin2 tool call
          yield { candidates: [{ content: { parts: [{
            functionCall: { name: 'plugin2', args: ['arg'] }
          }] } }], functionCalls: [{ name: 'plugin2', args: ['arg'] }] }

          // finish reason to trigger processing (both accumulated tool calls)
          yield { candidates: [{ content: { parts: [] }, finishReason: 'STOP' }], functionCalls: [] }

          // now the text response
          const content = 'response'
          for (let i = 0; i < content.length; i++) {
            yield { candidates: [{ finishReason: 'none', content: { parts: [ { text: content[i] } ] }, functionCalls: [] }] }
          }
          yield { candidates: [{ finishReason: 'STOP' }], text: null, functionCalls: [] }
        }
      }
    })
  }
  const Type = { STRING: 'string', NUMBER: 'number', OBJECT: 'object' }
  const FunctionCallingConfigMode = { AUTO: 'auto', NONE: 'none', ANY: 'any' }
  return { GoogleGenAI, Type, FunctionCallingConfigMode }
})

let config: EngineCreateOpts = {}
beforeEach(() => {
  vi.clearAllMocks()
  config = {
    apiKey: '123',
  }
})

test('Google Load Models', async () => {
  const models = await loadGoogleModels(config)
  expect(models!.chat).toStrictEqual([
    { id: 'gemini-pro-latest', name: 'Gemini Pro Latest', meta: expect.any(Object), capabilities: { tools: true, vision: true, reasoning: true, caching: false } },
    { id: 'gemini-1.5-latest', name: 'Gemini 1.5', meta: expect.any(Object), capabilities: { tools: true, vision: false, reasoning: false, caching: false } },
    //{ id: 'gemini-1.5', name: 'Gemini 1.5', meta: expect.any(Object), capabilities: { tools: true, vision: false, reasoning: false, caching: false } },
    { id: 'gemma-model', name: 'Gemma Model', meta: expect.any(Object), capabilities: { tools: false, vision: false, reasoning: false, caching: false } },
  ])
  expect(models!.image).toStrictEqual([
    { id: 'image-model', name: 'Image Model', meta: expect.any(Object), capabilities: { tools: true, vision: false, reasoning: false, caching: false } },
    // { id: 'gemini-2.0', name: 'Gemini 2.0', meta: expect.any(Object), capabilities: { tools: true, vision: false, reasoning: false, caching: false } },
  ])
  expect(models!.video).toStrictEqual([
    { id: 'video-model', name: 'Video Model', meta: expect.any(Object), capabilities: { tools: true, vision: false, reasoning: false, caching: false } },
  ])
  expect(models!.embedding).toStrictEqual([
    { id: 'embed-content', name: 'Non Generate Content', meta: expect.any(Object), capabilities: { tools: true, vision: false, reasoning: false, caching: false } },
  ])
  expect(models!.computer).toStrictEqual([
    { id: 'gemini-2.5-computer-use-preview-10-2025', name: 'Computer Use', meta: expect.any(Object), capabilities: { tools: true, vision: true, reasoning: false, caching: false } },
  ])
  expect(models!.realtime).toStrictEqual([
    { id: 'native-audio-dialog-model', name: 'Dialog Model', meta: expect.any(Object), capabilities: { tools: false, vision: false, reasoning: false, caching: false } },
  ])
  expect(models!.tts).toStrictEqual([
    { id: 'gemini-2.5-tts', name: 'Gemini 2.5 TTS', meta: expect.any(Object), capabilities: { tools: false, vision: false, reasoning: false, caching: false } },
  ])
  expect(await loadModels('google', config)).toStrictEqual(models)
})

test('Google Basic', async () => {
  const google = new Google(config)
  expect(google.getName()).toBe('google')
})

test('Google buildGooglePayload with tool calls', async () => {
  const google = new Google(config)
  const message = new Message('assistant', 'text', undefined, [
    { id: 'uuid', function: 'plugin2', args: { param: 'value' }, result: { result: 'ok' }, thoughtSignature: 'abcdef' }
  ])
  expect(google.buildGooglePayload([ message ], google.buildModel('llama:latest'), )).toStrictEqual([
    { role: 'model', parts: [{
      thoughtSignature: 'abcdef',
      functionCall: { name: 'plugin2', args: { param: 'value' } },
    }]},
    { role: 'user', parts : [{
      functionResponse: { id: 'plugin2', name: 'plugin2', response: { result: 'ok' } }
    }]},
    // what the reply wrote comes after the results it saw
    { role: 'model', parts: [{ text: 'text' }]},
  ])
})

test('Google capabilities cover dotted 3.x releases', async () => {
  // The globs read 'gemini-3-*', which wants a hyphen after "gemini-3". Every dotted
  // release has a dot, so 3.1 through 3.8 were all classified as no vision and no
  // reasoning despite being multimodal thinking models.
  const google = new Google(config)
  const caps = (name: string) => google.getModelCapabilities({ name } as any)

  for (const name of [
    'gemini-3-flash-preview', 'gemini-3-pro-preview',
    'gemini-3.1-flash-lite', 'gemini-3.5-flash',
    'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',
  ]) {
    expect(caps(name).vision, `${name} vision`).toBe(true)
    expect(caps(name).reasoning, `${name} reasoning`).toBe(true)
  }

  // still scoped: an unrelated major must not be swept in by a bare 'gemini-3*'
  expect(caps('gemini-30-imaginary').vision).toBe(false)
  expect(caps('gemini-2.0-flash-001').reasoning).toBe(false)

  // tts models are swept in by the version globs but neither see nor reason,
  // wherever "tts" sits in the name
  for (const tts of ['gemini-2.5-flash-preview-tts', 'gemini-3.1-flash-tts-preview']) {
    expect(caps(tts).vision, `${tts} vision`).toBe(false)
    expect(caps(tts).reasoning, `${tts} reasoning`).toBe(false)
    expect(caps(tts).tools, `${tts} tools`).toBe(false)
  }
})

test('Google capabilities cover Gemma 4', async () => {
  // gemma-4-31b-it and gemma-4-26b-a4b-it are the only Gemma models the Gemini API
  // serves, and it supports images, function calling and thinking on both. The old
  // rules said no to all three: the vision glob only knew 'gemma-3*', there was no
  // reasoning glob for Gemma at all, and tools were refused for anything containing
  // "gemma", which predates Gemma 4's native function calling.
  const google = new Google(config)
  const caps = (name: string) => google.getModelCapabilities({ name } as any)

  for (const name of ['gemma-4-31b-it', 'gemma-4-26b-a4b-it']) {
    expect(caps(name).tools, `${name} tools`).toBe(true)
    expect(caps(name).vision, `${name} vision`).toBe(true)
    expect(caps(name).reasoning, `${name} reasoning`).toBe(true)
  }

  // Gemma 3 is unchanged: no native tool tokens, no thinking, and 1b is text only
  expect(caps('gemma-3-27b-it').tools).toBe(false)
  expect(caps('gemma-3-27b-it').reasoning).toBe(false)
  expect(caps('gemma-3-27b-it').vision).toBe(true)
  expect(caps('gemma-3-1b-it').vision).toBe(false)
  expect(caps('gemma-3n-e4b-it').tools).toBe(false)

  // an unrecognised Gemma is still assumed to have no tools
  expect(caps('gemma-model').tools).toBe(false)
})

test('Google never sends role tool on the wire', async () => {
  // Gemini's contents accept only 'user' and 'model'. Sending a function result as
  // role 'tool' returns 400 INVALID_ARGUMENT: "Role 'tool' is not supported." This
  // broke every tool call on gemini-3.6-flash.
  const google = new Google(config)
  const message = new Message('assistant', 'text', undefined, [
    { id: 'uuid', function: 'plugin2', args: { param: 'value' }, result: { result: 'ok' } }
  ])
  const payload = google.buildGooglePayload([ message ], google.buildModel('gemini-3.6-flash'))
  const roles = payload.map((c: any) => c.role)
  expect(roles).not.toContain('tool')
  for (const role of roles) {
    expect(['user', 'model', 'assistant']).toContain(role)
  }
  // the function result is still carried, just in a user turn
  const fnResponse = payload.find((c: any) => c.parts?.some((p: any) => p.functionResponse))
  expect(fnResponse).toBeDefined()
  expect(fnResponse!.role).toBe('user')
})

test('Google completion', async () => {
  const google = new Google(config)
  const response = await google.complete(google.buildModel('gemma'), [
    new Message('system', 'instruction'),
    new Message('user', 'prompt'),
  ], { temperature: 0.8 })
  expect(_Google.GoogleGenAI).toHaveBeenCalled()
  expect(_Google.GoogleGenAI.prototype.models.generateContent).toHaveBeenCalledWith({
    model: 'gemma',
    contents: [
      // no system instruction for gemma: it rides in the user turn (turns must alternate)
      { role: 'user', parts: [{ text: 'instruction' }, { text: 'prompt' }] },
    ], config: {
      // systemInstruction: 'instruction',
      temperature: 0.8
    }
  })
  expect(response).toStrictEqual({
    type: 'text',
    content: 'response',
    toolCalls: [],
  })
})

test('Google completion includes tool-use prompt tokens in the context snapshot', async () => {
  vi.mocked(_Google.GoogleGenAI.prototype.models.generateContent).mockResolvedValueOnce({
    text: 'response',
    functionCalls: [],
    usageMetadata: {
      promptTokenCount: 100,
      toolUsePromptTokenCount: 20,
      candidatesTokenCount: 5,
    },
  } as GenerateContentResponse)

  const google = new Google(config)
  const response = await google.complete(google.buildModel('gemma'), [
    new Message('user', 'prompt'),
  ], { usage: true })

  expect(response.usage).toMatchObject({
    prompt_tokens: 120,
    context_window_tokens: 120,
  })
})

test('Google streaming includes tool-use prompt tokens in the context snapshot', async () => {
  const google = new Google(config)
  const context: GoogleStreamingContext = {
    model: google.buildModel('model'),
    thread: [],
    opts: { usage: true },
    toolCalls: [],
    toolHistory: [],
    currentRound: 0,
    requestUsage: zeroUsage(),
    usage: zeroUsage(),
  } as GoogleStreamingContext
  const chunk = {
    candidates: [{ finishReason: 'STOP', content: { parts: [] } }],
    usageMetadata: {
      promptTokenCount: 100,
      toolUsePromptTokenCount: 20,
      candidatesTokenCount: 5,
    },
  } as unknown as GenerateContentResponse

  const chunks: LlmChunk[] = []
  for await (const result of google.processNativeChunk(chunk, context)) {
    chunks.push(result)
  }

  expect(chunks.at(-1)).toMatchObject({
    type: 'usage',
    usage: {
      prompt_tokens: 120,
      context_window_tokens: 120,
    },
  })
})

test('Google processNativeChunk Text', async () => {
  const google = new Google(config)
  const streamChunk: GenerateContentResponse = {
    candidates: [{
      index: 0,
      content: { role: 'model', parts: [{ text: 'response' }] },
      //finishReason: FinishReason.STOP,
    }],
    text: 'response',
    functionCalls: [],
  } as unknown as GenerateContentResponse
  const context: GoogleStreamingContext = {
    model: google.buildModel('model'),
    thread: [],
    opts: {},
    toolCalls: [],
    toolHistory: [],
    currentRound: 0,
    requestUsage: { prompt_tokens: 0, completion_tokens: 0 },
    usage: { prompt_tokens: 0, completion_tokens: 0 },
  } as any
  for await (const llmChunk of google.processNativeChunk(streamChunk, context)) {
    expect(llmChunk).toStrictEqual({ type: 'content', text: 'response', done: false })
  }
  streamChunk.candidates![0].finishReason = 'STOP' as FinishReason
  // @ts-expect-error mock
  streamChunk.candidates[0].content.parts[0].text = ''
  for await (const llmChunk of google.processNativeChunk(streamChunk, context)) {
    expect(llmChunk).toStrictEqual({ type: 'content', text: '', done: true })
  }
})

test('Google stream', async () => {

  // Updated to match new PluginTool format output
  const tools = [
    {
      functionDeclarations: [
        {
          description: 'Plugin 1',
          name: 'plugin1',
        },
        {
          description: 'Plugin 2',
          name: 'plugin2',
          parameters: {
            properties: {
              param1: {
                type: 'string',
                description: 'Parameter 1',
              },
              param2: {
                type: 'number',
                description: 'Parameter 2',
              },
              // param3: array with no items — must default to items: { type: 'string' }
              param3: {
                type: undefined,
                description: 'Parameter 3',
                items: {
                  properties: undefined,
                  type: 'string',
                },
              },
              param4: {
                type: undefined,
                description: 'Parameter 4',
                items: {
                  properties: undefined,
                  type: 'string',
                },
              },
              // param5: items.properties must be converted to Record (not left as array)
              param5: {
                type: undefined,
                description: 'Parameter 5',
                items: {
                  type: 'object',
                  properties: {
                    key: {
                      description: 'Key',
                      type: 'string',
                    },
                    value: {
                      description: 'Value',
                      type: 'number',
                    },
                  },
                },
              },
              // param6: no type, no items — should infer 'string'
              param6: {
                type: 'string',
                description: 'Parameter 6',
              },
              // param7: no type but has items — should infer 'array'
              param7: {
                type: undefined,  // inferred 'array' → Type.ARRAY not in mock → undefined
                description: 'Parameter 7',
                items: {
                  type: 'string',
                },
              },
              // param8: no type but has object items with properties — should infer 'array'
              // items.properties must be converted to Record
              param8: {
                type: undefined,  // inferred 'array' → Type.ARRAY not in mock → undefined
                description: 'Parameter 8',
                items: {
                  type: 'object',
                  properties: {
                    key: {
                      description: 'Key',
                      type: 'string',
                    },
                  },
                },
              },
              // param9: array with no items — must default to items: { type: 'string' }
              param9: {
                type: undefined,
                description: 'Parameter 9',
                items: {
                  type: 'string',
                },
              },
              // param10: array with object items but no properties
              param10: {
                type: undefined,
                description: 'Parameter 10',
                items: {
                  type: 'string',  // typeToSchemaType('object') with no properties falls to STRING
                },
              },
              // param11: nested array property inside object items must preserve items
              param11: {
                type: undefined,
                description: 'Parameter 11',
                items: {
                  type: 'object',
                  properties: {
                    name: {
                      type: 'string',
                      description: 'Object name',
                    },
                    fields: {
                      type: undefined,  // 'array' → Type.ARRAY not in mock → undefined
                      description: 'Field names',
                      items: {
                        type: 'string',
                      },
                    },
                    limit: {
                      type: 'number',
                      description: 'Max results',
                    },
                  },
                },
              },
              // param12: array-of-arrays (2D) must preserve inner items
              param12: {
                type: undefined,
                description: 'Parameter 12',
                items: {
                  type: 'object',
                  properties: {
                    range: {
                      type: 'string',
                      description: 'Cell range',
                    },
                    values: {
                      type: undefined,  // 'array' → Type.ARRAY not in mock → undefined
                      description: '2D array of values',
                      items: {
                        type: undefined,  // 'array' → Type.ARRAY not in mock → undefined
                        items: {
                          type: 'string',
                        },
                      },
                    },
                  },
                },
              },
            },
            required: ['param1', 'param3'],
            type: 'object',
          },
        },
      ],
    },
  ]

  const google = new Google(config);
  google.addPlugin(new Plugin1())
  google.addPlugin(new Plugin2())
  google.addPlugin(new Plugin3())
  const { stream, context } = await google.stream(google.buildModel('gemini-pro'), [
    new Message('system', 'instruction'),
    new Message('user', 'prompt'),
  ], { temperature: 1.0, top_k: 4 })
  expect(_Google.GoogleGenAI).toHaveBeenCalled()
  expect(_Google.GoogleGenAI.prototype.models.generateContentStream).toHaveBeenNthCalledWith(1, {
    model: 'gemini-pro',
    contents: [{
      role: 'user',
      parts: [{ text: 'prompt' }]
    }], config: {
      systemInstruction: 'instruction',
      topK: 4,
      temperature: 1.0,
      toolConfig: { functionCallingConfig: { mode: 'auto' } },
      tools: tools,
    }
  })
  let response = ''
  let lastMsg: LlmChunkContent | null = null
  const toolCalls: LlmChunk[] = []
  for await (const chunk of stream) {
    for await (const msg of google.processNativeChunk(chunk, context as GoogleStreamingContext)) {
      lastMsg = msg as LlmChunkContent
      if (msg.type === 'content') response += msg.text
      if (msg.type === 'tool') toolCalls.push(msg)
    }
  }
  expect(_Google.GoogleGenAI.prototype.models.generateContentStream).toHaveBeenNthCalledWith(2, {
    model: 'gemini-pro',
    contents: [
      { role: 'user', parts: [{ text: 'prompt' }] },
      { role: 'model', parts: [
        { functionCall: { name: 'plugin1', args: [] } },
        { functionCall: { name: 'plugin2', args: ['arg'] } }
      ] },
      { role: 'user', parts: [
        { functionResponse: { id: 'plugin1', name: 'plugin1', response: { result: 'result1' } } },
        { functionResponse: { id: 'plugin2', name: 'plugin2', response: { result: 'result2' } } }
      ] },
    ], config: {
      systemInstruction: 'instruction',
      topK: 4,
      temperature: 1.0,
      toolConfig: { functionCallingConfig: { mode: 'auto' } },
      tools: tools,
    }
  })
  // Verify generateContentStream was only called twice (initial + after tool execution)
  expect(_Google.GoogleGenAI.prototype.models.generateContentStream).toHaveBeenCalledTimes(2)
  expect(lastMsg?.done).toBe(true)
  expect(response).toBe('response')
  expect(Plugin1.prototype.execute).toHaveBeenCalledWith({ model: 'gemini-pro' }, [])
  expect(Plugin2.prototype.execute).toHaveBeenCalledWith({ model: 'gemini-pro' }, ['arg'])

  // Verify tool call sequence: preparing for both tools, then running, then completed
  expect(toolCalls[0]).toStrictEqual({ type: 'tool', id: expect.any(String), name: 'plugin1', state: 'preparing', status: 'prep1', done: false })
  expect(toolCalls[1]).toStrictEqual({ type: 'tool', id: expect.any(String), name: 'plugin2', state: 'preparing', status: 'prep2', done: false })
  expect(toolCalls[2]).toStrictEqual({ type: 'tool', id: expect.any(String), name: 'plugin1', state: 'running', status: 'run1 with []', call: { params: [], result: undefined }, done: false })
  expect(toolCalls[3]).toStrictEqual({ type: 'tool', id: expect.any(String), name: 'plugin1', state: 'completed', call: { params: [], result: 'result1' }, status: undefined, done: true })
  expect(toolCalls[4]).toStrictEqual({ type: 'tool', id: expect.any(String), name: 'plugin2', state: 'running', status: 'run2', call: { params: ['arg'], result: undefined }, done: false })
  expect(toolCalls[5]).toStrictEqual({ type: 'tool', id: expect.any(String), name: 'plugin2', state: 'completed', call: { params: ['arg'], result: 'result2' }, status: undefined, done: true })
  await google.stop(stream)
  //expect(response.controller.abort).toHaveBeenCalled()
})

test('Google stream tool choice option', async () => {
  const google = new Google(config);
  google.addPlugin(new Plugin1())
  google.addPlugin(new Plugin2())
  google.addPlugin(new Plugin3())
  await google.stream(google.buildModel('gemini-pro'), [
    new Message('system', 'instruction'),
    new Message('user', 'prompt'),
  ], { toolChoice: { type: 'none' } })
  expect(_Google.GoogleGenAI.prototype.models.generateContentStream).toHaveBeenLastCalledWith(expect.objectContaining({
    config: expect.objectContaining({
      toolConfig: { functionCallingConfig: { mode: 'none' } },
    })
  }))
  await google.stream(google.buildModel('gemini-pro'), [
    new Message('system', 'instruction'),
    new Message('user', 'prompt'),
  ], { toolChoice: { type: 'required' } })
  expect(_Google.GoogleGenAI.prototype.models.generateContentStream).toHaveBeenLastCalledWith(expect.objectContaining({
    config: expect.objectContaining({
      toolConfig: { functionCallingConfig: { mode: 'any' } },
    })
  }))
  const { stream, context } = await google.stream(google.buildModel('gemini-pro'), [
    new Message('system', 'instruction'),
    new Message('user', 'prompt'),
  ], { toolChoice: { type: 'tool', name: 'plugin1' } })
  expect(_Google.GoogleGenAI.prototype.models.generateContentStream).toHaveBeenLastCalledWith(expect.objectContaining({
    config: expect.objectContaining({
      toolConfig: { functionCallingConfig: { mode: 'any', allowedFunctionNames: ['plugin1'] } },
    })
  }))
  // eslint-disable-next-line @typescript-eslint/no-unused-vars
  for await (const chunk of stream) { for await (const msg of google.processNativeChunk(chunk, context as GoogleStreamingContext)) {/* empty */ } }
  expect(_Google.GoogleGenAI.prototype.models.generateContentStream).toHaveBeenLastCalledWith(expect.objectContaining({
    config: expect.objectContaining({
      toolConfig: { functionCallingConfig: { mode: 'auto' } },
    })
  }))
})

test('Google stream tools disabled', async () => {
  const google = new Google(config);
  google.addPlugin(new Plugin1())
  google.addPlugin(new Plugin2())
  google.addPlugin(new Plugin3())
  await google.stream(google.buildModel('model'), [
    new Message('system', 'instruction'),
    new Message('user', 'prompt'),
  ], { temperature: 1.0, top_k: 4, tools: false })
  expect(Plugin2.prototype.execute).not.toHaveBeenCalled()
})

test('Google stream without tools', async () => {
  const google = new Google(config)
  await google.stream(google.buildModel('gemini-pro'), [
    new Message('system', 'instruction'),
    new Message('user', 'prompt'),
  ], { top_p: 4 })
  expect(_Google.GoogleGenAI).toHaveBeenCalled()
  expect(_Google.GoogleGenAI.prototype.models.generateContentStream).toHaveBeenCalledWith({
    model: 'gemini-pro',
    contents: [{
      role: 'user',
      parts: [{ text: 'prompt' }]
    }], config: {
      systemInstruction: 'instruction',
      topP: 4
    }
  })
})


test('Google structured output', async () => {
  const google = new Google(config)
  await google.stream(google.buildModel('gemini-pro'), [
    new Message('system', 'instruction'),
    new Message('user', 'prompt'),
  ], { structuredOutput: { name: 'test', structure: z.object({}) } })
  // @ts-expect-error mock
  expect(_Google.GoogleGenAI.prototype.models.generateContentStream.mock.calls[0][0].config.responseMimeType).toBe('application/json')
  // @ts-expect-error mock
  expect(_Google.GoogleGenAI.prototype.models.generateContentStream.mock.calls[0][0].config.responseJsonSchema).toMatchObject({
    type: 'object',
    $schema: expect.any(String),
    additionalProperties: false,
    properties: expect.any(Object),
  })
})

test('Google Text Attachments', async () => {
  const google = new Google(config)
  await google.stream(google.buildModel('gemini-pro'), [
    new Message('system', 'instruction'),
    new Message('user', 'prompt1', new Attachment('text1', 'text/plain')),
    new Message('assistant', 'response1'),
    new Message('user', 'prompt2', new Attachment('text2', 'text/plain')),
  ])
  expect(_Google.GoogleGenAI.prototype.models.generateContentStream).toHaveBeenCalledWith({
    model: 'gemini-pro',
    config: { systemInstruction: 'instruction' },
    contents: [
      { role: 'user', parts: [{ text: 'prompt1' }, { text: 'text1' }] },
      { role: 'model', parts: [{ text: 'response1' }] },
      { role: 'user', parts: [{ text: 'prompt2', }, { text: 'text2' }] },
    ]
  })
})

test('Google Image Attachments', async () => {
  const google = new Google(config)
  await google.stream(google.buildModel('gemini-1.5-pro-latest'), [
    new Message('system', 'instruction'),
    new Message('user', 'prompt1', new Attachment('image1', 'image/png')),
    new Message('assistant', 'response1'),
    new Message('user', 'prompt2', new Attachment('image2', 'image/png')),
  ])
  expect(_Google.GoogleGenAI.prototype.models.generateContentStream).toHaveBeenCalledWith({
    model: 'gemini-1.5-pro-latest',
    config: { systemInstruction: 'instruction' },
    contents: [
      // { role: 'user', parts: [{ text: 'instruction' }] },
      { role: 'user', parts: [{ text: 'prompt1' }, { inlineData: { data: 'image1', mimeType: 'image/png' } }] },
      { role: 'model', parts: [{ text: 'response1' }] },
      { role: 'user', parts: [{ text: 'prompt2' }, { inlineData: { data: 'image2', mimeType: 'image/png' } }] },
    ]
  })
})

test('Google streaming validation deny - yields canceled chunk', async () => {
  const google = new Google(config)
  google.addPlugin(new Plugin2())

  const validator = vi.fn().mockResolvedValue({
    decision: 'deny',
    extra: { reason: 'Policy violation' }
  })

  const chunks: LlmChunk[] = []
  const context: GoogleStreamingContext = {
    model: google.buildModel('model'),
    thread: [],
    opts: { toolExecutionValidation: validator },
    toolCalls: [{ id: 'plugin2', function: 'plugin2', args: '{}', message: [] }],
    toolHistory: [],
    currentRound: 0,
    requestUsage: { prompt_tokens: 0, completion_tokens: 0 },
    usage: { prompt_tokens: 0, completion_tokens: 0 },
  } as any

  // Simulate function call finish_reason
  const toolCallChunk: GenerateContentResponse = {
    candidates: [{
      index: 0,
      content: { role: 'model', parts: [{
        functionCall: { name: 'plugin2', args: {} }
      }] },
      finishReason: 'STOP' as FinishReason,
    }],
  } as unknown as GenerateContentResponse

  for await (const chunk of google.processNativeChunk(toolCallChunk, context)) {
    chunks.push(chunk)
  }

  expect(validator).toHaveBeenCalled()
  expect(Plugin2.prototype.execute).not.toHaveBeenCalled()

  const toolChunks = chunks.filter(c => c.type === 'tool')
  const canceledChunk = toolChunks.find(c => c.state === 'canceled')
  expect(canceledChunk).toBeDefined()
  expect(canceledChunk).toMatchObject({
    type: 'tool',
    state: 'canceled',
    done: true
  })
})

test('Google streaming validation abort - yields tool_abort chunk', async () => {
  const google = new Google(config)
  google.addPlugin(new Plugin2())

  const validator = vi.fn().mockResolvedValue({
    decision: 'abort',
    extra: { reason: 'Security violation' }
  })

  const chunks: LlmChunk[] = []
  const context: GoogleStreamingContext = {
    model: google.buildModel('model'),
    thread: [],
    opts: { toolExecutionValidation: validator },
    toolCalls: [{ id: 'plugin2', function: 'plugin2', args: '{}', message: [] }],
    toolHistory: [],
    currentRound: 0,
    requestUsage: { prompt_tokens: 0, completion_tokens: 0 },
    usage: { prompt_tokens: 0, completion_tokens: 0 },
  } as any

  // Simulate function call finish_reason - abort throws, so we need to catch it
  const toolCallChunk: GenerateContentResponse = {
    candidates: [{
      index: 0,
      content: { role: 'model', parts: [{
        functionCall: { name: 'plugin2', args: {} }
      }] },
      finishReason: 'STOP' as FinishReason,
    }],
  } as unknown as GenerateContentResponse

  try {
    for await (const chunk of google.processNativeChunk(toolCallChunk, context)) {
      chunks.push(chunk)
    }
  } catch (error: any) {
    // The error IS the tool_abort chunk
    chunks.push(error)
  }

  expect(validator).toHaveBeenCalled()
  expect(Plugin2.prototype.execute).not.toHaveBeenCalled()

  const abortChunks = chunks.filter(c => c.type === 'tool_abort')
  expect(abortChunks.length).toBe(1)
  expect(abortChunks[0]).toMatchObject({
    type: 'tool_abort',
    name: 'plugin2',
    reason: {
      decision: 'abort',
      extra: { reason: 'Security violation' }
    }
  })
})

// Gemini is never forced to send optional params, so a null it sends is a value
// it chose: no coercion contract is declared and the tool receives it untouched
test('Google passes nulls for optional params to the tool untouched', async () => {
  const google = new Google(config)
  google.addPlugin(new Plugin2())
  const args = { param1: 'a', param2: null, param4: null }
  vi.mocked(_Google.GoogleGenAI.prototype.models.generateContent).mockImplementationOnce(() => Promise.resolve({
    candidates: [{ content: { role: 'model', parts: [{ functionCall: { name: 'plugin2', args } }] }, finishReason: 'STOP' }],
    functionCalls: [{ name: 'plugin2', args }],
    text: null
  }) as any)

  await google.complete(google.buildModel('model'), [
    new Message('system', 'instruction'),
    new Message('user', 'prompt'),
  ])

  expect(Plugin2.prototype.execute).toHaveBeenCalledWith({ model: 'model' }, { param1: 'a', param2: null, param4: null })
})

test('Google chat validation deny - throws error', async () => {
  const google = new Google(config)
  google.addPlugin(new Plugin2())

  const validator = vi.fn().mockResolvedValue({
    decision: 'deny',
    extra: { reason: 'Not allowed' }
  })

  // Mock to return tool calls (use mockImplementationOnce to preserve original mock)
  vi.mocked(_Google.GoogleGenAI.prototype.models.generateContent).mockImplementationOnce(() => Promise.resolve({
    candidates: [{
      content: {
        role: 'model',
        parts: [{
          functionCall: { name: 'plugin2', args: {} }
        }]
      },
      finishReason: 'STOP'
    }],
    functionCalls: [{ name: 'plugin2', args: {} }],
    text: null
  }) as any)

  await expect(
    google.complete(google.buildModel('model'), [
      new Message('system', 'instruction'),
      new Message('user', 'prompt'),
    ], { toolExecutionValidation: validator })
  ).rejects.toThrow('Tool execution was canceled')

  expect(validator).toHaveBeenCalled()
  expect(Plugin2.prototype.execute).not.toHaveBeenCalled()
})

test('Google chat validation abort - throws LlmChunkToolAbort', async () => {
  const google = new Google(config)
  google.addPlugin(new Plugin2())

  const validator = vi.fn().mockResolvedValue({
    decision: 'abort',
    extra: { reason: 'Security violation' }
  })

  // Mock to return tool calls (use mockImplementationOnce to preserve original mock)
  vi.mocked(_Google.GoogleGenAI.prototype.models.generateContent).mockImplementationOnce(() => Promise.resolve({
    candidates: [{
      content: {
        role: 'model',
        parts: [{
          functionCall: { name: 'plugin2', args: {} }
        }]
      },
      finishReason: 'STOP'
    }],
    functionCalls: [{ name: 'plugin2', args: {} }],
    text: null
  }) as any)

  try {
    await google.complete(google.buildModel('model'), [
      new Message('system', 'instruction'),
      new Message('user', 'prompt'),
    ], { toolExecutionValidation: validator })
    expect.fail('Should have thrown')
  } catch (error: any) {
    expect(validator).toHaveBeenCalled()
    expect(Plugin2.prototype.execute).not.toHaveBeenCalled()
    expect(error).toMatchObject({
      type: 'tool_abort',
      name: 'plugin2',
      reason: {
        decision: 'abort',
        extra: { reason: 'Security violation' }
      }
    })
  }
})

test('Google syncToolHistoryToThread updates thread from toolHistory by index order', () => {
  const google = new Google(config)

  // Google uses thread with functionResponse format
  // Test with SAME tool name called twice to verify index-based matching preserves order
  const context: GoogleStreamingContext = {
    model: google.buildModel('model'),
    thread: [
      { role: 'user', parts: [{ text: 'hello' }] },
      { role: 'model', parts: [{ functionCall: { name: 'search', args: {} } }] },
      { role: 'user', parts: [{ functionResponse: { id: 'search', name: 'search', response: { original: 'first_result' } } }] },
      { role: 'model', parts: [{ functionCall: { name: 'search', args: {} } }] },
      { role: 'user', parts: [{ functionResponse: { id: 'search', name: 'search', response: { original: 'second_result' } } }] },
    ],
    opts: {},
    toolCalls: [],
    toolHistory: [
      { id: 'id1', name: 'search', args: {}, result: 'FIRST_TRUNCATED', round: 0 },
      { id: 'id2', name: 'search', args: {}, result: { transformed: 'SECOND_TRUNCATED' }, round: 1 },
    ],
    currentRound: 2,
    requestUsage: { prompt_tokens: 0, completion_tokens: 0 },
    usage: { prompt_tokens: 0, completion_tokens: 0 },
  } as any

  // Call syncToolHistoryToThread
  google.syncToolHistoryToThread(context)

  // Verify content was updated IN ORDER (first history entry -> first tool response)
  const toolContent1 = context.thread[2] as any
  const toolContent2 = context.thread[4] as any

  expect(toolContent1.parts[0].functionResponse.response).toStrictEqual({ result: 'FIRST_TRUNCATED' })
  expect(toolContent2.parts[0].functionResponse.response).toStrictEqual({ transformed: 'SECOND_TRUNCATED' })
})

test('Google addHook and hook execution', async () => {
  const google = new Google(config)

  const hookCallback = vi.fn()
  const unsubscribe = google.addHook('beforeToolCallsResponse', hookCallback)

  const context: GoogleStreamingContext = {
    model: google.buildModel('model'),
    thread: [],
    opts: {},
    toolCalls: [],
    toolHistory: [{ id: 'call_1', name: 'test', args: {}, result: { data: 'original' }, round: 0 }],
    currentRound: 1,
    requestUsage: { prompt_tokens: 0, completion_tokens: 0 },
    usage: { prompt_tokens: 0, completion_tokens: 0 },
  } as any

  // @ts-expect-error accessing protected method for testing
  await google.callHook('beforeToolCallsResponse', context)

  expect(hookCallback).toHaveBeenCalledWith(context)

  // Test unsubscribe
  unsubscribe()
  hookCallback.mockClear()

  // @ts-expect-error accessing protected method for testing
  await google.callHook('beforeToolCallsResponse', context)

  expect(hookCallback).not.toHaveBeenCalled()
})

test('Google hook modifies tool results before second API call', async () => {
  const google = new Google(config)
  google.addPlugin(new Plugin1())
  google.addPlugin(new Plugin2())

  // Register hook that only truncates plugin1 result (not plugin2)
  google.addHook('beforeToolCallsResponse', (context) => {
    for (const entry of context.toolHistory) {
      if (entry.name === 'plugin1') {
        entry.result = '[truncated]'
      }
    }
  })

  const { stream, context } = await google.stream(google.buildModel('model'), [
    new Message('system', 'instruction'),
    new Message('user', 'prompt'),
  ])

  // Consume the stream to trigger tool execution and second API call
  for await (const chunk of stream) {
    // eslint-disable-next-line @typescript-eslint/no-unused-vars
    for await (const msg of google.processNativeChunk(chunk, context as GoogleStreamingContext)) {
      // just consume
    }
  }

  // Verify second API call has truncated plugin1 but original plugin2
  // Google uses functionResponse format with response field
  expect(_Google.GoogleGenAI.prototype.models.generateContentStream).toHaveBeenNthCalledWith(2, expect.objectContaining({
    contents: expect.arrayContaining([
      expect.objectContaining({
        role: 'user',
        parts: expect.arrayContaining([
          expect.objectContaining({ functionResponse: expect.objectContaining({ name: 'plugin1', response: { result: '[truncated]' } }) }),
          expect.objectContaining({ functionResponse: expect.objectContaining({ name: 'plugin2', response: { result: 'result2' } }) }),
        ])
      })
    ])
  }))
})

test('Google stream preserves text content before tool calls', async () => {
  // Override mock to emit text BEFORE tool calls
  vi.mocked(_Google.GoogleGenAI.prototype.models.generateContentStream).mockImplementationOnce(() => ({
    async * [Symbol.asyncIterator]() {
      // First: text content (model explains what it's about to do)
      yield { candidates: [{ content: { parts: [{ text: 'Let me search ' }] } }] }
      yield { candidates: [{ content: { parts: [{ text: 'for that.' }] } }] }

      // Then: tool call with finish reason
      yield {
        candidates: [{ content: { parts: [{ functionCall: { name: 'plugin1', args: [] } }] }, finishReason: 'STOP' }],
        functionCalls: [{ name: 'plugin1', args: [] }]
      }

      // After tool execution, final response
      yield { candidates: [{ content: { parts: [{ text: 'Done!' }] }, finishReason: 'STOP' }] }
    }
  }) as any)

  const google = new Google(config)
  google.addPlugin(new Plugin1())

  const { stream, context } = await google.stream(google.buildModel('gemini-1.5'), [
    new Message('system', 'instruction'),
    new Message('user', 'prompt'),
  ])

  // Consume the stream
  for await (const chunk of stream) {
    // eslint-disable-next-line @typescript-eslint/no-unused-vars
    for await (const msg of google.processNativeChunk(chunk, context)) {
      // just consume
    }
  }

  // Verify the second API call includes text content in the assistant message parts
  expect(_Google.GoogleGenAI.prototype.models.generateContentStream).toHaveBeenNthCalledWith(2, expect.objectContaining({
    contents: expect.arrayContaining([
      expect.objectContaining({
        role: 'model',
        parts: expect.arrayContaining([
          // Text part should come first
          expect.objectContaining({ text: 'Let me search for that.' }),
          // Then the function call
          expect.objectContaining({ functionCall: expect.objectContaining({ name: 'plugin1' }) })
        ])
      })
    ])
  }))
})

test('Google stream passes abort signal', async () => {
  const google = new Google(config)
  const abortSignal = new AbortController().signal
  await google.stream(google.buildModel('gemini-pro'), [ new Message('user', 'prompt') ], { abortSignal })
  expect(_Google.GoogleGenAI.prototype.models.generateContentStream).toHaveBeenLastCalledWith(expect.objectContaining({
    config: expect.objectContaining({ abortSignal }),
  }))
})

const thinkingConfigFor = async (model: string | ChatModel, opts: Record<string, unknown>) => {
  const google = new Google(config)
  const chatModel = typeof model === 'string' ? google.buildModel(model) : model
  await google.stream(chatModel, [new Message('user', 'prompt')], { tools: false, ...opts })
  // @ts-expect-error mock
  return _Google.GoogleGenAI.prototype.models.generateContentStream.mock.calls[0][0].config.thinkingConfig
}

test('Google capabilities: Gemini 4 reasons', async () => {
  const google = new Google(config)
  expect(google.getModelCapabilities({ name: 'models/gemini-4-pro' } as ModelGoogle).reasoning).toBe(true)
  expect(google.getModelCapabilities({ name: 'models/gemini-4.1-flash' } as ModelGoogle).reasoning).toBe(true)
})

test('Google thinking style: globs, meta and opts', async () => {
  const google = new Google(config)
  expect(google.getThinkingStyle(google.buildModel('gemini-4-pro'))).toBe('level')
  expect(google.getThinkingStyle(google.buildModel('models/gemini-4-flash'))).toBe('level')
  expect(google.getThinkingStyle(google.buildModel('gemini-3-pro-preview'))).toBe('budget')
  expect(google.getThinkingStyle(google.buildModel('gemini-2.5-flash'))).toBe('budget')
  expect(google.getThinkingStyle({ ...google.buildModel('alias'), meta: { thinking: 'level' } as any })).toBe('level')
  expect(google.getThinkingStyle({ ...google.buildModel('gemini-4-pro'), meta: { thinking: 'budget' } as any })).toBe('budget')
  expect(google.getThinkingStyle({ ...google.buildModel('gemini-4-pro'), meta: { thinking: 'dial' } as any })).toBe('level')
  expect(google.getThinkingStyle({ ...google.buildModel('alias'), meta: { thinking: 'budget' } as any }, { thinkingStyle: 'level' })).toBe('level')
  expect(google.getThinkingStyle(google.buildModel('gemini-4-pro'), { thinkingStyle: 'budget' })).toBe('budget')
})

test('Google level-only model: automatic budget sends thoughts only', async () => {
  expect(await thinkingConfigFor('gemini-4-pro', { thinkingBudget: -1 })).toStrictEqual({ includeThoughts: true })
})

test('Google level-only model: budget 0 asks for low', async () => {
  expect(await thinkingConfigFor('gemini-4-pro', { thinkingBudget: 0 })).toStrictEqual({ includeThoughts: true, thinkingLevel: 'LOW' })
})

test.each([
  [1, 'LOW'], [1024, 'LOW'], [1025, 'MEDIUM'], [8192, 'MEDIUM'], [8193, 'HIGH'], [32768, 'HIGH'],
])('Google level-only model: budget %i maps to %s', async (thinkingBudget, thinkingLevel) => {
  expect(await thinkingConfigFor('gemini-4-pro', { thinkingBudget })).toStrictEqual({ includeThoughts: true, thinkingLevel })
})

test('Google level-only model: explicit level wins over the budget', async () => {
  expect(await thinkingConfigFor('gemini-4-pro', { thinkingLevel: 'high', thinkingBudget: 0 })).toStrictEqual({ includeThoughts: true, thinkingLevel: 'HIGH' })
  vi.clearAllMocks()
  expect(await thinkingConfigFor('gemini-4-pro', { thinkingLevel: 'medium' })).toStrictEqual({ includeThoughts: true, thinkingLevel: 'MEDIUM' })
})

test('Google level-only model: never minimal, an unknown level falls back to the budget', async () => {
  expect(await thinkingConfigFor('gemini-4-pro', { thinkingLevel: 'minimal', thinkingBudget: 0 })).toStrictEqual({ includeThoughts: true, thinkingLevel: 'LOW' })
})

test('Google level-only model: never sends a budget', async () => {
  for (const thinkingBudget of [-1, 0, 1, 1024, 5000, 24576]) {
    vi.clearAllMocks()
    expect(await thinkingConfigFor('gemini-4-pro', { thinkingBudget })).not.toHaveProperty('thinkingBudget')
  }
})

test('Google level-only model: nothing asked or reasoning off sends no thinking config', async () => {
  expect(await thinkingConfigFor('gemini-4-pro', {})).toBeUndefined()
  vi.clearAllMocks()
  expect(await thinkingConfigFor('gemini-4-pro', { reasoning: false, thinkingBudget: 0 })).toBeUndefined()
})

test('Google level-only via meta: a proxy alias gets a level', async () => {
  const google = new Google(config)
  const model = { ...google.buildModel('stationone-hydrogen'), meta: { thinking: 'level' } as any }
  model.capabilities.reasoning = true
  expect(await thinkingConfigFor(model, { thinkingBudget: 0 })).toStrictEqual({ includeThoughts: true, thinkingLevel: 'LOW' })
})

test('Google budget models are unchanged', async () => {
  expect(await thinkingConfigFor('gemini-2.5-flash', { thinkingBudget: 0 })).toStrictEqual({ includeThoughts: true, thinkingBudget: 0 })
  vi.clearAllMocks()
  expect(await thinkingConfigFor('gemini-3-pro-preview', { thinkingBudget: -1, thinkingLevel: 'high' })).toStrictEqual({ includeThoughts: true, thinkingBudget: -1 })
  vi.clearAllMocks()
  expect(await thinkingConfigFor('gemini-2.5-pro', { thinkingBudget: 4096, reasoning: false })).toStrictEqual({ includeThoughts: true, thinkingBudget: 4096 })
  vi.clearAllMocks()
  expect(await thinkingConfigFor('gemini-2.0-flash', { thinkingBudget: 1024 })).toBeUndefined()
})

test('Google completion sends a tool round as model and user turns with object responses', async () => {
  // Gemini accepts only 'user' and 'model', and a function response must be an object
  vi.mocked(_Google.GoogleGenAI.prototype.models.generateContent)
    .mockResolvedValueOnce({
      text: '',
      candidates: [{ content: { role: 'model', parts: [{ functionCall: { name: 'plugin1', args: {} } }] } }],
      functionCalls: [{ name: 'plugin1', args: {} }],
    } as unknown as GenerateContentResponse)
    .mockResolvedValueOnce({ text: 'done', functionCalls: [] } as unknown as GenerateContentResponse)
  const google = new Google(config)
  google.addPlugin(new Plugin1())
  await google.complete(google.buildModel('gemini-pro'), [new Message('user', 'prompt')])
  const second = vi.mocked(_Google.GoogleGenAI.prototype.models.generateContent).mock.calls[1][0] as any
  expect(second.contents.slice(1)).toStrictEqual([
    { role: 'model', parts: [{ functionCall: { name: 'plugin1', args: {} } }] },
    { role: 'user', parts: [{ functionResponse: { name: 'plugin1', response: { result: 'result1' } } }] },
  ])
})

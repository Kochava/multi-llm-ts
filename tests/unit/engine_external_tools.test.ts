
// toolExecution: 'external' — generate() hands the turn's tool calls to the
// caller instead of running them, for every engine

import { vi, beforeEach, expect, test, describe } from 'vitest'
import { Plugin1, Plugin2 } from '../mocks/plugins'
import Message from '../../src/models/message'
import LlmEngine from '../../src/engine'
import OpenAI from '../../src/providers/openai'
import XAI from '../../src/providers/xai'
import DeepSeek from '../../src/providers/deepseek'
import Anthropic from '../../src/providers/anthropic'
import Google from '../../src/providers/google'
import MistralAI from '../../src/providers/mistralai'
import Groq from '../../src/providers/groq'
import Ollama from '../../src/providers/ollama'
import { LlmChunk, LlmToolCall } from '../../src/types/llm'

// the mocked SDKs stream `chunks` for the first request of a test and
// `followUp` for any later one; `requests` counts them
const script = vi.hoisted(() => ({ chunks: [] as any[], followUp: [] as any[], requests: 0 }))

const nativeStream = () => ({
  async * [Symbol.asyncIterator]() {
    const chunks = script.requests++ === 0 ? script.chunks : script.followUp
    for (const chunk of chunks) yield chunk
  },
  controller: { abort: () => {} },
})

vi.mock('openai', async () => {
  const OpenAI = vi.fn((opts: any) => {
    OpenAI.prototype.apiKey = opts.apiKey
    OpenAI.prototype.baseURL = opts.baseURL
  })
  OpenAI.prototype.chat = { completions: { create: vi.fn(() => nativeStream()) } }
  return { default: OpenAI }
})

vi.mock('@anthropic-ai/sdk', async () => {
  const Anthropic = vi.fn()
  Anthropic.prototype.apiKey = '123'
  Anthropic.prototype.messages = { create: vi.fn(() => nativeStream()) }
  return { default: Anthropic }
})

vi.mock('@google/genai', async () => {
  const GoogleGenAI = vi.fn()
  GoogleGenAI.prototype.models = { generateContentStream: vi.fn(() => nativeStream()) }
  const Type = { STRING: 'string', NUMBER: 'number', OBJECT: 'object' }
  const FunctionCallingConfigMode = { AUTO: 'auto', NONE: 'none', ANY: 'any' }
  return { GoogleGenAI, Type, FunctionCallingConfigMode }
})

vi.mock('@mistralai/mistralai', async () => {
  const Mistral = vi.fn()
  Mistral.prototype.options$ = { apiKey: '123' }
  Mistral.prototype.chat = { stream: vi.fn(() => nativeStream()) }
  return { Mistral }
})

vi.mock('groq-sdk', async () => {
  const Groq = vi.fn()
  Groq.prototype.apiKey = '123'
  Groq.prototype.chat = { completions: { create: vi.fn(() => nativeStream()) } }
  return { default: Groq }
})

Plugin1.prototype.execute = vi.fn((): Promise<string> => Promise.resolve('result1'))
Plugin2.prototype.execute = vi.fn((): Promise<string> => Promise.resolve('result2'))

// one turn: some text, then two parallel tool calls (plugin2's arguments
// split across deltas), as each provider streams it
const openaiTurn = () => [
  { choices: [{ delta: { content: 'Checking' }, finish_reason: null }] },
  { choices: [{ delta: { tool_calls: [{ index: 0, id: 'call_1', function: { name: 'plugin1', arguments: '{}' } }] }, finish_reason: null }] },
  { choices: [{ delta: { tool_calls: [{ index: 1, id: 'call_2', function: { name: 'plugin2', arguments: '{"q":' } }] }, finish_reason: null }] },
  { choices: [{ delta: { tool_calls: [{ index: 1, function: { arguments: '"arg"}' } }] }, finish_reason: null }] },
  { choices: [{ delta: {}, finish_reason: 'tool_calls' }] },
  { choices: [], usage: { prompt_tokens: 10, completion_tokens: 5 } },
]

// xAI sends each tool call complete and no tool finish reason
const xaiTurn = () => [
  { choices: [{ delta: { content: 'Checking' }, finish_reason: null }] },
  { choices: [{ delta: { tool_calls: [
    { index: 0, id: 'call_1', function: { name: 'plugin1', arguments: '{}' } },
    { index: 1, id: 'call_2', function: { name: 'plugin2', arguments: '{"q":"arg"}' } },
  ] }, finish_reason: null }] },
  { choices: [{ delta: {}, finish_reason: null }] },
  { choices: [{ delta: {}, finish_reason: 'stop' }] },
  { choices: [], usage: { prompt_tokens: 10, completion_tokens: 5 } },
]

const mistralTurn = () => openaiTurn().slice(0, -1).map((c, i, all) => ({ data: {
  choices: c.choices.map((ch: any) => ({
    delta: { content: ch.delta.content, toolCalls: ch.delta.tool_calls },
    finishReason: ch.finish_reason,
  })),
  ...(i === all.length - 1 ? { usage: { promptTokens: 10, completionTokens: 5 } } : {}),
} }))

const groqTurn = () => openaiTurn().slice(0, -1).map((c, i, all) => ({
  ...c,
  ...(i === all.length - 1 ? { x_groq: { usage: { prompt_tokens: 10, completion_tokens: 5 } } } : {}),
}))

const anthropicTurn = () => [
  { type: 'message_start', message: { usage: { input_tokens: 10, output_tokens: 0 } } },
  { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
  { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'Checking' } },
  { type: 'content_block_stop', index: 0 },
  { type: 'content_block_start', index: 1, content_block: { type: 'tool_use', id: 'toolu_1', name: 'plugin1' } },
  { type: 'content_block_delta', index: 1, delta: { type: 'input_json_delta', partial_json: '{}' } },
  { type: 'content_block_stop', index: 1 },
  { type: 'content_block_start', index: 2, content_block: { type: 'tool_use', id: 'toolu_2', name: 'plugin2' } },
  { type: 'content_block_delta', index: 2, delta: { type: 'input_json_delta', partial_json: '{"q":' } },
  { type: 'content_block_delta', index: 2, delta: { type: 'input_json_delta', partial_json: '"arg"}' } },
  { type: 'content_block_stop', index: 2 },
  { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 5 } },
  { type: 'message_stop' },
]

const googleTurn = () => [
  { candidates: [{ content: { parts: [{ text: 'Checking' }] } }] },
  { candidates: [{ content: { parts: [
    { functionCall: { id: 'g_1', name: 'plugin1', args: {} }, thoughtSignature: 'sig_1' },
    { functionCall: { id: 'g_2', name: 'plugin2', args: { q: 'arg' } } },
  ] } }] },
  { candidates: [{ content: { parts: [] }, finishReason: 'STOP' }], usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 5 } },
]

type EngineCase = {
  name: string
  create: () => LlmEngine
  model: string
  turn: () => any[]
  ids: [string, string]
}

const cases: EngineCase[] = [
  { name: 'openai', create: () => new OpenAI({ apiKey: '123' }), model: 'gpt-4.1', turn: openaiTurn, ids: ['call_1', 'call_2'] },
  { name: 'xai', create: () => new XAI({ apiKey: '123' }), model: 'grok-4', turn: xaiTurn, ids: ['call_1', 'call_2'] },
  { name: 'deepseek', create: () => new DeepSeek({ apiKey: '123' }), model: 'deepseek-chat', turn: openaiTurn, ids: ['call_1', 'call_2'] },
  { name: 'groq', create: () => new Groq({ apiKey: '123' }), model: 'llama-3.3-70b', turn: groqTurn, ids: ['call_1', 'call_2'] },
  { name: 'mistralai', create: () => new MistralAI({ apiKey: '123' }), model: 'mistral-large', turn: mistralTurn, ids: ['call_1', 'call_2'] },
  { name: 'anthropic', create: () => new Anthropic({ apiKey: '123' }), model: 'claude-sonnet-5', turn: anthropicTurn, ids: ['toolu_1', 'toolu_2'] },
  { name: 'google', create: () => new Google({ apiKey: '123' }), model: 'gemini-2.5-pro', turn: googleTurn, ids: ['g_1', 'g_2'] },
]

const collect = async (engine: LlmEngine, model: string, opts: any): Promise<LlmChunk[]> => {
  const chunks: LlmChunk[] = []
  const thread = [new Message('system', 'instructions'), new Message('user', 'prompt')]
  for await (const chunk of engine.generate(engine.buildModel(model), thread, opts)) {
    chunks.push(chunk)
  }
  return chunks
}

beforeEach(() => {
  vi.clearAllMocks()
  script.chunks = []
  script.followUp = []
  script.requests = 0
})

describe.each(cases)('$name with toolExecution external', (c) => {

  const setup = () => {
    script.chunks = c.turn()
    const engine = c.create()
    engine.addPlugin(new Plugin1())
    engine.addPlugin(new Plugin2())
    return engine
  }

  test('returns every parallel call with complete arguments and runs none', async () => {
    const engine = setup()
    const chunks = await collect(engine, c.model, { toolExecution: 'external' })

    const requested = chunks.filter((ch: any) => ch.type === 'tool' && ch.state === 'requested')
    expect(requested).toHaveLength(2)
    expect(requested[0]).toMatchObject({ type: 'tool', id: c.ids[0], name: 'plugin1', state: 'requested', call: { params: {}, result: undefined }, done: true })
    expect(requested[1]).toMatchObject({ type: 'tool', id: c.ids[1], name: 'plugin2', state: 'requested', call: { params: { q: 'arg' }, result: undefined }, done: true })

    // nothing ran and no follow-up request was made
    expect(script.requests).toBe(1)
    expect(Plugin1.prototype.execute).not.toHaveBeenCalled()
    expect(Plugin2.prototype.execute).not.toHaveBeenCalled()
    expect(chunks.some((ch: any) => ch.type === 'tool' && ['running', 'completed', 'error', 'canceled'].includes(ch.state))).toBe(false)
  })

  test('streams the turn text before the requested calls', async () => {
    const engine = setup()
    const chunks = await collect(engine, c.model, { toolExecution: 'external' })
    const text = chunks.filter((ch: any) => ch.type === 'content').map((ch: any) => ch.text).join('')
    expect(text).toContain('Checking')
    const firstText = chunks.findIndex((ch: any) => ch.type === 'content' && ch.text.includes('Checking'))
    const firstRequested = chunks.findIndex((ch: any) => ch.type === 'tool' && ch.state === 'requested')
    expect(firstText).toBeLessThan(firstRequested)
  })

  test('default behaviour still runs the tools', async () => {
    const engine = setup()
    const chunks = await collect(engine, c.model, {})
    expect(script.requests).toBe(2)
    expect(Plugin1.prototype.execute).toHaveBeenCalled()
    expect(Plugin2.prototype.execute).toHaveBeenCalled()
    expect(chunks.some((ch: any) => ch.state === 'requested')).toBe(false)
  })

})

test('google requested calls carry the thought signature', async () => {
  script.chunks = googleTurn()
  const engine = new Google({ apiKey: '123' })
  engine.addPlugin(new Plugin1())
  engine.addPlugin(new Plugin2())
  const chunks = await collect(engine, 'gemini-2.5-pro', { toolExecution: 'external' })
  const requested = chunks.filter((ch: any) => ch.state === 'requested')
  expect(requested[0]).toMatchObject({ id: 'g_1', thoughtSignature: 'sig_1' })
  expect(requested[1]).not.toHaveProperty('thoughtSignature')
})

test('openai requested calls carry reasoning details', async () => {
  script.chunks = openaiTurn()
  script.chunks[1].choices[0].delta.reasoning_details = [{ type: 'reasoning.encrypted', data: 'enc' }]
  const engine = new OpenAI({ apiKey: '123' })
  engine.addPlugin(new Plugin1())
  engine.addPlugin(new Plugin2())
  const chunks = await collect(engine, 'gpt-4.1', { toolExecution: 'external' })
  const requested = chunks.filter((ch: any) => ch.state === 'requested')
  expect(requested[0]).toMatchObject({ id: 'call_1', reasoningDetails: [{ type: 'reasoning.encrypted', data: 'enc' }] })
})

test('invalid JSON arguments are passed through raw', async () => {
  script.chunks = openaiTurn()
  script.chunks[3].choices[0].delta.tool_calls[0].function.arguments = '"arg"'
  const engine = new OpenAI({ apiKey: '123' })
  engine.addPlugin(new Plugin1())
  engine.addPlugin(new Plugin2())
  const chunks = await collect(engine, 'gpt-4.1', { toolExecution: 'external' })
  const requested = chunks.filter((ch: any) => ch.state === 'requested')
  expect(requested[1]).toMatchObject({ id: 'call_2', call: { params: '{"q":"arg"' } })
})

test('openai Responses API refuses external tool execution', async () => {
  script.chunks = []
  const engine = new OpenAI({ apiKey: '123' })
  await expect(collect(engine, 'gpt-4.1', { toolExecution: 'external', useResponsesApi: true })).rejects.toThrow(/not supported with the Responses API/)
})

// the paths that run tools in their own loop refuse the option rather than run tools

test('complete() refuses external tool execution', async () => {
  const engine = new OpenAI({ apiKey: '123' })
  engine.addPlugin(new Plugin1())
  await expect(engine.complete('gpt-4.1', [new Message('user', 'prompt')], { toolExecution: 'external' })).rejects.toThrow(/only supported by generate\(\)/)
  expect(script.requests).toBe(0)
})

test('ollama refuses external tool execution', async () => {
  const engine = new Ollama({})
  engine.addPlugin(new Plugin1())
  await expect(collect(engine, 'llama3.2', { toolExecution: 'external' })).rejects.toThrow(/toolExecution 'external' is not supported/)
})

//
// replay: the caller sends the next request with the assistant turn and the
// results it got from running the tools
//

const replayThread = () => {
  const toolCalls: LlmToolCall[] = [
    { id: 'id_1', function: 'plugin1', args: {}, result: 'result1' },
    { id: 'id_2', function: 'plugin2', args: { q: 'arg' }, result: { ok: true } },
  ]
  return [
    new Message('system', 'instructions'),
    new Message('user', 'prompt'),
    new Message('assistant', 'Checking', undefined, toolCalls),
  ]
}

test.each([
  ['openai', () => new OpenAI({ apiKey: '123' }), 'gpt-4.1'],
  ['xai', () => new XAI({ apiKey: '123' }), 'grok-4'],
  ['deepseek', () => new DeepSeek({ apiKey: '123' }), 'deepseek-chat'],
])('%s replays tool calls and results', (_, create, model) => {
  const engine = create() as OpenAI
  const thread = replayThread()
  // Anthropic-only data never reaches another provider
  thread[2].thinkingBlocks = [{ type: 'thinking', thinking: 't', signature: 's' }]
  const payload: any[] = engine.buildOpenAIPayload(engine.buildModel(model), thread, { toolExecution: 'external' })
  expect(JSON.stringify(payload)).not.toContain('thinking')
  const assistant = payload.find((p) => p.role === 'assistant')
  expect(assistant.tool_calls).toEqual([
    { type: 'function', id: 'id_1', function: { name: 'plugin1', arguments: '{}' } },
    { type: 'function', id: 'id_2', function: { name: 'plugin2', arguments: '{"q":"arg"}' } },
  ])
  const tools = payload.filter((p) => p.role === 'tool')
  expect(tools).toEqual([
    { role: 'tool', tool_call_id: 'id_1', name: 'plugin1', content: 'result1' },
    { role: 'tool', tool_call_id: 'id_2', name: 'plugin2', content: '{"ok":true}' },
  ])
})

test('groq replays tool calls and results', () => {
  const engine = new Groq({ apiKey: '123' })
  const payload: any[] = engine.buildGroqPayload(engine.buildModel('llama-3.3-70b'), replayThread())
  const assistant = payload.find((p) => p.role === 'assistant')
  expect(assistant.tool_calls.map((tc: any) => [tc.id, tc.function.name, tc.function.arguments])).toEqual([
    ['id_1', 'plugin1', '{}'],
    ['id_2', 'plugin2', '{"q":"arg"}'],
  ])
  expect(payload.filter((p) => p.role === 'tool').map((p) => [p.tool_call_id, p.content])).toEqual([
    ['id_1', 'result1'],
    ['id_2', '{"ok":true}'],
  ])
})

test('mistralai replays tool calls and results', () => {
  const engine = new MistralAI({ apiKey: '123' })
  const payload: any[] = engine.buildMistralPayload(engine.buildModel('mistral-large'), replayThread())
  const assistant = payload.find((p) => p.role === 'assistant')
  expect(assistant.toolCalls.map((tc: any) => [tc.id, tc.function.name, tc.function.arguments])).toEqual([
    ['id_1', 'plugin1', '{}'],
    ['id_2', 'plugin2', '{"q":"arg"}'],
  ])
  expect(payload.filter((p) => p.role === 'tool').map((p) => [p.toolCallId, p.content])).toEqual([
    ['id_1', 'result1'],
    ['id_2', '{"ok":true}'],
  ])
})

test('anthropic replays tool calls and results', () => {
  const engine = new Anthropic({ apiKey: '123' })
  const payload: any[] = engine.buildAnthropicPayload(engine.buildModel('claude-sonnet-5'), replayThread(), { toolExecution: 'external' })
  // one turn: the text came before the calls, and the request ends on the results
  const assistant = payload.find((p) => p.role === 'assistant')
  expect(assistant.content).toEqual([
    { type: 'text', text: 'Checking' },
    { type: 'tool_use', id: 'id_1', name: 'plugin1', input: {} },
    { type: 'tool_use', id: 'id_2', name: 'plugin2', input: { q: 'arg' } },
  ])
  expect(payload[payload.length - 1].role).toBe('user')
  // both results go back in one user message, right after the assistant turn
  const index = payload.indexOf(assistant)
  expect(payload[index + 1].role).toBe('user')
  expect(payload[index + 1].content).toEqual([
    { type: 'tool_result', tool_use_id: 'id_1', content: 'result1' },
    { type: 'tool_result', tool_use_id: 'id_2', content: '{"ok":true}' },
  ])
})

test('google replays tool calls and results', () => {
  const engine = new Google({ apiKey: '123' })
  const thread = replayThread()
  thread[2].toolCalls[0].thoughtSignature = 'sig_1'
  const payload: any[] = engine.buildGooglePayload(thread, engine.buildModel('gemini-2.5-pro'))
  const model = payload.find((p) => p.role === 'model')
  expect(model.parts).toEqual(expect.arrayContaining([
    { functionCall: { name: 'plugin1', args: {} }, thoughtSignature: 'sig_1' },
    { functionCall: { name: 'plugin2', args: { q: 'arg' } } },
  ]))
  const index = payload.indexOf(model)
  expect(payload[index + 1].role).toBe('user')
  expect(payload[index + 1].parts.map((p: any) => [p.functionResponse.name, p.functionResponse.response])).toEqual([
    ['plugin1', { result: 'result1' }],
    ['plugin2', { ok: true }],
  ])
})

test.each(cases)('$name ends a hand-off with one done chunk, then usage', async (c) => {
  script.chunks = c.turn()
  const engine = c.create()
  engine.addPlugin(new Plugin1())
  engine.addPlugin(new Plugin2())
  const chunks = await collect(engine, c.model, { toolExecution: 'external', usage: true })
  const first = chunks.findIndex((ch: any) => ch.state === 'requested')
  const tail = chunks.slice(first).map((ch: any) => ch.type === 'tool' ? `tool:${ch.state}` : `${ch.type}${ch.done ? ':done' : ''}`)
  expect(tail).toEqual(['tool:requested', 'tool:requested', 'content:done', 'usage'])
  const usage: any = chunks[chunks.length - 1]
  expect(usage.usage).toMatchObject({ prompt_tokens: 10, completion_tokens: 5 })
})

test('no usage chunk is added when usage is not requested', async () => {
  script.chunks = openaiTurn()
  const engine = new OpenAI({ apiKey: '123' })
  engine.addPlugin(new Plugin1())
  engine.addPlugin(new Plugin2())
  const chunks = await collect(engine, 'gpt-4.1', { toolExecution: 'external' })
  expect(chunks.some((ch) => ch.type === 'usage')).toBe(false)
  expect(chunks[chunks.length - 1]).toEqual({ type: 'content', text: '', done: true })
})


// Anthropic with thinking on, driven the way a server runner drives it: one
// generate() call per step, tools run by the caller, every turn replayed from
// Message objects in the next call

import { vi, beforeEach, expect, test } from 'vitest'
import { Plugin1, Plugin2 } from '../mocks/plugins'
import Message from '../../src/models/message'
import Anthropic from '../../src/providers/anthropic'
import { LlmChunk, LlmThinkingBlock, LlmToolCall } from '../../src/types/llm'
import * as _Anthropic from '@anthropic-ai/sdk'

// one scripted model response per request
const responses = vi.hoisted(() => ({ queue: [] as any[][] }))

vi.mock('@anthropic-ai/sdk', async () => {
  const Anthropic = vi.fn()
  Anthropic.prototype.apiKey = '123'
  Anthropic.prototype.messages = {
    create: vi.fn(() => {
      const chunks = responses.queue.shift() ?? []
      return {
        async * [Symbol.asyncIterator]() { for (const c of chunks) yield c },
        controller: { abort: () => {} },
      }
    }),
  }
  return { default: Anthropic }
})

Plugin1.prototype.execute = vi.fn((): Promise<string> => Promise.resolve('result1'))
Plugin2.prototype.execute = vi.fn((): Promise<string> => Promise.resolve('result2'))

type Block = { thinking?: string, signature?: string, redacted?: string, text?: string, tool?: { id: string, name: string, input: any } }

// stream a response made of the given content blocks
const response = (blocks: Block[], stop: 'tool_use'|'end_turn'): any[] => {
  const chunks: any[] = [{ type: 'message_start', message: { usage: { input_tokens: 10, output_tokens: 0 } } }]
  blocks.forEach((b, index) => {
    if (b.thinking !== undefined) {
      chunks.push({ type: 'content_block_start', index, content_block: { type: 'thinking', thinking: '', signature: '' } })
      chunks.push({ type: 'content_block_delta', index, delta: { type: 'thinking_delta', thinking: b.thinking.slice(0, 4) } })
      chunks.push({ type: 'content_block_delta', index, delta: { type: 'thinking_delta', thinking: b.thinking.slice(4) } })
      chunks.push({ type: 'content_block_delta', index, delta: { type: 'signature_delta', signature: b.signature } })
    } else if (b.redacted !== undefined) {
      chunks.push({ type: 'content_block_start', index, content_block: { type: 'redacted_thinking', data: b.redacted } })
    } else if (b.text !== undefined) {
      chunks.push({ type: 'content_block_start', index, content_block: { type: 'text', text: '' } })
      chunks.push({ type: 'content_block_delta', index, delta: { type: 'text_delta', text: b.text } })
    } else if (b.tool) {
      chunks.push({ type: 'content_block_start', index, content_block: { type: 'tool_use', id: b.tool.id, name: b.tool.name, input: {} } })
      chunks.push({ type: 'content_block_delta', index, delta: { type: 'input_json_delta', partial_json: JSON.stringify(b.tool.input) } })
    }
    chunks.push({ type: 'content_block_stop', index })
  })
  chunks.push({ type: 'message_delta', delta: { stop_reason: stop }, usage: { output_tokens: 5 } })
  chunks.push({ type: 'message_stop' })
  return chunks
}

// what Anthropic checks when thinking is on and a thread is replayed
const validateRequest = (req: any, expectedThinking: LlmThinkingBlock[][]) => {
  const messages: any[] = req.messages
  expect(req.thinking).toBeDefined()
  expect(messages[0].role).toBe('user')
  messages.forEach((m, i) => {
    // roles alternate and nothing is empty
    if (i > 0) expect(m.role).not.toBe(messages[i - 1].role)
    expect(typeof m.content === 'string' ? m.content.length : m.content.length).toBeGreaterThan(0)
    if (Array.isArray(m.content)) {
      for (const c of m.content) if (c.type === 'text') expect(c.text.length).toBeGreaterThan(0)
    }
  })
  // no assistant prefill: thinking models reject it, and it is not a tool loop
  expect(messages[messages.length - 1].role).toBe('user')

  const toolTurns = messages.filter((m) => m.role === 'assistant' && Array.isArray(m.content) && m.content.some((c: any) => c.type === 'tool_use'))
  expect(toolTurns).toHaveLength(expectedThinking.length)
  toolTurns.forEach((turn, t) => {
    // thinking blocks first, verbatim, then text, then tool uses
    const kinds = turn.content.map((c: any) => c.type)
    const firstTool = kinds.indexOf('tool_use')
    expect(kinds.slice(0, expectedThinking[t].length)).toEqual(expectedThinking[t].map((b) => b.type))
    expect(turn.content.slice(0, expectedThinking[t].length)).toEqual(expectedThinking[t])
    expect(kinds.slice(firstTool).every((k: string) => k === 'tool_use')).toBe(true)
    // every tool use answered in the very next message, and only there
    const next = messages[messages.indexOf(turn) + 1]
    expect(next.role).toBe('user')
    const ids = turn.content.filter((c: any) => c.type === 'tool_use').map((c: any) => c.id)
    expect(next.content.map((c: any) => c.type)).toEqual(ids.map(() => 'tool_result'))
    expect(next.content.map((c: any) => c.tool_use_id)).toEqual(ids)
  })
}

beforeEach(() => {
  vi.clearAllMocks()
  responses.queue = []
})

test('three-step tool loop with thinking, one generate() per step', async () => {

  const step1: LlmThinkingBlock[] = [{ type: 'thinking', thinking: 'need the first tool', signature: 'sig-step-1' }]
  const step2: LlmThinkingBlock[] = [
    { type: 'redacted_thinking', data: 'opaque-step-2' },
    { type: 'thinking', thinking: 'now two in parallel', signature: 'sig-step-2' },
  ]
  responses.queue = [
    response([{ thinking: step1[0].thinking, signature: 'sig-step-1' }, { text: 'Looking it up.' }, { tool: { id: 'toolu_1', name: 'plugin1', input: {} } }], 'tool_use'),
    response([{ redacted: 'opaque-step-2' }, { thinking: 'now two in parallel', signature: 'sig-step-2' }, { tool: { id: 'toolu_2', name: 'plugin2', input: { q: 'a' } } }, { tool: { id: 'toolu_3', name: 'plugin2', input: { q: 'b' } } }], 'tool_use'),
    response([{ thinking: 'done', signature: 'sig-step-3' }, { text: 'All set.' }], 'end_turn'),
  ]

  const engine = new Anthropic({ apiKey: '123' })
  engine.addPlugin(new Plugin1())
  engine.addPlugin(new Plugin2())
  const model = engine.buildModel('claude-sonnet-5')
  expect(model.capabilities.reasoning).toBe(true)

  const thread: Message[] = [new Message('system', 'instructions'), new Message('user', 'prompt')]
  const opts = { toolExecution: 'external' as const }
  let final = ''

  for (let step = 0; step < 5; step++) {

    // one step = one separate generate() call
    let text = ''
    const blocks: LlmThinkingBlock[] = []
    const requested: LlmChunk[] = []
    for await (const chunk of engine.generate(model, thread, opts)) {
      if (chunk.type === 'content') text += chunk.text
      if (chunk.type === 'reasoning' && chunk.thinkingBlock) blocks.push(chunk.thinkingBlock)
      if (chunk.type === 'tool' && chunk.state === 'requested') requested.push(chunk)
    }

    if (!requested.length) {
      final = text
      break
    }

    // the caller runs the tools and records the turn
    const toolCalls: LlmToolCall[] = requested.map((r: any) => ({ id: r.id, function: r.name, args: r.call.params, result: `ran ${r.id}` }))
    const turn = new Message('assistant', text.trim(), undefined, toolCalls)
    turn.thinkingBlocks = blocks
    thread.push(turn)
  }

  // three requests, none of them ran a tool in the engine
  const create = vi.mocked(_Anthropic.default.prototype.messages.create)
  expect(create).toHaveBeenCalledTimes(3)
  expect(Plugin1.prototype.execute).not.toHaveBeenCalled()
  expect(Plugin2.prototype.execute).not.toHaveBeenCalled()
  expect(final.trim()).toBe('All set.')

  // every replayed turn is one Anthropic would accept
  const requests = create.mock.calls.map((c: any) => c[0])
  validateRequest(requests[1], [step1])
  validateRequest(requests[2], [step1, step2])

  // and the text written before the first tool call stays in its turn
  const turn1 = requests[2].messages[1]
  expect(turn1.content.map((c: any) => c.type)).toEqual(['thinking', 'text', 'tool_use'])
  expect(turn1.content[1]).toEqual({ type: 'text', text: 'Looking it up.' })
  expect(requests[2].messages[2].content).toEqual([{ type: 'tool_result', tool_use_id: 'toolu_1', content: 'ran toolu_1' }])
  expect(requests[2].messages[4].content.map((c: any) => [c.tool_use_id, c.content])).toEqual([['toolu_2', 'ran toolu_2'], ['toolu_3', 'ran toolu_3']])
})

test('closing a thinking block emits it whole on an empty reasoning chunk', async () => {
  responses.queue = [response([{ thinking: 'abcdefgh', signature: 'sig' }, { redacted: 'opaque' }, { text: 'hi' }], 'end_turn')]
  const engine = new Anthropic({ apiKey: '123' })
  const chunks: LlmChunk[] = []
  for await (const chunk of engine.generate(engine.buildModel('claude-sonnet-5'), [new Message('system', 's'), new Message('user', 'u')], { toolExecution: 'external' })) {
    chunks.push(chunk)
  }
  const reasoning = chunks.filter((c) => c.type === 'reasoning') as any[]
  expect(reasoning.map((c) => c.text).join('')).toBe('abcdefgh')
  expect(reasoning.filter((c) => c.thinkingBlock).map((c) => [c.text, c.thinkingBlock])).toEqual([
    ['', { type: 'thinking', thinking: 'abcdefgh', signature: 'sig' }],
    ['', { type: 'redacted_thinking', data: 'opaque' }],
  ])
})

test('the desktop stream is unchanged: no thinking block chunks when the engine runs the tools', async () => {
  responses.queue = [response([{ thinking: 'abcdefgh', signature: 'sig' }, { redacted: 'opaque' }, { text: 'hi' }], 'end_turn')]
  const engine = new Anthropic({ apiKey: '123' })
  const chunks: LlmChunk[] = []
  for await (const chunk of engine.generate(engine.buildModel('claude-sonnet-5'), [new Message('system', 's'), new Message('user', 'u')])) {
    chunks.push(chunk)
  }
  const reasoning = chunks.filter((c) => c.type === 'reasoning') as any[]
  expect(reasoning.map((c) => c.text)).toEqual(['abcd', 'efgh'])
  expect(reasoning.some((c) => c.thinkingBlock)).toBe(false)
})

test('desktop history replay is unchanged without toolExecution external', () => {
  const engine = new Anthropic({ apiKey: '123' })
  const turn = new Message('assistant', 'final answer', undefined, [{ id: 'toolu_1', function: 'plugin1', args: {}, result: 'r1' }])
  const thread = [new Message('system', 's'), new Message('user', 'u'), turn, new Message('user', 'next')]
  const payload: any[] = engine.buildAnthropicPayload(engine.buildModel('claude-sonnet-5'), thread)
  expect(payload).toEqual([
    { role: 'user', content: [{ type: 'text', text: 'u' }] },
    { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_1', name: 'plugin1', input: {} }] },
    { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_1', content: 'r1' }] },
    { role: 'assistant', content: 'final answer' },
    { role: 'user', content: [{ type: 'text', text: 'next' }] },
  ])
})

test('a single turn leaves out empty text', () => {
  const engine = new Anthropic({ apiKey: '123' })
  const turn = new Message('assistant', '', undefined, [{ id: 'toolu_1', function: 'plugin1', args: {}, result: 'r1' }])
  turn.thinkingBlocks = [{ type: 'thinking', thinking: 't', signature: 's' }]
  const payload: any[] = engine.buildAnthropicPayload(engine.buildModel('claude-sonnet-5'), [new Message('system', 's'), new Message('user', 'u'), turn], { toolExecution: 'external' })
  // an empty text is left out rather than sent as an empty block
  expect(payload[1]).toEqual({ role: 'assistant', content: [
    { type: 'thinking', thinking: 't', signature: 's' },
    { type: 'tool_use', id: 'toolu_1', name: 'plugin1', input: {} },
  ] })
  expect(payload).toHaveLength(3)
})

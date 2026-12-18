
// OpenAI Responses API: caller-executed tools (toolExecution: 'external') and
// stateless replay (store:false, encrypted reasoning items re-sent verbatim,
// never previous_response_id), plus follow-ups that keep the caller's options

import { vi, beforeEach, expect, test, Mock } from 'vitest'
import { Plugin1, Plugin2 } from '../mocks/plugins'
import Message from '../../src/models/message'
import OpenAI from '../../src/providers/openai'
import * as _openai from 'openai'
import { LlmChunk, LlmReasoningItem } from '../../src/types/llm'

// every request answers with the next scripted response: streamed as events, or whole
const script = vi.hoisted(() => ({ responses: [] as any[][] }))

vi.mock('openai', async () => {
  const OpenAI = vi.fn((opts: any) => {
    OpenAI.prototype.apiKey = opts.apiKey
    OpenAI.prototype.baseURL = opts.baseURL
  })
  OpenAI.prototype.responses = {
    create: vi.fn((request: any) => {
      const output = script.responses.shift() ?? [message('done')]
      const id = `resp_${script.responses.length}`
      if (!request.stream) {
        return Promise.resolve({ id, output, usage: { input_tokens: 10, output_tokens: 5, input_tokens_details: { cached_tokens: 0 }, output_tokens_details: { reasoning_tokens: 0 } } })
      }
      return Promise.resolve({
        async * [Symbol.asyncIterator]() {
          yield { type: 'response.created', response: { id } }
          yield { type: 'response.in_progress', response: { id } }
          for (const item of output) {
            if (item.type === 'function_call') {
              yield { type: 'response.output_item.added', item: { ...item, arguments: '' } }
              yield { type: 'response.function_call_arguments.delta', item_id: item.id, delta: item.arguments }
              yield { type: 'response.function_call_arguments.done', item_id: item.id, name: item.name, arguments: item.arguments }
            } else {
              const { stripSummary, ...whole } = item
              yield { type: 'response.output_item.added', item: { ...whole, ...(item.type === 'message' ? { content: [] } : {}), ...(item.type === 'reasoning' ? { summary: [] } : {}) } }
              if (item.type === 'message') {
                yield { type: 'response.output_text.delta', delta: item.content[0].text }
              }
              // reasoning text streams as summary parts and deltas
              for (const [index, part] of (item.type === 'reasoning' ? item.summary ?? [] : []).entries()) {
                yield { type: 'response.reasoning_summary_part.added', item_id: item.id, summary_index: index, part: { type: 'summary_text', text: '' } }
                yield { type: 'response.reasoning_summary_text.delta', item_id: item.id, summary_index: index, delta: part.text }
              }
              // some responses close the item without its summary
              yield { type: 'response.output_item.done', item: stripSummary ? { ...whole, summary: [] } : whole }
              continue
            }
            yield { type: 'response.output_item.done', item }
          }
          yield { type: 'response.completed', response: { id, usage: { input_tokens: 10, output_tokens: 5, input_tokens_details: { cached_tokens: 0 }, output_tokens_details: { reasoning_tokens: 0 } } } }
        },
        controller: { abort: vi.fn() },
      })
    }),
  }
  OpenAI.prototype.chat = { completions: { create: vi.fn() } }
  OpenAI.prototype.models = { list: vi.fn() }
  return { default: OpenAI }
})

const reasoning = (n: number): LlmReasoningItem => ({ type: 'reasoning', id: `rs_${n}`, summary: [{ type: 'summary_text', text: `thought ${n}` }], encrypted_content: `enc_${n}` })
const message = (text: string) => ({ type: 'message', id: `msg_${text.length}`, role: 'assistant', status: 'completed', content: [{ type: 'output_text', text, annotations: [] }] })
const call = (n: number, name: string, args: string) => ({ type: 'function_call', id: `fc_${n}`, call_id: `call_${n}`, name, arguments: args, status: 'completed' })

// a turn that thinks, says something, then calls two tools in parallel
const toolTurn = () => [reasoning(1), message('Checking'), call(1, 'plugin1', '{}'), call(2, 'plugin2', '{"param1":"a","param2":["b"]}')]

const create = () => _openai.default.prototype.responses.create as Mock
const request = (n: number) => create().mock.calls[n][0]

const collect = async (engine: OpenAI, model: string, thread: Message[], opts: any): Promise<LlmChunk[]> => {
  const chunks: LlmChunk[] = []
  for await (const chunk of engine.generate(engine.buildModel(model), thread, opts)) {
    chunks.push(chunk)
  }
  return chunks
}

const thread = () => [new Message('system', 'instructions'), new Message('user', 'prompt')]

const engine = () => {
  const openai = new OpenAI({ apiKey: '123' })
  openai.addPlugin(new Plugin1())
  openai.addPlugin(new Plugin2())
  return openai
}

beforeEach(() => {
  vi.clearAllMocks()
  script.responses = []
  Plugin1.prototype.execute = vi.fn(async () => 'result1')
  Plugin2.prototype.execute = vi.fn(async () => 'result2')
})

//
// caller-executed tools on the Responses API, for the models that need it
//

test.each(['gpt-5.6-sol', 'gpt-6.2-sol', 'gpt-5.3-codex', 'o3-pro'])('%s hands every call to the caller and runs none', async (model) => {
  script.responses = [toolTurn()]
  const chunks = await collect(engine(), model, thread(), { toolExecution: 'external', usage: true })

  // one request, stateless, no tool run
  expect(create()).toHaveBeenCalledTimes(1)
  expect(request(0)).toMatchObject({ model, store: false, include: ['reasoning.encrypted_content'], stream: true })
  expect(request(0)).not.toHaveProperty('previous_response_id')
  expect(Plugin1.prototype.execute).not.toHaveBeenCalled()
  expect(Plugin2.prototype.execute).not.toHaveBeenCalled()

  // the text, the reasoning item to keep, then every call with complete arguments, keyed by call_id
  expect(chunks.filter((c) => c.type === 'content' && c.text).map((c: any) => c.text)).toEqual(['Checking'])
  expect(chunks.filter((c: any) => c.reasoningItem).map((c: any) => c.reasoningItem)).toEqual([reasoning(1)])
  const requested = chunks.filter((c: any) => c.type === 'tool' && c.state === 'requested') as any[]
  expect(requested.map((c) => [c.id, c.name, c.call.params])).toEqual([
    ['call_1', 'plugin1', {}],
    ['call_2', 'plugin2', { param1: 'a', param2: ['b'] }],
  ])
  expect(chunks.some((c: any) => c.type === 'tool' && ['running', 'completed'].includes(c.state))).toBe(false)

  // ends like a final turn
  const tail = chunks.slice(chunks.indexOf(requested[1]) + 1)
  expect(tail.map((c) => c.type)).toEqual(['content', 'usage'])
  expect(tail[0]).toMatchObject({ text: '', done: true })
})

test('invalid JSON arguments are passed through raw', async () => {
  script.responses = [[call(1, 'plugin2', '{"param1":')]]
  const chunks = await collect(engine(), 'gpt-6.2-sol', thread(), { toolExecution: 'external' })
  const requested = chunks.find((c: any) => c.state === 'requested') as any
  expect(requested.call.params).toBe('{"param1":')
})

test('a final answer ends normally', async () => {
  script.responses = [[reasoning(1), message('All done')]]
  const chunks = await collect(engine(), 'gpt-6.2-sol', thread(), { toolExecution: 'external' })
  expect(chunks.some((c: any) => c.state === 'requested')).toBe(false)
  expect(chunks.filter((c) => c.type === 'content').map((c: any) => [c.text, c.done])).toEqual([['All done', false], ['', true]])
})

test('the caller replays the turn: reasoning verbatim, text, calls and results, no previous_response_id', async () => {
  const turn = new Message('assistant', 'Checking', undefined, [
    { id: 'call_1', function: 'plugin1', args: {}, result: 'result1' },
    { id: 'call_2', function: 'plugin2', args: { param1: 'a' }, result: { ok: true } },
  ])
  turn.reasoningItems = [reasoning(1)]
  await collect(engine(), 'gpt-6.2-sol', [...thread(), turn], { toolExecution: 'external', responseId: 'resp_ignored' })

  expect(request(0)).not.toHaveProperty('previous_response_id')
  expect(request(0).instructions).toBe('instructions')
  expect(request(0).input).toEqual([
    { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'prompt' }] },
    reasoning(1),
    { role: 'assistant', content: 'Checking' },
    { type: 'function_call', call_id: 'call_1', name: 'plugin1', arguments: '{}' },
    { type: 'function_call', call_id: 'call_2', name: 'plugin2', arguments: '{"param1":"a"}' },
    { type: 'function_call_output', call_id: 'call_1', output: 'result1' },
    { type: 'function_call_output', call_id: 'call_2', output: '{"ok":true}' },
  ])
})

//
// the desktop: engine-run tools, stateless when asked
//

test('stateless tool rounds re-send the whole input with the round output, never previous_response_id', async () => {
  script.responses = [toolTurn(), [reasoning(2), message('Answer')]]
  const chunks = await collect(engine(), 'gpt-6.2-sol', thread(), { responsesStateless: true, responseId: 'resp_previous' })

  expect(Plugin1.prototype.execute).toHaveBeenCalled()
  expect(Plugin2.prototype.execute).toHaveBeenCalled()
  expect(create()).toHaveBeenCalledTimes(2)
  for (const n of [0, 1]) {
    expect(request(n)).toMatchObject({ store: false, include: ['reasoning.encrypted_content'] })
    expect(request(n)).not.toHaveProperty('previous_response_id')
  }
  expect(request(1).input).toEqual([
    { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'prompt' }] },
    reasoning(1),
    { role: 'assistant', content: 'Checking' },
    { type: 'function_call', call_id: 'call_1', name: 'plugin1', arguments: '{}' },
    { type: 'function_call', call_id: 'call_2', name: 'plugin2', arguments: '{"param1":"a","param2":["b"]}' },
    { type: 'function_call_output', call_id: 'call_1', output: 'result1' },
    { type: 'function_call_output', call_id: 'call_2', output: 'result2' },
  ])
  expect(request(1).tools).toHaveLength(2)

  // both rounds' reasoning items come back to be kept on the message
  expect(chunks.filter((c: any) => c.reasoningItem).map((c: any) => c.reasoningItem.id)).toEqual(['rs_1', 'rs_2'])
})

test('stateless complete() tool rounds re-send the whole input too', async () => {
  script.responses = [toolTurn(), [message('Answer')]]
  const response = await engine().complete('gpt-6.2-sol', thread(), { responsesStateless: true })
  expect(response.content).toBe('CheckingAnswer')
  expect(request(1)).not.toHaveProperty('previous_response_id')
  expect(request(1)).toMatchObject({ store: false, stream: false })
  expect(request(1).input.map((i: any) => i.type ?? i.role)).toEqual(['message', 'reasoning', 'assistant', 'function_call', 'function_call', 'function_call_output', 'function_call_output'])
})

test('a stateless desktop history replays its reasoning items before the turn', async () => {
  const turn = new Message('assistant', 'Final answer', undefined, [{ id: 'call_1', function: 'plugin1', args: {}, result: 'result1' }])
  turn.reasoningItems = [reasoning(1), reasoning(2)]
  await collect(engine(), 'gpt-6.2-sol', [...thread(), turn, new Message('user', 'next')], { responsesStateless: true })
  expect(request(0).input.map((i: any) => i.id ?? i.type ?? i.role)).toEqual(['message', 'rs_1', 'rs_2', 'assistant', 'function_call', 'function_call_output', 'message'])
})

test('a user store:false in customOpts goes stateless: the bug where every tool round failed', async () => {
  script.responses = [toolTurn(), [message('Answer')]]
  await collect(engine(), 'gpt-6.2-sol', thread(), { customOpts: { store: false } })
  expect(request(1)).toMatchObject({ store: false })
  expect(request(1)).not.toHaveProperty('previous_response_id')
  expect(request(1).input).toContainEqual(reasoning(1))
})

//
// default: unchanged, but a follow-up keeps every option of the first request
//

test('by default rounds chain on previous_response_id and keep the caller options', async () => {
  script.responses = [toolTurn(), [message('Answer')]]
  const chunks = await collect(engine(), 'gpt-4.1', thread(), {
    useResponsesApi: true, temperature: 0.3, maxTokens: 500, serviceTier: 'flex', customOpts: { metadata: { run: 'r1' } },
  })

  expect(request(0)).not.toHaveProperty('store')
  expect(request(0)).not.toHaveProperty('include')
  expect(request(1)).toMatchObject({
    previous_response_id: 'resp_1',
    instructions: 'instructions',
    temperature: 0.3,
    max_output_tokens: 500,
    service_tier: 'flex',
    metadata: { run: 'r1' },
    input: [
      { type: 'function_call_output', call_id: 'call_1', output: 'result1' },
      { type: 'function_call_output', call_id: 'call_2', output: 'result2' },
    ],
  })
  expect(request(1)).not.toHaveProperty('store')
  expect(chunks.some((c: any) => c.reasoningItem)).toBe(false)
})

test('by default a desktop history never sends reasoning items', async () => {
  const turn = new Message('assistant', 'Final answer')
  turn.reasoningItems = [reasoning(1)]
  await collect(engine(), 'gpt-6.2-sol', [...thread(), turn, new Message('user', 'next')], {})
  expect(JSON.stringify(request(0).input)).not.toContain('rs_1')
})

test('chat completions never sends reasoning items', () => {
  const openai = engine()
  const turn = new Message('assistant', 'Checking', undefined, [{ id: 'call_1', function: 'plugin1', args: {}, result: 'result1' }])
  turn.reasoningItems = [reasoning(1)]
  const payload = openai.buildPayload(openai.buildModel('gpt-4.1'), [...thread(), turn], { toolExecution: 'external' })
  expect(JSON.stringify(payload)).not.toContain('reasoning_items')
  expect(JSON.stringify(payload)).not.toContain('enc_1')
})

//
// reasoning text on the Responses API (it only streams with reasoning.summary set)
//

test('the default path never asks for summaries: unverified OpenAI orgs would be refused', async () => {
  script.responses = [[reasoning(1), message('ok')], [message('ok')]]
  await collect(engine(), 'gpt-6.2-sol', thread(), { reasoningEffort: 'high' })
  expect(request(0).reasoning).toEqual({ effort: 'high' })
  await collect(engine(), 'gpt-6.2-sol', thread(), {})
  expect(request(1)).not.toHaveProperty('reasoning')
})

test('a stateless caller gets summaries with the effort it asked for', async () => {
  script.responses = [[reasoning(1), message('ok')], [message('ok')], [message('ok')]]
  await collect(engine(), 'gpt-6.2-sol', thread(), { toolExecution: 'external', reasoningEffort: 'high' })
  expect(request(0).reasoning).toEqual({ effort: 'high', summary: 'auto' })
  await collect(engine(), 'gpt-6.2-sol', thread(), { responsesStateless: true })
  expect(request(1).reasoning).toEqual({ summary: 'auto' })
  // and can still turn them off
  await collect(engine(), 'gpt-6.2-sol', thread(), { responsesStateless: true, customOpts: { reasoning: { summary: null } } })
  expect(request(2).reasoning).toEqual({ summary: null })
})

test('any caller can opt in through customOpts', async () => {
  script.responses = [[message('ok')]]
  await collect(engine(), 'gpt-6.2-sol', thread(), { customOpts: { reasoning: { summary: 'auto' } } })
  expect(request(0).reasoning).toEqual({ summary: 'auto' })
})

test('reasoning text streams as reasoning chunks, before the answer', async () => {
  const twoParts: LlmReasoningItem = { type: 'reasoning', id: 'rs_9', summary: [{ type: 'summary_text', text: 'first' }, { type: 'summary_text', text: 'second' }], encrypted_content: 'enc' }
  script.responses = [[twoParts, message('Answer')]]
  const chunks = await collect(engine(), 'gpt-6.2-sol', thread(), { responsesStateless: true })
  const text = chunks.filter((c) => c.type === 'reasoning' && (c as any).text).map((c: any) => c.text).join('')
  expect(text).toBe('first\n\nsecond')
  const firstReasoning = chunks.findIndex((c) => c.type === 'reasoning' && (c as any).text)
  const firstContent = chunks.findIndex((c) => c.type === 'content' && (c as any).text)
  expect(firstReasoning).toBeLessThan(firstContent)
})

test('a reasoning item closed without its summary gets it from the streamed text, for replay', async () => {
  script.responses = [[{ ...reasoning(1), stripSummary: true }, message('ok')]]
  const chunks = await collect(engine(), 'gpt-6.2-sol', thread(), { toolExecution: 'external' })
  const item = (chunks.find((c: any) => c.reasoningItem) as any).reasoningItem
  expect(item.summary).toEqual([{ type: 'summary_text', text: 'thought 1' }])
  expect(item).not.toHaveProperty('stripSummary')
})

test('a reasoning item with no summary at all still carries an empty one', async () => {
  script.responses = [[{ type: 'reasoning', id: 'rs_0', encrypted_content: 'enc' }, message('ok')]]
  const chunks = await collect(engine(), 'gpt-6.2-sol', thread(), { toolExecution: 'external' })
  expect((chunks.find((c: any) => c.reasoningItem) as any).reasoningItem.summary).toEqual([])
})

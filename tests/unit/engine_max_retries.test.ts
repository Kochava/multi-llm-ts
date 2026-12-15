
// EngineCreateOpts.maxRetries reaches the SDK clients, so a caller that handles 429s itself
// (the server sidecar sets 0) sees the status instead of the SDK retrying it silently.
// Unset, every SDK keeps its own default.

import { beforeEach, expect, test, vi } from 'vitest'

const ctor = vi.hoisted(() => ({ openai: [] as any[], azure: [] as any[], anthropic: [] as any[], mistral: [] as any[] }))

vi.mock('openai', () => {
  const OpenAI = vi.fn(function (this: any, opts: any) { ctor.openai.push(opts) })
  const AzureOpenAI = vi.fn(function (this: any, opts: any) { ctor.azure.push(opts) })
  return { default: OpenAI, AzureOpenAI }
})
vi.mock('@anthropic-ai/sdk', () => ({ default: vi.fn(function (this: any, opts: any) { ctor.anthropic.push(opts) }) }))
vi.mock('@mistralai/mistralai', () => ({ Mistral: vi.fn(function (this: any, opts: any) { ctor.mistral.push(opts) }) }))

import OpenAIEngine from '../../src/providers/openai'
import Azure from '../../src/providers/azure'
import Anthropic from '../../src/providers/anthropic'
import MistralAI from '../../src/providers/mistralai'
import DeepSeek from '../../src/providers/deepseek'

beforeEach(() => {
  ctor.openai = []; ctor.azure = []; ctor.anthropic = []; ctor.mistral = []
})

test('unset: no SDK gets a maxRetries, so each keeps its default', () => {
  new OpenAIEngine({ apiKey: 'k' })
  new Azure({ apiKey: 'k', baseURL: 'https://azure' })
  new Anthropic({ apiKey: 'k' })
  new MistralAI({ apiKey: 'k' })
  expect(ctor.openai[0]).not.toHaveProperty('maxRetries')
  expect(ctor.azure[0]).not.toHaveProperty('maxRetries')
  expect(ctor.anthropic[0]).not.toHaveProperty('maxRetries')
  expect(ctor.mistral[0]).not.toHaveProperty('retryConfig')
})

test('set: OpenAI, Azure and Anthropic get it, 0 included', () => {
  new OpenAIEngine({ apiKey: 'k', maxRetries: 0 })
  new Azure({ apiKey: 'k', baseURL: 'https://azure', maxRetries: 3 })
  new Anthropic({ apiKey: 'k', maxRetries: 0 })
  expect(ctor.openai[0]).toMatchObject({ maxRetries: 0 })
  expect(ctor.azure[0]).toMatchObject({ maxRetries: 3 })
  expect(ctor.anthropic[0]).toMatchObject({ maxRetries: 0 })
})

test('OpenAI-compatible engines inherit it', () => {
  new DeepSeek({ apiKey: 'k', maxRetries: 1 })
  expect(ctor.openai[0]).toMatchObject({ maxRetries: 1 })
})

test('client options win over the engine config for OpenAI', () => {
  new OpenAIEngine({ apiKey: 'k', maxRetries: 4 }, { maxRetries: 0 })
  expect(ctor.openai[0]).toMatchObject({ maxRetries: 0 })
})

test('Mistral: 0 turns its retries off; another count keeps its backoff', () => {
  new MistralAI({ apiKey: 'k', maxRetries: 0 })
  new MistralAI({ apiKey: 'k', maxRetries: 2 })
  expect(ctor.mistral[0]).toMatchObject({ retryConfig: { strategy: 'none' } })
  expect(ctor.mistral[1]).not.toHaveProperty('retryConfig')
})

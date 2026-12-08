# Caller-Executed Tools

Let the caller run the tools the model asks for, instead of the engine.

## Overview

By default, `generate()` runs every tool call the model makes, sends the results back and keeps streaming until the model answers. With `toolExecution: 'external'`, it stops at the first tool round instead:

- the turn's text and reasoning stream as usual
- one `tool` chunk with `state: 'requested'` is emitted for **each** call the model made, including parallel calls, with complete arguments
- the generation ends with a `content` chunk with `done: true` (and a `usage` chunk when `usage` is requested)
- no tool runs and no follow-up request is made

This is for callers that run tools themselves, for example a server runner that checkpoints each step, applies its own policy, or calls tools on behalf of a user.

## Basic Usage

Tools are still declared to the model the usual way, with plugins or a [Tool Execution Delegate](/guide/tool-delegate). Only their execution moves to the caller.

```typescript
import { igniteModel, Message, LlmToolCall } from 'multi-llm-ts'

const model = igniteModel('anthropic', chatModel, config)
model.addPlugin(new WeatherPlugin())

const thread = [new Message('system', 'You are helpful'), new Message('user', 'Weather in Paris?')]

let text = ''
const toolCalls: LlmToolCall[] = []
for await (const chunk of model.generate(thread, { toolExecution: 'external' })) {
  if (chunk.type === 'content') text += chunk.text
  if (chunk.type === 'tool' && chunk.state === 'requested') {
    toolCalls.push({
      id: chunk.id,
      function: chunk.name,
      args: chunk.call!.params,
      thoughtSignature: chunk.thoughtSignature,
      reasoningDetails: chunk.reasoningDetails,
      result: undefined,
    })
  }
}

// run the tools yourself
for (const call of toolCalls) {
  call.result = await runTool(call.function, call.args)
}

// send the turn and its results back in the next call
thread.push(new Message('assistant', text, undefined, toolCalls))
for await (const chunk of model.generate(thread, { toolExecution: 'external' })) {
  // ... the model's answer, or another round of requested calls
}
```

## The Requested Chunk

```typescript
{
  type: 'tool',
  id: string,                 // the provider's call id, echo it back
  name: string,               // the tool name
  state: 'requested',
  status: string,             // the tool's preparation description
  call: { params: any, result: undefined },
  thoughtSignature?: string,  // Google: replay it with the call
  reasoningDetails?: any,     // OpenRouter: replay it with the call
  done: true
}
```

Arguments that are not valid JSON are passed through as the raw string.

## Replaying the Turn

Store the assistant turn as `Message('assistant', text, undefined, toolCalls)` with each `toolCalls[i].result` filled in. Each provider formats it as it expects: OpenAI and compatible providers (xAI, DeepSeek, Azure, OpenRouter...), Groq, Mistral, Anthropic and Google.

Keep any provider data the chunks carried (`thoughtSignature`, `reasoningDetails`) on the tool call, and treat it as opaque: send it back unchanged.

## Anthropic Extended Thinking

With extended thinking on, Anthropic requires a tool turn to be sent back with its thinking blocks and their signatures. Under `toolExecution: 'external'`, each thinking block is also emitted whole when it closes, on an empty `reasoning` chunk:

```typescript
{ type: 'reasoning', text: '', thinkingBlock: { type: 'thinking', thinking, signature } | { type: 'redacted_thinking', data }, done: false }
```

Collect them, in order, into the turn's `Message.thinkingBlocks`:

```typescript
const thinkingBlocks = []
for await (const chunk of model.generate(thread, { toolExecution: 'external' })) {
  if (chunk.type === 'reasoning' && chunk.thinkingBlock) thinkingBlocks.push(chunk.thinkingBlock)
  // ... text and requested calls as above
}
const turn = new Message('assistant', text, undefined, toolCalls)
turn.thinkingBlocks = thinkingBlocks
```

The turn then replays as `[thinking..., text, tool_use...]`, followed by one user message with all its `tool_result`s. Thinking blocks are only sent to Anthropic. Without `toolExecution: 'external'`, neither the stream nor the payload changes.

## OpenAI Responses API

Models routed to the Responses API (gpt-5.6 and later, o3-pro, codex) run stateless under `toolExecution: 'external'` (see [`responsesStateless`](/guide/generation-options#responsesstateless)):

- the requested chunks carry the `call_id` as `id`: echo it back on the tool call
- each reasoning item is emitted on an empty `reasoning` chunk (`chunk.reasoningItem`): keep them, in order, on the turn's `Message.reasoningItems`

```typescript
const reasoningItems = []
for await (const chunk of model.generate(thread, { toolExecution: 'external' })) {
  if (chunk.type === 'reasoning' && chunk.reasoningItem) reasoningItems.push(chunk.reasoningItem)
  // ... text and requested calls as above
}
const turn = new Message('assistant', text, undefined, toolCalls)
turn.reasoningItems = reasoningItems
```

The turn then replays as its reasoning items, its text, its `function_call`s and their `function_call_output`s, with `store: false` and no `previous_response_id`.

## Not Supported

These paths run tools in their own loop, so they refuse the option with an error instead of running tools:

- `complete()`: use `generate()`
- Ollama

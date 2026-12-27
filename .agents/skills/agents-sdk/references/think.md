# Think (Experimental)

*Creative Studio adapted this reference from Cloudflare's Agents SDK skill.*

Fetch https://developers.cloudflare.com/agents/harnesses/think/index.md for complete documentation.

`@cloudflare/think` — a higher-level chat agent class that handles the `streamText` loop, tool execution, and message persistence for you. You provide `getModel()` and `getSystemPrompt()`; Think handles the rest.

```bash
npm install @cloudflare/think @cloudflare/computer agents ai@^7 zod @ai-sdk/provider@^4
```

## Agent with a Custom Tool

Think uses AI SDK 7 tool definitions. This example returns fixed weather data
as a fixture for the `getTools()` hook.

```typescript
import { Think } from "@cloudflare/think";
import { routeAgentRequest } from "agents";
import { createAI } from "agents/models/ai-sdk";
import { tool } from "ai";
import { z } from "zod";

export class MyAgent extends Think<Env> {
  getModel() {
    return createAI({ binding: this.env.AI })("@cf/zai-org/glm-4.7-flash");
  }

  getSystemPrompt() {
    return "You are a helpful assistant.";
  }

  getTools() {
    return {
      getWeather: tool({
        description: "Get sample weather for a city",
        inputSchema: z.object({ city: z.string() }),
        execute: async ({ city }) => `72°F in ${city}`
      })
    };
  }
}

export default {
  async fetch(req: Request, env: Env) {
    return (await routeAgentRequest(req, env)) ?? new Response("Not found", { status: 404 });
  }
};
```

## Wrangler Config

```jsonc
{
  "compatibility_flags": ["nodejs_compat"],
  "durable_objects": {
    "bindings": [{ "name": "MyAgent", "class_name": "MyAgent" }]
  },
  "migrations": [{ "tag": "v1", "new_sqlite_classes": ["MyAgent"] }],
  "ai": { "binding": "AI" }
}
```

## Lifecycle Hooks

| Hook | When | Use for |
|------|------|---------|
| `configureSession()` | Agent starts | Set up memory, context providers |
| `beforeTurn(ctx)` | Once per turn before `streamText` | Return `TurnConfig` to override the model, tools or system prompt |
| `beforeStep(ctx)` | Before each model step | Run checks on every call, including calls after tool results |
| `onChunk(chunk)` | Each streaming chunk | Progress tracking |
| `onChatResponse(result)` | After LLM turn completes | Chaining, follow-up `saveMessages` |
| `onChatError(error)` | On LLM error | Error handling |

```typescript
async beforeTurn(ctx: TurnContext): Promise<TurnConfig> {
  if (ctx.continuation) {
    return { model: cheaperModel };
  }
  return {};
}
```

## Sub-Agents

Inside an async parent method, await the child lookup and pass a `StreamCallback`
to `chat`. Each `onEvent` receives a JSON-serialized `UIMessageChunk`.
If the stream stalls, a scheduled continuation can take over. In that case
`chat()` resolves after `onInterrupted` and the parent reports recovery.
Only `onDone` makes the collected chunks available to the caller.

```typescript
const child = await this.subAgent(SpecialistAgent, "specialist-1");
const chunks: string[] = [];
let result: string[] | { status: "recovering" } | undefined;
await child.chat("Analyze this data...", {
  onStart() {},
  onEvent(json) {
    chunks.push(json);
  },
  onDone() {
    result = chunks;
  },
  onInterrupted() {
    result = { status: "recovering" };
  },
  onError(message) {
    throw new Error(message);
  }
});
if (result === undefined) throw new Error("Missing child stream outcome");
return result;
```

## Client

Install `react` and `@ai-sdk/react@^4` for the React client. Think provides its own `useAgentChat` hook.

```tsx
import { useAgent } from "agents/react";
import { useAgentChat } from "@cloudflare/think/react";

const agent = useAgent({ agent: "MyAgent", name: "session-1" });
const { messages, sendMessage, status } = useAgentChat({ agent });
```

## Think vs AIChatAgent

| | Think | AIChatAgent |
|-|-------|-------------|
| `streamText` loop | Built-in | You write it |
| Tool execution | Automatic | You wire it |
| Customization | Override hooks | Full control in `onChatMessage` |
| Built-in tools | Workspace, execute, browser | None |

The Think API is experimental and may change. This example requires only `nodejs_compat`.

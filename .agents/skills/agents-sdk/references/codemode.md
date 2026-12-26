# Codemode (Experimental)

*Creative Studio adapted this reference from Cloudflare's Agents SDK skill.*

Fetch https://developers.cloudflare.com/agents/tools/codemode/api-reference/index.md for complete documentation.

Codemode lets LLMs write and execute code that orchestrates your tools, instead of calling them one at a time. The LLM gets a single "write code" tool; generated JavaScript runs in an isolated Worker sandbox.

## When to Use

| Scenario | Use Codemode? |
|----------|---------------|
| Single tool call | No — standard tool calling is simpler |
| Chained tool calls with logic | Yes |
| Conditional logic across tools | Yes |
| MCP multi-server workflows | Yes |
| Simple Q&A chat | No |

## Setup

### Wrangler Config

Set a current `compatibility_date` in Wrangler for Worker Loaders.

```jsonc
{
  "ai": { "binding": "AI" },
  "worker_loaders": [{ "binding": "LOADER" }],
  "compatibility_flags": ["nodejs_compat"],
  "durable_objects": {
    "bindings": [{ "name": "MyAgent", "class_name": "MyAgent" }]
  },
  "migrations": [{ "tag": "v1", "new_sqlite_classes": ["MyAgent"] }]
}
```

### Install

```bash
npm install agents @cloudflare/ai-chat @cloudflare/codemode ai@^7 zod
```

## Usage

Connect a chat client to `MyAgent` using the [chat agent setup](https://developers.cloudflare.com/agents/agent-class/communication-channels/chat/chat-agents/index.md).
`AIChatAgent` invokes `onChatMessage` with the persisted message history available on `this.messages`.
This example gives Code Mode two tools that convert temperatures.

```typescript
import { AIChatAgent } from "@cloudflare/ai-chat";
import { createCodeTool } from "@cloudflare/codemode/ai";
import { DynamicWorkerExecutor } from "@cloudflare/codemode";
import { routeAgentRequest } from "agents";
import { createAI } from "agents/models/ai-sdk";
import { convertToModelMessages, stepCountIs, streamText, tool } from "ai";
import { z } from "zod";

const tools = {
  toCelsius: tool({
    description: "Convert Fahrenheit to Celsius",
    inputSchema: z.object({ fahrenheit: z.number() }),
    execute: async ({ fahrenheit }) => (fahrenheit - 32) * 5 / 9
  }),
  toFahrenheit: tool({
    description: "Convert Celsius to Fahrenheit",
    inputSchema: z.object({ celsius: z.number() }),
    execute: async ({ celsius }) => celsius * 9 / 5 + 32
  })
};

export class MyAgent extends AIChatAgent<Env> {
  async onChatMessage(_onFinish: unknown, options?: { abortSignal?: AbortSignal }) {
    const ai = createAI({ binding: this.env.AI });
    const executor = new DynamicWorkerExecutor({
      loader: this.env.LOADER
    });

    const codemode = createCodeTool({ tools, executor });

    const result = streamText({
      abortSignal: options?.abortSignal,
      model: ai("@cf/zai-org/glm-4.7-flash"),
      system: "You are a helpful assistant.",
      messages: await convertToModelMessages(this.messages),
      tools: { codemode },
      stopWhen: stepCountIs(5)
    });

    return result.toUIMessageStreamResponse();
  }
}

export default {
  async fetch(request: Request, env: Env) {
    return (await routeAgentRequest(request, env)) ?? new Response("Not found", { status: 404 });
  }
};
```

## With MCP Tools

```typescript
const codemode = createCodeTool({
  tools: {
    ...myTools,
    ...this.mcp.getAITools()
  },
  executor
});
```

## How It Works

1. `createCodeTool` generates TypeScript type definitions from your tools
2. The LLM writes an async arrow function calling `codemode.toolName(args)`
3. Code runs in an isolated Worker sandbox via `DynamicWorkerExecutor`
4. Tool calls route back to the host via Workers RPC
5. External `fetch()` is blocked by default — sandbox can only call your tools

## Network Isolation

```typescript
const executor = new DynamicWorkerExecutor({
  loader: env.LOADER,
  globalOutbound: null           // default — fully isolated
  // globalOutbound: env.MY_SERVICE  // route through a Fetcher
});
```

## Limitations

- Experimental — API may change
- The stateless `createCodeTool()` excludes tools whose `needsApproval` is `true` or a function. Tools with `needsApproval: false` remain available. Use the [durable Code Mode runtime](https://developers.cloudflare.com/agents/tools/codemode/durable-runtime/index.md) with an AI SDK tool connector when execution needs to pause for approval.
- JavaScript execution only
- Requires `worker_loaders` binding

# Browse the Web (Experimental)

*Creative Studio adapted this reference from Cloudflare's Agents SDK skill.*

Fetch https://developers.cloudflare.com/agents/tools/browser/index.md for complete documentation.

CDP-powered browser tools that let agents scrape, screenshot, and interact with web pages. This example uses the legacy `createBrowserTools` helper. For new integrations, see `Browser` and `browserTool` in the Browser documentation above.

## Setup

```jsonc
// wrangler.jsonc
{
  "ai": { "binding": "AI" },
  "browser": { "binding": "BROWSER" },
  "worker_loaders": [{ "binding": "LOADER" }],
  "compatibility_flags": ["nodejs_compat"]
}
```

## Usage with AI SDK

Use the [chat agent setup](https://developers.cloudflare.com/agents/agent-class/communication-channels/chat/chat-agents/index.md) to configure the `MyAgent` binding, migration, and Worker route. Use a recent compatibility date for Worker Loaders.

```bash
npm install @cloudflare/codemode
```

```typescript
import { AIChatAgent } from "@cloudflare/ai-chat";
import { createBrowserTools } from "agents/browser/ai";
import { createAI } from "agents/models/ai-sdk";
import { convertToModelMessages, stepCountIs, streamText } from "ai";

// Export this when the Code Mode Vite plugin is not configured.
export { CodemodeRuntime } from "agents/browser";

export class MyAgent extends AIChatAgent<Env> {
  async onChatMessage(_onFinish: unknown, options?: { abortSignal?: AbortSignal }) {
    const ai = createAI({ binding: this.env.AI });
    const browserTools = createBrowserTools({
      ctx: this.ctx,
      browser: this.env.BROWSER,
      loader: this.env.LOADER
    });

    const result = streamText({
      abortSignal: options?.abortSignal,
      model: ai("@cf/zai-org/glm-4.7-flash"),
      messages: await convertToModelMessages(this.messages),
      tools: browserTools,
      stopWhen: stepCountIs(5)
    });
    return result.toUIMessageStreamResponse();
  }
}
```

## Available Tools

| Tool | Purpose |
|------|---------|
| `browser_execute` | Navigate to URL, execute JS, return results |
| `browser_markdown` | Read a page or HTML as Markdown |
| `browser_extract` | Extract structured data from a page |
| `browser_links` | List links on a page |
| `browser_scrape` | Extract elements by CSS selector |

The model writes JavaScript for `browser_execute`, which uses a fresh browser session by default. The four Quick Action tools are enabled by default when a Browser Run binding is present.

## When to Use

- Need a real browser (JS rendering, screenshots, interaction) → browser tools
- Just need HTML/API data → use `fetch()` instead (faster, cheaper)

For direct browser control, see the [Browser API](https://developers.cloudflare.com/agents/tools/browser/index.md).

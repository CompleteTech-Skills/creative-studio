# Voice (Experimental)

*Creative Studio adapted this reference from Cloudflare's Agents SDK skill.*

Fetch https://developers.cloudflare.com/agents/agent-class/communication-channels/voice/index.md for complete documentation.

`agents/voice` provides real-time speech-to-text and text-to-speech for agents over WebSocket.

```bash
npm install agents ai@^7
```

## Server

Declare `"ai": { "binding": "AI" }` in Wrangler for speech recognition, synthesis,
and the language model. Add a Durable Object binding and SQLite migration for
`VoiceAgent`, and forward its WebSocket requests with `routeAgentRequest`.

```typescript
import { Agent, routeAgentRequest } from "agents";
import { createAI } from "agents/models/ai-sdk";
import { withVoice, WorkersAIFluxSTT, WorkersAITTS, type VoiceTurnContext } from "agents/voice";
import { streamText } from "ai";

const VoiceAgentBase = withVoice(Agent);

export class VoiceAgent extends VoiceAgentBase<Env> {
  transcriber = new WorkersAIFluxSTT(this.env.AI);
  tts = new WorkersAITTS(this.env.AI);

  async onTurn(transcript: string, context: VoiceTurnContext) {
    const ai = createAI({ binding: this.env.AI });
    const result = streamText({
      model: ai("@cf/zai-org/glm-4.7-flash"),
      system: "You are a voice assistant. Keep responses concise.",
      messages: [
        ...context.messages.flatMap(({ role, content }) =>
          role === "user" || role === "assistant" ? [{ role, content }] : []
        ),
        { role: "user", content: transcript }
      ],
      abortSignal: context.signal
    });

    return result.textStream;
  }
}

export default {
  async fetch(request: Request, env: Env) {
    return (await routeAgentRequest(request, env)) ?? new Response("Not found", { status: 404 });
  }
};
```

## Lifecycle Hooks

| Hook | Purpose |
|------|---------|
| `onTurn(transcript, ctx)` | Handle transcribed speech (required) |
| `beforeCallStart(conn)` | Auth/validation before call starts |
| `onCallStart(conn)` | Call connected |
| `onCallEnd(conn)` | Call disconnected |
| `onInterrupt(conn)` | User interrupted agent speech |

## Client (React)

```tsx
import { useVoiceAgent } from "agents/voice/react";

function VoiceUI() {
  const { status, startCall, endCall } = useVoiceAgent({
    agent: "VoiceAgent",
    name: "session-1"
  });

  return <button onClick={status === "idle" ? startCall : endCall}>
    {status === "idle" ? "Start Call" : "End Call"}
  </button>;
}
```

## STT/TTS Providers

Workers AI (default), Deepgram, ElevenLabs — install the provider package and swap the `transcriber`/`tts` properties.

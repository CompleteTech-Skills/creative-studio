# Routing

*Creative Studio adapted this reference from Cloudflare's Agents SDK skill.*

Fetch https://developers.cloudflare.com/agents/agent-class/routing/index.md for complete documentation.

## Default URL Pattern

`/agents/{kebab-case-binding-name}/{instance-name}`

```typescript
import { routeAgentRequest } from "agents";

export default {
  async fetch(req: Request, env: Env) {
    return (await routeAgentRequest(req, env)) ?? new Response("Not found", { status: 404 });
  }
};
```

| Binding name | URL |
|--------------|-----|
| `Counter` | `/agents/counter/user-123` |
| `ChatRoom` | `/agents/chat-room/lobby` |
| `MyAgent` | `/agents/my-agent/default` |

Subpaths after the instance name (e.g. `/agents/my-agent/default/api/data`) route to `onRequest`.

## Custom Routing with `getAgentByName`

```typescript
import { getAgentByName, routeAgentRequest } from "agents";

export default {
  async fetch(req: Request, env: Env) {
    const url = new URL(req.url);
    if (url.pathname.startsWith("/api/")) {
      const agent = await getAgentByName(env.MyAgent, "singleton");
      return agent.fetch(req);
    }
    return (await routeAgentRequest(req, env)) ?? new Response("Not found", { status: 404 });
  }
};
```

## Options

```typescript
routeAgentRequest(req, env, {
  cors: true,
  prefix: "api/agents",
  locationHint: "enam",
  jurisdiction: "eu",
  props: { userId: "123" },
  onBeforeConnect: async (req) => { /* auth check */ },
  onBeforeRequest: async (req) => { /* auth check */ }
});
```

`props` are delivered to `onStart(props)` on first access.

## Client Side

A custom `basePath` replaces the generated route. Include the Worker prefix, the kebab-case binding name and the instance name. The client appends `path` to reach `/api/agents/my-agent/instance-1/custom-subpath`.

```tsx
useAgent({
  agent: "MyAgent",
  name: "instance-1",
  host: "https://my-worker.workers.dev",
  basePath: "api/agents/my-agent/instance-1",
  path: "custom-subpath"
});
```

## Common Mistakes

- Wrangler’s binding `name` determines the URL. A binding named `MyAgent` maps to `my-agent` even if its `class_name` is `Counter`.
- For "Namespace not found", check that the route matches a binding in the Worker environment.
- If `sendIdentityOnConnect: false`, the `ready` promise on the client may never resolve — use state sync instead

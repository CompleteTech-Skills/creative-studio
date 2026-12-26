# Configuration

*Creative Studio adapted this reference from Cloudflare's Agents SDK skill.*

See [Wrangler configuration](https://developers.cloudflare.com/workers/wrangler/configuration/index.md) and [Workers AI binding setup](https://developers.cloudflare.com/workers-ai/configuration/bindings/index.md).

## Wrangler Config (`wrangler.jsonc`)

```jsonc
{
  "name": "my-agent",
  "main": "src/index.ts",
  "compatibility_date": "2025-01-28",
  "compatibility_flags": ["nodejs_compat"],
  "durable_objects": {
    "bindings": [
      { "name": "MyAgent", "class_name": "MyAgent" },
      { "name": "ChatAgent", "class_name": "ChatAgent" }
    ]
  },
  "migrations": [
    { "tag": "v1", "new_sqlite_classes": ["MyAgent", "ChatAgent"] }
  ],
  "ai": { "binding": "AI" },
  "assets": {
    "directory": "./dist/client",
    "binding": "ASSETS",
    "not_found_handling": "single-page-application",
    "run_worker_first": true
  }
}
```

## Key Rules

- Every agent class needs a DO binding AND a `new_sqlite_classes` migration entry
- `nodejs_compat` is required
- Never edit old migrations — add a new tag (e.g. `v2`) for new classes
- Do NOT enable `experimentalDecorators` in tsconfig — it breaks `@callable`
- Declare the Workers AI binding in `wrangler.jsonc` as shown above. Set `"remote": true` in the `ai` object to explicitly enable remote inference during `wrangler dev`.
- Use `wrangler secret put` for secrets, never hardcode them

## Vite Setup

```typescript
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { cloudflare } from "@cloudflare/vite-plugin";
import { agents } from "agents/vite";

export default defineConfig({
  plugins: [react(), cloudflare(), agents()]
});
```

## Type Generation

```bash
npx wrangler types
```

By default, Wrangler writes the typed `Env` bindings to `worker-configuration.d.ts` at the project root. Regenerate after changing `wrangler.jsonc`.

## tsconfig

Extend the agents tsconfig for correct settings:

```jsonc
{
  "extends": ["agents/tsconfig"],
  "include": ["worker-configuration.d.ts", "src/**/*.ts", "src/**/*.tsx"],
  "compilerOptions": { "paths": { "~/*": ["./src/*"] } }
}
```

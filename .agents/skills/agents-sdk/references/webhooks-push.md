# Webhooks & Push Notifications

*Creative Studio adapted this reference from Cloudflare's Agents SDK skill.*

## Webhooks

Fetch https://developers.cloudflare.com/agents/agent-class/communication-channels/webhooks/index.md for complete documentation.

Verify the delivery in the Worker before looking up the agent. This example
expects a provider whose signed JSON includes a URL-safe `entityId`. Bind
`WebhookAgent` as a SQLite Durable Object and configure `WEBHOOK_SECRET` as a
Worker secret. Supply `verifyWebhook` and `processWebhook` in `./webhook-provider`.
The verifier must use the provider's signing rules over the original bytes and
headers, including any required timestamp checks. The processor should deduplicate
deliveries by provider event ID before performing side effects.

```typescript
import { Agent, getAgentByName } from "agents";
import { processWebhook, verifyWebhook } from "./webhook-provider";

type WebhookEvent = { entityId: string } & Record<string, unknown>;

function isWebhookEvent(payload: unknown): payload is WebhookEvent {
  return !!payload && typeof payload === "object" && "entityId" in payload &&
    typeof payload.entityId === "string" && payload.entityId.length > 0;
}

export default {
  async fetch(request: Request, env: Env) {
    const url = new URL(request.url);
    const route = /^\/webhooks\/([A-Za-z0-9_-]+)$/.exec(url.pathname);
    if (!route) return new Response("Not found", { status: 404 });
    if (request.method !== "POST") {
      return new Response("Method not allowed", { status: 405, headers: { Allow: "POST" } });
    }

    const rawBody = await request.arrayBuffer();
    if (!(await verifyWebhook(rawBody, request.headers, env.WEBHOOK_SECRET))) {
      return new Response("Unauthorized", { status: 401 });
    }

    let payload: unknown;
    try {
      payload = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(rawBody));
    } catch {
      return new Response("Invalid JSON", { status: 400 });
    }
    if (!isWebhookEvent(payload)) {
      return new Response("Invalid entity ID", { status: 400 });
    }
    if (payload.entityId !== route[1]) {
      return new Response("Entity ID mismatch", { status: 403 });
    }

    const agent = await getAgentByName(env.WebhookAgent, payload.entityId);
    await agent.enqueueWebhook(payload);
    return new Response("Accepted", { status: 202 });
  }
};

export class WebhookAgent extends Agent<Env> {
  // The Worker calls this over Durable Object RPC after verification.
  async enqueueWebhook(payload: WebhookEvent) {
    await this.queue("processWebhook", payload);
  }

  async processWebhook(payload: WebhookEvent) {
    await processWebhook(payload);
  }
}
```

The queue write completes before the Worker acknowledges the delivery. The
queue runs the event processor separately. Keep the enqueue method off the
client-callable and public HTTP surfaces.

## Push Notifications

Fetch https://developers.cloudflare.com/agents/agent-class/communication-channels/webhooks/push-notifications/index.md for complete documentation.

Store endpoints and keys in the agent's server-only SQLite. Agent state is
synchronized to connected clients. Keep any UI status in state separate from
the subscription records.

```bash
npm install web-push
npm install -D @types/web-push
```

Call `registerSubscription` over Durable Object RPC from a Worker route that
authenticates the user and authorizes the device registration. Derive `userId`
from that authenticated session and accept HTTPS endpoints from trusted push
services. Use the same trusted user ID when scheduling `sendReminder` for that user.

```typescript
import { Agent } from "agents";
import webpush, { type PushSubscription } from "web-push";

export class NotifyAgent extends Agent<Env> {
  onStart() {
    this.sql`CREATE TABLE IF NOT EXISTS push_subscriptions (
      user_id TEXT NOT NULL,
      endpoint TEXT NOT NULL,
      subscription TEXT NOT NULL,
      PRIMARY KEY (user_id, endpoint)
    )`;
  }

  async registerSubscription(userId: string, subscription: PushSubscription) {
    this.sql`INSERT INTO push_subscriptions (user_id, endpoint, subscription)
      VALUES (${userId}, ${subscription.endpoint}, ${JSON.stringify(subscription)})
      ON CONFLICT (user_id, endpoint) DO UPDATE SET subscription = excluded.subscription`;
  }

  async sendReminder(payload: { userId: string; message: string }) {
    const subscriptions = this.sql<{ endpoint: string; subscription: string }>`
      SELECT endpoint, subscription FROM push_subscriptions WHERE user_id = ${payload.userId}`;
    for (const row of subscriptions) {
      const subscription: PushSubscription = JSON.parse(row.subscription);
      try {
        await webpush.sendNotification(subscription, JSON.stringify({
          title: "Reminder",
          body: payload.message
        }), {
          vapidDetails: {
            subject: this.env.VAPID_SUBJECT,
            publicKey: this.env.VAPID_PUBLIC_KEY,
            privateKey: this.env.VAPID_PRIVATE_KEY
          }
        });
      } catch (error) {
        if (!(error instanceof webpush.WebPushError) ||
            (error.statusCode !== 404 && error.statusCode !== 410)) throw error;
        this.sql`DELETE FROM push_subscriptions WHERE user_id = ${payload.userId}
          AND endpoint = ${row.endpoint} AND subscription = ${row.subscription}`;
      }
    }
  }
}
```

Enable `nodejs_compat` in Wrangler. Generate the VAPID keys with
`npx web-push generate-vapid-keys` and store the private key as a Worker secret.
Set `VAPID_SUBJECT` to your application contact URI.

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

Use one shared SQLite Durable Object for all users. In every Worker route,
use `const notify = await getAgentByName(env.NotifyAgent, "push")` from
`agents` for registration, logout and scheduling. Separate per-user objects
cannot enforce unique endpoint ownership.

- Authenticate the session and derive `userId` on the server. Allow only HTTPS
  endpoints from trusted push services. Verify control of the subscription
  (for example, with a one-time push challenge bound to the session) before
  calling `await notify.registerSubscription(userId, subscription)` over RPC.
  Repeat verification on account changes. The upsert transfers ownership and
  replaces the keys in one statement.
- On logout, call `await notify.unregisterSubscription(userId, endpoint)`
  for this browser before clearing the session. Also unsubscribe in the
  browser. The owner check protects a newer registration by another user.
- Schedule `sendReminder` with the trusted recipient ID. Keep these methods
  server-only. Pushes already submitted can arrive after logout, so use
  generic notification text and fetch private details after authentication.

This schema assumes a fresh store. If upgrading from a composite key, stop
old senders, retire the old subscriptions and require verified registration
in a fresh store. `CREATE TABLE IF NOT EXISTS` cannot change an existing key.

```typescript
import { Agent } from "agents";
import { sendNotification, WebPushError, type PushSubscription } from "web-push";

export class NotifyAgent extends Agent<Env> {
  onStart() {
    this.sql`CREATE TABLE IF NOT EXISTS push_subscriptions (
      user_id TEXT NOT NULL,
      endpoint TEXT NOT NULL PRIMARY KEY,
      subscription TEXT NOT NULL
    )`;
  }

  async registerSubscription(userId: string, subscription: PushSubscription) {
    this.sql`INSERT INTO push_subscriptions (user_id, endpoint, subscription)
      VALUES (${userId}, ${subscription.endpoint}, ${JSON.stringify(subscription)})
      ON CONFLICT (endpoint) DO UPDATE SET
        user_id = excluded.user_id, subscription = excluded.subscription`;
  }

  async unregisterSubscription(userId: string, endpoint: string) {
    this.sql`DELETE FROM push_subscriptions WHERE user_id = ${userId} AND endpoint = ${endpoint}`;
  }

  async sendReminder(payload: { userId: string; message: string }) {
    const endpoints = this.sql<{ endpoint: string }>`
      SELECT endpoint FROM push_subscriptions WHERE user_id = ${payload.userId}`;
    for (const { endpoint } of endpoints) {
      // Ownership or keys may have changed while awaiting the previous send.
      const [row] = this.sql<{ subscription: string }>`
        SELECT subscription FROM push_subscriptions
        WHERE user_id = ${payload.userId} AND endpoint = ${endpoint}`;
      if (!row) continue;
      const subscription: PushSubscription = JSON.parse(row.subscription);
      try {
        await sendNotification(subscription, JSON.stringify({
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
        if (!(error instanceof WebPushError) ||
            (error.statusCode !== 404 && error.statusCode !== 410)) throw error;
        this.sql`DELETE FROM push_subscriptions WHERE user_id = ${payload.userId}
          AND endpoint = ${endpoint} AND subscription = ${row.subscription}`;
      }
    }
  }
}
```

Enable `nodejs_compat` in Wrangler. Generate the VAPID keys with
`npx web-push generate-vapid-keys` and store the private key as a Worker secret.
Set `VAPID_SUBJECT` to your application contact URI.

"""Regression tests for the project-local Cloudflare Agents SDK skill."""

import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import unittest
from urllib.parse import quote


SKILL = Path(__file__).resolve().parents[1] / ".agents" / "skills" / "agents-sdk"
DOCS = "https://developers.cloudflare.com/"


def document(name):
    path = SKILL / name if name == "SKILL.md" else SKILL / "references" / name
    return path.read_text(encoding="utf-8")


def example(name, marker, language="typescript"):
    blocks = re.findall(rf"^```{language}\n(.*?)^```$", document(name), re.M | re.S)
    for block in blocks:
        if marker in block:
            return block
    raise AssertionError(f"Missing {language} example containing {marker!r} in {name}")


class AgentsSdkReferenceTests(unittest.TestCase):
    def test_stateless_code_mode_excludes_tools_requiring_approval(self):
        text = document("codemode.md")
        self.assertRegex(
            text, r"`createCodeTool\(\)` excludes tools whose `needsApproval` is `true` or a function"
        )
        self.assertIn(DOCS + "agents/tools/codemode/durable-runtime/index.md", text)

    def test_workers_ai_binding_is_declared_in_wrangler(self):
        name = "configuration.md"
        config = json.loads(example(name, '"ai"', language="jsonc"))
        self.assertEqual(config["ai"]["binding"], "AI")
        self.assertIn('`"remote": true` in the `ai` object', document(name))
        self.assertNotIn(".dev.vars", document(name))
        for name in (name, "SKILL.md"):
            with self.subTest(name=name):
                self.assertIn(DOCS + "workers-ai/configuration/bindings/index.md", document(name))
                self.assertNotIn("/runtime/operations/configuration/", document(name))

    def test_tsconfig_includes_default_wrangler_types(self):
        name = "configuration.md"
        self.assertEqual(example(name, "wrangler types", "bash").strip(), "npx wrangler types")
        self.assertIn("`worker-configuration.d.ts`", document(name))
        config = json.loads(example(name, '"include"', "jsonc"))
        self.assertIn("worker-configuration.d.ts", config["include"])

    def test_think_turn_and_step_timing(self):
        text = document("think.md")
        self.assertRegex(text, r"\| `beforeTurn\(ctx\)` \| Once per turn before `streamText` \|")
        self.assertRegex(text, r"\| `beforeStep\(ctx\)` \| Before each model step \| .*tool results")

    def test_think_experimental_api_uses_node_compatibility(self):
        config = json.loads(example("think.md", "compatibility_flags", "jsonc"))
        self.assertEqual(config["compatibility_flags"], ["nodejs_compat"])
        text = document("think.md")
        self.assertIn("Think (Experimental)", text)
        self.assertNotIn("`experimental`", text)

    def test_counter_binding_matches_the_routing_example(self):
        config = json.loads(example("SKILL.md", "durable_objects", "jsonc"))
        self.assertIn({"name": "Counter", "class_name": "Counter"},
                      config["durable_objects"]["bindings"])
        self.assertIn("Counter", config["migrations"][0]["new_sqlite_classes"])

    def test_routes_use_binding_names(self):
        for name in ("SKILL.md", "routing.md"):
            with self.subTest(name=name):
                self.assertIn("| Binding name | URL |", document(name))
                self.assertNotIn("{kebab-class-name}", document(name))

    def test_fiber_checkpoint_reference_distinguishes_reads_from_writes(self):
        text = document("durable-execution.md")
        self.assertIn("| `ctx.snapshot` | Read", text)
        self.assertIn("`ctx.stash(data)` / `this.stash(data)` | Write", text)

    def test_callable_introspection_uses_server_method(self):
        text = document("callable.md")
        self.assertIn("`this.getCallableMethods()` returns a `Map`", text)
        self.assertNotIn('agent.call("getCallableMethods"', text)

    def test_browser_tool_inventory_matches_legacy_ai_sdk_helper(self):
        text = document("browse-the-web.md")
        advertised = set(re.findall(r"^\| `(browser_\w+)` \|", text, re.M))
        self.assertEqual(advertised, {
            "browser_execute", "browser_markdown", "browser_extract",
            "browser_links", "browser_scrape",
        })
        self.assertIn("Quick Action tools are enabled by default when a Browser Run binding is present", text)

    def test_general_ai_sdk_v5_migration_guide(self):
        text = document("SKILL.md")
        self.assertIn("[General AI SDK v5 migration guide]"
                      "(https://ai-sdk.dev/docs/migration-guides/migration-guide-5-0)", text)
        self.assertNotIn("migration-to-ai-sdk-v5.md", text)

    def test_skill_documents_upstream_pin_and_local_changes(self):
        text = document("SKILL.md")
        self.assertIn("47dfc2ce969bf62acf8bc231198ade4bb02712e0/skills/agents-sdk", text)
        self.assertIn("made local corrections", text)
        self.assertTrue((SKILL / "LICENSE").is_file())


class AgentsSdkExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        playwright = importlib.util.find_spec("playwright")
        candidates = []
        if playwright and playwright.origin:
            binary = "node.exe" if os.name == "nt" else "node"
            candidates.append(Path(playwright.origin).parent / "driver" / binary)
        node_on_path = shutil.which("node")
        if node_on_path:
            candidates.append(Path(node_on_path))
        for node in candidates:
            if not node.is_file():
                continue
            probe = subprocess.run(
                [str(node), "--input-type=module-typescript"],
                input="import { DatabaseSync } from 'node:sqlite'; const check: number = 1;",
                encoding="utf-8", capture_output=True, timeout=10,
            )
            if probe.returncode == 0:
                cls.node = str(node)
                return
        raise unittest.SkipTest("The examples need Node.js 22.18 or later with node:sqlite")

    def run_example(self, name, marker, setup, assertions, *, modules=None, replace=()):
        # Fixture bindings stand in for Workers services. Node strips types and
        # the test calls callable methods directly, without their decorators.
        imports = []
        body = []
        for line in example(name, marker).splitlines(keepends=True):
            if re.match(r"^ *@callable\(.*\)\n?$", line):
                continue
            if line.startswith("import "):
                if modules:
                    match = re.search(r"""from\s+(['"])([^'"]+)\1""", line)
                    if match and match.group(2) in modules:
                        quote_char, spec = match.group(1), match.group(2)
                        url = "data:text/javascript," + quote(modules[spec], safe="")
                        imports.append(line.replace(f"{quote_char}{spec}{quote_char}", f'"{url}"', 1))
                continue
            body.append(line)
        source = "".join(body)
        source = source.replace('export { CodemodeRuntime } from "agents/browser";', "")
        source = source.replace("export default {", "const worker = {")
        for old, new in replace:
            source = source.replace(old, new)
        script = 'import assert from "node:assert/strict";\n' + "".join(imports) + setup + source + assertions
        result = subprocess.run(
            [self.node, "--disable-warning=ExperimentalWarning", "--input-type=module-typescript"],
            input=script, encoding="utf-8", capture_output=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_vite_setup_uses_default_agents_import_and_plugin_order(self):
        self.run_example(
            "configuration.md",
            "agents/vite",
            "",
            r"""
assert.deepEqual(config.plugins, ["agents", "react", "cloudflare"]);
""",
            modules={
                "vite": "export const defineConfig = (config) => config;",
                "@vitejs/plugin-react": 'export default () => "react";',
                "@cloudflare/vite-plugin": 'export const cloudflare = () => "cloudflare";',
                "agents/vite": 'export default () => "agents";',
            },
            replace=(("export default defineConfig(", "const config = defineConfig("),),
        )

    def test_signed_webhook_waits_for_one_durable_enqueue(self):
        self.run_example("webhooks-push.md", "getAgentByName", WEBHOOK_FIXTURE, r"""
const event = { entityId: "team-1", eventId: "sample" };
const raw = JSON.stringify(event, null, 2);
const delivered = worker.fetch(delivery(raw), env);
await writeStarted.promise;
await new Promise((resolve) => setImmediate(resolve));
assert.equal(await Promise.race([delivered, Promise.resolve("pending")]), "pending");
assert.deepEqual(calls, ["verify", "get:team-1", "queue"]);
assert.equal(writes.length, 0);
finishWrite.resolve();
assert.equal((await delivered).status, 202);
assert.deepEqual(writes, [{ handler: "processWebhook", event }]);
""")

    def test_failed_webhook_enqueue_prevents_acknowledgment(self):
        self.run_example("webhooks-push.md", "getAgentByName", WEBHOOK_FIXTURE, r"""
const delivered = worker.fetch(delivery('{"entityId":"team-1"}'), env);
await writeStarted.promise;
finishWrite.reject(new Error("queue unavailable"));
await assert.rejects(delivered, /queue unavailable/);
assert.equal(writes.length, 0);
""")

    def test_webhook_rejects_bad_signatures_and_mismatched_entities_before_lookup(self):
        self.run_example("webhooks-push.md", "getAgentByName", WEBHOOK_FIXTURE, r"""
const valid = '{"entityId":"team-1"}';
const cases = [
  [delivery(valid, "/unrelated"), 404],
  [new Request("https://example.invalid/webhooks/team-1"), 405],
  [delivery("invalid JSON", "/webhooks/team-1", "invalid"), 401],
  [delivery("invalid JSON"), 400],
  [delivery('{"entityId":123}'), 400],
  [delivery('{"eventId":"unknown-entity"}'), 400],
  [delivery(valid, "/webhooks/team-2"), 403],
];
for (const [request, status] of cases) {
  assert.equal((await worker.fetch(request, env)).status, status);
}
assert.deepEqual(calls, Array(5).fill("verify"));
assert.equal(writes.length, 0);
""")

    def test_async_agent_routes_respond_to_matches_and_misses(self):
        examples = (
            ("SKILL.md", "class Counter"),
            ("routing.md", 'import { routeAgentRequest }'),
            ("routing.md", "agent.fetch(req)"),
            ("email.md", "routeAgentEmail(message"),
            ("codemode.md", "class MyAgent"),
            ("think.md", "export default"),
            ("voice.md", "const VoiceAgentBase"),
        )
        for name, marker in examples:
            with self.subTest(name=name, marker=marker):
                self.run_example(name, marker, r"""
class Agent {}
class AIChatAgent {}
class Think {}
const withVoice = (Base) => Base;
const tool = (definition) => definition;
const z = { object: (schema) => schema, number: () => "number" };
const bound = {};
const routeAgentRequest = async (req) => new URL(req.url).pathname === "/agents/match"
  ? new Response("matched") : null;
const getAgentByName = async (binding, name) => {
  assert.equal(binding, bound);
  assert.equal(name, "singleton");
  return { fetch: async (req) => new Response(new URL(req.url).pathname) };
};
""", r"""
const env = { MyAgent: bound };
const base = "https://example.invalid";
const response = await worker.fetch(new Request(base + "/agents/match"), env);
assert.equal(await response.text(), "matched");
assert.equal((await worker.fetch(new Request(base + "/missing"), env)).status, 404);
""" + (r"""
assert.equal(await (await worker.fetch(new Request(base + "/api/example"), env)).text(), "/api/example");
""" if marker == "agent.fetch(req)" else ""))

    def test_custom_client_url_matches_worker_options(self):
        client = example("routing.md", "useAgent(", "tsx")
        self.run_example("routing.md", "prefix:", r"""
let options;
const useAgent = (config) => { options = config; };
""" + client + r"""
const url = new URL(options.host);
url.pathname = [options.basePath, options.path].join("/");
const req = new Request(url);
const env = { MyAgent: {} };
let route;
function routeAgentRequest(request, bindings, { prefix }) {
  assert.equal(prefix, "api/agents");
  const pathname = new URL(request.url).pathname;
  assert.ok(pathname.startsWith('/' + prefix + '/'));
  route = pathname.slice(prefix.length + 2).split('/');
  assert.ok(bindings[options.agent]);
}
""", r"""
assert.equal(options.agent, "MyAgent");
assert.equal(options.name, "instance-1");
const binding = options.agent.replace(/([a-z])([A-Z])/g, "$1-$2").toLowerCase();
assert.deepEqual(route, [binding, options.name, "custom-subpath"]);
""")

    def test_counter_accepted_and_rejected_state_changes(self):
        self.run_example("SKILL.md", "class Counter", r"""
class Agent {
  setState(next, source = "server") {
    this.validateStateChange(next, source);
    this.state = next;
    this.onStateChanged(next, source);
  }
}
""", r"""
const counter = new Counter();
counter.state = counter.initialState;
const logs = [];
console.log = (...args) => logs.push(args);
const client = { id: "client" };
counter.setState({ count: 2 }, client);
for (const count of ["2", null, true, undefined, -1, NaN, Infinity]) {
  assert.throws(() => counter.setState({ count }, client));
  assert.equal(counter.state.count, 2);
}
assert.equal(counter.increment(), 3);
assert.deepEqual(logs, [["State updated:", { count: 2 }], ["State updated:", { count: 3 }]]);
""")

    def test_code_mode_chat_uses_history_and_read_only_tools(self):
        self.run_example("codemode.md", "class MyAgent", r"""
const env = { AI: {}, LOADER: {} };
const signal = new AbortController().signal;
const submitted = [{ role: "user", content: "Convert 68 Fahrenheit to Celsius." }];
class AIChatAgent {
  env = env;
  async chat(messages) {
    this.messages = messages;
    return this.onChatMessage(() => {}, { abortSignal: signal });
  }
}
const createAI = ({ binding }) => {
  assert.equal(binding, env.AI);
  return () => "fixture model";
};
class DynamicWorkerExecutor {
  constructor({ loader }) { assert.equal(loader, env.LOADER); }
}
const tool = (definition) => definition;
const z = { object: (schema) => schema, number: () => "number" };
const createCodeTool = ({ tools }) => ({ tools });
const convertToModelMessages = async (messages) => messages;
const stepCountIs = (steps) => steps;
const streamText = ({ messages, tools, stopWhen, abortSignal }) => {
  assert.equal(abortSignal, signal);
  assert.deepEqual(messages, submitted);
  assert.ok(stopWhen > 1);
  assert.deepEqual(Object.keys(tools.codemode.tools).sort(), ["toCelsius", "toFahrenheit"]);
  return { toUIMessageStreamResponse: () => new Response("chat stream") };
};
const routeAgentRequest = async (request) => new MyAgent().chat(await request.json());
""", r"""
const response = await worker.fetch(new Request("https://example.invalid/agents/my-agent/test", {
  method: "POST", body: JSON.stringify(submitted),
}), env);
assert.equal(await response.text(), "chat stream");
assert.equal(await tools.toCelsius.execute({ fahrenheit: 68 }), 20);
assert.equal(await tools.toFahrenheit.execute({ celsius: 20 }), 68);
""")

    def test_browser_chat_forwards_abort_signal(self):
        self.run_example("browse-the-web.md", "class MyAgent", r"""
class AIChatAgent {
  env = { AI: {}, BROWSER: {}, LOADER: {} };
  messages = [];
}
const createAI = () => () => "fixture model";
const createBrowserTools = () => ({});
const convertToModelMessages = async (messages) => messages;
const stepCountIs = (steps) => steps;
const signal = new AbortController().signal;
const streamText = ({ abortSignal }) => {
  assert.equal(abortSignal, signal);
  return { toUIMessageStreamResponse: () => new Response("chat stream") };
};
""", r"""
const response = await new MyAgent().onChatMessage(() => {}, { abortSignal: signal });
assert.equal(await response.text(), "chat stream");
""")

    def test_push_subscriptions_remain_private_and_scoped_to_the_user(self):
        self.run_example("webhooks-push.md", "class NotifyAgent", PUSH_FIXTURE, PUSH_START + r"""
await agent.registerSubscription("owner-a", subscription("a"));
await agent.registerSubscription("owner-a", subscription("expired"));
await agent.registerSubscription("owner-b", subscription("b"));
await agent.sendReminder({ userId: "owner-a", message: "Reminder for A" });
await agent.sendReminder({ userId: "owner-b", message: "Reminder for B" });
assert.deepEqual(sent.sort(), [
  [subscription("a").endpoint, "Reminder for A"],
  [subscription("b").endpoint, "Reminder for B"],
  [subscription("expired").endpoint, "Reminder for A"],
]);
const rows = database.prepare("SELECT endpoint FROM push_subscriptions ORDER BY endpoint").all();
assert.deepEqual(rows.map((row) => row.endpoint), [subscription("a").endpoint, subscription("b").endpoint]);
""", modules=PUSH_MODULES)

    def test_push_account_switch_replaces_owner_even_without_logout(self):
        self.run_example("webhooks-push.md", "class NotifyAgent", PUSH_FIXTURE, PUSH_START + r"""
const shared = subscription("shared");
await agent.registerSubscription("a", shared);
await agent.registerSubscription("b", shared);
await agent.sendReminder({ userId: "a", message: "Private A" });
await agent.sendReminder({ userId: "b", message: "Private B" });
assert.deepEqual(sent, [[shared.endpoint, "Private B"]]);
""", modules=PUSH_MODULES)

    def test_push_logout_revokes_only_the_current_owners_device(self):
        self.run_example("webhooks-push.md", "class NotifyAgent", PUSH_FIXTURE, PUSH_START + r"""
const shared = subscription("shared");
await agent.registerSubscription("a", shared);
await agent.registerSubscription("a", subscription("other"));
await agent.unregisterSubscription("a", shared.endpoint);
await agent.sendReminder({ userId: "a", message: "Private A" });
await agent.registerSubscription("b", shared);
await agent.unregisterSubscription("a", shared.endpoint);
await agent.sendReminder({ userId: "b", message: "Private B" });
assert.deepEqual(sent, [
  [subscription("other").endpoint, "Private A"],
  [shared.endpoint, "Private B"],
]);
""", modules=PUSH_MODULES)

    def test_push_rechecks_ownership_after_awaiting_delivery(self):
        self.run_example("webhooks-push.md", "class NotifyAgent", PUSH_FIXTURE, PUSH_START + r"""
const devices = [subscription("first"), subscription("second")];
for (const device of devices) await agent.registerSubscription("a", device);
globalThis.__afterSend = async (device) => {
  const other = devices.find(item => item.endpoint !== device.endpoint);
  await agent.registerSubscription("b", other);
};
await agent.sendReminder({ userId: "a", message: "Private A" });
assert.equal(sent.length, 1);
""", modules=PUSH_MODULES)

    def test_email_auto_reply_utility_parses_raw_headers(self):
        self.run_example(
            "email.md",
            "isAutoReplyEmail",
            r"""
const processed = [];
const seenHeaders = [];
globalThis.__seenHeaders = seenHeaders;
const agent = {
""",
            r"""
};
const autoReply = {
  headers: new Headers({ "auto-submitted": "auto-replied" }),
  getRaw: async () => "raw-auto",
};
const normal = {
  headers: new Headers({ subject: "Hello" }),
  getRaw: async () => "raw-normal",
};
await agent.onEmail(autoReply);
await agent.onEmail(normal);
assert.deepEqual(processed, [normal]);
assert.deepEqual(seenHeaders, [
  [{ key: "auto-submitted", value: "auto-replied" }],
  [{ key: "subject", value: "Hello" }],
]);
""",
            modules={
                "agents/email": r"""
export function isAutoReplyEmail(headers) {
  globalThis.__seenHeaders.push(headers);
  return headers.some(
    (h) => h.key.toLowerCase() === "auto-submitted" && h.value.toLowerCase() !== "no"
  );
}
""",
                "postal-mime": r"""
export default {
  async parse(raw) {
    return raw === "raw-auto"
      ? { subject: "Out of office", headers: [{ key: "auto-submitted", value: "auto-replied" }] }
      : { subject: "Hello", headers: [{ key: "subject", value: "Hello" }] };
  },
};
""",
            },
            replace=(("// Process email...", "processed.push(email);"),),
        )

    def test_email_logs_events_without_sender_subject_or_rejection_details(self):
        self.run_example("email.md", "onEmail(email: AgentEmail)", r"""
const entries = [];
const console = { log: (...values) => entries.push(values) };
const email = { from: "customer@example.invalid", getRaw: async () => "raw message" };
const PostalMime = { parse: async () => ({ subject: "Fixture account details" }) };
class Agent {
  async replyToEmail(message, reply) {
    assert.equal(reply.subject, "Re: Fixture account details");
  }
}
""", r"""
await new EmailAgent().onEmail(email);
assert.deepEqual(entries, [["Inbound email received"]]);
""")
        self.run_example("email.md", "onInvalidSignature:", r"""
const entries = [];
const console = { warn: (...values) => entries.push(values) };
const env = { EMAIL_SECRET: "" };
const createSecureReplyEmailResolver = (secret, { onInvalidSignature }) => onInvalidSignature;
""", r"""
resolver({ from: "customer@example.invalid" }, "Fixture rejection detail");
assert.deepEqual(entries, [["Email reply signature rejected"]]);
""")

    def test_fiber_recovery_handles_empty_and_both_saved_steps(self):
        self.run_example("durable-execution.md", "class MyAgent", r"""
const snapshots = [];
const transforms = [];
class Agent {
  state = { preserved: true };
  setState(state) { this.state = state; }
  async runFiber(name, callback) {
    assert.equal(name, "process-data");
    await callback({ stash: (snapshot) => snapshots.push(snapshot) });
  }
}
const fetchData = async () => "input";
const transform = async (data) => {
  transforms.push(data);
  return data.toUpperCase();
};
""", r"""
await new MyAgent().onRequest(new Request("https://example.invalid/"));
assert.deepEqual(snapshots, [{ step: 1, data: "input" }, { step: 2, result: "INPUT" }]);
const agent = new MyAgent();
await agent.onFiberRecovered({ name: "process-data", snapshot: null });
await agent.onFiberRecovered({ name: "unrelated", snapshot: snapshots[0] });
assert.deepEqual(agent.state, { preserved: true });
await agent.onFiberRecovered({ name: "process-data", snapshot: snapshots[0] });
assert.deepEqual(agent.state, { preserved: true, result: "INPUT" });
const recovered = new MyAgent();
await recovered.onFiberRecovered({ name: "process-data", snapshot: snapshots[1] });
assert.deepEqual(recovered.state, agent.state);
assert.deepEqual(transforms, ["input", "input"]);
""")

    def test_both_callable_streams_deliver_completion(self):
        self.run_example("callable.md", "streamResults(stream:", r"""
class Agent {}
async function* fetchResults(query) { yield query; yield "last"; }
class StreamingResponse {
  events = [];
  send(chunk) { this.events.push(JSON.parse(chunk)); }
  end() { this.onDone(); }
  onDone() { this.events.push("done"); }
  error(message) { assert.fail(message); }
}
""", r"""
const agent = new MyAgent();
const results = new StreamingResponse();
await agent.streamResults(results, "first");
assert.deepEqual(results.events, ["first", "last", "done"]);
const guarded = new StreamingResponse();
await agent.streamWithError(guarded);
assert.deepEqual(guarded.events, ["done"]);
""")

    def test_observability_subscribes_to_typed_rpc_and_state_keys(self):
        self.run_example("observability.md", 'import { subscribe }', r"""
import { channel } from "node:diagnostics_channel";
const entries = [];
const console = { log: (entry) => entries.push(entry) };
const subscribe = (key, callback) => channel("agents:" + key).subscribe(callback);
""", r"""
channel("agents:rpc").publish({ type: "rpc", payload: { method: "fixture" } });
channel("agents:state").publish({ agent: "counter" });
assert.deepEqual(entries, ["RPC call: fixture", "State change on counter"]);
""")

    def test_voice_turn_returns_text_stream_with_history_and_abort_signal(self):
        self.assertIn('from "agents/voice";', example("voice.md", "async onTurn"))
        self.run_example("voice.md", "async onTurn", r"""
const binding = {};
class Agent { env = { AI: binding }; }
const withVoice = (Base) => Base;
class WorkersAIFluxSTT {
  constructor(ai) { assert.equal(ai, binding); }
}
class WorkersAITTS extends WorkersAIFluxSTT {}
const createAI = ({ binding: actual }) => {
  assert.equal(actual, binding);
  return () => "fixture model";
};
const options = [];
const textStream = { chunks: ["hello"] };
const streamText = (input) => {
  options.push(input);
  return { textStream };
};
""", r"""
const voice = new VoiceAgent();
const signal = new AbortController().signal;
const history = [{ role: "assistant", content: "Earlier reply" }];
assert.equal(await voice.onTurn("First", { messages: [], signal }), textStream);
assert.equal(await voice.onTurn("Second", { messages: history, signal }), textStream);
assert.deepEqual(options.map(({ messages }) => messages), [
  [{ role: "user", content: "First" }],
  [...history, { role: "user", content: "Second" }],
]);
assert.ok(options.every(({ abortSignal }) => abortSignal === signal));
""")

    def test_think_sub_agent_streams_after_async_lookup(self):
        self.run_example("think.md", "this.subAgent(", r"""
class SpecialistAgent {}
let outcome = "done";
const event = JSON.stringify({ type: "text-delta", id: "1", delta: "Hello" });
const parent = {
  async subAgent(agent, name) {
    assert.equal(agent, SpecialistAgent);
    assert.equal(name, "specialist-1");
    return {
      async chat(prompt, callback) {
        assert.equal(typeof callback.onError, "function");
        await callback.onStart({ requestId: "request" });
        await callback.onEvent(event);
        if (outcome === "interrupted") {
          await callback.onInterrupted();
        } else if (outcome === "done") {
          await callback.onDone();
        }
      }
    };
  },
  async analyze() {
""", r"""
  }
};
assert.deepEqual(await parent.analyze(), [event]);
outcome = "interrupted";
assert.deepEqual(await parent.analyze(), { status: "recovering" });
outcome = "missing";
await assert.rejects(parent.analyze(), /Missing child stream outcome/);
""")

    def test_think_tool_uses_ai_sdk_input_schema(self):
        self.run_example("think.md", "getWeather: tool", r"""
class Think {}
const z = { object: (schema) => schema, string: () => "string" };
const tool = (definition) => {
  assert.deepEqual(definition.inputSchema, { city: "string" });
  assert.equal("parameters" in definition, false);
  return definition;
};
""", r"""
const { getWeather } = new MyAgent().getTools();
assert.match(await getWeather.execute({ city: "Sample City" }), /Sample City/);
""")


PUSH_MODULES = {
    "web-push": r"""
export class WebPushError extends Error {
  constructor(statusCode) {
    super("Push service error");
    this.statusCode = statusCode;
  }
}
export async function sendNotification(subscription, body) {
  globalThis.__sent.push([subscription.endpoint, JSON.parse(body).body]);
  if (subscription.endpoint.endsWith("/expired")) throw new WebPushError(410);
  await globalThis.__afterSend?.(subscription, body);
}
""",
}

PUSH_FIXTURE = r"""
import { DatabaseSync } from "node:sqlite";
const database = new DatabaseSync(":memory:");
class Agent {
  env = {};
  setState() { assert.fail("subscription records must stay server-side"); }
  sql(strings, ...args) {
    const sql = strings.join("?");
    const statement = database.prepare(sql);
    return sql.trim().startsWith("SELECT") ? statement.all(...args) : statement.run(...args);
  }
}
const sent = [];
globalThis.__sent = sent;
"""

PUSH_START = r"""
const agent = new NotifyAgent();
agent.onStart();
const subscription = (device) => ({
  endpoint: "https://push.example.invalid/" + device, keys: { p256dh: "fixture", auth: "fixture" },
});
"""


WEBHOOK_FIXTURE = r"""
import { createHmac } from "node:crypto";
const env = { WEBHOOK_SECRET: "synthetic fixture", WebhookAgent: {} };
const calls = [];
const writes = [];
const writeStarted = Promise.withResolvers();
const finishWrite = Promise.withResolvers();
const sign = (raw, secret = env.WEBHOOK_SECRET) => createHmac("sha256", secret).update(raw).digest("hex");
const delivery = (raw, path = "/webhooks/team-1", signature = sign(raw)) =>
  new Request("https://example.invalid" + path, {
    method: "POST", body: raw, headers: { "X-Signature": signature },
  });
const verifyWebhook = async (body, headers, secret) => {
  calls.push("verify");
  return headers.get("X-Signature") === sign(Buffer.from(body), secret);
};
const getAgentByName = async (namespace, name) => {
  assert.equal(namespace, env.WebhookAgent);
  calls.push("get:" + name);
  return new WebhookAgent();
};
class Agent {
  async queue(handler, event) {
    calls.push("queue");
    writeStarted.resolve();
    await finishWrite.promise;
    writes.push({ handler, event });
  }
}
"""

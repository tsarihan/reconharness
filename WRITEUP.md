# Recon Harness — Design Notes

From only a domain, the harness fingerprints the app, builds evidence,
adaptively chooses discovery channels, classifies findings, uses a local LLM for
the parts that need judgement, and emits an evidence-backed, prioritized handoff
— all read-only. One full run: **68 requests with 0 timeouts, errors, or
rate-limit responses; 84 endpoints; 32 state-changing operations recorded as
intel (none invoked); 4 LLM calls; 2 prompt-injection findings.** 429/503 and
`Retry-After` handling are implemented and regression-tested, based on target
throttling observed during development. Artifacts in `output/`.

## Discovery strategy and why

I treat reconnaissance as an **evidence-driven planning problem**, not URL
enumeration. The controller fingerprints `/`, reads cheap metadata (`robots`,
`sitemap`, `security.txt`), does a bounded same-scope crawl, then repeatedly runs
the **highest-value channel given the current evidence**:

- **Target-linked source.** The homepage advertises two GitHub repositories
  (a web app and a mobile app); the harness follows them and inspects
  them statically via the unauthenticated GitHub API — the highest-yield channel,
  surfacing routes the rendered app never links (`/sup3r_s3cr3t_admin`,
  `/internal/secret`, `/admin/delete_account/{user_id}`, versioned
  `/api/v{version}/forgot-password`).
- **OpenAPI.** The spec URL is advertised inside the `/api/docs` Swagger-UI
  configuration rather than as a plain link, so the harness reads inline
  SwaggerUIBundle / Redoc config, fetches `/static/openapi.json`, and parses it
  (39 documented operations); source-hosted `openapi.json` files are parsed the
  same way. Documentation and source cross-confirm — a route can carry both
  `source_discovered` and `documented`, kept distinct from `runtime_confirmed`.
- **Client JavaScript** contributes `fetch`/`axios` routes the HTML never shows.
- **Provenance is first-class.** `2xx/3xx/401/403/405` → `runtime_confirmed`;
  `404` → `runtime_observed` (a miss, not a confirmation). Parameterized
  templates (`{id}`, `<int:user_id>`) are recorded but **never probed with the
  literal placeholder** — a 404 for `/x/{id}` proves nothing, and synthesizing an
  id would start touching real business objects.

I chose this over a wordlist because source/spec/client artifacts carry far more
information per request, and blind probing a Cloudflare-fronted target burns
budget and invites rate-limiting.

## LLM integration (model `gemma4:26b`, local Ollama) — and whether it helped

Transport is the OpenAI-compatible Chat Completions API, so it runs against a
local Ollama endpoint by default (or any compatible server — the model is a
config choice). I chose **`gemma4:26b`**: the two jobs need reliable
instruction-following and clean JSON, not frontier reasoning, so a mid-size
local model is the right trade-off, and its mixture-of-experts design makes it
noticeably faster than a dense model of similar quality on commodity hardware.
Running locally also keeps target-derived evidence on the machine and makes runs
reproducible at zero cost. The LLM does two narrow, advisory jobs: **semantic
classification** of endpoints whose meaning is ambiguous from their shape, and
**strategic prioritization** of the surface. Deterministic Python owns every
fact, scope decision, and safety rule.

Because a local model is slow, classification is **batched** (~10 endpoints per
call), so classifying the whole surface takes only 3 calls — plus one
prioritization call, four in total. Only structured evidence is
ever sent to the model — never raw page bodies — and it passes through a
**prompt-injection filter** (neutralizes instruction-shaped text, strips
zero-width / bidi characters, length-caps) so a hostile chat/AI page cannot steer
or stall it. Injection-shaped content is also **reported as a finding** with its
source URL as provenance — this run flags two: the app's own "Ignore previous
instructions…" demo in the target-linked source, and instruction-shaped text
served live from `/api/ai/system-info` (flagged whenever the target isn't
rate-limiting that route to a 429). Each is a vector against any downstream agent
that ingests that content.

**It helped:** the source-only admin routes are `unknown` to the rule
classifier; the model recognizes them as data-oriented `rest-api` operations and
names their business objects, which — with deterministic admin/internal +
object-identifier + documented signals — floats them to the top of the handoff.

**It hindered:** a model over-values security-sounding names, so model interest
is a **capped** additive term (≤ +1.5) — enough to nudge a borderline endpoint
across a tier, but well below the combined weight of the documented / confirmed /
admin / object-identifier signals. The model may refine a *semantic* call (the
category of an `unknown`/`page` endpoint, its business object) but never a
deterministic **fact** — status, provenance, and scope are decided only in Python,
and a runtime observation always outweighs the model. The model recommends,
Python decides. On a local model, latency (not accuracy) is the main constraint.

## What didn't work

- **Per-endpoint LLM classification.** Sending one endpoint per model call is far
  too slow on a local model, so I batch ~10 per call.
- **Confirming parameterized routes by synthesizing identifiers.** Substituting
  an id to test `/x/{id}` is both unsafe (it interacts with real objects) and
  uninformative, so those routes stay source/documented candidates for the
  pentester.
- **Blind path / wordlist enumeration.** High request cost, low yield on a
  Cloudflare-fronted target, and a rate-limit magnet — the source and spec
  channels provide a much higher-information route list instead (still treated as
  claims, not runtime truth, until confirmed).
- **GraphQL introspection.** The surface is recorded, but an introspection query
  is a step past reconnaissance, so it is not sent.

## How it could learn and improve over repeated runs

Each channel records `target-fingerprint → action → cost → new endpoints →
noise/errors`. Across many targets that becomes signal: learn which channels pay
off under which fingerprints (e.g. "Flask + advertised GitHub repo ⇒ prioritize
source inspection; deprioritize spec probing"), and which ambiguous shapes the
model resolves usefully versus noisily. Any proposed policy change is **replayed
offline against prior runs** and promoted only if it improves coverage/precision,
so self-improvement can never silently degrade the tool.

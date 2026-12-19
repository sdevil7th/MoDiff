// node --test tests/web_bridge.test.mjs
// Drive the actual approval document's state machine without a server,
// desktop editor, real model cache or credentials.
import assert from 'node:assert/strict'
import { once } from 'node:events'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { runInNewContext } from 'node:vm'

const source = readFileSync(new URL('../modiff/web_bridge/approval.js', import.meta.url), 'utf8')
const origin = 'https://modiff.sourav-das.in'
const nonce = 'abcdef00'.repeat(4)
const pair = { type: 'modiff:pair', version: 1, nonce }
const draft = {
  type: 'draft', id: '12345678'.repeat(4), json: JSON.stringify({
    manifest: { packageType: 'modiff-workflow-share', schemaVersion: 1, media: null, template: null, provenance: null },
    metadata: { studio: {}, preview: null },
    graph: { nodes: [{ id: '1', data: {}, position: { x: 0, y: 1 } }], edges: [] },
    restore: null, apiGraph: null, latestOutput: null,
  }),
}

function fixture(t, rows = []) {
  const elements = {}
  const element = (id) => elements[id] ??= { hidden: true }
  const handlers = {}
  const requests = []
  const challenges = []
  let now = 0
  let poll
  const window = {
    opener: {
      postMessage(payload, target, [port]) {
        challenges.push({ payload, target, port })
        t.after(() => port.close())
      },
    },
    addEventListener(type, handler) { handlers[type] = handler },
    removeEventListener(type) { delete handlers[type] },
  }
  window.top = window
  runInNewContext(source, {
    window, location: { href: 'http://127.0.0.1:8088/web-bridge' }, document: { getElementById: element },
    setInterval(callback) { poll = callback }, clearInterval() {}, setTimeout, clearTimeout,
    Date: { now: () => now }, Blob, AbortController, MessageChannel,
    async fetch(url) {
      requests.push(url)
      return { ok: true, json: async () => rows }
    },
  })
  const offer = (changes) => handlers.message?.({ source: window.opener, data: pair, origin, ...changes })
  return {
    offer, requests, challenges, element,
    expire() { now = 900_000; poll() },
    loseOpener() { window.opener.closed = true; poll() },
  }
}

async function receive(port, expected, send) {
  const pending = once(port, 'message')
  if (send) port.postMessage(send)
  const [data] = await pending
  assert.deepEqual(data, expected)
}

test('only one exact opener, site, version and nonce can pair', { timeout: 5000 }, async (t) => {
  const ui = fixture(t)
  for (const invalid of [
    { origin: 'https://example.com' }, { origin: origin + '.example.com' }, { origin: 'null' },
    { origin: 'http://127.0.0.1:4964' }, { origin: 'https://huggingface.co' }, { source: {} },
    { data: { ...pair, version: 2 } }, { data: { ...pair, nonce: 'bad' } },
    { data: { ...pair, run: true } }, { data: { ...pair, nonce: nonce.toUpperCase() } },
  ]) ui.offer(invalid)
  assert.equal(ui.challenges.length, 0)
  ui.offer()
  ui.offer()
  assert.equal(ui.challenges.length, 1)
  const [{ port, payload, target }] = ui.challenges
  assert.equal(target, origin)
  assert.deepEqual({ ...payload }, { ...pair, type: 'modiff:challenge' })
  assert.equal(ui.element('pair-code').textContent, 'ABCDEF')
  port.postMessage({ type: 'refresh' })
  port.postMessage(draft)
  await new Promise((resolve) => setTimeout(resolve, 30))
  assert.equal(ui.element('review').hidden, true)
  assert.deepEqual(ui.requests, [])
  const declined = receive(port, { type: 'denied' })
  ui.element('decline').onclick()
  await declined
  assert.deepEqual(ui.requests, [])
})

test('inventory is bounded and private cache details stay local', { timeout: 5000 }, async (t) => {
  const row = { complete: true, installed: true, id: 'org/test', planned_revision: 'local', active_files: ['private'] }
  const rows = Array.from({ length: 4100 }, (_, i) => ({ ...row, id: 'org/model-' + i }))
  const ui = fixture(t, [
    row, row, { ...row, id: '../token' }, { ...row, id: 'foo/bar/baz' },
    { ...row, id: 'org/partial', complete: false }, { ...row, id: 'org/partial', installed: false },
    { ...row, id: 'org/.private' }, { ...row, id: 'org/metadata', metadata_only: true },
    { ...row, id: 'org/repair', repair_required: true }, ...rows,
  ])
  ui.offer({ origin: 'https://sourav-das-modiff.static.hf.space' })
  const [{ port }] = ui.challenges
  ui.element('allow').onclick()
  await receive(port, { type: 'connected' })
  await receive(port, { type: 'inventory', available: [row.id, ...rows.slice(0, 4095).map((item) => item.id)] })
  const closed = receive(port, { type: 'disconnect' })
  ui.loseOpener()
  await closed
  assert.deepEqual(ui.requests, ['/hf_cache?compact=1'])
})

test('invalid, oversized, ambiguous and concurrent drafts fail closed, expiry clears review', { timeout: 5000 }, async (t) => {
  const ui = fixture(t)
  ui.offer({ origin: 'http://127.0.0.1:4962' })
  const [{ port }] = ui.challenges
  ui.element('allow').onclick()
  await receive(port, { type: 'connected' })
  await receive(port, { type: 'inventory', available: [] })
  const invalid = { type: 'error', code: 'draft', id: draft.id }
  const pkg = JSON.parse(draft.json)
  for (const json of ['{', '{}', '⛵'.repeat(3_000_000), JSON.stringify({ ...pkg, nodes: [], edges: [] }),
    JSON.stringify({ ...pkg, apiGraph: {} }), JSON.stringify({ ...pkg, restore: {} }),
    JSON.stringify({ ...pkg, manifest: { ...pkg.manifest, schemaVersion: 2 } }),
    JSON.stringify({ ...pkg, graph: { nodes: [], edges: [] } }),
    JSON.stringify({ ...pkg, graph: { ...pkg.graph, edges: [{ source: '1', target: '2' }] } }),
  ]) await receive(port, invalid, { ...draft, json })
  await receive(port, { type: 'error', code: 'draft' }, { ...draft, id: 'bad' })
  await receive(port, invalid, { ...draft, execute: true })
  assert.equal(ui.element('review').hidden, true)
  await receive(port, { type: 'review', id: draft.id }, draft)
  await receive(port, invalid, draft)
  ui.element('details').open = true
  ui.element('details').ontoggle()
  assert.equal(ui.element('json').value, draft.json)
  const expired = receive(port, { type: 'disconnect' })
  ui.expire()
  await expired
  assert.equal(ui.element('review').hidden, true)
  assert.equal(ui.element('json').value, '')
  assert.deepEqual(ui.requests, ['/hf_cache?compact=1'])
})

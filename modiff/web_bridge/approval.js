// This document runs on the desktop loopback origin. Its opener gets one
// capability (a MessagePort), never a general proxy to the local API.
(() => {
  'use strict'

  const sites = new Set([
    'https://modiff.sourav-das.in',
    'https://sourav-das-modiff.static.hf.space',
    'http://127.0.0.1:4962',
    'http://127.0.0.1:4963',
    'http://127.0.0.1:5173',
    'http://127.0.0.1:5174',
    'http://127.0.0.1:4750',
  ])
  const byId = (id) => document.getElementById(id)
  const status = (message) => { byId('status').textContent = message }
  const object = (value) => value !== null && typeof value === 'object' && !Array.isArray(value)
  const exactly = (value, keys) => object(value) && Object.keys(value).length === keys.length &&
    keys.every((key) => Object.hasOwn(value, key))
  const validId = (id) => typeof id === 'string' && /^[0-9a-f]{32}$/.test(id)

  function installedIds(rows) {
    if (!Array.isArray(rows)) throw new Error()
    const ids = new Set()
    for (const row of rows) {
      if (row?.installed !== true || row.complete !== true || row.repair_required || row.metadata_only) continue
      if (typeof row.id !== 'string' || !/^[A-Za-z0-9_.-]{1,100}\/[A-Za-z0-9_.-]{1,100}$/.test(row.id)) continue
      if (row.id.split('/').some((name) => name.startsWith('.'))) continue
      ids.add(row.id)
      if (ids.size === 4096) break
    }
    return [...ids]
  }

  function inspectDraft(json) {
    const max = 8 * 1024 * 1024
    if (typeof json !== 'string' || json.length > max || new Blob([json]).size > max) throw new Error()
    const pkg = JSON.parse(json, (key, value) => {
      if (key === '__proto__' || key === 'prototype' || key === 'constructor') throw new Error()
      return value
    })
    // Native import has other pathways for output packages, restore snapshots
    // and top-level node arrays. Accept only the graph actually reviewed here.
    if (!exactly(pkg, ['manifest', 'metadata', 'graph', 'apiGraph', 'latestOutput', 'restore']) ||
        pkg.manifest?.schemaVersion !== 1 || pkg.manifest.packageType !== 'modiff-workflow-share' ||
        pkg.manifest.media !== null || pkg.manifest.template !== null || pkg.manifest.provenance !== null ||
        pkg.apiGraph !== null || pkg.latestOutput !== null || pkg.restore !== null ||
        !object(pkg.metadata?.studio) || pkg.metadata.preview !== null) throw new Error()
    const { nodes, edges } = pkg.graph
    if (!Array.isArray(nodes) || !nodes.length || !Array.isArray(edges)) throw new Error()
    const ids = new Set()
    for (const node of nodes) {
      if (!object(node) || typeof node.id !== 'string' || !node.id || ids.has(node.id) || !object(node.data) ||
          !Number.isFinite(node.position?.x) || !Number.isFinite(node.position?.y)) throw new Error()
      ids.add(node.id)
    }
    if (edges.some((edge) => !ids.has(edge?.source) || !ids.has(edge?.target))) throw new Error()
    return nodes.length + (nodes.length === 1 ? ' node' : ' nodes') + ' · ' +
      edges.length + (edges.length === 1 ? ' connection' : ' connections')
  }

  const opener = window.opener
  if (!opener || window !== window.top || location.href !== 'http://127.0.0.1:8088/web-bridge') {
    status('Start a connection from MoDiff Web using the default local Desktop address.')
    return
  }

  const expires = Date.now() + 15 * 60_000
  let port
  let approved = false
  let ended = false
  let inventoryRequest
  let review
  let importing = false
  const poll = setInterval(available, 1000)

  function available() {
    if (ended) return false
    if (opener.closed || Date.now() >= expires) {
      finish(opener.closed ? 'The Web tab was closed.' : 'Connection expired. Reconnect from MoDiff Web.')
      return false
    }
    return true
  }

  function clearReview() {
    review = null
    byId('review').hidden = true
    byId('draft-summary').textContent = ''
    byId('details').open = false
    byId('json').value = ''
  }

  function finish(message, type = 'disconnect') {
    if (ended) return
    ended = true
    approved = false
    clearInterval(poll)
    inventoryRequest?.abort()
    window.removeEventListener('message', pair)
    if (type) port?.postMessage({ type })
    port?.close()
    clearReview()
    for (const name of ['consent', 'identity', 'session']) byId(name).hidden = true
    byId('title').textContent = 'Disconnected'
    status(message)
  }

  async function inventory(refresh = false) {
    if (!available() || !approved || inventoryRequest) return
    const request = new AbortController()
    inventoryRequest = request
    const timeout = setTimeout(() => request.abort(), 120_000)
    const label = byId('inventory')
    label.textContent = 'Checking installed models…'
    try {
      const response = await fetch(refresh ? '/hf_cache?compact=1&refresh=1' : '/hf_cache?compact=1', {
        mode: 'same-origin', cache: 'no-store', redirect: 'error', credentials: 'omit', signal: request.signal,
      })
      if (!response.ok) throw new Error()
      const ids = installedIds(await response.json())
      if (!available()) return
      port.postMessage({ type: 'inventory', available: ids })
      label.textContent = 'Installed repository names shared: ' + ids.length
    } catch {
      if (!available()) return
      port.postMessage({ type: 'error', code: 'inventory' })
      label.textContent = 'Could not check installed models. Try refreshing in MoDiff Web.'
    } finally {
      clearTimeout(timeout)
      inventoryRequest = null
    }
  }

  // Only this local click opens a new editor. The existing native JSON import
  // owns parsing, tab creation and graph restoration, exactly as for a file.
  async function openDraft() {
    if (!available() || !review || importing) return
    const { id, json } = review
    clearReview()
    importing = true
    status('Waiting for the new Desktop editor…')
    try {
      const editor = window.open('/', '_blank')
      if (!editor) throw new Error()
      editor.opener = null
      const deadline = Date.now() + 120_000
      let priorTabs
      while (available() && !editor.closed && Date.now() < deadline) {
        await new Promise((resolve) => setTimeout(resolve, 100))
        if (!available() || editor.closed) throw new Error()
        if (editor.location.href === 'about:blank') continue
        if (editor.location.href !== location.origin + '/') throw new Error()
        const doc = editor.document
        if (priorTabs) {
          const current = doc.querySelector('[data-workflow-tab-id][data-selected="true"]')
          if (current && !priorTabs.has(current.dataset.workflowTabId) &&
              doc.querySelector('[aria-label="Dismiss notification: Workflow opened as a new tab"]')) {
            port.postMessage({ type: 'opened', id })
            status('Draft opened. Review it in the Desktop tab before choosing Run.')
            return
          }
          continue
        }
        const canvas = doc.querySelector('#workflow-canvas .react-flow')
        if (!canvas || doc.querySelector('[data-testid="startup-workspace-gate"]')) continue
        const input = doc.querySelector('[data-testid="task-launcher"] input[aria-label="Workflow JSON file"]')
        priorTabs = new Set([...doc.querySelectorAll('[data-workflow-tab-id]')].map((tab) => tab.dataset.workflowTabId))
        const data = new editor.DataTransfer()
        data.items.add(new editor.File([json], 'MoDiff Web.json', { type: 'application/json' }))
        if (input) {
          input.files = data.files
          input.dispatchEvent(new editor.Event('change', { bubbles: true }))
        } else {
          canvas.dispatchEvent(new editor.DragEvent('drop', { dataTransfer: data, bubbles: true, cancelable: true }))
        }
      }
      throw new Error()
    } catch {
      if (available()) {
        status('Could not confirm import. Check the Desktop tab and allow pop-ups, or import the JSON file manually.')
        port.postMessage({ type: 'error', code: 'open', id })
      }
    } finally {
      importing = false
    }
  }

  function receive({ data }) {
    if (!available()) return
    if (exactly(data, ['type']) && data.type === 'disconnect') {
      finish('MoDiff Web disconnected.', null)
      return
    }
    if (!approved) return
    if (exactly(data, ['type']) && data.type === 'refresh') {
      void inventory(true)
      return
    }
    if (data?.type !== 'draft') return
    try {
      if (review || importing || !exactly(data, ['type', 'id', 'json']) || !validId(data.id)) throw new Error()
      const summary = inspectDraft(data.json)
      review = { id: data.id, json: data.json }
      byId('draft-summary').textContent = summary
      byId('review').hidden = false
      status('A Web draft is ready to review.')
      port.postMessage({ type: 'review', id: data.id })
    } catch {
      const error = { type: 'error', code: 'draft' }
      if (validId(data.id)) error.id = data.id
      port.postMessage(error)
    }
  }

  function pair(event) {
    if (port || !available() || event.source !== opener || !sites.has(event.origin)) return
    const data = event.data
    if (!exactly(data, ['type', 'version', 'nonce']) || data.type !== 'modiff:pair' ||
        data.version !== 1 || !validId(data.nonce)) return
    window.removeEventListener('message', pair)
    const channel = new MessageChannel()
    port = channel.port1
    port.onmessage = receive
    port.onmessageerror = () => finish('Connection lost. Reconnect from MoDiff Web.')
    port.addEventListener('close', () => finish('Connection lost. Reconnect from MoDiff Web.', null))
    opener.postMessage({ type: 'modiff:challenge', version: 1, nonce: data.nonce }, event.origin, [channel.port2])
    byId('site-origin').textContent = event.origin
    byId('pair-code').textContent = data.nonce.slice(0, 6).toUpperCase()
    byId('identity').hidden = byId('consent').hidden = false
    status('MoDiff Web is asking to connect.')
  }

  byId('allow').onclick = () => {
    if (!available() || !port || approved) return
    approved = true
    byId('title').textContent = 'Connected to MoDiff Web'
    byId('consent').hidden = true
    byId('session').hidden = false
    status('Send a draft from your Web tab to review it here.')
    port.postMessage({ type: 'connected' })
    void inventory()
  }
  byId('decline').onclick = () => finish('Connection declined.', 'denied')
  byId('disconnect').onclick = () => finish('You disconnected MoDiff Web.')
  byId('open').onclick = openDraft
  byId('cancel').onclick = () => {
    if (!available() || !review) return
    port.postMessage({ type: 'cancelled', id: review.id })
    clearReview()
    status('Draft cancelled. You can send another from MoDiff Web.')
  }
  byId('details').ontoggle = () => {
    byId('json').value = review && byId('details').open ? review.json : ''
  }
  window.addEventListener('message', pair)
  window.addEventListener('pagehide', () => finish('Connection ended. Reconnect from MoDiff Web.'))
})()

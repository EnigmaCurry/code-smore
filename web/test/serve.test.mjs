// just web-test
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { copyFileSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { fileURLToPath } from 'node:url'

const SERVE = fileURLToPath(new URL('../serve.mjs', import.meta.url))

/** Runs a server and gives its address, as it prints it. */
function serve(script, args, command = process.execPath) {
  const child = spawn(command, [script, ...args], { stdio: ['ignore', 'pipe', 'inherit'] })
  const url = new Promise((yes, no) => {
    let said = ''
    child.stdout.on('data', (d) => { said += d; if (said.includes('\n')) yes(said.trim()) })
    child.on('exit', (code) => no(new Error(`it ended: ${code}`)))
    child.on('error', no)
  })
  return { url, stop: () => child.kill() }
}

test('serves the site, and nothing outside it', async () => {
  const { url, stop } = serve(SERVE, ['0'])
  try {
    const at = await url
    assert.match(at, /^http:\/\/localhost:[1-9]\d*\/$/)
    const page = await fetch(at)
    assert.equal(page.status, 200)
    assert.match(page.headers.get('content-type'), /text\/html/)
    assert.equal(page.headers.get('cache-control'), 'no-cache')
    assert.match(await page.text(), /<title>/)
    const script = await fetch(at + 'app.js')
    assert.equal(script.status, 200)
    assert.match(script.headers.get('content-type'), /javascript/)
    const wasm = await fetch(at + 'code_smore.wasm')
    assert.equal(wasm.status, 200)
    assert.equal(wasm.headers.get('content-type'), 'application/wasm')
    for (const path of ['nothing.js', '..%2fserve.mjs', '%2e%2e/%2e%2e/Cargo.toml', '..%5c..%5cCargo.toml', '%00', '%zz']) {
      assert.equal((await fetch(at + path)).status, 404, path)
    }
  } finally { stop() }
})

test('in a folder with the site beside it, as in the zip, it serves that folder', async () => {
  const folder = mkdtempSync(join(tmpdir(), 'code-smore-serve-'))
  copyFileSync(SERVE, join(folder, 'serve.mjs'))
  writeFileSync(join(folder, 'index.html'), '<title>here</title>')
  const { url, stop } = serve(join(folder, 'serve.mjs'), ['0'])
  try {
    assert.equal(await (await fetch(await url)).text(), '<title>here</title>')
  } finally { stop(); rmSync(folder, { recursive: true }) }
})

test('takes another port when 8080 is taken', async (t) => {
  const taken = createServer()
  const free = await new Promise((yes) => taken.once('error', () => yes(false)).listen(8080, '127.0.0.1', () => yes(true)))
  // either way 8080 is taken now: by this, or by something else
  const { url, stop } = serve(SERVE, [])
  try {
    const at = await url
    assert.notEqual(new URL(at).port, '8080')
    assert.equal((await fetch(at)).status, 200)
  } finally { stop(); if (free) taken.close() }
})

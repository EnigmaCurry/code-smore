// Reproducible headless screenshot generator for the Code-Smore web app.
// Usage: just screenshots (or: node web/screenshots.mjs after `just web-build`).
// Uses only Node.js built-ins + global WebSocket and headless Firefox WebDriver BiDi.
import assert from 'node:assert/strict'
import { execFile, spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

const execFileAsync = promisify(execFile)

const HERE = dirname(fileURLToPath(import.meta.url))
const REPO = resolve(HERE, '..')
const WASM = join(HERE, 'site', 'code_smore.wasm')
const OUT_DIR = join(REPO, 'docs', 'screenshots')
const FIREFOX = process.env.FIREFOX || 'firefox'

const RATE = 16000
const RAMP_S = 0.006

const MORSE = {
  A: '.-', B: '-...', C: '-.-.', D: '-..', E: '.', F: '..-.', G: '--.', H: '....', I: '..', J: '.---',
  K: '-.-', L: '.-..', M: '--', N: '-.', O: '---', P: '.--.', Q: '--.-', R: '.-.', S: '...', T: '-',
  U: '..-', V: '...-', W: '.--', X: '-..-', Y: '-.--', Z: '--..',
  0: '-----', 1: '.----', 2: '..---', 3: '...--', 4: '....-', 5: '.....', 6: '-....', 7: '--...', 8: '---..', 9: '----.',
  '<BK>': '-...-.-', '<SK>': '...-.-',
}

const QSO_TURNS = [
  { hz: 590, wpm: 20, text: 'CQ CQ DE W1AW W1AW K', pauseAfter: 1.1 },
  { hz: 730, wpm: 19, text: 'W1AW DE K6XYZ RST 579 QTH CA <BK>', pauseAfter: 1.1 },
  { hz: 590, wpm: 20, text: 'K6XYZ DE W1AW TU UR 599 73 <SK>', pauseAfter: 1.6 },
]

// Harmonious custom dark 4-color palette [surface, copy, callsigns, 2nd station] for web-themes.png.
const CUSTOM_THEME = ['#101521', '#f6c86e', '#6be5f5', '#f58ca8']

function tokenize(text) {
  return [...text.matchAll(/<[^>]+>|\S/g)].map(([m]) => m)
}

function encodeTurn(text) {
  return text.trim().split(/\s+/).map((word) => tokenize(word).map((tok) => {
    const code = MORSE[tok]
    if (!code) throw new Error(`No Morse code for token: ${tok}`)
    return code
  }))
}

function turnDuration(text, wpm) {
  const unit = 1.2 / wpm
  const words = encodeTurn(text)
  let units = 0
  words.forEach((chars, wi) => {
    if (wi > 0) units += 7
    chars.forEach((code, ci) => {
      if (ci > 0) units += 3
      for (let ei = 0; ei < code.length; ei++) {
        if (ei > 0) units += 1
        units += code[ei] === '-' ? 3 : 1
      }
    })
  })
  return units * unit
}

function mulberry32(seed) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Synthesizes a 100% deterministic 16 kHz mono 16-bit PCM WAV of the 3-turn two-station QSO. */
function synthesizeQso() {
  const leadIn = 1.25
  const spans = []
  let cursor = leadIn
  for (const turn of QSO_TURNS) {
    const dur = turnDuration(turn.text, turn.wpm)
    spans.push({ ...turn, start: cursor, end: cursor + dur })
    cursor += dur + turn.pauseAfter
  }
  const totalSeconds = cursor
  const totalSamples = Math.ceil(totalSeconds * RATE)
  const samples = new Float32Array(totalSamples)

  // Deterministic band-limited receiver noise (biquad bandpass around 660 Hz, Q=0.7 -> ~340–1280 Hz passband)
  // plus a small broadband floor so the 300–1200 Hz waterfall shows natural radio texture.
  const rand = mulberry32(0x57314157)
  const f0 = 660
  const Q = 0.7
  const w0 = (2 * Math.PI * f0) / RATE
  const alpha = Math.sin(w0) / (2 * Q)
  const a0 = 1 + alpha
  const b0 = alpha / a0
  const b2 = -alpha / a0
  const a1 = (-2 * Math.cos(w0)) / a0
  const a2 = (1 - alpha) / a0
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0

  for (let i = 0; i < totalSamples; i++) {
    // Box-Muller Gaussian sample
    const u1 = Math.max(1e-7, rand())
    const u2 = rand()
    const g = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2)
    const y = b0 * g + b2 * x2 - a1 * y1 - a2 * y2
    x2 = x1; x1 = g
    y2 = y1; y1 = y
    samples[i] = 0.032 * y + 0.005 * g
  }

  // Key each turn with 6 ms raised-cosine ramps and gentle slow QSB fading.
  const rampSamples = Math.round(RAMP_S * RATE)
  spans.forEach((span, ti) => {
    const unit = 1.2 / span.wpm
    const words = encodeTurn(span.text)
    const amp = ti === 1 ? 0.34 : 0.38
    const qsbRate = ti === 1 ? 0.14 : 0.11
    const qsbPhase = ti * 1.9 + 0.4
    let t = span.start

    words.forEach((chars, wi) => {
      if (wi > 0) t += 7 * unit
      chars.forEach((code, ci) => {
        if (ci > 0) t += 3 * unit
        for (let ei = 0; ei < code.length; ei++) {
          if (ei > 0) t += unit
          const dur = (code[ei] === '-' ? 3 : 1) * unit
          const s0 = Math.round(t * RATE)
          const s1 = Math.min(totalSamples, Math.round((t + dur) * RATE))
          const len = s1 - s0
          const r = Math.min(rampSamples, Math.floor(len / 2))
          for (let k = 0; k < len; k++) {
            let env = 1
            if (k < r) env = 0.5 - 0.5 * Math.cos((Math.PI * k) / r)
            else if (k >= len - r) env = 0.5 - 0.5 * Math.cos((Math.PI * (len - 1 - k)) / r)
            const idx = s0 + k
            const sec = idx / RATE
            const qsb = 1 - 0.12 * (0.5 - 0.5 * Math.cos(2 * Math.PI * qsbRate * sec + qsbPhase))
            samples[idx] += amp * qsb * env * Math.sin(2 * Math.PI * span.hz * sec)
          }
          t += dur
        }
      })
    })
  })

  // Encode 16-bit mono PCM WAV buffer.
  const pcm = new Int16Array(totalSamples)
  for (let i = 0; i < totalSamples; i++) {
    pcm[i] = Math.max(-32768, Math.min(32767, Math.round(samples[i] * 32767)))
  }
  const wav = Buffer.allocUnsafe(44 + pcm.byteLength)
  wav.write('RIFF', 0, 'ascii')
  wav.writeUInt32LE(36 + pcm.byteLength, 4)
  wav.write('WAVEfmt ', 8, 'ascii')
  wav.writeUInt32LE(16, 16)
  wav.writeUInt16LE(1, 20)
  wav.writeUInt16LE(1, 22)
  wav.writeUInt32LE(RATE, 24)
  wav.writeUInt32LE(RATE * 2, 28)
  wav.writeUInt16LE(2, 32)
  wav.writeUInt16LE(16, 34)
  wav.write('data', 36, 'ascii')
  wav.writeUInt32LE(pcm.byteLength, 40)
  Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength).copy(wav, 44)

  return { wav, spans, totalSeconds }
}

/** Spawns `node web/serve.mjs 0` and resolves with `{ child, url }`. */
function startServer(onSpawn) {
  return new Promise((resolvePromise, reject) => {
    const child = spawn(process.execPath, [join(HERE, 'serve.mjs'), '0'], {
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    onSpawn?.(child)
    let out = ''
    let err = ''
    const timer = setTimeout(() => {
      try { child.kill('SIGKILL') } catch { /* ignore */ }
      reject(new Error(`Timed out waiting for serve.mjs:\n${out}\n${err}`))
    }, 10_000)

    child.stdout.on('data', (chunk) => {
      out += chunk.toString()
      const m = out.match(/https?:\/\/(?:localhost|127\.0\.0\.1):(\d+)\//)
      if (m) {
        clearTimeout(timer)
        resolvePromise({ child, url: `http://127.0.0.1:${m[1]}/` })
      }
    })
    child.stderr.on('data', (chunk) => { err += chunk.toString() })
    child.once('error', (e) => { clearTimeout(timer); reject(e) })
    child.once('exit', (code) => {
      clearTimeout(timer)
      reject(new Error(`serve.mjs exited early with code ${code}:\n${out}\n${err}`))
    })
  })
}

/** Launches headless Firefox with an isolated profile and resolves with `{ child, wsUrl }`. */
function startFirefox(tmpDir, onSpawn) {
  const profileDir = join(tmpDir, 'profile')
  return mkdir(profileDir, { recursive: true }).then(() => new Promise((resolvePromise, reject) => {
    const child = spawn(FIREFOX, [
      '--headless',
      '--no-remote',
      '--remote-debugging-port=0',
      '--profile', profileDir,
      'about:blank',
    ], {
      stdio: ['ignore', 'pipe', 'pipe'],
      env: {
        ...process.env,
        HOME: tmpDir,
        XDG_CONFIG_HOME: join(tmpDir, 'cfg'),
        XDG_CACHE_HOME: join(tmpDir, 'cache'),
        MOZ_HEADLESS: '1',
      },
    })
    onSpawn?.(child)
    let logs = ''
    const timer = setTimeout(() => {
      try { child.kill('SIGKILL') } catch { /* ignore */ }
      reject(new Error(`Timed out waiting for Firefox BiDi:\n${logs}`))
    }, 20_000)

    const onData = (chunk) => {
      logs += chunk.toString()
      const m = logs.match(/WebDriver BiDi listening on (ws:\/\/127\.0\.0\.1:\d+)/)
      if (m) {
        clearTimeout(timer)
        resolvePromise({ child, wsUrl: `${m[1]}/session` })
      }
    }
    child.stdout.on('data', onData)
    child.stderr.on('data', onData)
    child.once('error', (e) => { clearTimeout(timer); reject(new Error(`Failed to launch ${FIREFOX}: ${e.message}`)) })
    child.once('exit', (code) => {
      clearTimeout(timer)
      reject(new Error(`Firefox exited early with code ${code}:\n${logs}`))
    })
  }))
}

/** Minimal WebDriver BiDi client over Node's global WebSocket. */
class BiDiClient {
  #ws
  #nextId = 1
  #pending = new Map()

  constructor(ws) {
    this.#ws = ws
    ws.addEventListener('message', (event) => {
      const msg = JSON.parse(typeof event.data === 'string' ? event.data : Buffer.from(event.data).toString())
      if (msg.id == null) return
      const entry = this.#pending.get(msg.id)
      if (!entry) return
      this.#pending.delete(msg.id)
      clearTimeout(entry.timer)
      if (msg.type === 'error') entry.reject(new Error(`BiDi ${entry.method} failed: ${msg.error}: ${msg.message}`))
      else entry.resolve(msg.result)
    })
    ws.addEventListener('close', () => {
      for (const [, entry] of this.#pending) {
        clearTimeout(entry.timer)
        entry.reject(new Error(`BiDi WebSocket closed while waiting for ${entry.method}`))
      }
      this.#pending.clear()
    })
  }

  static connect(url) {
    return new Promise((resolvePromise, reject) => {
      const ws = new WebSocket(url)
      const timer = setTimeout(() => { ws.close(); reject(new Error(`Timed out connecting to ${url}`)) }, 10_000)
      ws.addEventListener('open', () => { clearTimeout(timer); resolvePromise(new BiDiClient(ws)) }, { once: true })
      ws.addEventListener('error', (e) => { clearTimeout(timer); reject(new Error(`WebSocket error: ${e.message ?? e}`)) }, { once: true })
    })
  }

  send(method, params = {}, timeoutMs = 30_000) {
    const id = this.#nextId++
    return new Promise((resolvePromise, reject) => {
      const timer = setTimeout(() => {
        this.#pending.delete(id)
        reject(new Error(`BiDi ${method} timed out after ${timeoutMs} ms`))
      }, timeoutMs)
      this.#pending.set(id, { resolve: resolvePromise, reject, method, timer })
      this.#ws.send(JSON.stringify({ id, method, params }))
    })
  }

  async eval(context, expression, { awaitPromise = false, timeoutMs = 30_000 } = {}) {
    const res = await this.send('script.evaluate', {
      expression,
      target: { context },
      awaitPromise,
      resultOwnership: 'none',
    }, timeoutMs)
    if (res.type === 'exception') {
      const text = res.exceptionDetails?.text ?? JSON.stringify(res.exceptionDetails)
      throw new Error(`Page JS exception: ${text}`)
    }
    return unpackRemote(res.result)
  }

  close() {
    try { this.#ws.close() } catch { /* ignore */ }
  }
}

function unpackRemote(val) {
  if (!val) return undefined
  switch (val.type) {
    case 'undefined': return undefined
    case 'null': return null
    case 'string':
    case 'number':
    case 'boolean':
      return val.value
    case 'array':
      return (val.value ?? []).map(unpackRemote)
    case 'object': {
      const out = {}
      for (const [k, v] of val.value ?? []) out[typeof k === 'string' ? k : unpackRemote(k)] = unpackRemote(v)
      return out
    }
    default:
      return val.value
  }
}

function verifyPng(buf, expectedW, expectedH, label) {
  const sig = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
  assert.ok(buf.length >= 24 && buf.subarray(0, 8).equals(sig), `${label}: invalid PNG signature`)
  const width = buf.readUInt32BE(16)
  const height = buf.readUInt32BE(20)
  assert.equal(width, expectedW, `${label}: expected width ${expectedW}, got ${width}`)
  assert.equal(height, expectedH, `${label}: expected height ${expectedH}, got ${height}`)
  return { width, height, bytes: buf.length }
}

async function settle(bidi, context, frames = 4) {
  await bidi.eval(context, `new Promise((resolve) => {
    let n = ${frames};
    const tick = () => (--n <= 0 ? resolve(true) : requestAnimationFrame(tick));
    requestAnimationFrame(tick);
  })`, { awaitPromise: true })
}

async function scrub(bidi, context, seconds) {
  await bidi.eval(context, `(() => {
    const seek = document.getElementById('seek');
    seek.value = ${JSON.stringify(String(seconds.toFixed(2)))};
    seek.dispatchEvent(new Event('input', { bubbles: true }));
    if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
  })()`)
  await settle(bidi, context, 4)
}

async function optimizePng(filePath) {
  try {
    await execFileAsync('magick', [
      filePath,
      '-strip',
      '+set', 'date:create',
      '+set', 'date:modify',
      '-define', 'png:compression-level=9',
      '-define', 'png:compression-filter=5',
      filePath,
    ])
    return await readFile(filePath)
  } catch {
    return null
  }
}

async function stopChild(child) {
  if (!child || child.exitCode != null) return
  child.kill('SIGTERM')
  await new Promise((resolvePromise) => {
    const timer = setTimeout(() => {
      try { child.kill('SIGKILL') } catch { /* ignore */ }
      resolvePromise()
    }, 3000)
    child.once('exit', () => { clearTimeout(timer); resolvePromise() })
  })
}

async function main() {
  if (!existsSync(WASM)) {
    console.error(`Missing ${WASM}.\nRun \`just screenshots\` (or \`just web-build\` first) to compile the WebAssembly decoder.`)
    process.exit(1)
  }

  const tmpDir = await mkdtemp(join(tmpdir(), 'code-smore-shots-'))
  let serverChild = null
  let firefoxChild = null
  let bidi = null
  let cleanupPromise = null

  const cleanup = () => (cleanupPromise ??= (async () => {
    bidi?.close()
    await Promise.all([stopChild(firefoxChild), stopChild(serverChild)])
    await rm(tmpDir, { recursive: true, force: true })
  })())

  const onSignal = (sig) => {
    cleanup().finally(() => process.exit(sig === 'SIGINT' ? 130 : 143))
  }
  process.once('SIGINT', onSignal)
  process.once('SIGTERM', onSignal)

  try {
    const { wav, spans, totalSeconds } = synthesizeQso()
    const wavPath = join(tmpDir, 'qso.wav')
    await writeFile(wavPath, wav)

    const srv = await startServer((c) => { serverChild = c })
    const ff = await startFirefox(tmpDir, (c) => { firefoxChild = c })

    bidi = await BiDiClient.connect(ff.wsUrl)
    await bidi.send('session.new', { capabilities: {} })
    const tree = await bidi.send('browsingContext.getTree', {})
    const context = tree.contexts[0].context

    await bidi.send('browsingContext.setViewport', {
      context,
      viewport: { width: 1280, height: 800 },
      devicePixelRatio: 2,
    })
    await bidi.send('browsingContext.navigate', {
      context,
      url: srv.url,
      wait: 'complete',
    })
    await settle(bidi, context, 4)

    // Load the synthesized QSO WAV through the real hidden #file input.
    const located = await bidi.send('browsingContext.locateNodes', {
      context,
      locator: { type: 'css', value: '#file' },
    })
    assert.ok(located.nodes?.length > 0, 'Could not locate #file input')
    await bidi.send('input.setFiles', {
      context,
      element: { sharedId: located.nodes[0].sharedId },
      files: [wavPath],
    })

    // Wait for WASM decode to finish completely.
    const decoded = await bidi.eval(context, `new Promise((resolve, reject) => {
      const deadline = performance.now() + 60_000;
      const poll = () => {
        const problem = document.getElementById('problem');
        if (problem && !problem.hidden) return reject(new Error('App error: ' + problem.textContent));
        const live = document.getElementById('live');
        const player = document.getElementById('player');
        const toggle = document.getElementById('toggle');
        const msgs = [...document.querySelectorAll('#messages .message')];
        if (live.hidden && !player.hidden && toggle.textContent.includes('START') && msgs.length >= 3) {
          return resolve({
            lanes: document.getElementById('transcript').classList.contains('lanes'),
            telemetry: {
              wpm: document.getElementById('wpm').textContent,
              snr: document.getElementById('snr').textContent,
              rst: document.getElementById('rst').textContent,
              confidence: document.getElementById('confidence').textContent,
            },
            messages: msgs.map((m) => ({
              lane: m.classList.contains('lane1') ? 1 : 0,
              when: m.querySelector('.when span:first-child')?.textContent ?? '',
              hz: m.querySelector('.hz')?.textContent ?? '',
              text: [...m.querySelectorAll('.word')].map((w) => w.textContent).join(' '),
              calls: [...m.querySelectorAll('.word.call')].map((w) => w.textContent),
            })),
          });
        }
        if (performance.now() > deadline) {
          return reject(new Error('Timed out waiting for decode; msgs=' + msgs.length + ' liveHidden=' + live.hidden + ' playerHidden=' + player.hidden));
        }
        setTimeout(poll, 100);
      };
      poll();
    })`, { awaitPromise: true, timeoutMs: 65_000 })

    // Verify exact decoded QSO transcript and two-lane rendering.
    const expectedTexts = QSO_TURNS.map((t) => t.text)
    const actualTexts = decoded.messages.map((m) => m.text)
    console.log('Decoded QSO transcript:')
    for (const m of decoded.messages) {
      console.log(`  [lane ${m.lane} | ${m.when} | ${m.hz}] ${m.text}`)
    }
    console.log(`Telemetry: ${decoded.telemetry.wpm}, ${decoded.telemetry.snr}, RST ${decoded.telemetry.rst}, Conf ${decoded.telemetry.confidence}`)

    assert.ok(decoded.lanes, 'Expected two-lane transcript (.lanes)')
    assert.ok(decoded.messages.some((m) => m.lane === 1), 'Expected a second-station message (.lane1)')
    assert.deepEqual(actualTexts, expectedTexts, `Decoded transcript mismatch:\n  expected: ${JSON.stringify(expectedTexts)}\n  actual:   ${JSON.stringify(actualTexts)}`)
    const allCalls = new Set(decoded.messages.flatMap((m) => m.calls))
    assert.ok(allCalls.has('W1AW') && allCalls.has('K6XYZ'), `Expected W1AW and K6XYZ highlighted as callsigns, got: ${[...allCalls]}`)

    // Bookmark all 3 QSO transmissions so the default Bookmarks tab in History is populated
    // with real bookmarked entries (including WAV download buttons).
    const bookmarked = await bidi.eval(context, `new Promise((resolve, reject) => {
      const marks = [...document.querySelectorAll('#messages .message .mark')];
      if (marks.length !== 3) return reject(new Error('Expected 3 bookmark buttons, found ' + marks.length));
      for (const btn of marks) btn.click();
      const deadline = performance.now() + 15_000;
      const poll = () => {
        const problem = document.getElementById('problem');
        if (problem && !problem.hidden) return reject(new Error('Bookmark error: ' + problem.textContent));
        const allMarked = [...document.querySelectorAll('#messages .message .mark')].every((b) => b.classList.contains('on'));
        const pastCards = [...document.querySelectorAll('#past article.old')];
        const bookmarksActive = document.getElementById('bookmarks')?.getAttribute('aria-pressed') === 'true';
        const allSaved = pastCards.length === 3 && pastCards.every((a) => a.querySelector('.icon.on'));
        if (allMarked && bookmarksActive && allSaved) {
          return resolve({ count: pastCards.length, bookmarksActive });
        }
        if (performance.now() > deadline) {
          return reject(new Error('Timed out waiting for bookmarks: marked=' + allMarked + ' cards=' + pastCards.length + ' active=' + bookmarksActive));
        }
        setTimeout(poll, 50);
      };
      poll();
    })`, { awaitPromise: true, timeoutMs: 20_000 })
    assert.equal(bookmarked.count, 3, 'Expected 3 bookmarked QSO entries in History > Bookmarks')
    assert.ok(bookmarked.bookmarksActive, 'Expected Bookmarks tab to be selected by default')

    await mkdir(OUT_DIR, { recursive: true })
    const summary = []

    async function capture(filename, expectedW, expectedH) {
      await settle(bidi, context, 4)
      const { data } = await bidi.send('browsingContext.captureScreenshot', { context })
      const png = Buffer.from(data, 'base64')
      const info = verifyPng(png, expectedW, expectedH, filename)
      const outPath = join(OUT_DIR, filename)
      await writeFile(outPath, png)
      const optimized = await optimizePng(outPath)
      const finalInfo = optimized ? verifyPng(optimized, expectedW, expectedH, filename) : info
      summary.push({ filename, ...finalInfo })
    }

    // Mid-Turn-3 timestamp where the 8 s wide waterfall shows BOTH the end of Turn 2 (~730 Hz,
    // "CA <BK>") and the start of Turn 3 (~590 Hz, "K6XYZ") with clean margins, while scrubbing
    // inside K6XYZ so lit/unlit dits & dahs and .word.chosen show clearly.
    const heroScrub = Math.min(totalSeconds - 0.5, spans[2].start + 3.9)
    // Just after Turn 2 ends so the tall keying waterfall shows Turn 2's full "RST 579 QTH CA <BK>"
    // keying without clipping at the bottom edge.
    const tallScrub = spans[1].end + 0.35

    // -------------------------------------------------------------------------
    // 1. docs/screenshots/web-dark-wide.png (1280x800 @ 2x = 2560x1600)
    // Dark theme, Wide waterfall (both 590 Hz + 730 Hz traces), decoded dits/dahs player.
    // -------------------------------------------------------------------------
    await bidi.eval(context, `(() => {
      for (let i = 0; i < 3 && document.body.dataset.view !== 'wide'; i++) {
        document.getElementById('waterfall-view').click();
      }
      const dits = document.querySelector('input[data-setting="dits"]');
      if (!dits.checked) {
        dits.checked = true;
        dits.dispatchEvent(new Event('change', { bubbles: true }));
      }
    })()`)
    await scrub(bidi, context, heroScrub)
    await capture('web-dark-wide.png', 2560, 1600)

    // -------------------------------------------------------------------------
    // 2. docs/screenshots/web-light-tall.png (1280x800 @ 2x = 2560x1600)
    // Light ink-on-paper theme, Tall keying waterfall, amplitude waveform player,
    // multi-word selection ("RST 579 QTH CA") with floating Copy/Play popover.
    // -------------------------------------------------------------------------
    await bidi.eval(context, `(() => {
      document.querySelector('button[data-mode="light"]').click();
      for (let i = 0; i < 3 && document.body.dataset.view !== 'tall'; i++) {
        document.getElementById('waterfall-view').click();
      }
      const dits = document.querySelector('input[data-setting="dits"]');
      if (dits.checked) {
        dits.checked = false;
        dits.dispatchEvent(new Event('change', { bubbles: true }));
      }
    })()`)
    await scrub(bidi, context, tallScrub)
    const selBarVisible = await bidi.eval(context, `(() => {
      const msg = document.querySelectorAll('#messages .message')[1];
      const words = [...msg.querySelectorAll('.word')];
      const startWord = words.find((w) => w.textContent === 'RST');
      const endWord = words.find((w) => w.textContent === 'CA');
      if (!startWord || !endWord) throw new Error('Could not find RST..CA words for selection');
      const range = document.createRange();
      range.setStart(startWord.firstChild, 0);
      range.setEnd(endWord.firstChild, endWord.firstChild.length);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      document.dispatchEvent(new Event('selectionchange'));
      const bar = document.getElementById('selection-bar');
      const play = document.getElementById('play-selection');
      return !bar.hidden && !play.disabled;
    })()`)
    assert.ok(selBarVisible, 'Expected #selection-bar with enabled Play button in web-light-tall.png')
    await capture('web-light-tall.png', 2560, 1600)

    // -------------------------------------------------------------------------
    // 3. docs/screenshots/web-themes.png (1280x800 @ 2x = 2560x1600)
    // Settings panel open over the decoded QSO with custom 4-color palette and color picker open.
    // -------------------------------------------------------------------------
    await bidi.eval(context, `((palette) => {
      window.getSelection()?.removeAllRanges();
      document.dispatchEvent(new Event('selectionchange'));
      document.querySelector('button[data-mode="dark"]').click();
      for (let i = 0; i < 3 && document.body.dataset.view !== 'wide'; i++) {
        document.getElementById('waterfall-view').click();
      }
      document.getElementById('open-settings').click();
      const details = document.getElementById('choose-colors');
      details.open = true;
      const input = document.querySelector('#color-picker input');
      palette.forEach((hex, role) => {
        document.querySelector('#swatches .swatch[data-role="' + role + '"]').click();
        input.value = hex;
        input.dispatchEvent(new Event('input', { bubbles: true }));
      });
      // Highlight the Copy swatch so the picker displays a vibrant hue.
      document.querySelector('#swatches .swatch[data-role="1"]').click();
      input.blur();
      // Hide the transient Firefox overlay scrollbar before scrolling so captures stay 100% deterministic.
      const dialog = document.getElementById('settings');
      dialog.style.scrollbarWidth = 'none';
      dialog.scrollTop = dialog.scrollHeight - dialog.clientHeight;
      if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
    })(${JSON.stringify(CUSTOM_THEME)})`)
    await scrub(bidi, context, heroScrub)
    await capture('web-themes.png', 2560, 1600)

    // -------------------------------------------------------------------------
    // 4. docs/screenshots/web-mobile.png (390x844 @ 2x = 780x1688)
    // Mobile portrait single-column layout: wide waterfall, two-lane QSO copy, waveform player.
    // -------------------------------------------------------------------------
    await bidi.eval(context, `(() => {
      document.getElementById('theme-reset').click();
      document.getElementById('choose-colors').open = false;
      const dialog = document.getElementById('settings');
      dialog.style.scrollbarWidth = '';
      dialog.close();
      for (let i = 0; i < 3 && document.body.dataset.view !== 'wide'; i++) {
        document.getElementById('waterfall-view').click();
      }
      const dits = document.querySelector('input[data-setting="dits"]');
      if (dits.checked) {
        dits.checked = false;
        dits.dispatchEvent(new Event('change', { bubbles: true }));
      }
    })()`)
    await bidi.send('browsingContext.setViewport', {
      context,
      viewport: { width: 390, height: 844 },
      devicePixelRatio: 2,
    })
    await scrub(bidi, context, heroScrub)
    await capture('web-mobile.png', 780, 1688)

    console.log('Generated screenshots:')
    for (const s of summary) {
      console.log(`  docs/screenshots/${s.filename}: ${s.width}x${s.height} (${(s.bytes / 1024).toFixed(1)} KiB)`)
    }

    await bidi.send('session.end', {})
  } finally {
    process.off('SIGINT', onSignal)
    process.off('SIGTERM', onSignal)
    await cleanup()
  }
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})

// Decodes and keeps the recording, away from the page: neither waits for the other.
import { Decoder } from './decoder.js'
import { RATE, Recording, Resampler } from './recording.js'

const wasm = fetch(new URL('code_smore.wasm', import.meta.url)).then(async (r) => {
  if (!r.ok) throw new Error(`code_smore.wasm: ${r.status}`)
  return WebAssembly.compile(await r.arrayBuffer())
})
wasm.catch(() => {})        // told when it is wanted

const recording = new Recording()
const BEHIND = 30           // seconds of sound not yet decoded: too slow
let receiving = null
let lock = { hz: null, width: 120 }
let deaf = false

class Receiving {
  pieces = []
  waiting = 0
  scheduled = false
  over = false

  constructor(module, id, rate) {
    this.id = id
    this.offset = recording.seconds
    this.decoder = new Decoder(module, RATE)
    this.resampler = new Resampler(rate)
    this.locked = lock
    if (lock.hz) this.decoder.lock(lock.hz, lock.width)
  }

  /** Live sound. */
  take(piece) {
    if (this.over) return
    this.pieces.push(this.resampler.push(piece))
    this.waiting += this.pieces.at(-1).length
    if (this.waiting > BEHIND * RATE) return fail(this.id, 'This device is too slow to decode')
    if (this.scheduled) return
    this.scheduled = true
    // all that has come in by then: when behind, larger pieces take less work
    setTimeout(() => {
      this.scheduled = false
      if (this.over || !this.waiting) return
      const all = new Float32Array(this.waiting)
      let at = 0
      for (const p of this.pieces) { all.set(p, at); at += p.length }
      this.pieces = []
      this.waiting = 0
      attempt(this.id, () => this.decode(all, deaf))
    })
  }

  decode(samples, silent) {
    recording.write(samples)
    if (this.locked !== lock) { this.locked = lock; this.decoder.lock(lock.hz, lock.width) }
    // what the page plays was received before
    const copy = this.decoder.push(silent ? new Float32Array(samples.length) : samples)
    const rows = this.decoder.waterfall()
    postMessage({ type: 'copy', id: this.id, offset: this.offset, copy, rows }, [rows.buffer])
  }

  /** A whole recording, as fast as it goes, with room in between for what the user does. */
  async file(samples) {
    const step = RATE / 2
    for (let at = 0; at < samples.length && !this.over; at += step) {
      this.decode(samples.subarray(at, at + step), false)
      postMessage({ type: 'progress', id: this.id, done: Math.min(1, (at + step) / samples.length) })
      await new Promise((r) => setTimeout(r))
    }
    if (!this.over) this.close(true)
  }

  close(finished = false) {
    if (this.over) return
    this.over = true
    if (receiving === this) receiving = null
    const copy = { ...this.decoder.close(), end: true }
    postMessage({ type: 'closed', id: this.id, offset: this.offset, copy, finished })
  }
}

function fail(id, why) {
  if (receiving?.id === id) { receiving.over = true; receiving = null }
  postMessage({ type: 'failed', id, why })
}

async function attempt(id, what) {
  try { await what() } catch (e) { console.error(e); fail(id, `The decoder failed: ${e.message}`) }
}

let wanted = 0

const on = {
  open({ id, rate, port, samples }) {
    wanted = id
    return attempt(id, async () => {
      const module = await wasm
      if (wanted !== id) return           // stopped while it loaded
      receiving = new Receiving(module, id, rate)
      const mine = receiving
      if (port) port.onmessage = ({ data }) => mine.take(data)
      else await mine.file(samples)
    })
  },
  stop({ id }) {
    wanted = 0
    if (receiving) attempt(id, () => receiving.close())
  },
  lock({ hz, width }) { lock = { hz, width } },
  deaf({ on }) { deaf = on },
  read({ ask, from, to }) {
    const pcm = recording.read(from, to)
    // the beginning of it may be gone
    postMessage({ type: 'sound', ask, pcm, from: Math.max(from, recording.seconds - recording.capacity / RATE, 0) }, pcm ? [pcm.buffer] : [])
  },
}

onmessage = ({ data }) => on[data.type](data)

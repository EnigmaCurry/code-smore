// Decodes and keeps the recording, away from the page: neither waits for the other.
import { BandSim, Decoder, instantiate } from './decoder.js'
import { RATE, Recording, Resampler } from './recording.js'

const wasm = fetch(new URL('code_smore.wasm', import.meta.url)).then(async (r) => {
  if (!r.ok) throw new Error(`code_smore.wasm: ${r.status}`)
  return instantiate(await WebAssembly.compile(await r.arrayBuffer()))
})
wasm.catch(() => {})        // told when it is wanted

const recording = new Recording()
const BEHIND = 30           // seconds of sound not yet decoded: too slow
const SIM_STEP_MS = 100
const SIM_MAX_LAG_MS = 500
let receiving = null
let lock = { hz: null, width: 120 }
let deaf = false
let simSound = false
let simPreset = 'quiet'
let simNoise = true

class Receiving {
  pieces = []
  waiting = 0
  scheduled = false
  over = false
  sim = null
  timer = null

  constructor(exports, id, rate) {
    this.exports = exports
    this.id = id
    this.offset = recording.seconds
    this.decoder = new Decoder(exports, RATE)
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

  /** Live simulated CW band paced at 100 ms chunks with drift compensation. */
  simulate({ preset, seedLo = 0, seedHi = 0, noise = true }) {
    this.sim = new BandSim(this.exports, RATE, preset, seedLo, seedHi, noise)
    const chunk = Math.round(RATE * SIM_STEP_MS / 1000)
    let nextDue = performance.now()
    const tick = () => {
      if (this.over || !this.sim) return
      const now = performance.now()
      if (now - nextDue > SIM_MAX_LAG_MS) nextDue = now
      attempt(this.id, () => {
        if (this.over || !this.sim) return
        const samples = this.sim.next(chunk)
        this.decode(samples, false)
        if (simSound && !this.over) postMessage({ type: 'sim-audio', id: this.id, samples, rate: RATE }, [samples.buffer])
      })
      if (this.over || !this.sim) return
      nextDue += SIM_STEP_MS
      this.timer = setTimeout(tick, Math.max(0, nextDue - performance.now()))
    }
    tick()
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

  stopSim() {
    clearTimeout(this.timer)
    this.timer = null
    this.sim?.close()
    this.sim = null
  }

  close(finished = false) {
    if (this.over) return
    this.over = true
    this.stopSim()
    if (receiving === this) receiving = null
    const copy = { ...this.decoder.close(), end: true }
    postMessage({ type: 'closed', id: this.id, offset: this.offset, copy, finished })
  }
}

function fail(id, why) {
  if (receiving?.id === id) {
    receiving.over = true
    receiving.stopSim()
    receiving = null
    simSound = false
  }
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
      const exports = await wasm
      if (wanted !== id) return           // stopped while it loaded
      if (receiving) receiving.close()
      receiving = new Receiving(exports, id, rate)
      const mine = receiving
      if (port) port.onmessage = ({ data }) => mine.take(data)
      else await mine.file(samples)
    })
  },
  start({ id, rate = RATE, sim }) {
    wanted = id
    simPreset = sim?.preset ?? 'quiet'
    simSound = Boolean(sim?.sound)
    simNoise = sim?.noise ?? true
    return attempt(id, async () => {
      const exports = await wasm
      if (wanted !== id) return           // stopped while it loaded
      if (receiving) receiving.close()
      receiving = new Receiving(exports, id, rate)
      receiving.simulate({ ...sim, preset: simPreset, noise: simNoise })
    })
  },
  stop({ id }) {
    wanted = 0
    simSound = false
    if (receiving) attempt(id, () => receiving.close())
  },
  lock({ hz, width }) { lock = { hz, width } },
  deaf({ on }) { deaf = on },
  'sim-preset'({ preset }) {
    simPreset = preset
    receiving?.sim?.setPreset(preset)
  },
  'sim-noise'({ on }) {
    simNoise = Boolean(on)
    receiving?.sim?.setNoise(simNoise)
  },
  'sim-sound'({ on }) { simSound = !!on },
  read({ ask, from, to }) {
    const pcm = recording.read(from, to)
    // the beginning of it may be gone
    postMessage({ type: 'sound', ask, pcm, from: Math.max(from, recording.seconds - recording.capacity / RATE, 0) }, pcm ? [pcm.buffer] : [])
  },
}

onmessage = ({ data }) => on[data.type](data)

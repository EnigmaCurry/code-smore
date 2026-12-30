// The receiver and band simulator, native/, as WebAssembly.
import { parseCopy } from './transcript.js'

/** Hz of the waterfall's first and last column, which is all that the decoder listens to. */
export const LOW = 300
export const HIGH = 1200
export const COLUMNS = 145
export const SIM_PRESETS = Object.freeze({ quiet: 0, normal: 1, busy: 2, dx: 3 })

export function presetId(preset) {
  if (typeof preset === 'number') return preset >= 0 && preset <= 3 ? preset | 0 : SIM_PRESETS.quiet
  return SIM_PRESETS[String(preset ?? '').toLowerCase()] ?? SIM_PRESETS.quiet
}

/** Instantiates a WebAssembly.Module once so Decoder and BandSim share linear memory and weights. */
export function instantiate(wasm) {
  if (wasm instanceof WebAssembly.Module) return new WebAssembly.Instance(wasm, {}).exports
  if (wasm instanceof WebAssembly.Instance) return wasm.exports
  return wasm
}

export class Decoder {
  #wasm
  #handle

  /** wasm: exports from instantiate(), a WebAssembly.Instance, or a WebAssembly.Module. */
  constructor(wasm, rate) {
    this.#wasm = instantiate(wasm)
    if (this.#wasm.columns() !== COLUMNS) throw new Error('code_smore.wasm is of another version')
    this.#handle = this.#wasm.open(rate)
    if (!this.#handle) throw new Error(this.#text(1000).split('\0')[0])
  }

  // the memory may have moved with any call: look at it anew each time
  #bytes(count) { return new Uint8Array(this.#wasm.memory.buffer, this.#wasm.output() >>> 0, count) }
  #text(count) { return new TextDecoder().decode(this.#bytes(count)) }

  /** Samples, -1 to 1, to what they brought. */
  push(samples) {
    const at = this.#wasm.input(samples.length) >>> 0
    new Float32Array(this.#wasm.memory.buffer, at, samples.length).set(samples)
    return parseCopy(this.#text(this.#wasm.push(this.#handle)))
  }

  /** The waterfall's new rows, oldest first, COLUMNS bytes each. */
  waterfall() { return this.#bytes(this.#wasm.waterfall(this.#handle)).slice() }

  /** Copy only the signal at this pitch; null: any. */
  lock(hz, width) { this.#wasm.lock(this.#handle, hz ?? 0, width) }

  /** The last of the copy. */
  close() {
    const handle = this.#handle
    this.#handle = 0
    return parseCopy(this.#text(this.#wasm.close(handle)))
  }
}

export class BandSim {
  #wasm
  #handle

  /** wasm: exports from instantiate(), a WebAssembly.Instance, or a WebAssembly.Module. */
  constructor(wasm, rate, preset = SIM_PRESETS.quiet, seedLo = 0, seedHi = 0, noise = true) {
    this.#wasm = instantiate(wasm)
    this.#handle = this.#wasm.sim_open(rate, presetId(preset), seedLo >>> 0, seedHi >>> 0)
    if (!this.#handle) throw new Error('Could not open the simulated band')
    if (!noise) this.#wasm.sim_set_noise(this.#handle, 0)
  }

  /** Generates `count` mono f32 samples in [-0.98, 0.98], copied out of WASM linear memory. */
  next(count) {
    if (!this.#handle || !(count > 0)) return new Float32Array(0)
    const at = this.#wasm.sim_next(this.#handle, count) >>> 0
    return new Float32Array(this.#wasm.memory.buffer, at, count).slice()
  }

  /** Switches preset smoothly (~20 ms crossfade). */
  setPreset(preset) {
    if (!this.#handle) return
    this.#wasm.sim_set_preset(this.#handle, presetId(preset))
  }

  /** Enables or disables the simulated receiver noise floor (~20 ms ramp mid-stream). */
  setNoise(enabled) {
    if (!this.#handle) return
    this.#wasm.sim_set_noise(this.#handle, enabled ? 1 : 0)
  }

  close() {
    const handle = this.#handle
    this.#handle = 0
    if (handle) this.#wasm.sim_close(handle)
  }
}

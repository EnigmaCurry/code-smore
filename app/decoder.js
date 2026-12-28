// The receiver, native/, as WebAssembly.
import { parseCopy } from './transcript.js'

/** Hz of the waterfall's first and last column, which is all that the decoder listens to. */
export const LOW = 300
export const HIGH = 1200
export const COLUMNS = 145

export class Decoder {
  #wasm
  #handle

  /** wasm: a WebAssembly.Module of code_smore.wasm. */
  constructor(wasm, rate) {
    this.#wasm = new WebAssembly.Instance(wasm, {}).exports
    if (this.#wasm.columns() !== COLUMNS) throw new Error('code_smore.wasm is of another version')
    this.#handle = this.#wasm.open(rate)
    if (!this.#handle) throw new Error(this.#text(1000).split('\0')[0])
  }

  // the memory may have moved with any call: look at it anew each time
  #bytes(count) { return new Uint8Array(this.#wasm.memory.buffer, this.#wasm.output(), count) }
  #text(count) { return new TextDecoder().decode(this.#bytes(count)) }

  /** Samples, -1 to 1, to what they brought. */
  push(samples) {
    const at = this.#wasm.input(samples.length)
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

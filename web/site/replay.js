// The waterfall of a sound that is there as a whole, at any place in it: for playing a recording.
import { COLUMNS } from './decoder.js'
import { RATE } from './recording.js'
import { LATE, ROW, Waterfall } from './waterfall.js'

// as in spectrum.rs
const DOWN = 5                  // from RATE to the 3200 Hz of the decoder
const HOP = 160
const SIZE = 512
const FIRST = 48
const RANGE = 35                // dB
const QUIET = -50

const HALF = 32
/** Keeps what would fold back out of the band. */
const FILTER = (() => {
  const f = Float32Array.from({ length: 2 * HALF + 1 }, (_, i) => {
    const x = 2 * Math.PI * 1600 / RATE * (i - HALF)
    return (x ? Math.sin(x) / x : 1) * (0.54 + 0.46 * Math.cos(Math.PI * (i - HALF) / HALF))
  })
  const sum = f.reduce((a, b) => a + b)
  return f.map((v) => v / sum)
})()
const WINDOW = Float32Array.from({ length: SIZE }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / SIZE))
const [COS, SIN] = [Math.cos, Math.sin].map((f) => Float32Array.from({ length: SIZE / 2 }, (_, i) => f(2 * Math.PI * i / SIZE)))

/** In place. */
function fft(re, im) {
  for (let i = 1, j = 0; i < SIZE; i++) {
    let bit = SIZE >> 1
    for (; j & bit; bit >>= 1) j ^= bit
    j ^= bit
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]] }
  }
  for (let half = 1; half < SIZE; half *= 2) {
    const step = SIZE / 2 / half
    for (let at = 0; at < SIZE; at += 2 * half) {
      for (let k = 0; k < half; k++) {
        const [a, b] = [at + k, at + k + half]
        const [c, s] = [COS[k * step], -SIN[k * step]]
        const x = re[b] * c - im[b] * s
        const y = re[b] * s + im[b] * c
        re[b] = re[a] - x; im[b] = im[a] - y
        re[a] += x; im[a] += y
      }
    }
  }
}

const PIECE = 20                // rows that are worked out at once: a second
const APART = 10 / ROW          // rows from one place where the noise is measured to the next
const SOME = 12                 // rows that it is measured in there
const BLANK = new Uint8Array(COLUMNS)

export class Replay extends Waterfall {
  #sound = null
  #read
  #last = 0
  #pieces = new Map()
  #floors = new Map()
  /** Where it is, in rows: `rows` is the first whole one after it. */
  position = 0

  /** Another sound, if it is another. read: gives its samples, -1 to 1, from one to another, at RATE. */
  open(sound, read) {
    if (sound === this.#sound) return
    this.#sound = sound
    this.#read = read
    this.#last = Math.floor(sound.seconds / ROW)
    this.#pieces.clear()
    this.#floors.clear()
  }

  /** What was heard until then, in seconds. parts: the keying around there, as of Tape. */
  show(at, parts) {
    this.position = (at + LATE) / ROW
    this.rows = Math.ceil(this.position)
    this.marks = []
    this.letters = []
    for (const { at: begins, lane, hz, words, keying } of parts) {
      const row = (t) => (begins + t + LATE) / ROW
      const its = new Map(keying.letters.map((l) => [l, { text: l.text, call: l.call, word: words[l.word].from, column: l.column, hz, lane, from: row(l.from), to: row(l.to), maybe: false }]))
      this.letters.push(...its.values())
      for (const m of keying.marks) this.marks.push({ from: row(m.from), to: row(m.to), hz, strength: 1, letter: its.get(m.letter) ?? null })
    }
    for (const all of [this.marks, this.letters]) all.sort((a, b) => a.from - b.from)
  }

  row(y) {
    const row = this.rows - y
    if (row < 1) return BLANK
    const n = Math.floor(row / PIECE)
    if (!this.#pieces.has(n)) this.#pieces.set(n, this.#work(n * PIECE))
    const at = (row - n * PIECE) * COLUMNS
    return this.#pieces.get(n).subarray(at, at + COLUMNS)
  }

  #work(first) {
    const values = new Uint8Array(PIECE * COLUMNS)
    this.#decibels(first, PIECE).forEach((v, i) => { values[i] = Math.max(0, Math.min(255, (v - this.#floor(first + Math.floor(i / COLUMNS))) / RANGE * 255)) })
    return values
  }

  /** How loud each column is, in these rows. Row n ends n * ROW after the beginning. */
  #decibels(first, count) {
    const begins = first * HOP - SIZE
    const length = (count - 1) * HOP + SIZE
    const from = begins * DOWN - HALF
    const samples = new Float32Array(length * DOWN + 2 * HALF)
    if (from + samples.length > 0) samples.set(this.#read(Math.max(0, from), from + samples.length), Math.max(0, -from))
    const low = new Float32Array(length)
    for (let i = 0; i < length; i++) {
      let sum = 0
      for (let k = 0; k <= 2 * HALF; k++) sum += samples[i * DOWN + k] * FILTER[k]
      low[i] = sum
    }
    const all = new Float32Array(count * COLUMNS)
    for (let n = 0; n < count; n++) {
      const re = Float32Array.from(WINDOW, (w, i) => w * low[n * HOP + i])
      const im = new Float32Array(SIZE)
      fft(re, im)
      for (let c = 0; c < COLUMNS; c++) all[n * COLUMNS + c] = 10 * Math.log10(Math.max(1e-9, re[FIRST + c] ** 2 + im[FIRST + c] ** 2))
    }
    return all
  }

  /** The noise around this row. The decoder follows it as it comes; here it is the same from wherever one gets there. */
  #floor(row) {
    const n = Math.floor(row / APART)
    const part = row / APART - n
    return this.#noise(n) * (1 - part) + this.#noise(n + 1) * part
  }
  #noise(n) {
    let noise = this.#floors.get(n)
    if (noise != null) return noise
    const middle = (all) => all.sort()[all.length >> 1]
    const rows = Array.from({ length: SOME }, (_, i) => Math.round((n - 1 + 2 * i / SOME) * APART))
    const inside = rows.filter((r) => r >= SIZE / HOP && r <= this.#last)
    noise = inside.length ? Math.max(QUIET, middle(Float32Array.from(inside, (r) => middle(this.#decibels(r, 1))))) : null
    // beyond its ends, or too short to tell
    noise ??= n > 0 ? this.#noise(n - 1) : QUIET
    this.#floors.set(n, noise)
    return noise
  }
}

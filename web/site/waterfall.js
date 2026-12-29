import { COLUMNS, HIGH, LOW } from './decoder.js'

export const HEIGHT = 160           // eight seconds
const STEP = (HIGH - LOW) / (COLUMNS - 1)
const NEAR = 40
// of spectrum.rs: seconds from one row to the next, and from the middle of a row's sound to its end
const ROW = 0.05
const LATE = 0.08
const GAP = 2               // rows, at least, between the lines of two characters

export const column = (hz) => Math.max(0, Math.min(COLUMNS - 1, Math.round((hz - LOW) / STEP)))
export const pitch = (column) => LOW + column * STEP

/** Black, blue, cyan, yellow; in the byte order of an ImageData. */
const COLORS = Uint32Array.from({ length: 256 }, (_, i) => {
  const stops = [[0, 0x02030f], [70, 0x0a1e78], [130, 0x1478dc], [180, 0x28e6e6], [220, 0xe6ff32], [256, 0xffffa0]]
  const k = stops.findLastIndex(([at]) => at <= i)
  const [[a, from], [b, to]] = [stops[k], stops[k + 1]]
  const part = (shift) => {
    const p = from >> shift & 255
    const q = to >> shift & 255
    return Math.trunc(p + (q - p) * (i - a) / (b - a))
  }
  return (255 << 24 | part(0) << 16 | part(8) << 8 | part(16)) >>> 0
})

/** The picture: the newest row on top. */
export class Waterfall {
  pixels = new Uint32Array(COLUMNS * HEIGHT).fill(COLORS[0])
  #values = new Uint8Array(COLUMNS * HEIGHT)
  /** How many there have been. */
  rows = 0
  /** Those of the words still in the picture, oldest first: {text, word, column, hz, lane, from, to}; from and to are rows; maybe: may still change. */
  letters = []

  /** Rows from Decoder.waterfall. */
  add(rows) {
    const n = rows.length / COLUMNS
    const fresh = Math.min(n, HEIGHT)
    this.rows += n
    const seen = new Set(this.letters.filter((l) => this.y(l.to) < HEIGHT).map((l) => l.word))
    this.letters = this.letters.filter((l) => seen.has(l.word))
    this.#values.copyWithin(fresh * COLUMNS, 0)
    this.pixels.copyWithin(fresh * COLUMNS, 0)
    for (let y = 0; y < fresh; y++) {
      for (let x = 0; x < COLUMNS; x++) {
        const v = rows[(n - 1 - y) * COLUMNS + x]
        this.#values[y * COLUMNS + x] = v
        this.pixels[y * COLUMNS + x] = COLORS[v]
      }
    }
  }

  /** Takes away those that may still change. */
  forget() { this.letters = this.letters.filter((l) => !l.maybe) }

  /**
   * A character beside its signal. from, to: when it was keyed, in seconds after the row `start`; word: the same for all
   * of a word. The word stays at the pitch of its first character.
   */
  write({ text, word, hz, lane, from, to, maybe = false }, start) {
    const before = this.letters.findLast((l) => l.word === word)
    if (before) hz = before.hz
    if (hz == null) return
    const row = (t) => start + (t + LATE) / ROW
    // the speed is not exact: the line of the one before is to end before this one's begins
    const last = this.letters.at(-1)
    if (last) last.to = Math.max(last.from, Math.min(last.to, row(from) - GAP))
    this.letters.push({ text, word, hz, lane, column: before ? before.column + before.text.length : 0, from: row(from), to: row(to), maybe })
  }

  /** How far down the picture this row is, in rows. */
  y(row) { return this.rows + 0.5 - row }

  /** The strongest signal of the last few seconds close to this pitch. */
  nearest(hz) {
    const c = column(hz)
    const reach = Math.round(NEAR / STEP)
    let best = c
    let most = -1
    for (let x = Math.max(0, c - reach); x <= Math.min(COLUMNS - 1, c + reach); x++) {
      let sum = 0
      for (let y = 0; y < HEIGHT / 2; y++) sum += this.#values[y * COLUMNS + x]
      if (sum > most || sum === most && Math.abs(x - c) < Math.abs(best - c)) { best = x; most = sum }
    }
    return pitch(best)
  }
}

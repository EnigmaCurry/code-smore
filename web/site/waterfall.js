import { COLUMNS, HIGH, LOW } from './decoder.js'
import { codeOf } from './transcript.js'

export const HEIGHT = 160           // eight seconds
export const KEPT = 1200            // rows: a minute, for the tall one
const STEP = (HIGH - LOW) / (COLUMNS - 1)
const NEAR = 40
// of spectrum.rs: seconds from one row to the next, and from the middle of a row's sound to its end
export const ROW = 0.05
export const LATE = 0.08
const GAP = 2               // rows, at least, between the lines of two characters
const REACH = 4             // rows that a letter's marks may begin away from where they should

const rowOf = (t, start) => start + (t + LATE) / ROW

/** How little these marks, from the one `at` on, look like the code: 0 if they are just that. */
function unlike(marks, at, its, code) {
  if (!code) return 0
  const lengths = marks.slice(Math.max(0, at - 8), at + 12).map((m) => m.to - m.from)
  const [least, most] = [Math.min(...lengths), Math.max(...lengths)]
  let off = code.length - its.length
  // where there are dits and dahs
  if (most > 2 * least) its.forEach((m, k) => { if (m.to - m.from > Math.sqrt(least * most) !== (code[k] === '-')) off++ })
  const gap = (k) => (marks[k]?.from ?? Infinity) - (marks[k - 1]?.to ?? -Infinity)
  const within = Math.max(0, ...its.slice(1).map((_, k) => gap(at + k + 1)))
  // there is more room before it and after it than in it
  if (gap(at) < within * 1.4) off++
  if (gap(at + its.length) < within * 1.4) off++
  return off
}

export const column = (hz) => Math.max(0, Math.min(COLUMNS - 1, Math.round((hz - LOW) / STEP)))
export const pitch = (column) => LOW + column * STEP

/** Black, blue, cyan, yellow. */
const STOPS = [[0, 0x02030f], [70, 0x0a1e78], [130, 0x1478dc], [180, 0x28e6e6], [220, 0xe6ff32], [256, 0xffffa0]]

/** The color of each value, in the byte order of an ImageData. */
const colorsOf = (stops) => Uint32Array.from({ length: 256 }, (_, i) => {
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
  #colors = colorsOf(STOPS)
  #values = new Uint8Array(COLUMNS * KEPT)
  /** How many there have been. */
  rows = 0
  /**
   * Those of the words that are kept, oldest first: {text, word, column, hz, lane, from, to, about}; from and to are rows,
   * measured if its marks are known, else as in about; maybe: may still change.
   */
  letters = []
  /** The dits and dahs, oldest first: {from, to, hz, strength, letter}; from and to are rows; letter: whose it is, if known. */
  marks = []
  /** The one that has not ended. */
  down = null

  /** Rows from Decoder.waterfall. */
  add(rows) {
    const n = rows.length / COLUMNS
    const fresh = Math.min(n, KEPT)
    this.rows += n
    const seen = new Set(this.letters.filter((l) => this.y(l.to) < KEPT).map((l) => l.word))
    this.letters = this.letters.filter((l) => seen.has(l.word))
    this.marks = this.marks.filter((m) => this.y(m.to) < KEPT)
    this.#values.copyWithin(fresh * COLUMNS, 0)
    for (let y = 0; y < fresh; y++) this.#values.set(rows.subarray((n - 1 - y) * COLUMNS, (n - y) * COLUMNS), y * COLUMNS)
  }

  /** Empties it. */
  clear() {
    this.#values.fill(0)
    this.letters = []
    this.marks = []
    this.down = null
  }

  /** The values of the row that is so many before the newest, which is less than KEPT. */
  row(y) { return this.#values.subarray(y * COLUMNS, (y + 1) * COLUMNS) }

  /** All of its width into `pixels`, the newest row on top. */
  whole(pixels) {
    for (let y = 0; y < pixels.length / COLUMNS; y++) this.row(y).forEach((v, x) => { pixels[y * COLUMNS + x] = this.#colors[v] })
  }

  /** In other colors, also what is there already. stops: [value, 0xrrggbb] from 0 to 256; the usual ones if there are none. */
  recolor(stops = STOPS) { this.#colors = colorsOf(stops) }

  /** Into `pixels`, `across` wide and the newest row on top: only what is around the pitch that hzOf says for a row. */
  around(pixels, across, hzOf) {
    for (let y = 0; y < pixels.length / across; y++) {
      const first = column(hzOf(this.rows - y)) - (across - 1) / 2
      const row = y < KEPT ? this.row(y) : null
      for (let x = 0; x < across; x++) {
        const c = first + x
        pixels[y * across + x] = this.#colors[row?.[c] ?? 0]
      }
    }
  }

  /** New marks, [from, to, hz, strength] in seconds after the row `start`, and the one that has not ended, or null. */
  key(marks, down, start) {
    const mark = ([from, to, hz, strength]) => ({ from: rowOf(from, start), to: rowOf(to, start), hz, strength, letter: null })
    this.marks.push(...marks.map(mark))
    this.down = down && mark(down)
  }

  /** Finds out which marks are of which letter: those that begin about when it does, and look the most like it. */
  match() {
    const { marks } = this
    for (const m of marks) m.letter = null
    let free = 0
    for (const [i, l] of this.letters.entries()) {
      Object.assign(l, l.about)
      const { from, to } = l.about
      while (free < marks.length && marks[free].to < from - REACH) free++
      const code = codeOf(l.text)
      let best = null
      for (let at = free; at < marks.length && marks[at].from < from + REACH; at++) {
        const its = marks.slice(at, code ? at + code.length : undefined)
        if (!code) its.splice(Math.max(1, its.findLastIndex((m) => m.to <= to + REACH) + 1))
        const off = Math.abs(marks[at].from - from) / REACH + unlike(marks, at, its, code)
        if (!best || off < best.off) best = { off, at, its }
      }
      if (!best) continue
      // not those of the next one, if there are fewer than there should be
      const next = this.letters[i + 1]?.about.from ?? Infinity
      const its = best.its.filter((m, k) => !k || (m.from + m.to) / 2 < next)
      for (const m of its) m.letter = l
      free = best.at + its.length
      l.from = its[0].from
      l.to = its.at(-1).to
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
    const about = { from: rowOf(from, start), to: rowOf(to, start) }
    // the speed is not exact: the line of the one before is to end before this one's begins
    const last = this.letters.at(-1)
    if (last) last.about.to = last.to = Math.max(last.from, Math.min(last.to, about.from - GAP))
    this.letters.push({ text, word, hz, lane, column: before ? before.column + before.text.length : 0, ...about, about, maybe })
  }

  /** How far down the picture this row is, in rows. */
  y(row) { return this.rows + 0.5 - row }

  /** The strongest signal of the last few seconds close to this pitch. */
  nearest(hz) {
    const c = column(hz)
    const reach = Math.round(NEAR / STEP)
    const rows = Array.from({ length: HEIGHT / 2 }, (_, y) => this.row(y))
    let best = c
    let most = -1
    for (let x = Math.max(0, c - reach); x <= Math.min(COLUMNS - 1, c + reach); x++) {
      let sum = 0
      for (const row of rows) sum += row[x]
      if (sum > most || sum === most && Math.abs(x - c) < Math.abs(best - c)) { best = x; most = sum }
    }
    return pitch(best)
  }
}

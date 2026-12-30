// just web-test
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { BandSim, COLUMNS, Decoder, instantiate, presetId, SIM_PRESETS } from '../site/decoder.js'
import { fromHsv, toHsv, typed } from '../site/picker.js'
import { keyingOf, marksOf, Tape } from '../site/keying.js'
import { samplesOf, waveformOf } from '../site/player.js'
import { selectionClipOf, Session, SIM, wordClipOf } from '../site/session.js'
import { joined, RATE, Recording, Resampler, toPcm, wav } from '../site/recording.js'
import { Replay } from '../site/replay.js'
import { adaptTheme, apart, contrast, hex, isTheme, lch, normalizeTheme, random, scheme, USUAL, USUAL_DARK, USUAL_LIGHT } from '../site/theme.js'
import { add, beganAt, certain, EMPTY, expandTokenSpan, guessGoesOn, isCall, keyed, parseCopy, textOf } from '../site/transcript.js'
import { column, HEIGHT, KEPT, pitch, Waterfall } from '../site/waterfall.js'

const near = (a, b, by) => assert.ok(Math.abs(a - b) <= by, `${a} is not ${b}`)
const copy = (tokens, more = {}) => ({
  tokens: tokens.map(([text, at, hz]) => ({ text, at, hz })), guess: '', pitch: null, end: false, signal: true, level: -20, telemetry: { wpm: 20 }, ...more,
})

test('words and when they were keyed', () => {
  const at = { offset: 100, epoch: 5000, run: 1 }
  let t = add(EMPTY, copy([[' ', 0.9], ['D', 1]]), at)
  t = add(t, copy([['E', 1.6], [' ', 1.9]], { guess: 'K' }), at)
  assert.ok(t.open && t.spaced)
  t = add(t, copy([['K', 2.1]], { end: true }), at)
  assert.ok(!t.open)
  const [m] = t.messages
  assert.equal(textOf(m), 'DE K')
  assert.equal(m.id, 6000)
  near(m.words[0].from, 101, 1e-9)
  near(m.words[0].to, 101.6 + 0.12, 1e-9)       // to the end of its last character
  near(m.words[1].from, 102.1, 1e-9)
  assert.equal(m.telemetry.wpm, 20)
  t = add(t, copy([['E', 9], ['E', 9.2]], { end: true, telemetry: { wpm: null } }), at)
  assert.deepEqual(t.messages.map(textOf), ['DE K', 'EE'])
  t = add(EMPTY, copy([['E', 1]]), { ...at, after: 90_000 })
  assert.equal(t.messages[0].id, 90_001)        // not that of one in the history
})

test('two stations are in two lanes', () => {
  const say = (at, tokens, more) => copy(tokens.map(([s, hz], i) => [s, at + i * 0.3, hz]), { guess: 'X', telemetry: {}, ...more })
  let t = EMPTY
  const take = (c) => { t = add(t, c, { offset: 0, epoch: 0, run: 1 }) }
  take(say(1, [['K', 550], [' ', null], ['E', 556], ['E', 700], ['E', 550]], { pitch: 600 }))       // one crackle
  assert.deepEqual(t.messages.map(textOf), ['K EEE'])
  assert.equal(t.guessLane, 1)
  assert.ok(!guessGoesOn(t))
  assert.ok(guessGoesOn(certain(t)) && certain(t).guess === '')       // not shown: the cursor stays with the last message
  take(say(5, [['R', 600], ['R', 600], [' ', null], ['T', null]], { pitch: 600 }))
  assert.ok(guessGoesOn(t))
  take(say(9, [['S', 553]], { end: true }))
  take(say(20, [['U', 604], ['V', 550], ['W', 550]]))
  assert.deepEqual(t.messages.map((m) => [textOf(m), m.lane]), [['K EEE', 0], ['RR T', 1], ['S', 0], ['U', 1], ['VW', 0]])
})

test('prosigns are words of their own', () => {
  const t = add(EMPTY, copy([['K', 1], ['1', 1.5], ['A', 2], ['<SK>', 2.5], ['E', 3.5], ['E', 3.6]]), { offset: 0, epoch: 0, run: 1 })
  assert.equal(textOf(t.messages[0]), 'K1A <SK> EE')
})

test('callsigns', () => {
  for (const c of ['AI7XP', 'WA7PGE', 'W1AW', '2E0ABC', '9A1AA', 'K1A', 'W1AW/P', 'VE3/W1AW']) assert.ok(isCall(c), c)
  for (const c of ['CQ', '599', '5NN', 'R~', '73', '<SK>', 'QTH', 'OREGON', 'TU73']) assert.ok(!isCall(c), c)
})

test('what the decoder says', () => {
  const c = parseCopy('{"tokens":[["C",1.25,656.25],["<BK>",2.5,null]],"guess":"Q","guesses":[["Q",3.5,650.0]],"pitch":650.0,"end":false,"signal":true,"level":-20.5,"wpm":18,"snr":20.6,"hz":649.7,"rst":"579","confidence":0.956}')
  assert.deepEqual(c.tokens, [{ text: 'C', at: 1.25, hz: 656.25 }, { text: '<BK>', at: 2.5, hz: null }])
  assert.deepEqual(c.guesses, [{ text: 'Q', at: 3.5, hz: 650 }])
  assert.deepEqual(c.telemetry, { wpm: 18, snr: 21, hz: 650, rst: '579', confidence: 96 })
})

test('the recording goes round', () => {
  const r = new Recording(3, RATE)
  const all = Int16Array.from({ length: 6.5 * RATE }, (_, i) => i % 30011)
  for (let i = 0; i < all.length; i += 1601) r.write(Float32Array.from(all.subarray(i, i + 1601), (v) => v / 32768))
  assert.equal(r.seconds, 6.5)
  assert.deepEqual(r.read(4.5, 5.5), all.slice(4.5 * RATE, 5.5 * RATE))
  assert.deepEqual(r.read(1, 4), all.slice(3.5 * RATE, 4 * RATE))       // the rest of it is gone
  assert.deepEqual(r.read(6, 9), all.slice(6 * RATE))
  assert.equal(r.read(1, 3), null)
})

test('a transcript that is saved again keeps the sound that is gone from the recording', () => {
  const all = Int16Array.from({ length: 5 * RATE }, (_, i) => i % 30011)
  const piece = (from, to) => ({ pcm: all.slice(from * RATE, to * RATE), from })
  assert.deepEqual(joined(piece(0, 3), piece(2, 5)), piece(0, 5))
  assert.deepEqual(joined(piece(0, 2), piece(2, 5)), piece(0, 5))
  assert.deepEqual(joined(piece(1, 3), piece(1, 5)), piece(1, 5))
  assert.equal(joined(piece(0, 1), piece(2, 5)), null)          // some is missing between them
  assert.deepEqual(toPcm(Float32Array.of(0, 0.5, -1, 1, 2)), Int16Array.of(0, 16384, -32768, 32767, 32767))
})

test('resampling keeps the tone and takes away what would fold back', () => {
  for (const rate of [48000, 44100, 96000]) {
    const tone = (hz) => {
      const r = new Resampler(rate)
      const out = []
      for (let at = 0; at < rate; at += 4410) out.push(...r.push(Float32Array.from({ length: 4410 }, (_, i) => Math.sin(2 * Math.PI * hz * (at + i) / rate))))
      return out
    }
    const heard = tone(700)
    near(heard.length, RATE, RATE / 10 + 50)
    let error = 0
    for (let i = 1000; i < 9000; i++) error = Math.max(error, Math.abs(heard[i] - Math.sin(2 * Math.PI * 700 * i / RATE)))
    assert.ok(error < 0.01, `${rate}: ${error}`)
    assert.ok(Math.max(...tone(15300).slice(1000, 9000).map(Math.abs)) < 0.01, `${rate}: folds back`)
  }
})

test('a WAV file', async () => {
  const b = new DataView(await wav(Int16Array.of(1, -2)).arrayBuffer())
  assert.equal(b.byteLength, 48)
  assert.equal(b.getUint32(24, true), RATE)
  assert.equal(b.getInt16(46, true), -2)
})

test('a tap finds the signal beside it', () => {
  const w = new Waterfall()
  const row = new Uint8Array(COLUMNS).fill(20)
  row[column(650)] = 255
  for (let i = 0; i < 50; i++) w.add(row)
  near(w.nearest(675), 650, 4)
  near(w.nearest(900), 900, 4)          // nothing there: just where it was tapped
  w.add(new Uint8Array(COLUMNS * 500))  // more than fits
})

test('letters go down with their signal', () => {
  const w = new Waterfall()
  w.add(new Uint8Array(COLUMNS * 100))
  const write = (text, word, hz, from) => w.write({ text, word, hz, lane: 0, from, to: from + 0.5 }, 20)
  write('<SK>', 1, 600, 1)
  write('E', 1, 640, 2)
  write('T', 3, null, 3)                // of no known pitch: nowhere to write it
  assert.deepEqual(w.letters.map((l) => [l.text, l.column, l.hz]), [['<SK>', 0, 600], ['E', 4, 600]])
  near(w.y(w.letters[0].from), 100.5 - 20 - 1.08 / 0.05, 1e-9)
  assert.ok(w.letters[0].to <= w.letters[1].from - 2)
  const y = w.y(w.letters[1].to)
  w.add(new Uint8Array(COLUMNS * 10))
  near(w.y(w.letters[1].to), y + 10, 1e-9)
  w.add(new Uint8Array(COLUMNS * (KEPT - 45)))
  assert.ok(w.y(w.letters[0].to) > KEPT && w.y(w.letters[1].to) < KEPT)      // stays for the rest of its word
  w.add(new Uint8Array(COLUMNS * 45))
  assert.equal(w.letters.length, 0)
  write('A', 7, 600, 1)
  w.write({ text: 'B', word: 7, hz: 600, lane: 0, from: 2, to: 2.5, maybe: true }, 20)
  w.forget()
  assert.deepEqual(w.letters.map((l) => l.text), ['A'])
})

test('each letter has its own marks', () => {
  // N and D at 20 WPM, then a stray mark
  const w = new Waterfall()
  const u = 0.06
  const at = (units, n) => [1 + units * u, 1 + (units + n) * u, 600, 1]
  w.key([at(0, 3), at(4, 1), at(8, 3), at(12, 1), at(14, 1), at(30, 1)], null, 0)
  // where they are said to be is a little off
  w.write({ text: 'N', word: 1, hz: 600, lane: 0, from: 1.05, to: 1.4 }, 0)
  w.write({ text: 'D', word: 1, hz: 600, lane: 0, from: 1.42, to: 1.9 }, 0)
  w.match()
  assert.deepEqual(w.marks.map((m) => m.letter?.text), ['N', 'N', 'D', 'D', 'D', undefined])
  near(w.letters[1].from, (1 + 8 * u + 0.08) / 0.05, 1e-9)
  near(w.letters[1].to, (1 + 15 * u + 0.08) / 0.05, 1e-9)
  w.forget()
  w.match()
  assert.equal(w.marks.filter((m) => m.letter).length, 5)       // the same again
})

// -- the decoder itself, as the browser runs it --

function noise(seconds) {
  let seed = 1
  return Float32Array.from({ length: seconds * RATE }, () => {
    seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5
    return 0.02 * ((seed >>> 0) / 2 ** 32 - 0.5)
  })
}

/** Keyed at 20 WPM, from `at` seconds. */
function key(pcm, code, at, hz, loud) {
  let t = at * RATE
  for (const c of code) {
    const n = { '-': 3, '.': 1 }[c] * 0.06 * RATE || 2 * 0.06 * RATE
    if (c !== ' ') {
      for (let i = 0; i < n; i++) pcm[t + i] += loud * Math.min(1, Math.min(i, n - i) / RATE / 0.005) * Math.sin(2 * Math.PI * hz * (t + i) / RATE)
      t += 0.06 * RATE
    }
    t += n
  }
}

test('copies a locked station beside a louder one', () => {
  const pcm = noise(22)
  key(pcm, '-.-. --.-  -.. .  .- .. --... -..- .--.', 6, 550, 0.1)
  key(pcm, '- . ... -  - . ... -  - . ... -', 6.3, 850, 0.2)
  const wasm = new WebAssembly.Module(readFileSync(new URL('../site/code_smore.wasm', import.meta.url)))
  for (const [hz, text] of [[550, 'CQ DE AI7XP'], [850, 'TEST TEST TEST']]) {
    const d = new Decoder(wasm, RATE)
    d.lock(hz, 120)
    let t = EMPTY
    let rows = 0
    const take = (c) => { t = add(t, c, { offset: 0, epoch: 0, run: 1 }) }
    for (let i = 0; i < pcm.length; i += 1600) {
      take(d.push(pcm.subarray(i, i + 1600)))
      rows += d.waterfall().length / COLUMNS
    }
    take(d.close())
    assert.deepEqual(t.messages.map(textOf), [text])
    near(t.messages[0].words[0].from, 6, 0.6)
    near(t.messages[0].pitch, hz, 20)
    near(rows, 437, 5)
  }
})

test('the waterfall of what is played is that of the decoder', () => {
  const pcm = noise(30)
  key(pcm, '-.-. --.-  -.. .  -.-', 13, 600, 0.2)
  const wasm = new WebAssembly.Module(readFileSync(new URL('../site/code_smore.wasm', import.meta.url)))
  const d = new Decoder(wasm, RATE)
  const live = new Waterfall()
  for (let i = 0; i < pcm.length; i += 1600) { d.push(pcm.subarray(i, i + 1600)); live.add(d.waterfall()) }
  const replay = new Replay()
  const sound = { seconds: 30 }
  replay.open(sound, (from, to) => pcm.slice(from, to))
  const words = [{ text: 'CQ', from: 113 }]
  const letter = { text: 'C', call: false, word: 0, column: 0, from: 13, to: 13.66 }
  const parts = [{ at: 0, lane: 1, hz: 600, words, keying: { marks: [{ from: 13, to: 13.18, letter }], letters: [letter] } }]
  for (const at of [20, 15, 28]) {                // there and back
    replay.show(at, parts)
    let off = 0
    for (let y = 0; y < 200; y++) {
      const other = live.row(live.rows - replay.rows + y)
      replay.row(y).forEach((v, x) => { off += Math.abs(v - other[x]) / 200 / COLUMNS })
    }
    assert.ok(off < 12, `${at}: ${off} of 255`)
  }
  replay.show(15, parts)
  near(replay.nearest(620), 600, 7)
  assert.equal(replay.marks[0].letter, replay.letters[0])
  assert.equal(replay.letters[0].word, 113)
  // the first dah is where it is heard
  const loud = (t) => replay.row(replay.rows - Math.round((t + 0.08) / 0.05))[column(600)]
  assert.ok(loud(13.09) > 200 && loud(12.6) < 128)
  replay.show(0, [])
  assert.ok(replay.row(5).every((v) => !v))
})

test('letters are level with their keying', () => {
  const pcm = noise(14)
  key(pcm, '-.-. --.-  -.. .  -.-', 3, 600, 0.2)
  const wasm = new WebAssembly.Module(readFileSync(new URL('../site/code_smore.wasm', import.meta.url)))
  const d = new Decoder(wasm, RATE)
  const w = new Waterfall()
  const heard = []              // of each row, the brightness at the pitch
  const letters = []
  let wpm = null
  const take = (c) => {
    wpm = c.telemetry.wpm ?? wpm
    w.key(c.marks, c.down, 0)
    for (const t of c.tokens) if (t.text !== ' ') { w.write({ text: t.text, word: t.at, hz: 600, lane: 0, ...keyed(t, wpm) }, 0); letters.push(w.letters.at(-1)) }
  }
  for (let i = 0; i < pcm.length; i += 1600) {
    take(d.push(pcm.subarray(i, i + 1600)))
    const rows = d.waterfall()
    for (let y = 0; y < rows.length; y += COLUMNS) heard.push(rows[y + column(600)])
    w.add(rows)
  }
  take(d.close())
  assert.equal(letters.map((l) => l.text).join(''), 'CQDEK')
  // from the first row to the last with its signal; units of 60 ms: C 11, 3 between, Q 13, 5 between, D 7, 3 between, E 1, 5 between, K 9
  const begins = [0, 14, 32, 42, 48].map((units) => 3 + units * 0.06)
  letters.forEach((l, i) => near(l.from, (begins[i] + 0.08) / 0.05, 1.5))
  letters.forEach((l, i) => near(l.to - l.from, [11, 13, 7, 1, 9][i] * 0.06 / 0.05, 1.5))
  near(heard.findIndex((v) => v > 128), letters[0].from, 2)
  w.match()
  assert.equal(w.marks.map((m) => m.letter?.text).join(''), 'CCCCQQQQDDDEKKK')
  letters.forEach((l, i) => near(l.from, (begins[i] + 0.08) / 0.05, 0.3))
  letters.forEach((l, i) => near(l.to - l.from, [11, 13, 7, 1, 9][i] * 0.06 / 0.05, 0.4))
})

test('colors there and back', () => {
  for (const c of ['#000000', '#ffffff', '#90f5b0', '#22e5f5', '#ff0000', '#0000ff', '#808080']) {
    const { l, c: chroma, h } = lch(c)
    assert.ok(apart(hex(l, chroma, h), c) < 0.01, `${c} became ${hex(l, chroma, h)}`)
  }
})

const seeded = (seed) => () => (seed = seed * 16807 % 2147483647) / 2147483647
const lightOf = (stops) => stops.map(([, c]) => lch('#' + c.toString(16).padStart(6, '0')).l)

test('any colors make a scheme that can be read, dark or light', () => {
  const some = ['#000000', '#ffffff', '#808080', '#ff0000', '#00ff00', '#0000ff', '#ffff00', '#400040', '#90f5b0', '#22e5f5']
  const themes = [USUAL, USUAL_DARK, USUAL_LIGHT, ...some.flatMap((a) => some.map((b) => [a, b])), ...some.map((a) => [a, a, a, a]),
    ['#000000', '#ffffff', '#000000', '#ffffff'], ['#ffffff', '#000000', '#808080', '#7f7f7f'], ['#808080', '#90f5b0', '#90f5b1', '#8ff5b0']]
  const any = seeded(1)
  for (let i = 0; i < 120; i++) themes.push(random(i % 2 ? 'light' : 'dark', any), some.map(() => some[Math.floor(any() * some.length)]).slice(0, 4))
  for (const theme of themes) {
    assert.ok(isTheme(theme), String(theme))
    for (const mode of ['dark', 'light']) {
      const { css, stops } = scheme(theme, mode)
      const about = `${mode} ${theme}`
      for (const color of Object.values(css)) assert.match(color, /^#[0-9a-f]{6}$/)
      for (const text of ['--copy', '--call', '--other', '--mark', '--dim', '--text', '--red']) {
        for (const back of ['--back', '--panel']) assert.ok(contrast(css[text], css[back]) >= 4.5, `${about}: ${text} on ${back}`)
      }
      for (const text of ['--copy', '--call', '--other']) assert.ok(contrast(css[text], css['--chosen']) >= 4.5, `${about}: ${text} on what is chosen`)
      assert.ok(contrast(css['--mark'], css['--warn']) >= 4.5, about)
      for (const [a, b] of [['--copy', '--call'], ['--copy', '--other'], ['--call', '--other']]) assert.ok(apart(css[a], css[b]) >= 0.1, `${about}: ${a} ${css[a]}, ${b} ${css[b]}`)
      // the page is as dark or as light as it is to be, and a surface is never vivid
      const [back, text] = [lch(css['--back']), lch(css['--text'])]
      assert.ok(mode === 'dark' ? back.l < 0.2 && text.l > 0.95 : back.l > 0.94 && text.l < 0.22, `${about}: ${css['--back']} ${css['--text']}`)
      for (const surface of ['--back', '--panel', '--deep']) assert.ok(lch(css[surface]).c <= 0.045, `${about}: ${surface} ${css[surface]}`)
      // the waterfall gets lighter as it gets louder; and on a light page darker, as ink on paper
      const light = lightOf(stops)
      assert.equal(stops.length, 6)
      assert.deepEqual([stops[0][0], stops[5][0]], [0, 256])
      assert.ok(light.every((l, i) => !i || (mode === 'dark' ? l > light[i - 1] : l < light[i - 1])), `${about}: ${light}`)
      assert.ok(mode === 'dark' ? light[0] < 0.15 && light[5] > 0.9 : light[0] > 0.95 && light[5] < 0.35, `${about}: ${light}`)
    }
  }
})

test('a color that can be read is kept as it was chosen', () => {
  const dark = scheme(USUAL_DARK, 'dark').css
  assert.deepEqual([dark['--copy'], dark['--call'], dark['--other']], USUAL_DARK.slice(1))
  const light = scheme(USUAL_LIGHT, 'light').css
  assert.deepEqual([light['--copy'], light['--call'], light['--other']], USUAL_LIGHT.slice(1))
  assert.equal(USUAL, USUAL_DARK)
  assert.ok(![null, 'red', ['#90f5b0'], ['#90f5b0', 'red;'], [1, 2], ['#90f5b0', '#22e5f5', '#ffc59a'], ['#0b0c0e', '#90f5b0', '#22e5f5', 'red']].some(isTheme))
  assert.ok(isTheme(['#90f5b0', '#22e5f5']) && isTheme(USUAL_DARK) && isTheme(USUAL_LIGHT))
})

test('two colors that were chosen before are four', () => {
  const old = ['#90f5b0', '#22e5f5']
  for (const mode of ['dark', 'light']) {
    const four = normalizeTheme(old, mode)
    assert.ok(four.length === 4 && isTheme(four))
    assert.deepEqual(four.slice(1, 3), old)
    assert.ok(lch(four[0]).c <= 0.03 && (lch(four[0]).l > 0.5) === (mode === 'light'), four[0])
    assert.deepEqual(scheme(old, mode), scheme(four, mode))
  }
  assert.deepEqual(normalizeTheme(USUAL_LIGHT), USUAL_LIGHT)
  assert.notEqual(normalizeTheme(USUAL_LIGHT), USUAL_LIGHT)         // a new one, that can be changed
  assert.deepEqual(scheme(old).css['--copy'], old[0])
})

test('random colors are a harmony for a dark page or a light one', () => {
  const any = seeded(7)
  for (let i = 0; i < 200; i++) {
    const mode = i % 2 ? 'light' : 'dark'
    const theme = random(mode, any)
    assert.ok(theme.length === 4 && isTheme(theme), String(theme))
    const [surface, ...inks] = theme.map(lch)
    assert.ok(surface.c <= 0.035 && (mode === 'dark' ? surface.l < 0.25 : surface.l > 0.94), `${mode} ${theme}`)
    for (const ink of inks) assert.ok(ink.c > 0.03 && (mode === 'dark' ? ink.l > 0.7 : ink.l < 0.5), `${mode} ${theme}`)
    // shown as they are: none has to be changed much to be read
    const { css } = scheme(theme, mode)
    for (const [i, name] of ['--copy', '--call', '--other'].entries()) assert.ok(apart(css[name], theme[i + 1]) < 0.12, `${mode} ${theme}: ${name} ${css[name]}`)
  }
  assert.deepEqual(random(seeded(3)), random('dark', seeded(3)))          // as it was called before
  assert.equal(random().length, 4)
})

test('colors go from a dark page to a light one and back', () => {
  const any = seeded(11)
  const hueApart = (a, b) => Math.abs((lch(a).h - lch(b).h + 540) % 360 - 180)
  const themes = [USUAL_DARK, USUAL_LIGHT]
  for (let i = 0; i < 60; i++) themes.push(random(i % 2 ? 'light' : 'dark', any))
  for (const [i, theme] of themes.entries()) {
    const [mode, other] = i % 2 ? ['light', 'dark'] : ['dark', 'light']
    assert.deepEqual(adaptTheme(theme, mode), theme, `${mode} ${theme}`)               // it is of that page already
    const there = adaptTheme(theme, other)
    assert.ok(isTheme(there) && there.length === 4)
    const [surface, ...inks] = there.map(lch)
    assert.ok(other === 'dark' ? surface.l < 0.27 : surface.l > 0.92, `${other} ${there}`)
    assert.ok(surface.c <= 0.045, `${other} ${there}`)
    for (const [j, ink] of inks.entries()) {
      assert.ok(other === 'dark' ? ink.l > 0.7 : ink.l < 0.52, `${other} ${there}`)
      if (lch(theme[j + 1]).c > 0.04 && ink.c > 0.02) assert.ok(hueApart(there[j + 1], theme[j + 1]) < 12, `${theme} to ${there}`)
    }
    assert.deepEqual(adaptTheme(there, other), there)
    // and back: much as it was
    const back = adaptTheme(there, mode)
    for (const [j, color] of back.entries()) assert.ok(apart(color, theme[j]) < 0.05, `${theme} came back as ${back}`)
  }
  // two colors of before
  assert.equal(adaptTheme(['#90f5b0', '#22e5f5'], 'light').length, 4)
})

test('the waterfall changes its colors and back', () => {
  const w = new Waterfall()
  w.add(new Uint8Array(COLUMNS * 3).map((_, i) => i))
  const pixels = () => { const p = new Uint32Array(COLUMNS * HEIGHT); w.whole(p); return p }
  const usual = pixels()
  w.recolor(scheme(['#ff0000', '#ffff00']).stops)
  assert.notDeepEqual(pixels(), usual)
  w.recolor()
  assert.deepEqual(pixels(), usual)
})

test('the picker gives back the color it shows', () => {
  for (let i = 0; i < 0x1000000; i += 4099) {
    const color = '#' + i.toString(16).padStart(6, '0')
    assert.equal(fromHsv(toHsv(color)), color)
  }
  assert.equal(fromHsv({ h: 120, s: 1, v: 1 }), '#00ff00')
  assert.deepEqual(['#FF5fa2', ' ff5fa2', '#f0a', 'f0', '#12345g', ''].map(typed), ['#ff5fa2', '#ff5fa2', '#ff00aa', null, null, null])
})

test('the player has the dits and dahs of a clip', () => {
  for (const loud of [0.2, 0.02]) {
    const sound = noise(6)
    key(sound, '-.- .---- .- -... -.-.', 1, 600, loud)
    key(sound, '... --- ... ... --- ...', 1, 900, loud)          // another station
    const pcm = Int16Array.from(sound, (v) => v * 32767)
    const marks = marksOf(pcm, 612)
    assert.equal(marks.map((m) => m.to - m.from > 0.12 ? '-' : '.').join(''), '-.-.----.--...-.-.')
    near(marks[0].from, 1, 0.01)
    near(marks[0].to, 1.18, 0.01)
    const k = keyingOf(pcm, ['K1ABC'], { hz: 612, wpm: 20 })
    near(k.dit, 0.06, 0.008)
    near(k.seconds, 6, 1e-9)
    assert.equal(k.letters.map((l) => l.text).join(''), 'K1ABC')
    assert.ok(k.letters.every((l) => l.call))
    assert.equal(k.marks.map((m) => m.letter?.text).join(''), 'KKK11111AABBBBCCCC')
  }
})

test('the marks around a word, and those copied wrong, are of no letter', () => {
  const sound = noise(6)
  key(sound, '.  -.-. --.-  -', 1, 700, 0.2)
  const pcm = Int16Array.from(sound, (v) => v * 32767)
  const by = (...words) => keyingOf(pcm, words, { hz: null, wpm: 20 }).marks.map((m) => m.letter?.text ?? '_').join('')
  assert.equal(by('CQ'), '_CCCCQQQQ_')
  assert.equal(by('E', 'CQ', 'T'), 'ECCCCQQQQT')
  assert.equal(by('C'), '_CCCC_____')
  assert.equal(keyingOf(new Int16Array(16000), ['E']).marks.length, 0)
  assert.equal(keyingOf(new Int16Array(0), ['E']).marks.length, 0)
})

test('a word begins with its first dit or dah, not after it', () => {
  near(beganAt({ text: 'K1ABC', from: 10 }, 20), 10 - 2.8 * 0.06, 1e-9)
  near(beganAt({ text: 'EE', from: 10 }, 20), 10 - 0.75 * 0.06, 1e-9)
  assert.equal(beganAt({ text: '<BK>', from: 10 }, 20), 10)
})

test('the tape of a long recording, piece by piece', () => {
  const sound = noise(70)
  const words = []
  for (let i = 0; i < 30; i++) {
    key(sound, '-.-. --.-', 2 + i * 2, 600, 0.2)
    words.push({ text: 'CQ', from: 100 + 2 + i * 2 + 0.17, to: 100 + 2 + i * 2 + 1.7 })
  }
  const messages = [{ words, telemetry: { wpm: 20 }, pitch: 600, lane: 1 }]
  const tape = new Tape((from, to) => sound.slice(from, to), 100)
  assert.equal(tape.parts(messages, 65, 70).length, 0)
  assert.equal(tape.parts(messages, 0, 5).length, 1)
  const all = tape.parts(messages, 0, 70)
  assert.equal(all.length, 2)
  assert.equal(all[0].keying, tape.parts(messages, 0, 5)[0].keying)           // not again
  const marks = all.flatMap(({ at, keying }) => keying.marks.map((m) => [at + m.from, m.letter?.text]))
  assert.equal(marks.map((m) => m[1]).join(''), 'CCCCQQQQ'.repeat(30))
  for (let i = 0; i < 30; i++) near(marks[i * 8][0], 2 + i * 2, 0.02)
  assert.equal(all[0].lane, 1)
})

function fakeSound(samples, rate = RATE) {
  let reads = 0
  let maxChunk = 0
  const buffer = {
    length: samples.length,
    copyFromChannel(to, channel, start = 0) {
      assert.equal(channel, 0)
      reads++
      maxChunk = Math.max(maxChunk, to.length)
      to.set(samples.subarray(start, start + to.length))
    },
  }
  return { buffer, seconds: samples.length / rate, get reads() { return reads }, get maxChunk() { return maxChunk } }
}

test('waveform peaks, normalization, floor, and edge cases', () => {
  // positive and negative peaks normalized to the loudest bucket
  const s = fakeSound(Float32Array.of(0.1, 0.2, -0.8, 0.1, 0, 0, 0.4, -0.1))
  const four = waveformOf(s, 4)
  assert.equal(four.length, 4)
  const want = [0.25, 1, 0, 0.5]
  want.forEach((v, i) => near(four[i], v, 1e-6))

  // mutating the returned array does not alter the cached envelope
  four[1] = 0
  near(waveformOf(s, 4)[1], 1, 1e-6)

  // quiet signal above the 0.01 floor scales up to 1; below the floor stays scaled by 0.01
  near(waveformOf(fakeSound(Float32Array.of(0.05, 0.025)), 2)[0], 1, 1e-6)
  near(waveformOf(fakeSound(Float32Array.of(0.004, 0.002)), 2)[0], 0.4, 1e-6)
  near(waveformOf(fakeSound(Float32Array.of(0.004, 0.002)), 2)[1], 0.2, 1e-6)

  // silence stays flat at 0
  assert.deepEqual([...waveformOf(fakeSound(new Float32Array(256)), 8)], Array(8).fill(0))

  // short clip with fewer samples than bars upsamples cleanly
  const short = waveformOf(fakeSound(Float32Array.of(0, 1, 0.5)), 6)
  assert.deepEqual([...short], [0, 0, 1, 1, 0.5, 0.5])
  near(waveformOf(fakeSound(Float32Array.of(-0.5)), 1)[0], 1, 1e-6)

  // empty / invalid inputs
  const empty = fakeSound(new Float32Array(0))
  assert.equal(waveformOf(empty, 10).length, 0)
  assert.equal(empty.reads, 0)
  for (const bad of [0, -4, 0.5, NaN, Infinity]) assert.equal(waveformOf(s, bad).length, 0)
  for (const bad of [null, undefined, {}]) assert.equal(waveformOf(bad, 10).length, 0)
})

test('waveform reads long clips in bounded chunks, caches per buffer, and preserves spikes', () => {
  const samples = new Float32Array(200_000)
  samples[65_535] = 0.25        // right at chunk boundary
  samples[70_000] = -0.5        // inside chunk 2
  samples[199_999] = 1.0        // very last sample
  const s = fakeSound(samples)

  const a = waveformOf(s, 100)
  assert.equal(s.reads, Math.ceil(200_000 / 65536))
  assert.ok(s.maxChunk <= 65536)
  near(a[32], 0.25, 1e-6)
  near(a[35], 0.5, 1e-6)
  near(a[99], 1, 1e-6)

  // subsequent redraws / resizes hit the cache without re-reading the buffer
  const b = waveformOf(s, 50)
  const c = waveformOf(s, 300)
  assert.equal(s.reads, Math.ceil(200_000 / 65536))
  assert.equal(b.length, 50)
  assert.equal(c.length, 300)
  near(b[17], 0.5, 1e-6)
  near(b[49], 1, 1e-6)
  near(c[299], 1, 1e-6)
})

test('a word clicked in an opened recording becomes its own clip', () => {
  const pcm = noise(10)
  key(pcm, '-.-. --.-', 2, 600, 0.2)
  key(pcm, '-.. .', 6, 600, 0.2)
  const file = { sound: fakeSound(pcm), tape: { offset: 100 } }
  const message = {
    words: [
      { text: 'CQ', from: 102.17, to: 103.7 },
      { text: 'DE', from: 106.17, to: 106.7 },
    ],
    telemetry: { wpm: 20, hz: 600 },
    pitch: 600,
    lane: 1,
  }
  const clip = wordClipOf(file, message, message.words[1], (samples, rate) => fakeSound(samples, rate))
  assert.ok(clip)
  assert.equal(clip.title, 'DE')
  assert.equal(clip.message, message)
  assert.equal(clip.word, message.words[1])
  assert.equal(clip.within, file)      // the waterfall shows it there
  near(clip.from, beganAt(message.words[1], message.telemetry.wpm) - 0.08 - file.tape.offset, 1e-9)
  assert.ok(clip.sound.seconds > 0.5 && clip.sound.seconds < 2)
  assert.equal(clip.keying.letters.map((l) => l.text).join(''), 'DE')
  assert.equal(clip.keying.marks.map((m) => m.letter?.text).join(''), 'DDDE')
  const wave = waveformOf(clip.sound, 40)
  assert.equal(wave.length, 40)
  near(Math.max(...wave), 1, 1e-6)

  // out-of-range word or missing tape offset produces no clip
  assert.equal(wordClipOf(file, message, { text: 'X', from: 200, to: 201 }, (samples, rate) => fakeSound(samples, rate)), null)
  assert.equal(wordClipOf({ sound: file.sound, tape: { offset: null } }, message, message.words[1], (samples, rate) => fakeSound(samples, rate)), null)
  assert.equal(wordClipOf({ sound: file.sound, tape: {} }, message, message.words[1], (samples, rate) => fakeSound(samples, rate)), null)
  assert.equal(wordClipOf(null, message, message.words[1], (samples, rate) => fakeSound(samples, rate)), null)
})

test('a word clicked in a saved transcript becomes its own clip, with replay waterfall and lifecycle', async () => {
  const pcm = noise(10)
  key(pcm, '-.-. --.-', 2, 600, 0.2)
  key(pcm, '-.. .', 6, 600, 0.2)
  const audioFrom = 250
  const message = {
    id: 1001,
    run: 1,
    words: [
      { text: 'CQ', from: audioFrom + 2.17, to: audioFrom + 3.7 },
      { text: 'DE', from: audioFrom + 6.17, to: audioFrom + 6.7 },
    ],
    telemetry: { wpm: 20, hz: 600 },
    pitch: 600,
    lane: 1,
  }
  const transcript = { id: 1001, messages: [message], audioFrom, seconds: 10 }

  // pure wordClipOf on a saved transcript container with non-zero audioFrom
  const fullSound = fakeSound(pcm)
  const container = { transcript, sound: fullSound, tape: new Tape((from, to) => samplesOf(fullSound, from, to), audioFrom) }
  const sliced = wordClipOf(container, message, message.words[1], (samples, rate) => fakeSound(samples, rate))
  assert.ok(sliced)
  assert.equal(sliced.title, 'DE')
  assert.equal(sliced.within, container)
  const expectedFrom = Math.round((beganAt(message.words[1], 20) - 0.08 - audioFrom) * RATE) / RATE
  near(sliced.from, expectedFrom, 1e-12)
  assert.ok(sliced.sound.seconds > 0.5 && sliced.sound.seconds < 2)
  assert.equal(sliced.keying.letters.map((l) => l.text).join(''), 'DE')

  // full Session flow with minimal browser-global stubs
  const savedGlobals = { Worker: globalThis.Worker, document: globalThis.document, AudioBuffer: globalThis.AudioBuffer }
  class StubWorker { postMessage() {} }
  class StubAudioBuffer {
    constructor({ length, sampleRate }) { this.length = length; this.sampleRate = sampleRate; this.duration = length / sampleRate; this.data = new Float32Array(length) }
    getChannelData() { return this.data }
    copyFromChannel(to, channel, start = 0) { to.set(this.data.subarray(start, start + to.length)) }
  }
  globalThis.Worker = StubWorker
  globalThis.document = { addEventListener() {}, visibilityState: 'hidden' }
  globalThis.AudioBuffer = StubAudioBuffer
  try {
    const session = new Session()
    const pcm16 = toPcm(pcm)
    let soundReads = 0
    session.library.transcripts = [transcript]
    session.library.messages = [{ ...message, audio: false, audioFrom: 0 }]
    session.library.transcriptSound = async (id) => {
      if (id !== transcript.id) return null
      soundReads++
      return pcm16
    }
    const playedRanges = []
    let playerAt = 0
    session.player = {
      playing: false,
      get at() { return playerAt },
      async play(sound, _sink, from = 0, to = sound.seconds) {
        playedRanges.push({ sound, from, to })
        playerAt = from
        this.playing = true
      },
      pause() { this.playing = false },
      move(at) { this.playing = false; playerAt = at },
      stop() { this.playing = false; playerAt = 0 },
    }

    // 1. Clicking a word in a saved transcript opens a standalone single-word clip
    await session.replayTranscript(transcript, message, message.words[1])
    assert.equal(soundReads, 1)
    assert.equal(session.clip.title, 'DE')
    assert.equal(session.clip.word, message.words[1])
    assert.equal(session.clip.within.transcript, transcript)
    assert.equal(session.clip.tape, undefined)
    assert.ok(session.clip.sound.seconds < 2)
    assert.equal(playedRanges.at(-1).from, 0)
    near(playedRanges.at(-1).to, session.clip.sound.seconds, 1e-9)
    assert.equal(session.parts(0, 10).length, 1)
    assert.equal(session.parts(0, 10)[0].keying, session.clip.keying)
    assert.equal(session.dit, session.clip.keying.dit)
    assert.equal(session.played, session.clip)

    // 2. Replay waterfall aligns to clip.from + player.at and sees the saved transcript's messages
    assert.equal(session.isReplayed, true)
    playerAt = 0.25
    const wf = session.look(8)
    assert.equal(wf, session.replay)
    near(wf.position, (session.clip.from + 0.25 + 0.08) / 0.05, 1e-9)
    assert.ok(wf.letters.some((l) => l.word === message.words[0].from && l.text === 'C'))
    assert.ok(wf.letters.some((l) => l.word === message.words[1].from && l.text === 'D'))

    // 3. Clicking another word on the waterfall while viewing a word clip reuses the container and slices the new word
    const firstContainer = session.clip.within
    await session.replayWord(message.words[0].from)
    assert.equal(soundReads, 1) // no second IndexedDB read
    assert.equal(session.clip.title, 'CQ')
    assert.equal(session.clip.word, message.words[0])
    assert.equal(session.clip.within, firstContainer)
    assert.ok(session.clip.sound.seconds < 2.5)

    // 4. "Play all of it" on the same transcript reuses the container
    await session.replayTranscript(transcript)
    assert.equal(soundReads, 1)
    assert.equal(session.clip, firstContainer)
    near(session.clip.sound.seconds, 10, 1e-9)

    // 5. closeClip() from a word clip returns to the full saved transcript; closing again returns to file (or null)
    const fakeFile = { id: 99, title: 'rec.wav', sound: fullSound, tape: new Tape(() => new Float32Array(0), 0) }
    session.file = fakeFile
    await session.replayTranscript(transcript, message, message.words[1])
    assert.equal(session.clip.within, firstContainer)
    session.closeClip()
    assert.equal(session.clip, firstContainer)
    session.closeClip()
    assert.equal(session.clip, fakeFile)
    session.closeClip()
    assert.equal(session.clip, null)

    // 6. clearHistory(false, false) and delete(m) do NOT close a saved transcript's word clip
    await session.replayTranscript(transcript, message, message.words[1])
    const wordClip = session.clip
    await session.clearHistory(false, false)
    assert.equal(session.clip, wordClip)
    await session.delete(message)
    assert.equal(session.clip, wordClip)

    // 7. deleteTranscript(t) while viewing a word clip of t resets to file (NOT the deleted within transcript)
    await session.deleteTranscript(transcript)
    assert.equal(session.clip, fakeFile)

    // 8. clearHistory(false, true) while viewing a word clip of t resets to file (NOT the deleted within transcript)
    session.library.transcripts = [transcript]
    session.library.messages = [{ ...message, audio: false, audioFrom: 0 }]
    await session.replayTranscript(transcript, message, message.words[1])
    assert.equal(session.clip.within.transcript, transcript)
    await session.clearHistory(false, true)
    assert.equal(session.clip, fakeFile)
  } finally {
    for (const [k, v] of Object.entries(savedGlobals)) {
      if (v === undefined) delete globalThis[k]
      else globalThis[k] = v
    }
  }
})

test('the usual settings', () => {
  const saved = { Worker: globalThis.Worker, document: globalThis.document, localStorage: Object.getOwnPropertyDescriptor(globalThis, 'localStorage') }
  globalThis.Worker = class { postMessage() {} }
  globalThis.document = { addEventListener() {}, visibilityState: 'hidden' }
  Object.defineProperty(globalThis, 'localStorage', { value: undefined, configurable: true, writable: true })       // nothing saved
  try {
    const { guess, rising, letters, dits, screenOn, deaf, mode, theme } = new Session().settings
    assert.deepEqual({ guess, rising, letters, dits, screenOn, deaf, mode, theme }, { guess: false, rising: true, letters: true, dits: false, screenOn: true, deaf: true, mode: 'dark', theme: null })
  } finally {
    if (saved.localStorage) Object.defineProperty(globalThis, 'localStorage', saved.localStorage)
    else delete globalThis.localStorage
    for (const k of ['Worker', 'document']) {
      if (saved[k] === undefined) delete globalThis[k]
      else globalThis[k] = saved[k]
    }
  }
})

test('the waterfall has the letters that may still change, whether or not the live copy shows them', async () => {
  const names = ['Worker', 'document', 'AudioBuffer', 'OfflineAudioContext']
  const saved = Object.fromEntries(names.map((k) => [k, globalThis[k]]))
  const storage = Object.getOwnPropertyDescriptor(globalThis, 'localStorage')
  let worker
  class StubAudioBuffer {
    constructor({ length, sampleRate }) { this.length = length; this.sampleRate = sampleRate; this.duration = length / sampleRate; this.numberOfChannels = 1; this.data = new Float32Array(length) }
    getChannelData() { return this.data }
    copyFromChannel(to, channel, start = 0) { to.set(this.data.subarray(start, start + to.length)) }
  }
  globalThis.Worker = class { constructor() { worker = this } postMessage() {} }
  globalThis.document = { addEventListener() {}, visibilityState: 'hidden' }
  globalThis.AudioBuffer = StubAudioBuffer
  globalThis.OfflineAudioContext = class { async decodeAudioData() { return new StubAudioBuffer({ length: RATE * 4, sampleRate: RATE }) } }
  Object.defineProperty(globalThis, 'localStorage', { value: undefined, configurable: true, writable: true })
  try {
    for (const shown of [false, true]) {
      const session = new Session()
      session.settings.guess = shown
      session.player = { playing: false, at: 0, stop() {}, pause() {} }
      await session.open({ name: 'cq.wav', arrayBuffer: async () => new ArrayBuffer(8) })
      const { id } = session.file
      const said = { ...copy([['C', 1, 600]], { guess: 'Q' }), guesses: [{ text: 'Q', at: 1.5, hz: 600 }] }
      worker.onmessage({ data: { type: 'copy', id, offset: 0, copy: said, rows: [] } })
      assert.deepEqual(session.waterfall.letters.map((l) => [l.text, l.maybe]), [['C', false], ['Q', true]])
      assert.equal(session.transcript.guess, 'Q')
      assert.equal(certain(session.transcript).guess, '')       // what the live copy shows when the setting is off
      assert.deepEqual(session.transcript.messages.map(textOf), ['C'])
      // and when it is final, it is written again as such
      worker.onmessage({ data: { type: 'copy', id, offset: 0, copy: copy([['Q', 1.5, 600]]), rows: [] } })
      assert.deepEqual(session.waterfall.letters.map((l) => [l.text, l.maybe]), [['C', false], ['Q', false]])
    }
  } finally {
    if (storage) Object.defineProperty(globalThis, 'localStorage', storage)
    else delete globalThis.localStorage
    for (const k of names) {
      if (saved[k] === undefined) delete globalThis[k]
      else globalThis[k] = saved[k]
    }
  }
})

test('expandTokenSpan expands partially selected prosigns without altering plain text', () => {
  assert.deepEqual(expandTokenSpan('K1ABC', 1, 4), { startCol: 1, endCol: 4, text: '1AB' })
  assert.deepEqual(expandTokenSpan('<SK>', 0, 2), { startCol: 0, endCol: 4, text: '<SK>' })
  assert.deepEqual(expandTokenSpan('<SK>', 2, 3), { startCol: 0, endCol: 4, text: '<SK>' })
  assert.deepEqual(expandTokenSpan('R~', 1, 2), { startCol: 0, endCol: 2, text: 'R~' })
  assert.deepEqual(expandTokenSpan('AB<SK>CD', 1, 4), { startCol: 1, endCol: 6, text: 'B<SK>' })
  assert.deepEqual(expandTokenSpan('AB<SK>CD', 0, 2), { startCol: 0, endCol: 2, text: 'AB' })
  assert.deepEqual(expandTokenSpan('CQ', 2, 2), { startCol: 2, endCol: 2, text: '' })
})

test('selectionClipOf slices multi-word and sub-word selections from an opened recording or transcript', () => {
  const pcm = noise(14)
  key(pcm, '-.-. --.-', 1.5, 600, 0.25)                    // CQ: ~1.5..3.06
  key(pcm, '-.. .', 3.6, 600, 0.25)                        // DE: ~3.6..4.26
  key(pcm, '-.- .---- .- -... -.-.', 5.0, 600, 0.25)       // K1ABC: ~5.0..8.66
  const offset = 100
  const fullSound = fakeSound(pcm)
  const container = { sound: fullSound, tape: new Tape((from, to) => samplesOf(fullSound, from, to), offset) }
  const m1 = {
    id: 1001,
    words: [
      { text: 'CQ', from: offset + 1.5 + 0.168, to: offset + 3.15 },
      { text: 'DE', from: offset + 3.6 + 0.168, to: offset + 4.35 },
    ],
    telemetry: { wpm: 20, hz: 600 },
    pitch: 600,
    lane: 0,
  }
  const m2 = {
    id: 1002,
    words: [
      { text: 'K1ABC', from: offset + 5.0 + 0.168, to: offset + 8.8 },
    ],
    telemetry: { wpm: 20, hz: 600 },
    pitch: 600,
    lane: 0,
  }

  // 1. Multi-word selection across two messages
  const multi = selectionClipOf(container, [
    { message: m1, word: m1.words[0], startCol: 0, endCol: 2, text: 'CQ' },
    { message: m1, word: m1.words[1], startCol: 0, endCol: 2, text: 'DE' },
  ], (s, r) => fakeSound(s, r))
  assert.ok(multi)
  assert.equal(multi.title, 'CQ DE')
  assert.equal(multi.within, container)
  assert.equal(multi.word, null)
  assert.equal(multi.words.size, 2)
  assert.ok(multi.words.has(m1.words[0]) && multi.words.has(m1.words[1]))
  near(multi.from, Math.round((beganAt(m1.words[0], 20) - 0.08 - offset) * RATE) / RATE, 1e-12)
  assert.ok(multi.sound.seconds > 2.5 && multi.sound.seconds < 3.5)
  assert.equal(multi.keying.letters.map((l) => l.text).join(''), 'CQDE')

  // 2. Sub-word partial character selection: "1AB" inside "K1ABC"
  const wholeCall = wordClipOf(container, m2, m2.words[0], (s, r) => fakeSound(s, r))
  const subWord = selectionClipOf(container, [
    { message: m2, word: m2.words[0], startCol: 1, endCol: 4, text: '1AB' },
  ], (s, r) => fakeSound(s, r))
  assert.ok(subWord)
  assert.equal(subWord.title, '1AB')
  assert.equal(subWord.within, container)
  assert.equal(subWord.word, null)
  assert.ok(subWord.words.has(m2.words[0]))
  assert.ok(subWord.sound.seconds < wholeCall.sound.seconds - 0.8, `expected trimmed duration ${subWord.sound.seconds} < ${wholeCall.sound.seconds}`)
  assert.ok(subWord.from > wholeCall.from + 0.3)
  assert.equal(subWord.keying.letters.map((l) => l.text).join(''), '1AB')

  // 3. Multi-word selection spanning messages with partial first and last words: "Q DE K1"
  const partialMulti = selectionClipOf(container, [
    { message: m1, word: m1.words[0], startCol: 1, endCol: 2, text: 'Q' },
    { message: m1, word: m1.words[1], startCol: 0, endCol: 2, text: 'DE' },
    { message: m2, word: m2.words[0], startCol: 0, endCol: 2, text: 'K1' },
  ], (s, r) => fakeSound(s, r))
  assert.ok(partialMulti)
  assert.equal(partialMulti.title, 'Q DE K1')
  assert.equal(partialMulti.keying.letters.map((l) => l.text).join(''), 'QDEK1')
  assert.ok(partialMulti.from > multi.from + 0.4)

  // 4. Single whole-word selection preserves clip.word and messages set
  const singleWhole = selectionClipOf(container, [
    { message: m1, word: m1.words[0], startCol: 0, endCol: 2, text: 'CQ' },
  ], (s, r) => fakeSound(s, r))
  assert.ok(singleWhole)
  assert.equal(singleWhole.title, 'CQ')
  assert.equal(singleWhole.word, m1.words[0])
  assert.equal(singleWhole.words.size, 1)
  assert.ok(singleWhole.messages.has(m1.id))

  // 5. Silent audio uses proportional keyingSeconds fallback for sub-word slicing
  const silent = { sound: fakeSound(new Float32Array(14 * RATE)), tape: { offset } }
  const silentWhole = wordClipOf(silent, m2, m2.words[0], (s, r) => fakeSound(s, r))
  const silentSub = selectionClipOf(silent, [
    { message: m2, word: m2.words[0], startCol: 1, endCol: 4, text: '1AB' },
  ], (s, r) => fakeSound(s, r))
  assert.ok(silentSub)
  assert.equal(silentSub.title, '1AB')
  assert.ok(silentSub.sound.seconds < silentWhole.sound.seconds - 0.5)
})

test('Session canPlaySelection and replaySelection across saved transcripts, live/file copy, and history', async () => {
  const pcm = noise(12)
  key(pcm, '-.-. --.-', 1.5, 600, 0.25)                    // CQ
  key(pcm, '-.- .---- .- -... -.-.', 4.0, 600, 0.25)       // K1ABC
  const audioFrom = 200
  const savedGlobals = { Worker: globalThis.Worker, document: globalThis.document, AudioBuffer: globalThis.AudioBuffer }
  let worker
  class StubAudioBuffer {
    constructor({ length, sampleRate }) { this.length = length; this.sampleRate = sampleRate; this.numberOfChannels = 1; this.duration = length / sampleRate; this.data = new Float32Array(length) }
    getChannelData() { return this.data }
    copyFromChannel(to, channel, start = 0) { to.set(this.data.subarray(start, start + to.length)) }
  }
  const pcm16 = toPcm(pcm)
  globalThis.Worker = class {
    constructor() { worker = this }
    postMessage(msg) {
      if (msg.type === 'read') {
        const s0 = Math.max(0, Math.round((msg.from - audioFrom) * RATE))
        const s1 = Math.min(pcm16.length, Math.round((msg.to - audioFrom) * RATE))
        const slice = s1 > s0 ? pcm16.slice(s0, s1) : null
        queueMicrotask(() => worker.onmessage({ data: { type: 'sound', ask: msg.ask, pcm: slice, from: audioFrom + s0 / RATE } }))
      }
    }
  }
  globalThis.document = { addEventListener() {}, visibilityState: 'hidden' }
  globalThis.AudioBuffer = StubAudioBuffer

  try {
    const session = new Session()
    const playedRanges = []
    let playerAt = 0
    session.player = {
      playing: false,
      get at() { return playerAt },
      async play(sound, _sink, from = 0, to = sound.seconds) {
        playedRanges.push({ sound, from, to })
        playerAt = from
        this.playing = true
      },
      pause() { this.playing = false },
      move(at) { this.playing = false; playerAt = at },
      stop() { this.playing = false; playerAt = 0 },
    }

    const oldRun = 1
    const mEarly = {
      id: 2001,
      run: oldRun,
      audio: true,
      audioFrom,
      words: [
        { text: 'CQ', from: audioFrom + 1.5 + 0.168, to: audioFrom + 3.15 },
      ],
      telemetry: { wpm: 20, hz: 600 },
      pitch: 600,
      lane: 0,
    }
    const mLate = {
      id: 2002,
      run: oldRun,
      audio: true,
      audioFrom,
      words: [
        { text: 'K1ABC', from: audioFrom + 4.0 + 0.168, to: audioFrom + 7.8 },
      ],
      telemetry: { wpm: 20, hz: 600 },
      pitch: 600,
      lane: 0,
    }
    const mGone = {
      id: 2003,
      run: oldRun,
      audio: false,
      audioFrom: 0,
      words: [{ text: 'OLD', from: 10, to: 11 }],
      telemetry: { wpm: 20, hz: 600 },
      pitch: 600,
      lane: 0,
    }
    const transcriptA = { id: 3001, messages: [mEarly, mLate], audioFrom, seconds: 12 }
    const transcriptB = { id: 3002, messages: [mGone], audioFrom: 50, seconds: 5 }
    session.library.messages = [mLate, mEarly, mGone]
    session.library.transcripts = [transcriptA, transcriptB]
    session.library.sound = async (id) => (id === mLate.id || id === mEarly.id ? pcm16 : null)
    session.library.transcriptSound = async (id) => (id === transcriptA.id ? pcm16 : null)

    // canPlaySelection edge cases
    assert.equal(session.canPlaySelection([]), false)
    assert.equal(session.canPlaySelection([{ message: mGone, word: mGone.words[0], transcript: null, startCol: 0, endCol: 3, text: 'OLD' }]), false)
    assert.equal(session.canPlaySelection([{ message: mLate, word: mLate.words[0], transcript: null, startCol: 1, endCol: 4, text: '1AB' }]), true)
    // Reverse-chronological past history articles (mLate before mEarly) -> not playable
    assert.equal(session.canPlaySelection([
      { message: mLate, word: mLate.words[0], transcript: null, startCol: 0, endCol: 5, text: 'K1ABC' },
      { message: mEarly, word: mEarly.words[0], transcript: null, startCol: 0, endCol: 2, text: 'CQ' },
    ]), false)
    // Disconnected old-run messages (not in file, not current run) -> not playable
    assert.equal(session.canPlaySelection([
      { message: mEarly, word: mEarly.words[0], transcript: null, startCol: 0, endCol: 2, text: 'CQ' },
      { message: mLate, word: mLate.words[0], transcript: null, startCol: 0, endCol: 5, text: 'K1ABC' },
    ]), false)
    // Saved transcript: same transcript playable, cross-transcript or before audioFrom not playable
    const tHits = [
      { message: mEarly, word: mEarly.words[0], transcript: transcriptA, startCol: 0, endCol: 2, text: 'CQ' },
      { message: mLate, word: mLate.words[0], transcript: transcriptA, startCol: 0, endCol: 2, text: 'K1' },
    ]
    assert.equal(session.canPlaySelection(tHits), true)
    assert.equal(session.canPlaySelection([
      tHits[0],
      { message: mGone, word: mGone.words[0], transcript: transcriptB, startCol: 0, endCol: 3, text: 'OLD' },
    ]), false)
    assert.equal(session.canPlaySelection([
      { message: mGone, word: mGone.words[0], transcript: transcriptB, startCol: 0, endCol: 3, text: 'OLD' },
    ]), false)

    // 1. replaySelection on saved transcript sets within + from + words and plays
    await session.replaySelection(tHits)
    assert.equal(session.clip.title, 'CQ K1')
    assert.equal(session.clip.within.transcript, transcriptA)
    assert.ok(session.clip.from > 1 && session.clip.from < 2)
    assert.equal(session.clip.words.size, 2)
    assert.equal(session.clip.keying.letters.map((l) => l.text).join(''), 'CQK1')
    assert.equal(session.played, session.clip)
    session.closeClip()
    assert.equal(session.clip.transcript, transcriptA)

    // 2. replaySelection on bookmarked history message with sub-word "1AB" trims cleanly
    await session.replaySelection([
      { message: mLate, word: mLate.words[0], transcript: null, startCol: 1, endCol: 4, text: '1AB' },
    ])
    assert.equal(session.clip.title, '1AB')
    assert.equal(session.clip.word, null)
    assert.ok(session.clip.words.has(mLate.words[0]))
    assert.equal(session.clip.keying.letters.map((l) => l.text).join(''), '1AB')
    assert.ok(session.clip.sound.seconds < 2.6)

    // 3. Multi-message selection in current live run (via file container and worker ring buffer #read)
    const fullSound = fakeSound(pcm)
    const origOAC = globalThis.OfflineAudioContext
    globalThis.OfflineAudioContext = class { async decodeAudioData() { return new StubAudioBuffer({ length: RATE * 12, sampleRate: RATE }) } }
    try {
      await session.open({ name: 'test.wav', arrayBuffer: async () => new ArrayBuffer(8) })
      const openId = session.file.id
      worker.onmessage({ data: { type: 'copy', id: openId, offset: audioFrom, copy: copy([['C', 1.668, 600], ['Q', 2.4, 600]], { end: true }), rows: [] } })
      worker.onmessage({ data: { type: 'copy', id: openId, offset: audioFrom, copy: copy([['K', 4.168, 600], ['1', 4.9, 600], ['A', 5.8, 600], ['B', 6.4, 600], ['C', 7.1, 600]], { end: true }), rows: [] } })
      const [live1, live2] = session.transcript.messages
      session.file.sound = fullSound
      const fileHits = [
        { message: live1, word: live1.words[0], transcript: null, startCol: 0, endCol: 2, text: 'CQ' },
        { message: live2, word: live2.words[0], transcript: null, startCol: 0, endCol: 5, text: 'K1ABC' },
      ]
      assert.equal(session.canPlaySelection(fileHits), true)
      await session.replaySelection(fileHits)
      assert.equal(session.clip.within, session.file)
      assert.equal(session.clip.title, 'CQ K1ABC')
      assert.equal(session.clip.words.size, 2)
      assert.equal(session.clip.keying.letters.map((l) => l.text).join(''), 'CQK1ABC')

      // Same messages when file is cleared use the current-run ring buffer (#read), including partial boundaries
      session.file = null
      assert.equal(session.canPlaySelection(fileHits), true)
      await session.replaySelection(fileHits)
      assert.equal(session.clip.within, undefined)
      assert.equal(session.clip.title, 'CQ K1ABC')
      assert.equal(session.clip.keying.letters.map((l) => l.text).join(''), 'CQK1ABC')

      const partialLiveHits = [
        { message: live1, word: live1.words[0], transcript: null, startCol: 1, endCol: 2, text: 'Q' },
        { message: live2, word: live2.words[0], transcript: null, startCol: 0, endCol: 2, text: 'K1' },
      ]
      await session.replaySelection(partialLiveHits)
      assert.equal(session.clip.title, 'Q K1')
      assert.equal(session.clip.word, null)
      assert.ok(session.clip.messages.has(live1.id) && session.clip.messages.has(live2.id))
      assert.equal(session.clip.keying.letters.map((l) => l.text).join(''), 'QK1')

      // Deleting a non-first message included in a selection clip closes the clip
      await session.delete(live2)
      assert.equal(session.clip, null)
    } finally {
      if (origOAC === undefined) delete globalThis.OfflineAudioContext
      else globalThis.OfflineAudioContext = origOAC
    }
  } finally {
    for (const [k, v] of Object.entries(savedGlobals)) {
      if (v === undefined) delete globalThis[k]
      else globalThis[k] = v
    }
  }
})

test('history tabs are ordered Bookmarks, Transcripts, All with Bookmarks default', async () => {
  const html = readFileSync(new URL('../site/index.html', import.meta.url), 'utf8')
  const historyBar = html.match(/<section id="history"[\s\S]*?<div class="bar">([\s\S]*?)<\/div>/)?.[1]
  assert.ok(historyBar, 'expected #history .bar in index.html')
  const chips = [...historyBar.matchAll(/<button\b([^>]*)>([\s\S]*?)<\/button>/g)]
    .map(([, attrs, label]) => ({
      id: attrs.match(/\bid="([^"]*)"/)?.[1] ?? '',
      className: attrs.match(/\bclass="([^"]*)"/)?.[1] ?? '',
      ariaPressed: attrs.match(/\baria-pressed="([^"]*)"/)?.[1] ?? null,
      label: label.trim(),
    }))
    .filter((b) => b.className.split(/\s+/).includes('chip'))

  assert.deepEqual(chips.map((b) => b.id), ['bookmarks', 'transcripts', 'all'])
  assert.deepEqual(chips.map((b) => b.label), ['Bookmarks', 'Transcripts', 'All'])
  assert.deepEqual(chips.map((b) => b.ariaPressed), ['true', 'false', 'false'])

  class FakeElement {
    constructor(tag) {
      this.tagName = tag.toUpperCase()
      this.id = ''
      this.className = ''
      this.attributes = new Map()
      this.dataset = {}
      this.childNodes = []
      this.parentElement = null
      this.hidden = false
      this.disabled = false
      this.value = ''
      this.checked = false
      this.open = false
      this.selectedIndex = 0
      this.clientWidth = 0
      this.clientHeight = 0
      this.offsetWidth = 176
      this.width = 0
      this.height = 0
      this.scrollHeight = 0
      this.scrollTop = 0
      const props = new Map()
      this.style = {
        setProperty: (k, v) => props.set(k, String(v)),
        getPropertyValue: (k) => props.get(k) ?? '',
      }
      this.classList = {
        add: (...names) => {
          const set = new Set(this.className.split(/\s+/).filter(Boolean))
          for (const n of names) set.add(n)
          this.className = [...set].join(' ')
        },
        remove: (...names) => {
          const drop = new Set(names)
          this.className = this.className.split(/\s+/).filter((n) => n && !drop.has(n)).join(' ')
        },
        toggle: (name, force) => {
          const has = this.classList.contains(name)
          const want = force === undefined ? !has : Boolean(force)
          if (want) this.classList.add(name)
          else this.classList.remove(name)
          return want
        },
        contains: (name) => this.className.split(/\s+/).includes(name),
      }
    }
    get children() { return this.childNodes.filter((n) => n instanceof FakeElement) }
    get childElementCount() { return this.children.length }
    get firstElementChild() { return this.children[0] ?? null }
    get lastElementChild() { return this.children.at(-1) ?? null }
    get nextElementSibling() {
      if (!this.parentElement) return null
      const siblings = this.parentElement.children
      const i = siblings.indexOf(this)
      return i >= 0 ? siblings[i + 1] ?? null : null
    }
    get textContent() {
      return this.childNodes.map((n) => typeof n === 'string' ? n : n.textContent).join('')
    }
    set textContent(v) {
      for (const c of this.children) c.parentElement = null
      this.childNodes = v === '' || v == null ? [] : [String(v)]
    }
    setAttribute(k, v) {
      const s = String(v)
      this.attributes.set(k, s)
      if (k === 'id') this.id = s
      if (k === 'class') this.className = s
    }
    getAttribute(k) { return this.attributes.get(k) ?? null }
    removeAttribute(k) { this.attributes.delete(k) }
    toggleAttribute(k, force) {
      const want = force === undefined ? !this.attributes.has(k) : Boolean(force)
      if (want) this.attributes.set(k, '')
      else this.attributes.delete(k)
      return want
    }
    append(...nodes) {
      for (const n of nodes) {
        if (n instanceof FakeElement) {
          n.remove()
          n.parentElement = this
          this.childNodes.push(n)
        } else if (n != null) {
          this.childNodes.push(String(n))
        }
      }
    }
    replaceChildren(...nodes) {
      for (const c of this.children) c.parentElement = null
      this.childNodes = []
      this.append(...nodes)
    }
    insertBefore(node, ref) {
      if (node instanceof FakeElement) {
        node.remove()
        node.parentElement = this
      }
      const idx = ref ? this.childNodes.indexOf(ref) : -1
      if (idx >= 0) this.childNodes.splice(idx, 0, node)
      else this.childNodes.push(node)
      return node
    }
    remove() {
      if (!this.parentElement) return
      const i = this.parentElement.childNodes.indexOf(this)
      if (i >= 0) this.parentElement.childNodes.splice(i, 1)
      this.parentElement = null
    }
    replaceWith(node) {
      if (!this.parentElement) return
      const parent = this.parentElement
      const i = parent.childNodes.indexOf(this)
      if (node instanceof FakeElement) {
        node.remove()
        node.parentElement = parent
      }
      if (i >= 0) parent.childNodes.splice(i, 1, node)
      this.parentElement = null
    }
    matches(sel) {
      if (sel.startsWith('#')) return this.id === sel.slice(1)
      if (sel.startsWith('.')) return this.classList.contains(sel.slice(1))
      return this.tagName === sel.toUpperCase()
    }
    querySelectorAll(sel) {
      const direct = sel.split('>').map((s) => s.trim())
      const out = []
      const walk = (el) => {
        for (const c of el.children) {
          if (direct.length === 2) {
            if (el.matches(direct[0]) && c.matches(direct[1])) out.push(c)
          } else if (c.matches(sel)) {
            out.push(c)
          }
          walk(c)
        }
      }
      walk(this)
      return out
    }
    querySelector(sel) { return this.querySelectorAll(sel)[0] ?? null }
    closest() { return null }
    contains() { return false }
    addEventListener() {}
    focus() {}
    showModal() {}
    close() {}
    getBoundingClientRect() { return { left: 0, top: 0, width: 100, height: 100 } }
    getContext() {
      return {
        createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
        putImageData() {},
        setTransform() {},
        clearRect() {},
        measureText: () => ({ width: 8 }),
        fillRect() {},
        strokeText() {},
        fillText() {},
        save() {},
        translate() {},
        scale() {},
        drawImage() {},
        restore() {},
        beginPath() {},
        roundRect() {},
        fill() {},
      }
    }
  }

  const byId = new Map()
  const getEl = (id) => {
    if (!byId.has(id)) {
      const el = new FakeElement('div')
      el.id = id
      byId.set(id, el)
    }
    return byId.get(id)
  }

  const historySection = new FakeElement('section')
  historySection.id = 'history'
  byId.set('history', historySection)
  const bar = new FakeElement('div')
  bar.className = 'bar'
  historySection.append(bar)
  for (const chip of chips) {
    const btn = new FakeElement('button')
    btn.setAttribute('id', chip.id)
    btn.setAttribute('class', chip.className)
    btn.setAttribute('aria-pressed', chip.ariaPressed)
    btn.textContent = chip.label
    byId.set(chip.id, btn)
    bar.append(btn)
  }
  const past = getEl('past')
  const saved = getEl('saved')
  saved.hidden = true
  historySection.append(past, saved)

  const colorPicker = getEl('color-picker')
  const shades = new FakeElement('div'); shades.className = 'shades'; shades.append(new FakeElement('i'))
  const hues = new FakeElement('div'); hues.className = 'hues'; hues.append(new FakeElement('i'))
  const codeInput = new FakeElement('input')
  colorPicker.append(shades, hues, codeInput)
  getEl('problem').append(new FakeElement('span'))
  const corner = new FakeElement('div'); corner.className = 'corner'
  const themeMeta = { content: '' }

  const bookmarkedMsg = {
    id: 5002,
    run: 1,
    audio: true,
    audioFrom: 0,
    words: [{ text: 'CQ', from: 1, to: 1.5 }, { text: 'K1BOOK', from: 2, to: 3 }],
    telemetry: { wpm: 20, hz: 600, rst: '599' },
    pitch: 600,
    lane: 0,
  }
  const plainMsg = {
    id: 5001,
    run: 1,
    audio: false,
    audioFrom: 0,
    words: [{ text: 'TEST', from: 4, to: 4.8 }, { text: 'K1ALL', from: 5, to: 6 }],
    telemetry: { wpm: 18, hz: 650, rst: '579' },
    pitch: 650,
    lane: 0,
  }
  const savedTranscript = {
    id: 6001,
    messages: [{
      id: 6001,
      run: 1,
      words: [{ text: 'DE', from: 1, to: 1.4 }, { text: 'K1SAVED', from: 1.6, to: 2.8 }],
      telemetry: { wpm: 20, hz: 600 },
      pitch: 600,
      lane: 0,
    }],
    audioFrom: 0,
    seconds: 4,
  }

  const propNames = ['Worker', 'document', 'localStorage', 'indexedDB', 'addEventListener', 'getComputedStyle', 'matchMedia', 'devicePixelRatio', 'requestAnimationFrame', 'setInterval']
  const savedDescriptors = Object.fromEntries(propNames.map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]))
  const frames = []
  const flushFrames = () => { while (frames.length) frames.shift()() }
  const idbReq = (result) => {
    const r = { result }
    queueMicrotask(() => r.onsuccess?.())
    return r
  }
  const fakeDb = {
    transaction() {
      return {
        objectStore: (name) => ({
          getAll: () => idbReq(name === 'messages' ? [plainMsg, bookmarkedMsg] : name === 'transcripts' ? [savedTranscript] : []),
        }),
      }
    },
  }

  const setGlobal = (k, value) => Object.defineProperty(globalThis, k, { value, configurable: true, writable: true })
  setGlobal('Worker', class { postMessage() {} })
  setGlobal('localStorage', undefined)
  setGlobal('indexedDB', { open: () => idbReq(fakeDb) })
  setGlobal('addEventListener', () => {})
  setGlobal('getComputedStyle', () => ({
    getPropertyValue: (name) => name === '--base' ? '176' : name === '--mono' ? 'monospace' : '#ffffff',
  }))
  setGlobal('matchMedia', () => ({ matches: false }))
  setGlobal('devicePixelRatio', 1)
  setGlobal('requestAnimationFrame', (fn) => { frames.push(fn); return frames.length })
  setGlobal('setInterval', () => 0)
  setGlobal('document', {
    documentElement: new FakeElement('html'),
    body: new FakeElement('body'),
    visibilityState: 'hidden',
    activeElement: null,
    getElementById: getEl,
    createElement: (tag) => new FakeElement(tag),
    createElementNS: (_ns, tag) => new FakeElement(tag),
    addEventListener() {},
    querySelector: (sel) => sel === 'meta[name=theme-color]' ? themeMeta : sel === '.corner' ? corner : null,
    querySelectorAll: (sel) => sel === '#history .bar .chip' ? bar.querySelectorAll('.chip') : [],
  })

  try {
    await import('../site/app.js')

    // Initial synchronous draw before IndexedDB finishes: Bookmarks is active with its empty state
    assert.deepEqual(document.querySelectorAll('#history .bar .chip').map((b) => b.id), ['bookmarks', 'transcripts', 'all'])
    assert.equal(getEl('bookmarks').getAttribute('aria-pressed'), 'true')
    assert.equal(getEl('transcripts').getAttribute('aria-pressed'), 'false')
    assert.equal(getEl('all').getAttribute('aria-pressed'), 'false')
    assert.equal(past.hidden, false)
    assert.equal(saved.hidden, true)
    assert.match(past.textContent, /No bookmarks yet\./)

    // Let Library.open() finish loading seeded history and flush scheduled redraw
    await new Promise((r) => setTimeout(r, 0))
    flushFrames()

    // Default tab ("bookmarks") filters to bookmarked messages only
    assert.equal(getEl('bookmarks').getAttribute('aria-pressed'), 'true')
    assert.equal(getEl('transcripts').getAttribute('aria-pressed'), 'false')
    assert.equal(getEl('all').getAttribute('aria-pressed'), 'false')
    assert.equal(past.hidden, false)
    assert.equal(saved.hidden, true)
    assert.equal(past.children.length, 1)
    assert.match(past.textContent, /K1BOOK/)
    assert.doesNotMatch(past.textContent, /K1ALL/)

    // Clicking #all shows both bookmarked and unbookmarked messages
    getEl('all').onclick()
    assert.equal(getEl('bookmarks').getAttribute('aria-pressed'), 'false')
    assert.equal(getEl('transcripts').getAttribute('aria-pressed'), 'false')
    assert.equal(getEl('all').getAttribute('aria-pressed'), 'true')
    assert.equal(past.hidden, false)
    assert.equal(saved.hidden, true)
    assert.equal(past.children.length, 2)
    assert.match(past.textContent, /K1BOOK/)
    assert.match(past.textContent, /K1ALL/)

    // Clicking #transcripts switches to saved transcripts
    getEl('transcripts').onclick()
    assert.equal(getEl('bookmarks').getAttribute('aria-pressed'), 'false')
    assert.equal(getEl('transcripts').getAttribute('aria-pressed'), 'true')
    assert.equal(getEl('all').getAttribute('aria-pressed'), 'false')
    assert.equal(past.hidden, true)
    assert.equal(saved.hidden, false)
    assert.equal(saved.children.length, 1)
    assert.match(saved.textContent, /K1SAVED/)

    // Clicking #bookmarks switches cleanly back to bookmarked-only messages
    getEl('bookmarks').onclick()
    assert.equal(getEl('bookmarks').getAttribute('aria-pressed'), 'true')
    assert.equal(getEl('transcripts').getAttribute('aria-pressed'), 'false')
    assert.equal(getEl('all').getAttribute('aria-pressed'), 'false')
    assert.equal(past.hidden, false)
    assert.equal(saved.hidden, true)
    assert.equal(past.children.length, 1)
    assert.match(past.textContent, /K1BOOK/)
    assert.doesNotMatch(past.textContent, /K1ALL/)
  } finally {
    for (const [k, desc] of Object.entries(savedDescriptors)) {
      if (desc) Object.defineProperty(globalThis, k, desc)
      else delete globalThis[k]
    }
  }
})

test('WASM BandSim is deterministic, switches presets 0..3, and decodes cleanly sharing one WASM instance', () => {
  const wasm = new WebAssembly.Module(readFileSync(new URL('../site/code_smore.wasm', import.meta.url)))
  const exports = instantiate(wasm)

  // 1. Default preset & presetId() fallbacks map to Quiet QSO
  assert.equal(presetId(), SIM_PRESETS.quiet)
  assert.equal(presetId(null), SIM_PRESETS.quiet)
  assert.equal(presetId('unknown'), SIM_PRESETS.quiet)
  assert.equal(presetId(-1), SIM_PRESETS.quiet)
  assert.equal(presetId(99), SIM_PRESETS.quiet)
  const defSim = new BandSim(exports, RATE, undefined, 0x12345678, 0x9abcdef0)
  const quietSim = new BandSim(exports, RATE, SIM_PRESETS.quiet, 0x12345678, 0x9abcdef0)
  assert.deepEqual(defSim.next(1600), quietSim.next(1600))
  defSim.close()
  quietSim.close()

  // 2. 64-bit seed determinism & sim_output() export check on shared instance
  const a = new BandSim(exports, RATE, 'normal', 0x12345678, 0x9abcdef0)
  const b = new BandSim(exports, RATE, SIM_PRESETS.normal, 0x12345678, 0x9abcdef0)
  const c = new BandSim(exports, RATE, 'normal', 0x12345678, 0x9abcdef1)
  const chunkA = a.next(1600)
  assert.equal(chunkA.length, 1600)
  assert.ok((exports.sim_output() >>> 0) > 0)
  const chunkB = b.next(1600)
  const chunkC = c.next(1600)
  assert.deepEqual(chunkA, chunkB)
  assert.notDeepEqual(chunkA, chunkC)
  a.close()
  b.close()
  c.close()
  // Closing null handle is a safe no-op
  exports.sim_close(0)

  // 3. Preset switching across 0..3 stays finite, bounded, and non-silent
  const switcher = new BandSim(exports, RATE, 0, 77, 0)
  for (const preset of [0, 1, 2, 3, 'quiet', 'normal', 'busy', 'dx']) {
    switcher.setPreset(preset)
    const samples = switcher.next(4000)
    assert.equal(samples.length, 4000)
    let energy = 0
    for (let i = 0; i < samples.length; i++) {
      const s = samples[i]
      assert.ok(Number.isFinite(s) && Math.abs(s) <= 0.9801, `preset ${preset} sample ${i}: ${s}`)
      energy += s * s
    }
    const rms = Math.sqrt(energy / samples.length)
    assert.ok(rms > 0.005 && rms < 0.7, `preset ${preset}: unexpected rms ${rms}`)
  }
  switcher.close()

  // 4. BandSim + Decoder sharing the exact same WASM instance decode live simulated CW
  const sim = new BandSim(exports, RATE, 'quiet', 42, 0)
  const dec = new Decoder(exports, RATE)
  let t = EMPTY
  let rows = 0
  const take = (copyOut) => { t = add(t, copyOut, { offset: 0, epoch: 0, run: 1 }) }
  for (let i = 0; i < 220; i++) { // 22 seconds at 100 ms chunks
    const samples = sim.next(1600)
    take(dec.push(samples))
    rows += dec.waterfall().length / COLUMNS
  }
  take(dec.close())
  sim.close()

  assert.ok(rows > 400, `expected >400 waterfall rows, got ${rows}`)
  const decoded = t.messages.map(textOf).join(' ')
  assert.ok(decoded.length >= 6, `expected decoded CW copy from simulated band, got: ${JSON.stringify(decoded)}`)
  assert.ok(decoded.includes('CQ') || decoded.includes('DE'), `expected recognizable QSO text (CQ/DE), got: ${JSON.stringify(decoded)}`)
})

test('Session simulated band works without navigator.mediaDevices, switches presets, stays undeafened, ducks on replay, and gates Digirig audio', async () => {
  const propNames = ['Worker', 'document', 'localStorage', 'navigator', 'AudioContext', 'indexedDB']
  const saved = Object.fromEntries(propNames.map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]))
  const setGlobal = (k, value) => Object.defineProperty(globalThis, k, { value, configurable: true, writable: true })

  const store = new Map()
  const storage = {
    getItem: (k) => store.has(k) ? store.get(k) : null,
    setItem: (k, v) => store.set(k, String(v)),
  }
  const idbReq = (result) => {
    const r = { result }
    queueMicrotask(() => r.onsuccess?.())
    return r
  }
  const fakeDb = {
    transaction: () => ({ objectStore: () => ({ getAll: () => idbReq([]) }) }),
  }

  let worker
  const posted = []
  class StubWorker {
    constructor() { worker = this }
    postMessage(msg) { posted.push(msg) }
  }

  const contexts = []
  class StubAudioContext {
    currentTime = 1.0
    state = 'running'
    sinkId = ''
    destination = {}
    ramps = []
    scheduled = []
    sinks = []
    closed = false
    constructor() { contexts.push(this) }
    createGain() {
      const param = {
        value: 0,
        cancelScheduledValues: () => {},
        setValueAtTime: (v) => { param.value = v },
        linearRampToValueAtTime: (v, t) => { param.value = v; this.ramps.push({ v, t }) },
      }
      return { gain: param, connect: () => {} }
    }
    createBuffer(_ch, len, rate) {
      const data = new Float32Array(len)
      return { length: len, sampleRate: rate, getChannelData: () => data }
    }
    createBufferSource() {
      const node = {
        buffer: null,
        onended: null,
        connect: () => {},
        start: (when) => { this.scheduled.push(when) },
        stop: () => {},
      }
      return node
    }
    async setSinkId(sink) { this.sinks.push(sink); this.sinkId = sink }
    async resume() { this.state = 'running' }
    async close() { this.closed = true }
  }

  setGlobal('Worker', StubWorker)
  setGlobal('document', { addEventListener() {}, visibilityState: 'visible' })
  setGlobal('localStorage', storage)
  setGlobal('navigator', { mediaDevices: undefined })
  setGlobal('AudioContext', StubAudioContext)
  setGlobal('indexedDB', { open: () => idbReq(fakeDb) })

  try {
    const session = new Session()
    assert.equal(session.settings.simPreset, 'quiet')
    assert.equal(session.settings.simSound, true)
    assert.equal(session.settings.simNoise, true)

    // 1. Start SIM with no navigator.mediaDevices (offline / plain HTTP / no mic)
    session.choose(SIM)
    assert.equal(JSON.parse(store.get('settings')).source, SIM)
    await session.start()
    assert.equal(session.live, true)
    assert.equal(session.problem, null)

    const startMsg = posted.find((m) => m.type === 'start')
    assert.ok(startMsg, 'expected start message to worker')
    assert.equal(startMsg.rate, RATE)
    assert.equal(startMsg.sim.preset, 'quiet')
    assert.equal(startMsg.sim.noise, true)
    assert.equal(typeof startMsg.sim.seedLo, 'number')
    assert.equal(typeof startMsg.sim.seedHi, 'number')
    assert.ok(posted.some((m) => m.type === 'sim-sound' && m.on === true))
    assert.equal(contexts.length, 1)

    // 2. Live preset switching persists and posts sim-preset to worker
    session.set('simPreset', 'busy')
    assert.equal(JSON.parse(store.get('settings')).simPreset, 'busy')
    assert.deepEqual(posted.at(-1), { type: 'sim-preset', preset: 'busy' })

    // 2b. Live noise-floor toggling persists and posts sim-noise to worker
    session.set('simNoise', false)
    assert.equal(JSON.parse(store.get('settings')).simNoise, false)
    assert.deepEqual(posted.at(-1), { type: 'sim-noise', on: false })
    session.set('simNoise', true)
    assert.equal(JSON.parse(store.get('settings')).simNoise, true)
    assert.deepEqual(posted.at(-1), { type: 'sim-noise', on: true })

    // 3. Incoming sim-audio chunks schedule contiguously and snap forward after tab lag
    const ctx = contexts[0]
    worker.onmessage({ data: { type: 'sim-audio', id: startMsg.id, samples: new Float32Array(1600), rate: RATE } })
    worker.onmessage({ data: { type: 'sim-audio', id: startMsg.id, samples: new Float32Array(1600), rate: RATE } })
    assert.equal(ctx.scheduled.length, 2)
    near(ctx.scheduled[0], 1.12, 1e-6)
    near(ctx.scheduled[1], 1.22, 1e-6)
    ctx.currentTime = 8.0 // simulate suspended tab jump
    worker.onmessage({ data: { type: 'sim-audio', id: startMsg.id, samples: new Float32Array(1600), rate: RATE } })
    near(ctx.scheduled[2], 8.05, 1e-6)

    // 4. hearsPage === false: replay NEVER deafens SIM decoder, and smoothly ducks monitor gain
    posted.length = 0
    ctx.ramps.length = 0
    session.player.playing = true
    session.player.onchange()
    assert.ok(!posted.some((m) => m.type === 'deaf' && m.on === true), 'SIM must never deafen on replay')
    assert.equal(ctx.ramps.at(-1).v, 0)
    near(ctx.ramps.at(-1).t, ctx.currentTime + 0.005, 1e-6)

    session.player.playing = false
    session.player.onchange()
    assert.equal(ctx.ramps.at(-1).v, 1)

    // 5. Toggling simSound off silences worker transfer and stops monitor cleanly
    posted.length = 0
    session.set('simSound', false)
    assert.ok(posted.some((m) => m.type === 'sim-sound' && m.on === false))
    session.stop()
    assert.equal(session.live, false)

    // 6. Digirig / USB radio-adapter safety: keeps live monitor muted & asks before playing
    posted.length = 0
    contexts.length = 0
    session.set('simSound', true)
    session.outputs = [
      { deviceId: 'default', label: 'Digirig Mobile', kind: 'audiooutput', groupId: 'g1' },
      { deviceId: 'headphones', label: 'Built-in Headphones', kind: 'audiooutput', groupId: 'g2' },
    ]
    await session.start()
    assert.equal(session.live, true, 'decoding must still run when live monitor is safety-muted')
    assert.equal(contexts.length, 0, 'must NOT open monitor AudioContext on risky Digirig output')
    assert.ok(posted.some((m) => m.type === 'sim-sound' && m.on === false))
    assert.ok(!posted.some((m) => m.type === 'sim-sound' && m.on === true))
    assert.ok(session.problem, 'expected Digirig safety warning banner')
    assert.match(session.problem.text, /Digirig Mobile/)
    assert.equal(session.problem.action, 'Play anyway')

    // Choosing a safe non-adapter output in settings unblocks monitor via setSinkId before enabling sound
    posted.length = 0
    session.set('output', 'headphones')
    await new Promise((r) => setTimeout(r, 0))
    assert.equal(session.problem, null)
    assert.equal(contexts.length, 1)
    assert.deepEqual(contexts[0].sinks, ['headphones'])
    assert.equal(posted.at(-1).type, 'sim-sound')
    assert.equal(posted.at(-1).on, true)
    session.stop()

    // Clicking "Play anyway" on risky default output grants consent for that adapter
    posted.length = 0
    contexts.length = 0
    session.set('output', '')
    await session.start()
    assert.equal(contexts.length, 0)
    assert.equal(session.problem?.action, 'Play anyway')
    session.problem.act()
    await new Promise((r) => setTimeout(r, 0))
    assert.equal(session.problem, null)
    assert.equal(contexts.length, 1)
    assert.ok(posted.some((m) => m.type === 'sim-sound' && m.on === true))
    session.stop()
  } finally {
    for (const [k, desc] of Object.entries(saved)) {
      if (desc) Object.defineProperty(globalThis, k, desc)
      else delete globalThis[k]
    }
  }
})

test('Session SIM monitor never plays on default sink while setSinkId is pending (initial, live switch, session 2, and rejection)', async () => {
  const propNames = ['Worker', 'document', 'localStorage', 'navigator', 'AudioContext', 'indexedDB']
  const saved = Object.fromEntries(propNames.map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]))
  const setGlobal = (k, value) => Object.defineProperty(globalThis, k, { value, configurable: true, writable: true })

  const store = new Map()
  const storage = { getItem: (k) => store.has(k) ? store.get(k) : null, setItem: (k, v) => store.set(k, String(v)) }
  const idbReq = (result) => { const r = { result }; queueMicrotask(() => r.onsuccess?.()); return r }
  const fakeDb = { transaction: () => ({ objectStore: () => ({ getAll: () => idbReq([]) }) }) }

  let worker
  const posted = []
  class StubWorker {
    constructor() { worker = this }
    postMessage(msg) { posted.push(msg) }
  }

  const contexts = []
  const pendingSinks = []
  class DeferredSinkAudioContext {
    currentTime = 1.0
    state = 'running'
    sinkId = ''
    destination = {}
    gainParam = null
    starts = []
    stoppedNodes = 0
    closed = false
    constructor() { contexts.push(this) }
    createGain() {
      const param = {
        value: 0,
        cancelScheduledValues: () => {},
        setValueAtTime: (v) => { param.value = v },
        linearRampToValueAtTime: (v) => { param.value = v },
      }
      this.gainParam = param
      return { gain: param, connect: () => {} }
    }
    createBuffer(_ch, len, rate) {
      const data = new Float32Array(len)
      return { length: len, sampleRate: rate, getChannelData: () => data }
    }
    createBufferSource() {
      return {
        buffer: null,
        onended: null,
        connect: () => {},
        start: (when) => { this.starts.push({ when, sinkId: this.sinkId }) },
        stop: () => { this.stoppedNodes++ },
      }
    }
    setSinkId(sink) {
      return new Promise((resolve, reject) => {
        pendingSinks.push({
          sink,
          resolve: () => { this.sinkId = sink; resolve() },
          reject,
        })
      })
    }
    async resume() { this.state = 'running' }
    async close() { this.closed = true }
  }

  setGlobal('Worker', StubWorker)
  setGlobal('document', { addEventListener() {}, visibilityState: 'visible' })
  setGlobal('localStorage', storage)
  setGlobal('navigator', { mediaDevices: undefined })
  setGlobal('AudioContext', DeferredSinkAudioContext)
  setGlobal('indexedDB', { open: () => idbReq(fakeDb) })

  try {
    const session = new Session()
    session.outputs = [
      { deviceId: 'default', label: 'Digirig Mobile', kind: 'audiooutput', groupId: 'g1' },
      { deviceId: 'headphones', label: 'Built-in Headphones', kind: 'audiooutput', groupId: 'g2' },
      { deviceId: 'speakers', label: 'Desk Speakers', kind: 'audiooutput', groupId: 'g3' },
    ]
    session.set('output', 'headphones')
    session.choose(SIM)

    // Session 1: setSinkId('headphones') is pending
    posted.length = 0
    const s1 = session.start()
    await new Promise((r) => setTimeout(r, 0))
    assert.equal(contexts.length, 1)
    assert.equal(pendingSinks.length, 1)
    assert.equal(pendingSinks[0].sink, 'headphones')
    const ctx1 = contexts[0]
    const id1 = posted.find((m) => m.type === 'start').id

    // Chunks arriving or replay state changing while setSinkId is pending must NEVER schedule or unmute on default sink ('')
    worker.onmessage({ data: { type: 'sim-audio', id: id1, samples: new Float32Array(1600), rate: RATE } })
    session.player.playing = false
    session.player.onchange()
    assert.equal(ctx1.starts.length, 0)
    assert.equal(ctx1.gainParam.value, 0)
    assert.ok(!posted.some((m) => m.type === 'sim-sound' && m.on === true))

    // Resolving setSinkId('headphones') enables audio only on 'headphones'
    pendingSinks.shift().resolve()
    await s1
    assert.equal(ctx1.gainParam.value, 1)
    assert.equal(posted.at(-1).type, 'sim-sound')
    assert.equal(posted.at(-1).on, true)
    worker.onmessage({ data: { type: 'sim-audio', id: id1, samples: new Float32Array(1600), rate: RATE } })
    assert.equal(ctx1.starts.length, 1)
    assert.equal(ctx1.starts[0].sinkId, 'headphones')

    // Live output switch ('headphones' -> 'speakers'): must mute & block chunks while setSinkId is pending
    posted.length = 0
    session.set('output', 'speakers')
    await new Promise((r) => setTimeout(r, 0))
    assert.equal(pendingSinks.length, 1)
    assert.equal(pendingSinks[0].sink, 'speakers')
    assert.equal(ctx1.gainParam.value, 0)
    assert.equal(ctx1.stoppedNodes, 1)
    assert.ok(posted.some((m) => m.type === 'sim-sound' && m.on === false))
    assert.ok(!posted.some((m) => m.type === 'sim-sound' && m.on === true))
    worker.onmessage({ data: { type: 'sim-audio', id: id1, samples: new Float32Array(1600), rate: RATE } })
    assert.equal(ctx1.starts.length, 1, 'must drop sim-audio while switching sinks')

    pendingSinks.shift().resolve()
    await new Promise((r) => setTimeout(r, 0))
    assert.equal(ctx1.gainParam.value, 1)
    assert.equal(posted.at(-1).type, 'sim-sound')
    assert.equal(posted.at(-1).on, true)
    worker.onmessage({ data: { type: 'sim-audio', id: id1, samples: new Float32Array(1600), rate: RATE } })
    assert.equal(ctx1.starts.length, 2)
    assert.equal(ctx1.starts[1].sinkId, 'speakers')

    session.stop()

    // Session 2 after Session 1 had sound on: must start muted and never schedule on default sink ('') before setSinkId resolves
    posted.length = 0
    session.set('output', 'headphones')
    const s2 = session.start()
    await new Promise((r) => setTimeout(r, 0))
    assert.equal(contexts.length, 2)
    assert.equal(pendingSinks.length, 1)
    const ctx2 = contexts[1]
    const id2 = posted.find((m) => m.type === 'start').id

    worker.onmessage({ data: { type: 'sim-audio', id: id2, samples: new Float32Array(1600), rate: RATE } })
    assert.equal(ctx2.starts.length, 0)
    assert.equal(ctx2.gainParam.value, 0)
    assert.ok(!posted.some((m) => m.type === 'sim-sound' && m.on === true))

    // If setSinkId rejects, monitor closes, sim-sound stays off, error is reported, and zero samples played on ''
    pendingSinks.shift().reject(new Error('device unavailable'))
    await s2
    assert.equal(ctx2.closed, true)
    assert.equal(ctx2.starts.length, 0)
    assert.ok(!posted.some((m) => m.type === 'sim-sound' && m.on === true))
    assert.match(session.problem?.text ?? '', /device unavailable/)
    session.stop()
  } finally {
    for (const [k, desc] of Object.entries(saved)) {
      if (desc) Object.defineProperty(globalThis, k, desc)
      else delete globalThis[k]
    }
  }
})

test('Session SIM waits for initial enumerateDevices() before opening monitor AudioContext on Digirig', async () => {
  const propNames = ['Worker', 'document', 'localStorage', 'navigator', 'AudioContext', 'indexedDB']
  const saved = Object.fromEntries(propNames.map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]))
  const setGlobal = (k, value) => Object.defineProperty(globalThis, k, { value, configurable: true, writable: true })

  const store = new Map()
  const storage = { getItem: (k) => store.has(k) ? store.get(k) : null, setItem: (k, v) => store.set(k, String(v)) }
  const idbReq = (result) => { const r = { result }; queueMicrotask(() => r.onsuccess?.()); return r }
  const fakeDb = { transaction: () => ({ objectStore: () => ({ getAll: () => idbReq([]) }) }) }

  const posted = []
  class StubWorker { postMessage(msg) { posted.push(msg) } }
  let audioContextsCreated = 0
  class GuardAudioContext {
    constructor() { audioContextsCreated++ }
  }

  let resolveDevices
  const devicesPromise = new Promise((r) => { resolveDevices = r })
  setGlobal('Worker', StubWorker)
  setGlobal('document', { addEventListener() {}, visibilityState: 'visible' })
  setGlobal('localStorage', storage)
  setGlobal('navigator', {
    mediaDevices: {
      enumerateDevices: () => devicesPromise,
      addEventListener() {},
    },
  })
  setGlobal('AudioContext', GuardAudioContext)
  setGlobal('indexedDB', { open: () => idbReq(fakeDb) })

  try {
    const session = new Session()
    session.choose(SIM)
    const starting = session.start()
    await new Promise((r) => setTimeout(r, 0))

    // While initial enumerateDevices() is still pending, decoding is live but NO AudioContext is opened
    assert.equal(session.live, true)
    assert.equal(audioContextsCreated, 0)
    assert.ok(!posted.some((m) => m.type === 'sim-sound' && m.on === true))

    // Now enumerateDevices() resolves with a Digirig default output
    resolveDevices([
      { deviceId: 'default', label: 'Digirig Mobile', kind: 'audiooutput', groupId: 'g1' },
    ])
    await starting

    assert.equal(session.live, true)
    assert.equal(audioContextsCreated, 0, 'must never create AudioContext on Digirig after delayed enumerateDevices')
    assert.ok(!posted.some((m) => m.type === 'sim-sound' && m.on === true))
    assert.ok(session.problem, 'expected Digirig safety warning banner')
    assert.match(session.problem.text, /Digirig Mobile/)
    assert.equal(session.problem.action, 'Play anyway')
    session.stop()
  } finally {
    for (const [k, desc] of Object.entries(saved)) {
      if (desc) Object.defineProperty(globalThis, k, desc)
      else delete globalThis[k]
    }
  }
})

test('WASM BandSim.setNoise disables and re-enables the noise floor while preserving CW decoding', () => {
  const wasm = new WebAssembly.Module(readFileSync(new URL('../site/code_smore.wasm', import.meta.url)))
  const exports = instantiate(wasm)

  // Starting with noise=false produces exact 0.0 during Quiet's initial 0.2 s delay
  // while keeping full-amplitude CW that decodes cleanly through Decoder.
  const sim = new BandSim(exports, RATE, 'quiet', 42, 0, false)
  const dec = new Decoder(exports, RATE)
  const initDelay = sim.next(3200)
  assert.ok(initDelay.every((s) => s === 0), 'expected exact 0.0 during initial delay with noise=false')

  let t = EMPTY
  let exactZeroSamples = 0
  let peak = 0
  const take = (copyOut) => { t = add(t, copyOut, { offset: 0, epoch: 0, run: 1 }) }
  take(dec.push(initDelay))
  for (let i = 0; i < 218; i++) {
    const samples = sim.next(1600)
    for (let j = 0; j < samples.length; j++) {
      const a = Math.abs(samples[j])
      if (a === 0) exactZeroSamples++
      if (a > peak) peak = a
    }
    take(dec.push(samples))
  }
  take(dec.close())

  assert.ok(peak > 0.08, `expected normal CW amplitude with noise disabled, got peak ${peak}`)
  assert.ok(exactZeroSamples > RATE * 4, `expected silent 0.0 gaps with noise disabled, got ${exactZeroSamples}`)
  const decoded = t.messages.map(textOf).join(' ')
  assert.ok(decoded.includes('CQ') && decoded.includes('DE'), `expected clean CQ/DE decode with noise disabled, got: ${JSON.stringify(decoded)}`)

  // Toggling setNoise(true) mid-stream restores the noise floor; setNoise(false) silences gaps again.
  sim.setNoise(true)
  sim.next(800) // finish 20 ms ramp
  const noisy = sim.next(4800)
  const noisyZeros = noisy.filter((s) => s === 0).length
  assert.ok(noisyZeros < 10, `expected continuous noise floor after setNoise(true), got ${noisyZeros} zeros`)

  sim.setNoise(false)
  sim.next(800) // finish 20 ms ramp
  const quietAgain = sim.next(RATE * 2)
  const quietZeros = quietAgain.filter((s) => s === 0).length
  assert.ok(quietZeros > RATE / 4, `expected silent 0.0 gaps after setNoise(false), got ${quietZeros}`)
  sim.close()
})

test('Session passes simNoise=false on start and app.js wires #sim-noise next to #sim-sound', async () => {
  const html = readFileSync(new URL('../site/index.html', import.meta.url), 'utf8')
  const sourceRow = html.match(/<div class="row" id="source-row">([\s\S]*?)<\/div>/)?.[1]
  assert.ok(sourceRow, 'expected #source-row in index.html')
  const soundPos = sourceRow.indexOf('id="sim-sound"')
  const noisePos = sourceRow.indexOf('id="sim-noise"')
  assert.ok(soundPos >= 0 && noisePos > soundPos, 'expected #sim-noise right after #sim-sound in #source-row')

  class FakeElement {
    constructor(tag) {
      this.tagName = tag.toUpperCase()
      this.id = ''
      this.className = ''
      this.attributes = new Map()
      this.dataset = {}
      this.childNodes = []
      this.parentElement = null
      this.hidden = false
      this.disabled = false
      this.value = ''
      this.title = ''
      this.checked = false
      this.open = false
      this.selectedIndex = 0
      this.clientWidth = 0
      this.clientHeight = 0
      this.offsetWidth = 176
      this.width = 0
      this.height = 0
      this.scrollHeight = 0
      this.scrollTop = 0
      const props = new Map()
      this.style = {
        setProperty: (k, v) => props.set(k, String(v)),
        getPropertyValue: (k) => props.get(k) ?? '',
      }
      this.classList = {
        add: (...names) => {
          const set = new Set(this.className.split(/\s+/).filter(Boolean))
          for (const n of names) set.add(n)
          this.className = [...set].join(' ')
        },
        remove: (...names) => {
          const drop = new Set(names)
          this.className = this.className.split(/\s+/).filter((n) => n && !drop.has(n)).join(' ')
        },
        toggle: (name, force) => {
          const has = this.classList.contains(name)
          const want = force === undefined ? !has : Boolean(force)
          if (want) this.classList.add(name)
          else this.classList.remove(name)
          return want
        },
        contains: (name) => this.className.split(/\s+/).includes(name),
      }
    }
    get children() { return this.childNodes.filter((n) => n instanceof FakeElement) }
    get childElementCount() { return this.children.length }
    get firstElementChild() { return this.children[0] ?? null }
    get lastElementChild() { return this.children.at(-1) ?? null }
    get nextElementSibling() {
      if (!this.parentElement) return null
      const siblings = this.parentElement.children
      const i = siblings.indexOf(this)
      return i >= 0 ? siblings[i + 1] ?? null : null
    }
    get textContent() { return this.childNodes.map((n) => typeof n === 'string' ? n : n.textContent).join('') }
    set textContent(v) {
      for (const c of this.children) c.parentElement = null
      this.childNodes = v === '' || v == null ? [] : [String(v)]
    }
    setAttribute(k, v) {
      const s = String(v)
      this.attributes.set(k, s)
      if (k === 'id') this.id = s
      if (k === 'class') this.className = s
    }
    getAttribute(k) { return this.attributes.get(k) ?? null }
    removeAttribute(k) { this.attributes.delete(k) }
    toggleAttribute(k, force) {
      const want = force === undefined ? !this.attributes.has(k) : Boolean(force)
      if (want) this.attributes.set(k, '')
      else this.attributes.delete(k)
      return want
    }
    append(...nodes) {
      for (const n of nodes) {
        if (n instanceof FakeElement) { n.remove(); n.parentElement = this; this.childNodes.push(n) }
        else if (n != null) this.childNodes.push(String(n))
      }
    }
    replaceChildren(...nodes) {
      for (const c of this.children) c.parentElement = null
      this.childNodes = []
      this.append(...nodes)
    }
    insertBefore(node, ref) {
      if (node instanceof FakeElement) { node.remove(); node.parentElement = this }
      const idx = ref ? this.childNodes.indexOf(ref) : -1
      if (idx >= 0) this.childNodes.splice(idx, 0, node)
      else this.childNodes.push(node)
      return node
    }
    remove() {
      if (!this.parentElement) return
      const i = this.parentElement.childNodes.indexOf(this)
      if (i >= 0) this.parentElement.childNodes.splice(i, 1)
      this.parentElement = null
    }
    replaceWith(node) {
      if (!this.parentElement) return
      const parent = this.parentElement
      const i = parent.childNodes.indexOf(this)
      if (node instanceof FakeElement) { node.remove(); node.parentElement = parent }
      if (i >= 0) parent.childNodes.splice(i, 1, node)
      this.parentElement = null
    }
    matches(sel) {
      if (sel.startsWith('#')) return this.id === sel.slice(1)
      if (sel.startsWith('.')) return this.classList.contains(sel.slice(1))
      return this.tagName === sel.toUpperCase()
    }
    querySelectorAll(sel) {
      const out = []
      const walk = (el) => {
        for (const c of el.children) {
          if (c.matches(sel)) out.push(c)
          walk(c)
        }
      }
      walk(this)
      return out
    }
    querySelector(sel) { return this.querySelectorAll(sel)[0] ?? null }
    closest() { return null }
    contains() { return false }
    addEventListener() {}
    focus() {}
    showModal() {}
    close() {}
    getBoundingClientRect() { return { left: 0, top: 0, width: 100, height: 100 } }
    getContext() {
      return {
        createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
        putImageData() {}, setTransform() {}, clearRect() {},
        measureText: () => ({ width: 8 }), fillRect() {}, strokeText() {}, fillText() {},
        save() {}, translate() {}, scale() {}, drawImage() {}, restore() {},
        beginPath() {}, roundRect() {}, fill() {},
      }
    }
  }

  const byId = new Map()
  const getEl = (id) => {
    if (!byId.has(id)) {
      const el = new FakeElement('div')
      el.id = id
      byId.set(id, el)
    }
    return byId.get(id)
  }
  const colorPicker = getEl('color-picker')
  const shades = new FakeElement('div'); shades.className = 'shades'; shades.append(new FakeElement('i'))
  const hues = new FakeElement('div'); hues.className = 'hues'; hues.append(new FakeElement('i'))
  colorPicker.append(shades, hues, new FakeElement('input'))
  getEl('problem').append(new FakeElement('span'))
  const corner = new FakeElement('div'); corner.className = 'corner'
  const themeMeta = { content: '' }

  const store = new Map()
  const storage = { getItem: (k) => store.has(k) ? store.get(k) : null, setItem: (k, v) => store.set(k, String(v)) }
  const idbReq = (result) => { const r = { result }; queueMicrotask(() => r.onsuccess?.()); return r }
  const fakeDb = { transaction: () => ({ objectStore: () => ({ getAll: () => idbReq([]) }) }) }

  const posted = []
  const frames = []
  const flushFrames = () => { while (frames.length) frames.shift()() }
  const propNames = ['Worker', 'document', 'localStorage', 'navigator', 'AudioContext', 'indexedDB', 'addEventListener', 'getComputedStyle', 'matchMedia', 'devicePixelRatio', 'requestAnimationFrame', 'setInterval']
  const savedDescriptors = Object.fromEntries(propNames.map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]))
  const setGlobal = (k, value) => Object.defineProperty(globalThis, k, { value, configurable: true, writable: true })

  setGlobal('Worker', class { postMessage(msg) { posted.push(msg) } })
  setGlobal('localStorage', storage)
  setGlobal('navigator', { mediaDevices: undefined })
  setGlobal('AudioContext', undefined)
  setGlobal('indexedDB', { open: () => idbReq(fakeDb) })
  setGlobal('addEventListener', () => {})
  setGlobal('getComputedStyle', () => ({ getPropertyValue: (name) => name === '--base' ? '176' : name === '--mono' ? 'monospace' : '#ffffff' }))
  setGlobal('matchMedia', () => ({ matches: false }))
  setGlobal('devicePixelRatio', 1)
  setGlobal('requestAnimationFrame', (fn) => { frames.push(fn); return frames.length })
  setGlobal('setInterval', () => 0)
  setGlobal('document', {
    documentElement: new FakeElement('html'),
    body: new FakeElement('body'),
    visibilityState: 'hidden',
    activeElement: null,
    getElementById: getEl,
    createElement: (tag) => new FakeElement(tag),
    createElementNS: (_ns, tag) => new FakeElement(tag),
    addEventListener() {},
    querySelector: (sel) => sel === 'meta[name=theme-color]' ? themeMeta : sel === '.corner' ? corner : null,
    querySelectorAll: () => [],
  })

  try {
    await import('../site/app.js?sim-noise-test')

    // Hidden on default non-SIM source
    assert.equal(getEl('sim-noise').hidden, true)
    assert.equal(getEl('sim-sound').hidden, true)

    // Selecting Simulated band shows #sim-noise in its enabled state
    getEl('source').value = SIM
    getEl('source').onchange()
    flushFrames()
    const noiseBtn = getEl('sim-noise')
    assert.equal(noiseBtn.hidden, false)
    assert.equal(noiseBtn.getAttribute('aria-pressed'), 'true')
    assert.equal(noiseBtn.classList.contains('muted'), false)
    assert.equal(noiseBtn.getAttribute('aria-label'), 'Disable the noise floor')
    assert.equal(noiseBtn.title, 'Disable the noise floor')
    const enabledPath = noiseBtn.querySelector('path')?.getAttribute('d') ?? ''
    assert.ok(enabledPath.length > 0 && !enabledPath.includes('M4,4L20,20'))

    // Clicking #sim-noise before starting persists simNoise=false and updates button state
    noiseBtn.onclick()
    flushFrames()
    assert.equal(JSON.parse(store.get('settings')).simNoise, false)
    assert.equal(noiseBtn.getAttribute('aria-pressed'), 'false')
    assert.equal(noiseBtn.classList.contains('muted'), true)
    assert.equal(noiseBtn.getAttribute('aria-label'), 'Enable the noise floor')
    assert.equal(noiseBtn.title, 'Enable the noise floor')
    const disabledPath = noiseBtn.querySelector('path')?.getAttribute('d') ?? ''
    assert.ok(disabledPath.includes('M4,4L20,20'))

    // Starting SIM with noise disabled sends sim.noise === false in 'start'
    posted.length = 0
    getEl('toggle').onclick()
    await new Promise((r) => setTimeout(r, 0))
    flushFrames()
    const startMsg = posted.find((m) => m.type === 'start')
    assert.ok(startMsg, 'expected start message')
    assert.equal(startMsg.sim.noise, false)

    // Toggling #sim-noise while live sends { type: 'sim-noise', on: true } then false
    noiseBtn.onclick()
    flushFrames()
    assert.deepEqual(posted.at(-1), { type: 'sim-noise', on: true })
    assert.equal(noiseBtn.getAttribute('aria-pressed'), 'true')
    assert.equal(noiseBtn.classList.contains('muted'), false)

    noiseBtn.onclick()
    flushFrames()
    assert.deepEqual(posted.at(-1), { type: 'sim-noise', on: false })
    assert.equal(noiseBtn.getAttribute('aria-pressed'), 'false')
    assert.equal(noiseBtn.classList.contains('muted'), true)
  } finally {
    for (const [k, desc] of Object.entries(savedDescriptors)) {
      if (desc) Object.defineProperty(globalThis, k, desc)
      else delete globalThis[k]
    }
  }
})

test('wide waterfall and scale pointer gestures: single click toggles lock, locked drag tunes continuously', async () => {
  const cssText = readFileSync(new URL('../site/style.css', import.meta.url), 'utf8')
  assert.match(cssText, /#scale\s*\{[^}]*touch-action:\s*pan-y[^}]*user-select:\s*none/)
  assert.match(cssText, /#waterfall\s*\{[^}]*touch-action:\s*pan-y[^}]*user-select:\s*none/)

  class FakeElement {
    constructor(tag) {
      this.tagName = tag.toUpperCase()
      this.id = ''
      this.className = ''
      this.attributes = new Map()
      this.dataset = {}
      this.childNodes = []
      this.parentElement = null
      this.hidden = false
      this.disabled = false
      this.value = ''
      this.title = ''
      this.checked = false
      this.open = false
      this.selectedIndex = 0
      this.clientWidth = 0
      this.clientHeight = 0
      this.offsetWidth = 176
      this.width = 0
      this.height = 0
      this.scrollHeight = 0
      this.scrollTop = 0
      this.focusCount = 0
      const props = new Map()
      this.style = {
        setProperty: (k, v) => props.set(k, String(v)),
        getPropertyValue: (k) => props.get(k) ?? '',
      }
      this.classList = {
        add: (...names) => {
          const set = new Set(this.className.split(/\s+/).filter(Boolean))
          for (const n of names) set.add(n)
          this.className = [...set].join(' ')
        },
        remove: (...names) => {
          const drop = new Set(names)
          this.className = this.className.split(/\s+/).filter((n) => n && !drop.has(n)).join(' ')
        },
        toggle: (name, force) => {
          const has = this.classList.contains(name)
          const want = force === undefined ? !has : Boolean(force)
          if (want) this.classList.add(name)
          else this.classList.remove(name)
          return want
        },
        contains: (name) => this.className.split(/\s+/).includes(name),
      }
    }
    get children() { return this.childNodes.filter((n) => n instanceof FakeElement) }
    get childElementCount() { return this.children.length }
    get firstElementChild() { return this.children[0] ?? null }
    get lastElementChild() { return this.children.at(-1) ?? null }
    get nextElementSibling() {
      if (!this.parentElement) return null
      const siblings = this.parentElement.children
      const i = siblings.indexOf(this)
      return i >= 0 ? siblings[i + 1] ?? null : null
    }
    get textContent() { return this.childNodes.map((n) => typeof n === 'string' ? n : n.textContent).join('') }
    set textContent(v) {
      for (const c of this.children) c.parentElement = null
      this.childNodes = v === '' || v == null ? [] : [String(v)]
    }
    setAttribute(k, v) {
      const s = String(v)
      this.attributes.set(k, s)
      if (k === 'id') this.id = s
      if (k === 'class') this.className = s
    }
    getAttribute(k) { return this.attributes.get(k) ?? null }
    removeAttribute(k) { this.attributes.delete(k) }
    toggleAttribute(k, force) {
      const want = force === undefined ? !this.attributes.has(k) : Boolean(force)
      if (want) this.attributes.set(k, '')
      else this.attributes.delete(k)
      return want
    }
    append(...nodes) {
      for (const n of nodes) {
        if (n instanceof FakeElement) { n.remove(); n.parentElement = this; this.childNodes.push(n) }
        else if (n != null) this.childNodes.push(String(n))
      }
    }
    replaceChildren(...nodes) {
      for (const c of this.children) c.parentElement = null
      this.childNodes = []
      this.append(...nodes)
    }
    insertBefore(node, ref) {
      if (node instanceof FakeElement) { node.remove(); node.parentElement = this }
      const idx = ref ? this.childNodes.indexOf(ref) : -1
      if (idx >= 0) this.childNodes.splice(idx, 0, node)
      else this.childNodes.push(node)
      return node
    }
    remove() {
      if (!this.parentElement) return
      const i = this.parentElement.childNodes.indexOf(this)
      if (i >= 0) this.parentElement.childNodes.splice(i, 1)
      this.parentElement = null
    }
    replaceWith(node) {
      if (!this.parentElement) return
      const parent = this.parentElement
      const i = parent.childNodes.indexOf(this)
      if (node instanceof FakeElement) { node.remove(); node.parentElement = parent }
      if (i >= 0) parent.childNodes.splice(i, 1, node)
      this.parentElement = null
    }
    matches(sel) {
      if (sel.startsWith('#')) return this.id === sel.slice(1)
      if (sel.startsWith('.')) return this.classList.contains(sel.slice(1))
      return this.tagName === sel.toUpperCase()
    }
    querySelectorAll(sel) {
      const out = []
      const walk = (el) => {
        for (const c of el.children) {
          if (c.matches(sel)) out.push(c)
          walk(c)
        }
      }
      walk(this)
      return out
    }
    querySelector(sel) { return this.querySelectorAll(sel)[0] ?? null }
    closest(sel) {
      for (let cur = this; cur; cur = cur.parentElement) if (cur.matches(sel)) return cur
      return null
    }
    contains(node) {
      for (let cur = node; cur; cur = cur.parentElement) if (cur === this) return true
      return false
    }
    addEventListener() {}
    focus() { this.focusCount++ }
    showModal() {}
    close() {}
    getBoundingClientRect() { return { left: 100, top: 0, width: 900, height: 150 } }
    getContext() {
      return {
        createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
        putImageData() {}, setTransform() {}, clearRect() {},
        measureText: () => ({ width: 8 }), fillRect() {}, strokeText() {}, fillText() {},
        save() {}, translate() {}, scale() {}, drawImage() {}, restore() {},
        beginPath() {}, roundRect() {}, fill() {},
      }
    }
  }

  const byId = new Map()
  const getEl = (id) => {
    if (!byId.has(id)) {
      const el = new FakeElement('div')
      el.id = id
      byId.set(id, el)
    }
    return byId.get(id)
  }
  const colorPicker = getEl('color-picker')
  const shades = new FakeElement('div'); shades.className = 'shades'; shades.append(new FakeElement('i'))
  const hues = new FakeElement('div'); hues.className = 'hues'; hues.append(new FakeElement('i'))
  colorPicker.append(shades, hues, new FakeElement('input'))
  getEl('problem').append(new FakeElement('span'))
  const corner = new FakeElement('div'); corner.className = 'corner'
  const themeMeta = { content: '' }

  const store = new Map([['settings', JSON.stringify({ view: 'wide', width: 120, source: SIM, simSound: false })]])
  const storage = { getItem: (k) => store.has(k) ? store.get(k) : null, setItem: (k, v) => store.set(k, String(v)) }
  const idbReq = (result) => { const r = { result }; queueMicrotask(() => r.onsuccess?.()); return r }
  const fakeDb = { transaction: () => ({ objectStore: () => ({ getAll: () => idbReq([]) }) }) }

  const posted = []
  let workerInstance = null
  const frames = []
  const flushFrames = () => { while (frames.length) frames.shift()() }
  const propNames = ['Worker', 'document', 'localStorage', 'navigator', 'AudioContext', 'indexedDB', 'addEventListener', 'getComputedStyle', 'matchMedia', 'devicePixelRatio', 'requestAnimationFrame', 'setInterval']
  const savedDescriptors = Object.fromEntries(propNames.map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]))
  const setGlobal = (k, value) => Object.defineProperty(globalThis, k, { value, configurable: true, writable: true })

  setGlobal('Worker', class {
    constructor() { workerInstance = this }
    postMessage(msg) { posted.push(msg) }
  })
  setGlobal('localStorage', storage)
  setGlobal('navigator', { mediaDevices: undefined })
  setGlobal('AudioContext', undefined)
  setGlobal('indexedDB', { open: () => idbReq(fakeDb) })
  setGlobal('addEventListener', () => {})
  setGlobal('getComputedStyle', () => ({ getPropertyValue: (name) => name === '--base' ? '176' : name === '--mono' ? 'monospace' : '#ffffff' }))
  setGlobal('matchMedia', () => ({ matches: false }))
  setGlobal('devicePixelRatio', 1)
  setGlobal('requestAnimationFrame', (fn) => { frames.push(fn); return frames.length })
  setGlobal('setInterval', () => 0)
  setGlobal('document', {
    documentElement: new FakeElement('html'),
    body: new FakeElement('body'),
    visibilityState: 'hidden',
    activeElement: null,
    getElementById: getEl,
    createElement: (tag) => new FakeElement(tag),
    createElementNS: (_ns, tag) => new FakeElement(tag),
    addEventListener() {},
    querySelector: (sel) => sel === 'meta[name=theme-color]' ? themeMeta : sel === '.corner' ? corner : null,
    querySelectorAll: () => [],
  })

  try {
    await import('../site/app.js?waterfall-lock-drag-test')
    flushFrames()

    const waterfall = getEl('waterfall')
    const scale = getEl('scale')
    const unlock = getEl('unlock')
    const band = getEl('band')
    const triangle = scale.querySelector('b')
    assert.ok(triangle, 'expected pointer triangle <b> inside #scale')
    assert.equal(waterfall.onclick, undefined, 'waterfall should use pointer handlers instead of onclick')

    // Start SIM and feed waterfall rows with a strong signal peak at ~625 Hz
    getEl('toggle').onclick()
    await new Promise((r) => setTimeout(r, 0))
    const startMsg = posted.find((m) => m.type === 'start')
    assert.ok(startMsg, 'expected start message')

    const peakCol = column(625)
    const peakHz = pitch(peakCol)
    const rows = new Uint8Array(COLUMNS * 20)
    for (let y = 0; y < 20; y++) rows[y * COLUMNS + peakCol] = 240
    workerInstance.onmessage({
      data: {
        type: 'copy',
        id: startMsg.id,
        offset: 0,
        copy: { tokens: [], guesses: [], marks: [], down: null, end: false, signal: true, level: -10, telemetry: { hz: peakHz } },
        rows,
      },
    })
    flushFrames()

    // Helper: left=100, width=900 maps 300..1200 Hz cleanly at 1 px/Hz
    const xOf = (hz) => 100 + (hz - 300)
    const locks = () => posted.filter((m) => m.type === 'lock')
    const lastLock = () => locks().at(-1)?.hz
    const pe = (clientX, more = {}) => ({ button: 0, pointerType: 'mouse', pointerId: 1, clientX, target: waterfall, ...more })

    // 1. Single click on #waterfall when unlocked -> enables lock via seen.nearest(hz)
    posted.length = 0
    waterfall.onpointerdown(pe(xOf(610)))
    waterfall.onpointerup(pe(xOf(610)))
    flushFrames()
    assert.equal(lastLock(), peakHz)
    assert.equal(waterfall.classList.contains('locked'), true)
    assert.equal(scale.classList.contains('locked'), true)
    assert.equal(band.hidden, false)
    assert.equal(unlock.hidden, false)
    assert.ok(waterfall.focusCount >= 1)

    // 3. Click-and-drag on #waterfall when locked -> continuously updates lock and stays locked on pointerup
    //    even for a small 15 Hz drag well inside the 120 Hz lock band width (no snapping back to peakHz)
    posted.length = 0
    waterfall.onpointerdown(pe(xOf(peakHz)))
    waterfall.onpointermove(pe(xOf(peakHz + 2))) // below 4 px threshold
    assert.equal(locks().length, 0)
    assert.equal(waterfall.classList.contains('dragging'), false)
    waterfall.onpointermove(pe(xOf(peakHz + 10)))
    assert.equal(waterfall.classList.contains('dragging'), true)
    assert.equal(scale.classList.contains('dragging'), true)
    near(lastLock(), peakHz + 10, 1e-6)
    waterfall.onpointermove(pe(xOf(peakHz + 15)))
    near(lastLock(), peakHz + 15, 1e-6)
    // Ignore unrelated pointerId during drag
    waterfall.onpointermove(pe(xOf(900), { pointerId: 99 }))
    near(lastLock(), peakHz + 15, 1e-6)
    waterfall.onpointerup(pe(xOf(peakHz + 15)))
    flushFrames()
    assert.equal(waterfall.classList.contains('dragging'), false)
    assert.equal(scale.classList.contains('dragging'), false)
    assert.equal(waterfall.classList.contains('locked'), true)
    near(lastLock(), peakHz + 15, 1e-6)

    // 4. Click-and-drag on #scale (targeting the amber triangle <b>) when locked -> tunes continuously & clamps
    posted.length = 0
    scale.onpointerdown(pe(xOf(peakHz + 15), { target: triangle }))
    scale.onpointermove(pe(xOf(760), { target: triangle }))
    assert.equal(scale.classList.contains('dragging'), true)
    assert.equal(waterfall.classList.contains('dragging'), true)
    near(lastLock(), 760, 1e-6)
    // Drag past right and left bounds clamps to [300, 1200]
    scale.onpointermove(pe(xOf(1400), { target: triangle }))
    assert.equal(lastLock(), 1200)
    scale.onpointermove(pe(xOf(100), { target: triangle }))
    assert.equal(lastLock(), 300)
    scale.onpointermove(pe(xOf(820), { target: triangle }))
    near(lastLock(), 820, 1e-6)
    scale.onpointerup(pe(xOf(820), { target: triangle }))
    flushFrames()
    assert.equal(scale.classList.contains('dragging'), false)
    assert.equal(scale.classList.contains('locked'), true)
    assert.equal(waterfall.classList.contains('locked'), true)
    assert.equal(unlock.textContent, '820 Hz  ×')
    near(lastLock(), 820, 1e-6)

    // 5a. Single click (with < 4 px jitter) on #waterfall when locked -> toggles lock OFF
    posted.length = 0
    waterfall.onpointerdown(pe(xOf(820)))
    waterfall.onpointermove(pe(xOf(823))) // 3 px < DRAG_THRESHOLD_PX (4)
    waterfall.onpointerup(pe(xOf(823)))
    flushFrames()
    assert.equal(lastLock(), null)
    assert.equal(waterfall.classList.contains('locked'), false)
    assert.equal(scale.classList.contains('locked'), false)
    assert.equal(band.hidden, true)
    assert.equal(unlock.hidden, true)

    // 6. Click-and-drag when unlocked (on #waterfall and #scale) -> does NOT enable lock
    posted.length = 0
    waterfall.onpointerdown(pe(xOf(500)))
    waterfall.onpointermove(pe(xOf(560)))
    assert.equal(waterfall.classList.contains('dragging'), false)
    waterfall.onpointerup(pe(xOf(560)))
    flushFrames()
    assert.equal(locks().length, 0)
    assert.equal(waterfall.classList.contains('locked'), false)

    scale.onpointerdown(pe(xOf(500), { target: scale }))
    scale.onpointermove(pe(xOf(580), { target: scale }))
    assert.equal(scale.classList.contains('dragging'), false)
    scale.onpointerup(pe(xOf(580), { target: scale }))
    flushFrames()
    assert.equal(locks().length, 0)

    // Non-primary mouse button is ignored
    waterfall.onpointerdown(pe(xOf(610), { button: 2 }))
    assert.equal(waterfall.onpointerup, null)

    // 2. Single click on #scale (triangle ruler) when unlocked -> enables lock via seen.nearest(hz)
    posted.length = 0
    scale.onpointerdown(pe(xOf(635), { target: triangle }))
    scale.onpointerup(pe(xOf(635), { target: triangle }))
    flushFrames()
    assert.equal(lastLock(), peakHz)
    assert.equal(scale.classList.contains('locked'), true)
    assert.equal(waterfall.classList.contains('locked'), true)

    // 5b. Single click on #scale when locked -> toggles lock OFF
    posted.length = 0
    scale.onpointerdown(pe(xOf(635), { target: triangle }))
    scale.onpointerup(pe(xOf(635), { target: triangle }))
    flushFrames()
    assert.equal(lastLock(), null)
    assert.equal(scale.classList.contains('locked'), false)

    // 7a. Clicking #unlock button (even with pointerdown bubbling to #waterfall) unlocks cleanly
    waterfall.onpointerdown(pe(xOf(610)))
    waterfall.onpointerup(pe(xOf(610)))
    flushFrames()
    assert.equal(lastLock(), peakHz)

    posted.length = 0
    const unlockChild = new FakeElement('span')
    unlock.append(unlockChild)
    waterfall.onpointerdown(pe(xOf(610), { target: unlockChild }))
    assert.equal(waterfall.onpointerup, null, 'pointerdown on #unlock must not start waterfall gesture')
    let stopped = false
    unlock.onclick({ stopPropagation() { stopped = true } })
    flushFrames()
    assert.equal(stopped, true)
    assert.equal(lastLock(), null)
    assert.equal(waterfall.classList.contains('locked'), false)

    // 7b. pointercancel mid-gesture does NOT toggle lock off and cleans up .dragging
    waterfall.onpointerdown(pe(xOf(610)))
    waterfall.onpointerup(pe(xOf(610)))
    flushFrames()
    assert.equal(lastLock(), peakHz)

    posted.length = 0
    waterfall.onpointerdown(pe(xOf(610)))
    waterfall.onpointercancel(pe(xOf(610)))
    flushFrames()
    assert.equal(locks().length, 0)
    assert.equal(waterfall.classList.contains('locked'), true)
    assert.equal(waterfall.onpointermove, null)

    // Also pointercancel after drag started cleans up .dragging and preserves dragged lock
    waterfall.onpointerdown(pe(xOf(610)))
    waterfall.onpointermove(pe(xOf(700)))
    assert.equal(waterfall.classList.contains('dragging'), true)
    waterfall.onpointercancel(pe(xOf(700)))
    flushFrames()
    assert.equal(waterfall.classList.contains('dragging'), false)
    assert.equal(scale.classList.contains('dragging'), false)
    assert.equal(waterfall.classList.contains('locked'), true)
    near(lastLock(), 700, 1e-6)
  } finally {
    for (const [k, desc] of Object.entries(savedDescriptors)) {
      if (desc) Object.defineProperty(globalThis, k, desc)
      else delete globalThis[k]
    }
  }
})

test('tri-state #waterfall-view button stays fixed in #source-row and cycles tall -> wide -> off -> tall', async () => {
  const html = readFileSync(new URL('../site/index.html', import.meta.url), 'utf8')
  const sourceRow = html.match(/<div class="row" id="source-row">([\s\S]*?)<\/div>/)?.[1]
  assert.ok(sourceRow, 'expected #source-row in index.html')
  const togglePos = sourceRow.indexOf('id="waterfall-view"')
  const iconPos = sourceRow.indexOf('id="source-icon"')
  const sourcePos = sourceRow.indexOf('id="source"')
  assert.ok(togglePos >= 0 && togglePos < iconPos && iconPos < sourcePos, 'expected #waterfall-view first in #source-row before #source-icon and #source')
  assert.ok(sourceRow.includes('id="waterfall-icon"') && sourceRow.includes('id="waterfall-label"'))
  assert.equal(html.includes('id="show-waterfall"'), false, '#show-waterfall should be removed')
  assert.equal(html.includes('class="corner"'), false, '.corner should be removed')
  const tallBar = html.match(/<aside id="tall"[^>]*>[\s\S]*?<div class="bar">([\s\S]*?)<\/div>/)?.[1]
  assert.ok(tallBar, 'expected #tall .bar in index.html')
  assert.ok(tallBar.includes('id="pitch"'), 'expected #pitch in #tall .bar')
  assert.equal(tallBar.includes('class="view'), false, '#tall .bar should not contain .view buttons')

  class FakeElement {
    constructor(tag) {
      this.tagName = tag.toUpperCase()
      this.id = ''
      this.className = ''
      this.attributes = new Map()
      this.dataset = {}
      this.childNodes = []
      this.parentElement = null
      this.hidden = false
      this.disabled = false
      this.value = ''
      this.title = ''
      this.checked = false
      this.open = false
      this.selectedIndex = 0
      this.clientWidth = 0
      this.clientHeight = 0
      this.offsetWidth = 176
      this.width = 0
      this.height = 0
      this.scrollHeight = 0
      this.scrollTop = 0
      const props = new Map()
      this.style = {
        setProperty: (k, v) => props.set(k, String(v)),
        getPropertyValue: (k) => props.get(k) ?? '',
      }
      this.classList = {
        add: (...names) => {
          const set = new Set(this.className.split(/\s+/).filter(Boolean))
          for (const n of names) set.add(n)
          this.className = [...set].join(' ')
        },
        remove: (...names) => {
          const drop = new Set(names)
          this.className = this.className.split(/\s+/).filter((n) => n && !drop.has(n)).join(' ')
        },
        toggle: (name, force) => {
          const has = this.classList.contains(name)
          const want = force === undefined ? !has : Boolean(force)
          if (want) this.classList.add(name)
          else this.classList.remove(name)
          return want
        },
        contains: (name) => this.className.split(/\s+/).includes(name),
      }
    }
    get children() { return this.childNodes.filter((n) => n instanceof FakeElement) }
    get childElementCount() { return this.children.length }
    get firstElementChild() { return this.children[0] ?? null }
    get lastElementChild() { return this.children.at(-1) ?? null }
    get nextElementSibling() {
      if (!this.parentElement) return null
      const siblings = this.parentElement.children
      const i = siblings.indexOf(this)
      return i >= 0 ? siblings[i + 1] ?? null : null
    }
    get textContent() { return this.childNodes.map((n) => typeof n === 'string' ? n : n.textContent).join('') }
    set textContent(v) {
      for (const c of this.children) c.parentElement = null
      this.childNodes = v === '' || v == null ? [] : [String(v)]
    }
    setAttribute(k, v) {
      const s = String(v)
      this.attributes.set(k, s)
      if (k === 'id') this.id = s
      if (k === 'class') this.className = s
    }
    getAttribute(k) { return this.attributes.get(k) ?? null }
    removeAttribute(k) { this.attributes.delete(k) }
    toggleAttribute(k, force) {
      const want = force === undefined ? !this.attributes.has(k) : Boolean(force)
      if (want) this.attributes.set(k, '')
      else this.attributes.delete(k)
      return want
    }
    append(...nodes) {
      for (const n of nodes) {
        if (n instanceof FakeElement) { n.remove(); n.parentElement = this; this.childNodes.push(n) }
        else if (n != null) this.childNodes.push(String(n))
      }
    }
    replaceChildren(...nodes) {
      for (const c of this.children) c.parentElement = null
      this.childNodes = []
      this.append(...nodes)
    }
    insertBefore(node, ref) {
      if (node instanceof FakeElement) { node.remove(); node.parentElement = this }
      const idx = ref ? this.childNodes.indexOf(ref) : -1
      if (idx >= 0) this.childNodes.splice(idx, 0, node)
      else this.childNodes.push(node)
      return node
    }
    remove() {
      if (!this.parentElement) return
      const i = this.parentElement.childNodes.indexOf(this)
      if (i >= 0) this.parentElement.childNodes.splice(i, 1)
      this.parentElement = null
    }
    replaceWith(node) {
      if (!this.parentElement) return
      const parent = this.parentElement
      const i = parent.childNodes.indexOf(this)
      if (node instanceof FakeElement) { node.remove(); node.parentElement = parent }
      if (i >= 0) parent.childNodes.splice(i, 1, node)
      this.parentElement = null
    }
    matches(sel) {
      if (sel.startsWith('#')) return this.id === sel.slice(1)
      if (sel.startsWith('.')) return this.classList.contains(sel.slice(1))
      return this.tagName === sel.toUpperCase()
    }
    querySelectorAll(sel) {
      const out = []
      const walk = (el) => {
        for (const c of el.children) {
          if (c.matches(sel)) out.push(c)
          walk(c)
        }
      }
      walk(this)
      return out
    }
    querySelector(sel) { return this.querySelectorAll(sel)[0] ?? null }
    closest() { return null }
    contains() { return false }
    addEventListener() {}
    focus() { doc.activeElement = this }
    showModal() {}
    close() {}
    getBoundingClientRect() { return { left: 0, top: 0, width: 100, height: 100 } }
    getContext() {
      return {
        createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
        putImageData() {}, setTransform() {}, clearRect() {},
        measureText: () => ({ width: 8 }), fillRect() {}, strokeText() {}, fillText() {},
        save() {}, translate() {}, scale() {}, drawImage() {}, restore() {},
        beginPath() {}, roundRect() {}, fill() {},
      }
    }
  }

  const byId = new Map()
  const getEl = (id) => {
    if (!byId.has(id)) {
      const el = new FakeElement('div')
      el.id = id
      byId.set(id, el)
    }
    return byId.get(id)
  }
  const colorPicker = getEl('color-picker')
  const shades = new FakeElement('div'); shades.className = 'shades'; shades.append(new FakeElement('i'))
  const hues = new FakeElement('div'); hues.className = 'hues'; hues.append(new FakeElement('i'))
  colorPicker.append(shades, hues, new FakeElement('input'))
  getEl('problem').append(new FakeElement('span'))
  const themeMeta = { content: '' }

  const store = new Map()
  const storage = { getItem: (k) => store.has(k) ? store.get(k) : null, setItem: (k, v) => store.set(k, String(v)) }
  const idbReq = (result) => { const r = { result }; queueMicrotask(() => r.onsuccess?.()); return r }
  const fakeDb = { transaction: () => ({ objectStore: () => ({ getAll: () => idbReq([]) }) }) }

  const frames = []
  const flushFrames = () => { while (frames.length) frames.shift()() }
  const propNames = ['Worker', 'document', 'localStorage', 'navigator', 'AudioContext', 'indexedDB', 'addEventListener', 'getComputedStyle', 'matchMedia', 'devicePixelRatio', 'requestAnimationFrame', 'setInterval']
  const savedDescriptors = Object.fromEntries(propNames.map((k) => [k, Object.getOwnPropertyDescriptor(globalThis, k)]))
  const setGlobal = (k, value) => Object.defineProperty(globalThis, k, { value, configurable: true, writable: true })

  const doc = {
    documentElement: new FakeElement('html'),
    body: new FakeElement('body'),
    visibilityState: 'hidden',
    activeElement: null,
    getElementById: getEl,
    createElement: (tag) => new FakeElement(tag),
    createElementNS: (_ns, tag) => new FakeElement(tag),
    addEventListener() {},
    querySelector: (sel) => sel === 'meta[name=theme-color]' ? themeMeta : null,
    querySelectorAll: () => [],
  }

  setGlobal('Worker', class { postMessage() {} })
  setGlobal('localStorage', storage)
  setGlobal('navigator', { mediaDevices: undefined })
  setGlobal('AudioContext', undefined)
  setGlobal('indexedDB', { open: () => idbReq(fakeDb) })
  setGlobal('addEventListener', () => {})
  setGlobal('getComputedStyle', () => ({ getPropertyValue: (name) => name === '--base' ? '176' : name === '--mono' ? 'monospace' : '#ffffff' }))
  setGlobal('matchMedia', () => ({ matches: false }))
  setGlobal('devicePixelRatio', 1)
  setGlobal('requestAnimationFrame', (fn) => { frames.push(fn); return frames.length })
  setGlobal('setInterval', () => 0)
  setGlobal('document', doc)

  try {
    await import('../site/app.js?waterfall-view-toggle-test')
    flushFrames()

    const btn = getEl('waterfall-view')
    const iconEl = getEl('waterfall-icon')
    const labelEl = getEl('waterfall-label')
    const iconPath = () => iconEl.querySelector('path')?.getAttribute('d') ?? ''
    const saved = () => JSON.parse(store.get('settings'))

    // Default state: tall
    assert.equal(doc.body.dataset.view, 'tall')
    assert.equal(btn.hidden, false)
    assert.equal(btn.classList.contains('off'), false)
    assert.equal(labelEl.textContent, 'Tall')
    assert.equal(btn.getAttribute('aria-label'), 'Waterfall: vertical — switch to horizontal')
    assert.equal(btn.title, 'Waterfall: vertical — switch to horizontal')
    assert.equal(iconPath(), 'M7.5,3h9v18h-9zM7.5,9h9')
    assert.equal(getEl('tall').hidden, false)
    assert.equal(getEl('scale').hidden, true)
    assert.equal(getEl('waterfall').hidden, true)

    // Focus stays on #waterfall-view across clicks
    btn.focus()
    assert.equal(doc.activeElement, btn)

    // Click 1: tall -> wide
    btn.onclick()
    flushFrames()
    assert.equal(doc.body.dataset.view, 'wide')
    assert.equal(btn.hidden, false)
    assert.equal(btn.classList.contains('off'), false)
    assert.equal(labelEl.textContent, 'Wide')
    assert.equal(btn.getAttribute('aria-label'), 'Waterfall: horizontal — hide waterfall')
    assert.equal(btn.title, 'Waterfall: horizontal — hide waterfall')
    assert.equal(iconPath(), 'M3,7.5h18v9H3zM9,7.5v9')
    assert.equal(getEl('tall').hidden, true)
    assert.equal(getEl('scale').hidden, false)
    assert.equal(getEl('waterfall').hidden, false)
    assert.equal(saved().view, 'wide')
    assert.equal(saved().minimized, false)
    assert.equal(doc.activeElement, btn)

    // Click 2: wide -> off
    btn.onclick()
    flushFrames()
    assert.equal(doc.body.dataset.view, 'off')
    assert.equal(btn.hidden, false)
    assert.equal(btn.classList.contains('off'), true)
    assert.equal(labelEl.textContent, 'Off')
    assert.equal(btn.getAttribute('aria-label'), 'Waterfall: hidden — show vertical waterfall')
    assert.equal(btn.title, 'Waterfall: hidden — show vertical waterfall')
    assert.equal(iconPath(), 'M5,18h14')
    assert.equal(getEl('tall').hidden, true)
    assert.equal(getEl('scale').hidden, true)
    assert.equal(getEl('waterfall').hidden, true)
    assert.equal(saved().minimized, true)
    assert.equal(doc.activeElement, btn)

    // Click 3: off -> tall
    btn.onclick()
    flushFrames()
    assert.equal(doc.body.dataset.view, 'tall')
    assert.equal(btn.hidden, false)
    assert.equal(btn.classList.contains('off'), false)
    assert.equal(labelEl.textContent, 'Tall')
    assert.equal(btn.getAttribute('aria-label'), 'Waterfall: vertical — switch to horizontal')
    assert.equal(btn.title, 'Waterfall: vertical — switch to horizontal')
    assert.equal(iconPath(), 'M7.5,3h9v18h-9zM7.5,9h9')
    assert.equal(getEl('tall').hidden, false)
    assert.equal(getEl('scale').hidden, true)
    assert.equal(getEl('waterfall').hidden, true)
    assert.equal(saved().view, 'tall')
    assert.equal(saved().minimized, false)
    assert.equal(doc.activeElement, btn)
    await new Promise((r) => setTimeout(r, 0))
    flushFrames()
  } finally {
    for (const [k, desc] of Object.entries(savedDescriptors)) {
      if (desc) Object.defineProperty(globalThis, k, desc)
      else delete globalThis[k]
    }
  }
})

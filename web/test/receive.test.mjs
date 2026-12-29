// just web-test
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { COLUMNS, Decoder } from '../site/decoder.js'
import { RATE, Recording, Resampler, wav } from '../site/recording.js'
import { add, certain, EMPTY, guessGoesOn, isCall, parseCopy, textOf } from '../site/transcript.js'
import { column, Waterfall } from '../site/waterfall.js'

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
  const c = parseCopy('{"tokens":[["C",1.25,656.25],["<BK>",2.5,null]],"guess":"Q","pitch":650.0,"end":false,"signal":true,"level":-20.5,"wpm":18,"snr":20.6,"hz":649.7,"rst":"579","confidence":0.956}')
  assert.deepEqual(c.tokens, [{ text: 'C', at: 1.25, hz: 656.25 }, { text: '<BK>', at: 2.5, hz: null }])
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

// -- the decoder itself, as the browser runs it --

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
  const pcm = new Float32Array(22 * RATE)
  let seed = 1
  for (let i = 0; i < pcm.length; i++) {
    seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5
    pcm[i] = 0.02 * ((seed >>> 0) / 2 ** 32 - 0.5)
  }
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

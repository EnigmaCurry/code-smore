// node --test web/test/send.test.mjs
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { Decoder } from '../site/decoder.js'
import { RATE } from '../site/recording.js'
import {
  buildSendWavBlob,
  CwSender,
  farnsworthGapsMs,
  morseToText,
  planCw,
  PROSIGN_MAP,
  SEND_DEFAULTS,
  SEND_MORSE_MAP,
  synthesizePlanPcm,
  textToMorse,
} from '../site/send.js'
import { Session, SIM } from '../site/session.js'
import { add, EMPTY, textOf } from '../site/transcript.js'

test('textToMorse and morseToText handle alphanumerics, punctuation, prosigns, and spacing parity with src/morse.rs', () => {
  // Extended vocabulary
  assert.equal(SEND_MORSE_MAP['='], '-...-')
  assert.equal(SEND_MORSE_MAP['+'], '.-.-.')
  assert.deepEqual(Object.keys(PROSIGN_MAP).sort(), ['<AR>', '<AS>', '<BK>', '<BT>', '<KN>', '<SK>', '<SOS>'])

  // Parity with src/morse.rs tests
  assert.equal(textToMorse('SOS'), '... --- ...')
  assert.equal(
    textToMorse('Hello   World 123. How are you?'),
    '.... . .-.. .-.. --- / .-- --- .-. .-.. -.. / .---- ..--- ...-- .-.-.- / .... --- .-- / .- .-. . / -.-- --- ..- ..--..',
  )

  // Punctuation and = / +
  assert.equal(textToMorse('.,?!-/@()=+'), '.-.-.- --..-- ..--.. -.-.-- -....- -..-. .--.-. -.--. -.--.- -...- .-.-.')

  // Case-insensitive joined prosigns
  assert.equal(
    textToMorse('<bt> <AR> <bk> <Kn> <sk> <as> <sos>'),
    '-...- / .-.-. / -...-.- / -.--. / ...-.- / .-... / ...---...',
  )
  assert.equal(textToMorse('CQ DE W1AW <bk>'), '-.-. --.- / -.. . / .-- .---- .- .-- / -...-.-')

  // Unsupported characters skipped cleanly without double separators
  assert.equal(textToMorse('A $$$ B'), '.- / -...')
  assert.equal(textToMorse('   ###   '), '')

  // morseToText: 1-2 spaces = char gap, / or 3+ spaces = word gap
  assert.equal(morseToText('.- -...'), 'AB')
  assert.equal(morseToText('.-  -...'), 'AB')
  assert.equal(morseToText('.- \t -...'), 'AB')
  assert.equal(morseToText('.- \n -...'), 'AB')
  assert.equal(morseToText('.- / -...'), 'A B')
  assert.equal(morseToText('.-/-...'), 'A B')
  assert.equal(morseToText('.-   -...'), 'A B')
  assert.equal(morseToText('.-    -...'), 'A B')
  assert.equal(morseToText('  .- -...  '), 'AB')
  assert.equal(morseToText('/ / .- / / -... /'), 'A B')

  // Reverse prosigns & punctuation
  assert.equal(morseToText('-...- .-.-. -.--. -...-.- ...-.- .-... ...---...'), '=+(<BK><SK><AS><SOS>')
  assert.equal(
    morseToText('.... . .-.. .-.. --- / .-- --- .-. .-.. -..'),
    'HELLO WORLD',
  )

  // Unknown dit/dah sequence renders cleanly without throwing
  assert.equal(morseToText('.- ........ -...'), 'A?B')
  assert.equal(morseToText(''), '')
})

test('farnsworthGapsMs, planCw, synthesizePlanPcm, and buildSendWavBlob produce exact timing, 5 ms Hann ramp, and valid 16 kHz WAV', async () => {
  // Standard 1:3:1:3:7 timing when farnsworthWpm === wpm
  assert.deepEqual(farnsworthGapsMs(20, 20), {
    dotMs: 60,
    dashMs: 180,
    intraGapMs: 60,
    charGapMs: 180,
    wordGapMs: 420,
  })
  // Farnsworth when farnsworthWpm < wpm (ARRL/PARIS formula: 20 WPM chars at 10 WPM overall)
  const farn = farnsworthGapsMs(20, 10)
  assert.equal(farn.dotMs, 60)
  assert.equal(farn.dashMs, 180)
  assert.equal(farn.intraGapMs, 60)
  // tDelay = 6000 - 31*60 = 4140 ms, unit = 4140 / 19 = 217.8947 ms
  assert.equal(farn.charGapMs, Math.round(3 * (4140 / 19))) // 654
  assert.equal(farn.wordGapMs, Math.round(7 * (4140 / 19))) // 1525
  assert.ok(farn.charGapMs > 3 * farn.dotMs)
  assert.ok(farn.wordGapMs > 7 * farn.dotMs)

  // planCw text mode: exact segment ratios for "A B" at 20 WPM (dot = 60 ms)
  const plan = planCw('A B', { wpm: 20, farnsworthWpm: 20, toneHz: 600 })
  assert.equal(plan.morseText, '.- / -...')
  assert.equal(plan.decodedText, 'A B')
  assert.equal(plan.tokens.length, 2)
  assert.deepEqual(plan.tokens[0], {
    index: 0, display: 'A', morse: '.-', inputStart: 0, inputEnd: 1, startMs: 0, endMs: 300, wordBreakBefore: false,
  })
  // B starts at 300 + 420 = 720 ms; B = -... = 180+60+60+60+60+60+60 = 540 ms -> ends 1260 ms
  assert.deepEqual(plan.tokens[1], {
    index: 1, display: 'B', morse: '-...', inputStart: 2, inputEnd: 3, startMs: 720, endMs: 1260, wordBreakBefore: true,
  })
  assert.equal(plan.totalMs, 1260)
  assert.deepEqual(plan.segments, [
    [600, 60], [0, 60], [600, 180],
    [0, 420],
    [600, 180], [0, 60], [600, 60], [0, 60], [600, 60], [0, 60], [600, 60],
  ])

  // planCw morseInput mode matches 3-space word separator and 2-space char gap
  const morseWordPlan = planCw('.-   -...', { morseInput: true, wpm: 20, farnsworthWpm: 20, toneHz: 600 })
  assert.deepEqual(morseWordPlan.segments, plan.segments)
  assert.equal(morseWordPlan.decodedText, 'A B')
  const morseCharPlan = planCw('.-  -...', { morseInput: true, wpm: 20, farnsworthWpm: 20, toneHz: 600 })
  assert.equal(morseCharPlan.tokens[1].startMs, 300 + 180)
  assert.equal(morseCharPlan.decodedText, 'AB')

  // Farnsworth plan stretches inter-char and inter-word gaps only, leaving elements untouched
  const farnPlan = planCw('AB C', { wpm: 20, farnsworthWpm: 10, toneHz: 700 })
  assert.equal(farnPlan.tokens[0].endMs, 300) // A unchanged
  assert.equal(farnPlan.tokens[1].startMs, 300 + farn.charGapMs) // stretched char gap
  assert.equal(farnPlan.tokens[2].startMs, farnPlan.tokens[1].endMs + farn.wordGapMs) // stretched word gap

  // synthesizePlanPcm: exact sample counts, lead-in/tail silence, 5 ms Hann ramp (zero endpoints)
  const pcm = synthesizePlanPcm(plan, { sampleRate: 16000, leadInMs: 100, tailMs: 200, scale: 0.8 })
  const lead = Math.floor(16000 * 100 / 1000)
  const tail = Math.floor(16000 * 200 / 1000)
  const body = Math.floor(16000 * 1260 / 1000)
  assert.equal(pcm.length, lead + body + tail)
  for (let i = 0; i < lead; i++) assert.equal(pcm[i], 0)
  for (let i = pcm.length - tail; i < pcm.length; i++) assert.equal(pcm[i], 0)
  // First and last sample of first dot (60 ms = 960 samples) are 0 due to Hann ramp
  assert.equal(pcm[lead], 0)
  assert.equal(pcm[lead + 959], 0)
  // Peak stays <= 0.8
  let maxAbs = 0
  for (let i = 0; i < pcm.length; i++) maxAbs = Math.max(maxAbs, Math.abs(pcm[i]))
  assert.ok(maxAbs > 0.79 && maxAbs <= 0.8001, `expected scaled peak ~0.8, got ${maxAbs}`)

  // buildSendWavBlob: valid 44-byte RIFF/WAVE header, 16 kHz mono 16-bit PCM, 350 ms lead-in + 500 ms tail
  assert.equal(buildSendWavBlob('   '), null)
  const built = buildSendWavBlob('CQ DE W1AW', { wpm: 20, farnsworthWpm: 20, toneHz: 600 })
  assert.ok(built)
  assert.equal(built.blob.type, 'audio/wav')
  const ab = await built.blob.arrayBuffer()
  const dv = new DataView(ab)
  const ascii = (off, len) => String.fromCharCode(...new Uint8Array(ab, off, len))
  assert.equal(ascii(0, 4), 'RIFF')
  assert.equal(ascii(8, 8), 'WAVEfmt ')
  assert.equal(dv.getUint16(20, true), 1) // PCM
  assert.equal(dv.getUint16(22, true), 1) // mono
  assert.equal(dv.getUint32(24, true), RATE) // 16000 Hz
  assert.equal(dv.getUint16(34, true), 16) // 16-bit
  assert.equal(ascii(36, 4), 'data')
  const dataBytes = dv.getUint32(40, true)
  assert.equal(ab.byteLength, 44 + dataBytes)
  const samples16 = new Int16Array(ab, 44)
  assert.equal(samples16.length, dataBytes / 2)
  // 350 ms lead-in = 5600 silent samples; 500 ms tail = 8000 silent samples
  for (let i = 0; i < 5600; i++) assert.equal(samples16[i], 0)
  for (let i = samples16.length - 8000; i < samples16.length; i++) assert.equal(samples16[i], 0)

  // Real WASM Decoder loopback: decode the synthesized WAV directly!
  const wasm = new WebAssembly.Module(readFileSync(new URL('../site/code_smore.wasm', import.meta.url)))
  const dec = new Decoder(wasm, RATE)
  const f32 = Float32Array.from(samples16, (v) => v / 32768)
  let t = EMPTY
  const take = (c) => { t = add(t, c, { offset: 0, epoch: 0, run: 1 }) }
  for (let i = 0; i < f32.length; i += 1600) take(dec.push(f32.subarray(i, i + 1600)))
  take(dec.close())
  assert.equal(t.messages.map(textOf).join(' '), 'CQ DE W1AW')
})

test('CwSender compose playback: play/pause/resume/stop, token highlight, WPM/Farnsworth coupling, blank input, async cancel & error', async () => {
  let clock = 1000
  const timers = []
  const playedCalls = []
  let stopCount = 0
  let pendingPlay = null
  let failNextPrepare = false
  let failNextPlay = false
  const audioStates = []
  const store = new Map()
  const storage = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
  }

  const audio = {
    sampleRate: 1000,
    currentTime: 0,
    preparedSink: null,
    async prepare(sink) {
      if (failNextPrepare) { failNextPrepare = false; throw new Error('sink error') }
      this.preparedSink = sink
    },
    play(pcm, offsetSec = 0) {
      if (failNextPlay) { failNextPlay = false; return Promise.reject(new Error('decode boom')) }
      playedCalls.push({ len: pcm.length, offsetSec })
      return new Promise((resolve) => { pendingPlay = { resolve } })
    },
    schedule() { return { startTime: 0, endTime: 0 } },
    stop() {
      stopCount++
      if (pendingPlay) {
        const p = pendingPlay
        pendingPlay = null
        p.resolve(false)
      }
    },
  }
  const finishPlay = () => { const p = pendingPlay; pendingPlay = null; p?.resolve(true) }
  const runTick = () => {
    while (timers.length) {
      const t = timers.shift()
      if (!t.cancelled) { t.fn(); return }
    }
  }

  let outputGate = async () => ({ sink: 'studio-out' })
  const sender = new CwSender({
    prepareOutput: (retry) => outputGate(retry),
    onAudioActive: (active) => audioStates.push(active),
    audio,
    now: () => clock,
    setTimer: (fn, ms) => { const e = { fn, ms, cancelled: false }; timers.push(e); return e },
    clearTimer: (e) => { if (e) e.cancelled = true },
    storage,
  })

  // Blank numeric inputs preserve previous values (no coercion to 0/min)
  sender.set('wpm', 25)
  assert.equal(sender.settings.wpm, 25)
  assert.equal(sender.settings.farnsworthWpm, 25) // advances with wpm when coupled!
  sender.set('wpm', '')
  sender.set('wpm', '   ')
  assert.equal(sender.settings.wpm, 25)

  // Lowering farnsworthWpm explicitly decouples it; raising wpm keeps explicit farnsworthWpm
  sender.set('farnsworthWpm', 15)
  assert.equal(sender.settings.farnsworthWpm, 15)
  sender.set('wpm', 30)
  assert.equal(sender.settings.wpm, 30)
  assert.equal(sender.settings.farnsworthWpm, 15)
  // Lowering wpm below farnsworthWpm clamps farnsworthWpm down
  sender.set('wpm', 12)
  assert.equal(sender.settings.farnsworthWpm, 12)
  // Now coupled again (12 === 12), raising wpm advances farnsworthWpm together
  sender.set('wpm', 20)
  assert.equal(sender.settings.farnsworthWpm, 20)

  // Empty text produces friendly error (and Morse mode uses dit/dah vernacular)
  assert.equal(await sender.play(), false)
  assert.ok(sender.error)
  sender.set('morseInput', true)
  assert.equal(await sender.play(), false)
  assert.equal(sender.error, 'Enter Morse code using dits (.) and dahs (-).')
  assert.equal(sender.buildWav(), null)
  assert.equal(sender.error, 'Enter Morse code using dits (.) and dahs (-).')
  sender.set('morseInput', false)

  // Play "A B" at 20 WPM (A: 0..300 ms, gap: 300..720 ms, B: 720..1260 ms)
  sender.set('text', 'A B')
  const playP = sender.play()
  await Promise.resolve()
  await Promise.resolve()
  assert.equal(audio.preparedSink, 'studio-out')
  assert.equal(sender.phase, 'playing')
  assert.equal(sender.active, true)
  assert.equal(sender.activeTokenIndex, 0)
  assert.equal(sender.sentCount, 0)
  assert.deepEqual(audioStates, [true])
  assert.equal(playedCalls.at(-1).offsetSec, 0)

  // Advance clock into B (at 800 ms) and tick
  clock = 1800
  runTick()
  assert.equal(sender.atMs, 800)
  assert.equal(sender.sentCount, 1)
  assert.equal(sender.activeTokenIndex, 1)
  assert.equal(sender.queuedCount, 0)

  // Pause at 900 ms -> stops audio, deactivates external audio, keeps offset
  clock = 1900
  assert.equal(sender.pause(), true)
  assert.equal(sender.phase, 'paused')
  assert.equal(sender.atMs, 900)
  assert.deepEqual(audioStates, [true, false])
  assert.equal(await playP, false)

  // Resume -> starts from offset 0.9 s
  const resumeP = sender.play()
  await Promise.resolve()
  await Promise.resolve()
  assert.equal(sender.phase, 'playing')
  assert.equal(playedCalls.at(-1).offsetSec, 0.9)
  assert.deepEqual(audioStates, [true, false, true])

  // Natural completion resets to idle
  finishPlay()
  assert.equal(await resumeP, true)
  assert.equal(sender.phase, 'idle')
  assert.equal(sender.active, false)
  assert.equal(sender.atMs, 0)
  assert.deepEqual(audioStates, [true, false, true, false])

  // Async startup cancellation: stop() while prepareOutput is pending cancels startup cleanly
  let resolveGate
  outputGate = () => new Promise((r) => { resolveGate = r })
  const pendingStart = sender.play()
  sender.stop()
  resolveGate({ sink: 'studio-out' })
  assert.equal(await pendingStart, false)
  assert.equal(sender.phase, 'idle')

  // Prepare error recovery
  outputGate = async () => ({ sink: '' })
  failNextPrepare = true
  assert.equal(await sender.play(), false)
  assert.match(sender.error, /sink error/)
  assert.equal(sender.phase, 'idle')

  // Playback error recovery
  failNextPlay = true
  assert.equal(await sender.play(), false)
  assert.match(sender.error, /decode boom/)
  assert.equal(sender.phase, 'idle')
  assert.equal(audioStates.at(-1), false)

  // Reloading from localStorage restores persisted settings
  const reloaded = new CwSender({ storage })
  assert.equal(reloaded.settings.text, 'A B')
  assert.equal(reloaded.settings.wpm, 20)
  assert.equal(reloaded.settings.farnsworthWpm, 20)
  assert.equal(reloaded.settings.showText, SEND_DEFAULTS.showText)
})

test('CwSender live keyer: arms via prepareOutput, queues type-ahead tokens & <PROSIGN>s, tracks progress, flushes on stop', async () => {
  const timers = []
  const scheduled = []
  let stopCount = 0
  const audioStates = []
  const audio = {
    sampleRate: 1000,
    currentTime: 10.0,
    preparedSink: null,
    async prepare(sink) { this.preparedSink = sink },
    play: async () => true,
    schedule(pcm, startTimeSec) {
      const endTime = startTimeSec + pcm.length / this.sampleRate
      const rec = { len: pcm.length, startTime: startTimeSec, endTime }
      scheduled.push(rec)
      return rec
    },
    stop() { stopCount++ },
  }
  const fireTick = () => {
    while (timers.length) {
      const t = timers.shift()
      if (!t.cancelled) { t.fn(); return }
    }
  }

  let gateAllow = false
  let savedRetry = null
  const sender = new CwSender({
    prepareOutput: async (retry) => {
      if (!gateAllow) { savedRetry = retry; return null }
      return { sink: 'hp-sink' }
    },
    onAudioActive: (active) => audioStates.push(active),
    audio,
    setTimer: (fn, ms) => { const e = { fn, ms, cancelled: false }; timers.push(e); return e },
    clearTimer: (e) => { if (e) e.cancelled = true },
    storage: { getItem: () => null, setItem() {} },
  })

  // Blocked by Digirig gate until allowed
  assert.equal(await sender.startLive(), false)
  assert.equal(sender.liveArmed, false)
  assert.equal(typeof savedRetry, 'function')

  gateAllow = true
  assert.equal(await savedRetry(), true)
  assert.equal(sender.liveArmed, true)
  assert.equal(sender.active, true)
  assert.equal(audio.preparedSink, 'hp-sink')

  // Type 'E' (60 ms at 20 WPM): scheduled at currentTime + 0.02 = 10.02..10.08
  sender.set('text', 'E')
  assert.equal(scheduled.length, 1)
  assert.ok(Math.abs(scheduled[0].startTime - 10.02) < 1e-6)
  assert.ok(Math.abs(scheduled[0].endTime - 10.08) < 1e-6)
  assert.equal(sender.queuedCount, 1)
  assert.deepEqual(audioStates, [true])

  // Immediately append 'T' (180 ms): queued after 3-dot char gap (0.18 s) -> 10.26..10.44
  sender.set('text', 'ET')
  assert.equal(scheduled.length, 2)
  assert.ok(Math.abs(scheduled[1].startTime - 10.26) < 1e-6)
  assert.ok(Math.abs(scheduled[1].endTime - 10.44) < 1e-6)

  // Type space + incomplete prosign '<B' -> held without scheduling garbage!
  sender.set('text', 'ET <B')
  assert.equal(scheduled.length, 2)
  sender.set('text', 'ET <BK')
  assert.equal(scheduled.length, 2)
  // Complete '<BK>' -> scheduled as a single prosign after 7-dot word gap (0.42 s) -> 10.86!
  sender.set('text', 'ET <BK>')
  assert.equal(scheduled.length, 3)
  assert.equal(sender.liveTokens[2].display, '<BK>')
  assert.equal(sender.liveTokens[2].wordBreakBefore, true)
  assert.ok(Math.abs(scheduled[2].startTime - 10.86) < 1e-6)

  // Advance audio clock into T (10.30 s) -> E sent, T active, <BK> queued
  audio.currentTime = 10.30
  fireTick()
  assert.equal(sender.sentCount, 1)
  assert.equal(sender.activeTokenIndex, 1)
  assert.equal(sender.queuedCount, 1)

  // Advance audio clock past <BK> -> all sent, external audio turns off while live keyer stays armed
  audio.currentTime = 15.0
  fireTick()
  assert.equal(sender.sentCount, 3)
  assert.equal(sender.activeTokenIndex, -1)
  assert.equal(sender.queuedCount, 0)
  assert.equal(sender.liveArmed, true)
  assert.deepEqual(audioStates, [true, false])

  // Queue another character, then stop() flushes immediately
  sender.set('text', 'ET <BK> A')
  assert.equal(scheduled.length, 4)
  const stopsBefore = stopCount
  sender.stop()
  assert.equal(stopCount, stopsBefore + 1)
  assert.equal(sender.liveArmed, false)
  assert.equal(sender.active, false)
  assert.equal(sender.liveTokens.length, 0)
  assert.equal(audioStates.at(-1), false)
})

test('CwSender live keyer regressions: mid-string edits never re-send, trailing-space backspace resets word gap, and incremental 3-space Morse word gap', async () => {
  const scheduled = []
  const audio = {
    sampleRate: 1000,
    currentTime: 20.0,
    async prepare() {},
    play: async () => true,
    schedule(pcm, startTimeSec) {
      const endTime = startTimeSec + pcm.length / this.sampleRate
      const rec = { len: pcm.length, startTime: startTimeSec, endTime }
      scheduled.push(rec)
      return rec
    },
    stop() {},
  }

  const sender = new CwSender({
    prepareOutput: async () => ({ sink: '' }),
    audio,
    setTimer: () => 0,
    clearTimer: () => {},
    storage: { getItem: () => null, setItem() {} },
  })

  // 1. Mid-string deletion ("HELLO" -> "HELO") must NOT re-send "O"
  await sender.startLive()
  sender.set('text', 'HELLO')
  assert.equal(scheduled.length, 5)
  assert.deepEqual(sender.liveTokens.map((t) => t.display), ['H', 'E', 'L', 'L', 'O'])

  sender.set('text', 'HELO')
  assert.equal(scheduled.length, 5, 'mid-string deletion must not re-transmit trailing characters')
  // Mid-string insertion ("HELO" -> "HXELO") must also NOT re-transmit suffix
  sender.set('text', 'HXELO')
  assert.equal(scheduled.length, 5, 'mid-string insertion must not re-transmit trailing characters')

  // 2. Trailing-space backspace ("CQ " -> "CQ" -> "CQX") uses charGapMs (3-dot = 180 ms), NOT wordGapMs (7-dot = 420 ms)
  sender.clearBuffer()
  scheduled.length = 0
  audio.currentTime = 30.0
  sender.set('text', 'CQ')
  assert.equal(scheduled.length, 2)
  const qEnd = scheduled[1].endTime
  sender.set('text', 'CQ ')
  sender.set('text', 'CQ') // backspace trailing space
  sender.set('text', 'CQX')
  assert.equal(scheduled.length, 3)
  assert.equal(sender.liveTokens[2].display, 'X')
  assert.equal(sender.liveTokens[2].wordBreakBefore, false)
  assert.ok(Math.abs((scheduled[2].startTime - qEnd) - 0.18) < 1e-6, `expected 0.18 s char gap, got ${scheduled[2].startTime - qEnd}`)

  // 3. Live keyer + morseInput: typing ".-", then " ", " ", " ", "-...", " " one keystroke at a time schedules a 7-dot word gap (0.42 s)
  sender.stop()
  scheduled.length = 0
  audio.currentTime = 40.0
  sender.set('morseInput', true)
  sender.set('text', '')
  await sender.startLive()

  let buf = ''
  for (const ch of ['.', '-', ' ', ' ', ' ', '-', '.', '.', '.', ' ']) {
    buf += ch
    sender.set('text', buf)
  }
  assert.equal(scheduled.length, 2)
  assert.deepEqual(sender.liveTokens.map((t) => t.display), ['A', 'B'])
  assert.equal(sender.liveTokens[1].wordBreakBefore, true)
  const gapAB = scheduled[1].startTime - scheduled[0].endTime
  assert.ok(Math.abs(gapAB - 0.42) < 1e-6, `expected 0.42 s (7-dot) word gap between A and B, got ${gapAB}`)

  // Backspacing a 3rd space in morseInput ("...   " -> "...  ") drops back to char gap (0.18 s)
  buf += '  ' // now 3 spaces total after "-..." (1 from loop + 2 = 3)
  sender.set('text', buf)
  buf = buf.slice(0, -1) // backspace to 2 spaces
  sender.set('text', buf)
  for (const ch of ['.', ' ']) {
    buf += ch
    sender.set('text', buf)
  }
  assert.equal(scheduled.length, 3)
  assert.equal(sender.liveTokens[2].display, 'E')
  assert.equal(sender.liveTokens[2].wordBreakBefore, false)
  const gapBE = scheduled[2].startTime - scheduled[1].endTime
  assert.ok(Math.abs(gapBE - 0.18) < 1e-6, `expected 0.18 s (3-dot) char gap after backspacing 3rd space, got ${gapBE}`)
})

test('Session setSendAudio and setQuizAudio track external audio independently without clobbering', async () => {
  const posted = []
  const monitorGain = {
    value: 1,
    cancelScheduledValues() {},
    setValueAtTime(v) { this.value = v },
    linearRampToValueAtTime(v) { this.value = v },
  }
  const fakeContext = {
    currentTime: 0,
    state: 'running',
    sinkId: '',
    destination: {},
    sampleRate: 44100,
    createGain: () => ({ gain: monitorGain, connect() { return this } }),
    createBuffer: (_ch, len) => ({ getChannelData: () => new Float32Array(len) }),
    createBufferSource: () => ({ connect() {}, start() {}, stop() {} }),
    createMediaStreamSource: () => ({ connect() { return this } }),
    audioWorklet: { addModule: async () => {} },
    resume: async () => {},
    close: async () => {},
    setSinkId: async (id) => { fakeContext.sinkId = id },
  }
  class FakeAudioContext { constructor() { return fakeContext } }
  FakeAudioContext.prototype.setSinkId = async () => {}

  const saved = {}
  const setG = (k, v) => {
    saved[k] = Object.getOwnPropertyDescriptor(globalThis, k)
    Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true })
  }
  const idbReq = (result) => { const r = { result }; queueMicrotask(() => r.onsuccess?.()); return r }
  setG('Worker', class { postMessage(msg) { posted.push(msg) } })
  setG('localStorage', { getItem: () => null, setItem() {} })
  setG('indexedDB', { open: () => idbReq({ transaction: () => ({ objectStore: () => ({ getAll: () => idbReq([]) }) }) }) })
  setG('AudioContext', FakeAudioContext)
  setG('AudioWorkletNode', class { constructor() { this.port = { postMessage() {} } } connect() { return this } })
  setG('document', { visibilityState: 'visible', addEventListener() {} })
  setG('navigator', {
    mediaDevices: {
      enumerateDevices: async () => [{ kind: 'audiooutput', deviceId: 'default', label: 'Headphones', groupId: 'g-hp' }],
      getUserMedia: async () => ({
        getAudioTracks: () => [{ label: 'Built-in Mic', getSettings: () => ({ groupId: 'g-mic' }), stop() {} }],
        getTracks: () => [{ stop() {} }],
      }),
      addEventListener() {},
    },
  })

  try {
    const session = new Session()
    await session.findDevices()

    // untouched reflects setSendAudio & setQuizAudio independently
    assert.equal(session.untouched, true)
    session.setSendAudio(true)
    assert.equal(session.untouched, false)
    session.setQuizAudio(true)
    session.setQuizAudio(false)
    assert.equal(session.untouched, false) // send is still active!
    session.setSendAudio(false)
    assert.equal(session.untouched, true)

    // Mic deafening stays on while either send or quiz is active
    await session.start()
    posted.length = 0
    session.setSendAudio(true)
    assert.ok(posted.some((m) => m.type === 'deaf' && m.on === true))
    session.setQuizAudio(true)
    session.setQuizAudio(false)
    // Still deaf because send is active
    assert.equal(posted.some((m) => m.type === 'deaf' && m.on === false), false)
    session.setSendAudio(false)
    clearTimeout(session.deafening)
    session.stop()

    // Simulated band monitor ducks when send is active and restores when inactive
    session.choose(SIM)
    await session.start()
    assert.equal(monitorGain.value, 1)
    session.setSendAudio(true)
    assert.equal(monitorGain.value, 0)
    session.setQuizAudio(true)
    session.setQuizAudio(false)
    assert.equal(monitorGain.value, 0) // send still ducking
    session.setSendAudio(false)
    assert.equal(monitorGain.value, 1)
    session.stop()
  } finally {
    for (const [k, desc] of Object.entries(saved)) {
      if (desc) Object.defineProperty(globalThis, k, desc)
      else delete globalThis[k]
    }
  }
})

test('app.js Send tab integration: #send/?send/?tab=send deep links, showText off by default, Open in Receiver loopback, and sw.js FILES', async () => {
  // Verify sw.js contains 'send.js' in single quotes and alphabetical order
  const swText = readFileSync(new URL('../site/sw.js', import.meta.url), 'utf8')
  const filesMatch = swText.match(/const FILES = \[([^\]]+)\]/)
  assert.ok(filesMatch, 'FILES array not found in sw.js')
  assert.ok(filesMatch[1].includes("'send.js'"), "sw.js FILES must include 'send.js'")

  // Verify index.html has #send section, desktop buttons, and 4 mobile nav tabs
  const html = readFileSync(new URL('../site/index.html', import.meta.url), 'utf8')
  assert.ok(html.includes('<section id="send"'))
  assert.ok(html.includes('id="open-send"'))
  assert.ok(html.includes('id="close-send"'))
  assert.ok(html.includes('id="send-open-quiz"'))
  assert.ok(html.includes('id="quiz-open-send"'))
  assert.ok(html.includes('data-tab="send"'))
  assert.ok(html.includes('<span>Input is Morse code</span>'))
  assert.equal(html.includes('Input is Morse (.- / ...)'), false)

  class FakeClassList {
    #set = new Set()
    add(...names) { for (const n of names) this.#set.add(n) }
    remove(...names) { for (const n of names) this.#set.delete(n) }
    toggle(name, force) {
      if (force === undefined) { if (this.#set.has(name)) this.#set.delete(name); else this.#set.add(name) }
      else if (force) this.#set.add(name)
      else this.#set.delete(name)
    }
    contains(name) { return this.#set.has(name) }
    set value(v) { this.#set = new Set(String(v).split(/\s+/).filter(Boolean)) }
  }
  class FakeElement {
    constructor(tag = 'div') {
      this.tagName = tag.toUpperCase()
      this.childNodes = []
      this.parentElement = null
      this.classList = new FakeClassList()
      this.dataset = {}
      this.style = { setProperty() {} }
      this.attributes = new Map()
      this.hidden = false
      this.disabled = false
      this.value = ''
      this.checked = false
      this.textContent = ''
      this.title = ''
      this.id = ''
    }
    get children() { return this.childNodes.filter((c) => c instanceof FakeElement) }
    get firstElementChild() { return this.children[0] ?? null }
    get lastElementChild() { return this.children.at(-1) ?? null }
    set className(v) { this.classList.value = v }
    setAttribute(k, v) { this.attributes.set(k, String(v)) }
    getAttribute(k) { return this.attributes.get(k) ?? null }
    removeAttribute(k) { this.attributes.delete(k) }
    toggleAttribute(k, force) { if (force) this.attributes.set(k, ''); else this.attributes.delete(k) }
    replaceChildren(...nodes) {
      for (const c of this.childNodes) if (c instanceof FakeElement) c.parentElement = null
      this.childNodes = []
      this.append(...nodes)
    }
    append(...nodes) {
      for (const n of nodes) {
        if (n instanceof FakeElement) { n.remove(); n.parentElement = this }
        this.childNodes.push(n)
      }
    }
    remove() {
      if (!this.parentElement) return
      const i = this.parentElement.childNodes.indexOf(this)
      if (i >= 0) this.parentElement.childNodes.splice(i, 1)
      this.parentElement = null
    }
    querySelectorAll(sel) {
      const out = []
      const walk = (el) => {
        for (const c of el.children) {
          if (sel.startsWith('.') ? c.classList.contains(sel.slice(1)) : c.tagName === sel.toUpperCase()) out.push(c)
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
    blur() {}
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
    if (!byId.has(id)) { const e = new FakeElement('div'); e.id = id; byId.set(id, e) }
    return byId.get(id)
  }
  const colorPicker = getEl('color-picker')
  const shades = new FakeElement('div'); shades.className = 'shades'; shades.append(new FakeElement('i'))
  const hues = new FakeElement('div'); hues.className = 'hues'; hues.append(new FakeElement('i'))
  colorPicker.append(shades, hues, new FakeElement('input'))
  getEl('problem').append(new FakeElement('span'))
  const corner = new FakeElement('div'); corner.className = 'corner'
  const themeMeta = { content: '' }

  const listeners = new Map()
  const frames = []
  const flushFrames = () => { while (frames.length) frames.shift()() }
  const store = new Map()
  const idbReq = (result) => { const r = { result }; queueMicrotask(() => r.onsuccess?.()); return r }
  const fakeDb = { transaction: () => ({ objectStore: () => ({ getAll: () => idbReq([]) }) }) }

  const pushedUrls = []
  const loc = { pathname: '/app/', search: '', hash: '#send' }
  const fakeHistory = {
    pushState(_state, _title, url) {
      pushedUrls.push(url)
      const parsed = new URL(url, 'https://example.test')
      loc.pathname = parsed.pathname
      loc.search = parsed.search
      loc.hash = parsed.hash
    },
  }

  const workerMsgs = []
  const decodedWavBytes = []
  class StubAudioBuffer {
    constructor({ length, sampleRate }) {
      this.length = length
      this.sampleRate = sampleRate
      this.duration = length / sampleRate
      this.numberOfChannels = 1
      this.data = new Float32Array(length)
    }
    getChannelData() { return this.data }
    copyFromChannel(to, _ch, start = 0) { to.set(this.data.subarray(start, start + to.length)) }
  }

  const saved = {}
  const setG = (k, v) => {
    saved[k] = Object.getOwnPropertyDescriptor(globalThis, k)
    Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true })
  }

  setG('location', loc)
  setG('history', fakeHistory)
  setG('Worker', class { postMessage(msg) { workerMsgs.push(msg) } })
  setG('localStorage', { getItem: (k) => (store.has(k) ? store.get(k) : null), setItem: (k, v) => store.set(k, String(v)) })
  setG('navigator', {
    mediaDevices: {
      enumerateDevices: async () => [{ kind: 'audiooutput', deviceId: 'default', label: 'Headphones', groupId: 'g1' }],
      addEventListener() {},
    },
  })
  setG('AudioContext', undefined)
  setG('AudioBuffer', StubAudioBuffer)
  setG('OfflineAudioContext', class {
    async decodeAudioData(bytes) {
      decodedWavBytes.push(bytes.byteLength)
      return new StubAudioBuffer({ length: RATE * 2, sampleRate: RATE })
    }
  })
  setG('indexedDB', { open: () => idbReq(fakeDb) })
  setG('addEventListener', (type, fn) => {
    if (!listeners.has(type)) listeners.set(type, [])
    listeners.get(type).push(fn)
  })
  setG('getComputedStyle', () => ({ getPropertyValue: (n) => (n === '--base' ? '176' : n === '--mono' ? 'monospace' : '#ffffff') }))
  setG('matchMedia', () => ({ matches: false }))
  setG('devicePixelRatio', 1)
  setG('requestAnimationFrame', (fn) => { frames.push(fn); return frames.length })
  setG('setInterval', () => 0)
  setG('document', {
    documentElement: new FakeElement('html'),
    body: new FakeElement('body'),
    visibilityState: 'hidden',
    activeElement: null,
    getElementById: getEl,
    createElement: (tag) => new FakeElement(tag),
    createElementNS: (_ns, tag) => new FakeElement(tag),
    addEventListener() {},
    querySelector: (sel) => (sel === 'meta[name=theme-color]' ? themeMeta : sel === '.corner' ? corner : null),
    querySelectorAll: () => [],
  })

  try {
    await import('../site/app.js?send-integration-test')
    flushFrames()

    // 1. Initial #send deep link opens Send tab directly and uses dit vernacular
    assert.equal(document.body.dataset.tab, 'send')
    assert.equal(getEl('send-dot-ms').textContent, '(60 ms dit)')
    assert.equal(getEl('send-show-text').checked, false)
    assert.equal(getEl('send-translation').hidden, true)
    assert.equal(getEl('send-output').textContent, '')

    // 2. Typing text keeps translation hidden & DOM free of Morse symbols until showText is enabled
    getEl('send-input').value = 'CQ DE W1AW'
    getEl('send-input').oninput()
    flushFrames()
    assert.equal(getEl('send-translation').hidden, true)
    assert.equal(getEl('send-output').textContent, '')
    assert.ok(getEl('send-stats').textContent.startsWith('8 characters'))

    // Toggling showText reveals encoded Morse
    getEl('send-show-text').checked = true
    getEl('send-show-text').onchange()
    flushFrames()
    assert.equal(getEl('send-translation').hidden, false)
    assert.equal(getEl('send-translation-label').textContent, 'Morse code')
    assert.equal(getEl('send-output').textContent, '-.-. --.- / -.. . / .-- .---- .- .--')

    // Toggling back off hides & clears Morse from DOM
    getEl('send-show-text').checked = false
    getEl('send-show-text').onchange()
    flushFrames()
    assert.equal(getEl('send-translation').hidden, true)
    assert.equal(getEl('send-output').textContent, '')

    // 3. Desktop cross-navigation and pushState URLs (#send <-> #quiz <-> receive)
    getEl('send-open-quiz').onclick()
    flushFrames()
    assert.equal(document.body.dataset.tab, 'quiz')
    assert.equal(pushedUrls.at(-1), '/app/#quiz')

    getEl('quiz-open-send').onclick()
    flushFrames()
    assert.equal(document.body.dataset.tab, 'send')
    assert.equal(pushedUrls.at(-1), '/app/#send')

    getEl('close-send').onclick()
    flushFrames()
    assert.equal(document.body.dataset.tab, 'receive')
    assert.equal(pushedUrls.at(-1), '/app/')

    // 4. ?send and ?tab=send via popstate / hashchange
    loc.search = '?send=1'
    loc.hash = ''
    for (const fn of listeners.get('popstate') ?? []) fn()
    flushFrames()
    assert.equal(document.body.dataset.tab, 'send')

    loc.search = '?tab=receive'
    loc.hash = ''
    for (const fn of listeners.get('popstate') ?? []) fn()
    flushFrames()
    assert.equal(document.body.dataset.tab, 'receive')

    loc.search = '?tab=send'
    loc.hash = ''
    for (const fn of listeners.get('popstate') ?? []) fn()
    flushFrames()
    assert.equal(document.body.dataset.tab, 'send')

    // Switching back to receive strips send/tab query params
    getEl('close-send').onclick()
    flushFrames()
    assert.equal(pushedUrls.at(-1), '/app/')

    // hashchange to #cw-send also routes to send
    loc.hash = '#cw-send'
    for (const fn of listeners.get('hashchange') ?? []) fn()
    flushFrames()
    assert.equal(document.body.dataset.tab, 'send')

    // 5. "Open in Receiver" synthesizes 16 kHz WAV, switches to receive, and calls session.open(file)
    workerMsgs.length = 0
    decodedWavBytes.length = 0
    getEl('send-loopback').onclick()
    await new Promise((r) => setTimeout(r, 20))
    flushFrames()
    assert.equal(document.body.dataset.tab, 'receive')
    assert.equal(decodedWavBytes.length, 1)
    assert.ok(decodedWavBytes[0] > 44 + RATE, `expected WAV bytes > 1s PCM, got ${decodedWavBytes[0]}`)
    assert.ok(workerMsgs.some((m) => m.type === 'open' && m.rate === RATE))
  } finally {
    for (const [k, desc] of Object.entries(saved)) {
      if (desc) Object.defineProperty(globalThis, k, desc)
      else delete globalThis[k]
    }
  }
})

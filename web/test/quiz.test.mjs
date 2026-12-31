// node --test web/test/quiz.test.mjs
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import {
  buildPrompts,
  DEFAULTS,
  detectPreset,
  FecrQuiz,
  GRADE_MESSAGES,
  MORSE_MAP,
  normalizeCharSet,
  PRESETS,
  Quiz,
  raisedCosineEnvelope,
  rampSamples,
  summarizeResults,
  synthesizeMorsePcm,
  synthesizeTonePcm,
  wpmToDotMs,
} from '../site/quiz.js'
import { Session, SIM } from '../site/session.js'

/** Deterministic PRNG (Mulberry32) for reproducible shuffle/random tests. */
function makeRng(seed) {
  let a = seed >>> 0
  return () => {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

test('MORSE_MAP, wpmToDotMs, normalizeCharSet, and presets match CLI', () => {
  assert.equal(Quiz, FecrQuiz)
  assert.equal(Object.keys(MORSE_MAP).length, 45)
  assert.equal(MORSE_MAP.A, '.-')
  assert.equal(MORSE_MAP.V, '...-')
  assert.equal(MORSE_MAP['0'], '-----')
  assert.equal(MORSE_MAP['@'], '.--.-.')
  assert.equal(MORSE_MAP['('], '-.--.')
  assert.equal(MORSE_MAP[')'], '-.--.-')

  assert.equal(wpmToDotMs(20), 60)
  assert.equal(wpmToDotMs(17), 70)
  assert.equal(wpmToDotMs(18), 66)
  assert.equal(wpmToDotMs(12), 100)
  assert.equal(wpmToDotMs(60), 20)
  assert.equal(wpmToDotMs(5), 240)
  assert.equal(wpmToDotMs(2000), 1)

  assert.equal(normalizeCharSet('a b c a ! ? # z 1 1'), 'ABC!?Z1')
  assert.equal(normalizeCharSet(''), '')
  assert.equal(normalizeCharSet('   $$$  '), '')
  assert.equal(PRESETS.alnum, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890')
  assert.equal(PRESETS.letters, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ')
  assert.equal(PRESETS.numbers, '0123456789')
  assert.equal(PRESETS.punct, '.,?!-/@()')
  assert.equal(detectPreset(PRESETS.alnum), 'alnum')
  assert.equal(detectPreset(PRESETS.letters.toLowerCase()), 'letters')
  assert.equal(detectPreset('AEIOU'), 'custom')
})

test('synthesizeTonePcm applies exact 5 ms raised-cosine Hann ramp and sustain peak', () => {
  const rate = 44100
  const durMs = 60
  const expectedSamples = Math.floor((rate * durMs) / 1000) // 2646
  const ramp = rampSamples(expectedSamples, rate) // round(0.005 * 44100) = 221
  assert.equal(ramp, 221)
  assert.equal(raisedCosineEnvelope(0, expectedSamples, ramp), 0)
  assert.equal(raisedCosineEnvelope(expectedSamples - 1, expectedSamples, ramp), 0)
  assert.equal(raisedCosineEnvelope(ramp, expectedSamples, ramp), 1)
  assert.equal(raisedCosineEnvelope(expectedSamples - ramp - 1, expectedSamples, ramp), 1)
  assert.ok(Math.abs(raisedCosineEnvelope(Math.floor(ramp / 2), expectedSamples, ramp) - 0.5) < 0.02)

  // Very short tone clamps ramp to floor(totalSamples / 2)
  assert.equal(rampSamples(10, rate), 5)
  assert.equal(rampSamples(1, rate), 0)

  const pcm = synthesizeTonePcm(durMs, 600, rate)
  assert.ok(pcm instanceof Float32Array)
  assert.equal(pcm.length, expectedSamples)
  assert.equal(pcm[0], 0)
  assert.equal(pcm[pcm.length - 1], 0)

  // Peak in sustain region reaches ~1.0
  let sustainPeak = 0
  for (let i = ramp; i < expectedSamples - ramp; i++) {
    sustainPeak = Math.max(sustainPeak, Math.abs(pcm[i]))
  }
  assert.ok(sustainPeak > 0.999 && sustainPeak <= 1.0, `expected sustain peak ~1, got ${sustainPeak}`)

  // Symmetry of envelope around endpoints
  const e10 = raisedCosineEnvelope(10, expectedSamples, ramp)
  const eEnd10 = raisedCosineEnvelope(expectedSamples - 1 - 10, expectedSamples, ramp)
  assert.ok(Math.abs(e10 - eEnd10) < 1e-12)
})

test('synthesizeMorsePcm produces exact element, intra-char, inter-char, and word gap durations', () => {
  const rate = 1000 // 1 sample per ms for exact sample-count verification
  const dotMs = 60

  // 'A' = '.-' -> dot(60) + intra(60) + dash(180) = 300 ms
  const aPcm = synthesizeMorsePcm('A', { dotMs, toneHz: 250, sampleRate: rate })
  assert.equal(aPcm.length, 300)
  // Intra-character gap [60, 120) must be exact silence
  for (let i = 60; i < 120; i++) assert.equal(aPcm[i], 0, `expected silence at sample ${i}`)
  // Tone regions must have non-zero energy
  assert.ok(aPcm.slice(10, 50).some((v) => Math.abs(v) > 0.5))
  assert.ok(aPcm.slice(130, 290).some((v) => Math.abs(v) > 0.5))

  // 'E T' -> E(60) + wordGap(420) + T(180) = 660 ms
  const etWords = synthesizeMorsePcm('E T', { dotMs, toneHz: 250, sampleRate: rate })
  assert.equal(etWords.length, 60 + 420 + 180)
  for (let i = 60; i < 480; i++) assert.equal(etWords[i], 0)

  // 'ET' -> E(60) + charGap(180) + T(180) = 420 ms
  const etChars = synthesizeMorsePcm('ET', { dotMs, toneHz: 250, sampleRate: rate })
  assert.equal(etChars.length, 60 + 180 + 180)
  for (let i = 60; i < 240; i++) assert.equal(etChars[i], 0)

  // 'VVV' -> 3 * ('...-' = 4*60 + 3*60 + 180 = 600ms? Wait: 3 dots(180) + 1 dash(180) + 3 intra(180) = 540ms) + 2*charGap(180)
  // V = '...-': 60+60+60+60+60+60+180 = 540 ms; VVV = 3*540 + 2*180 = 1980 ms
  const vvv = synthesizeMorsePcm('VVV', { dotMs, toneHz: 250, sampleRate: rate })
  assert.equal(vvv.length, 3 * 540 + 2 * 180)

  // Unknown characters only -> empty
  assert.equal(synthesizeMorsePcm('$$$', { dotMs, toneHz: 250, sampleRate: rate }).length, 0)
})

test('buildPrompts supports shuffle-deck and true-random modes', () => {
  const rng = makeRng(42)
  // Shuffle deck: 4 chars, 12 trials -> each char appears exactly 3 times
  const deck = buildPrompts('ABCD', 12, false, rng)
  assert.equal(deck.length, 12)
  const counts = Object.fromEntries(['A', 'B', 'C', 'D'].map((c) => [c, 0]))
  for (const ch of deck) counts[ch]++
  assert.deepEqual(counts, { A: 3, B: 3, C: 3, D: 3 })

  // Shuffle deck with remainder: 4 chars, 10 trials -> every char appears 2 or 3 times
  const deckRem = buildPrompts('abcd', 10, false, makeRng(7))
  assert.equal(deckRem.length, 10)
  const remCounts = Object.fromEntries(['A', 'B', 'C', 'D'].map((c) => [c, 0]))
  for (const ch of deckRem) remCounts[ch]++
  assert.deepEqual(Object.values(remCounts).sort(), [2, 2, 3, 3])

  // Randomize with replacement: length matches trials, all members from charSet, counts can be unbalanced
  const rand = buildPrompts('AB', 40, true, makeRng(1234))
  assert.equal(rand.length, 40)
  assert.ok(rand.every((c) => c === 'A' || c === 'B'))
  const aCount = rand.filter((c) => c === 'A').length
  assert.ok(aCount > 0 && aCount < 40 && aCount !== 20)

  // Empty charset or 0 trials
  assert.deepEqual(buildPrompts('', 10, false), [])
  assert.deepEqual(buildPrompts('AB', 0, false), [])
})

test('summarizeResults computes per-character averages, sorting, speed ratings, grades, and calibration', () => {
  // Per-character avgCorrectMs divides by timesCorrect (not count), avgIncorrectMs divides by timesIncorrect
  const res = summarizeResults({
    prompts: ['A', 'A', 'A', 'B', 'B', 'C'],
    responses: [true, true, false, true, true, false],
    reactionMs: [40, 80, 300, 100, 140, 250],
    dotMs: 60,
    calibration: false,
    baselineMs: 500,
  })

  assert.equal(res.total, 6)
  assert.equal(res.correct, 4)
  assert.equal(res.incorrect, 2)
  assert.ok(Math.abs(res.percentageCorrect - (4 / 6) * 100) < 1e-9)
  assert.equal(res.totalMs, 910)
  assert.equal(res.avgCorrectMs, (40 + 80 + 100 + 140) / 4) // 90 ms
  assert.equal(res.avgIncorrectMs, (300 + 250) / 2) // 275 ms
  assert.equal(res.speedScore, 'Good') // 60 < 90 <= 120
  assert.equal(res.grade, 'D') // 66.7% -> D
  assert.equal(res.message, GRADE_MESSAGES.D)
  assert.equal(res.baselineMs, 500)
  assert.equal(res.calibratedBaselineMs, null)

  // Row sorting: timesIncorrect asc, then avgCorrectMs asc (null treated as Infinity), then character
  assert.deepEqual(res.rows.map((r) => r.character), ['B', 'A', 'C'])
  const rowA = res.rows.find((r) => r.character === 'A')
  assert.equal(rowA.count, 3)
  assert.equal(rowA.timesCorrect, 2)
  assert.equal(rowA.timesIncorrect, 1)
  assert.equal(rowA.avgCorrectMs, 60) // (40 + 80) / 2, NOT / 3!
  assert.equal(rowA.avgIncorrectMs, 300) // 300 / 1, NOT / 3!
  assert.equal(rowA.morse, '.-')

  const rowB = res.rows.find((r) => r.character === 'B')
  assert.equal(rowB.avgCorrectMs, 120)
  assert.equal(rowB.avgIncorrectMs, null)

  const rowC = res.rows.find((r) => r.character === 'C')
  assert.equal(rowC.avgCorrectMs, null)
  assert.equal(rowC.avgIncorrectMs, 250)
  assert.deepEqual(res.missedCharacters, ['A', 'C'])

  // Grade matrix: A+ (100% + Excellent), A (>=90%), B, C, D, F and speed thresholds (<= dotMs, <= 2*dotMs, > 2*dotMs)
  const mk = (correctCount, total, rt, dotMs = 60, toneHz = 600) => summarizeResults({
    prompts: Array.from({ length: total }, () => 'E'),
    responses: Array.from({ length: total }, (_, i) => i < correctCount),
    reactionMs: Array.from({ length: total }, () => rt),
    dotMs,
    toneHz,
  })
  const perfectFast = mk(26, 26, 60, 60, 750)
  assert.equal(perfectFast.speedScore, 'Excellent')
  assert.equal(perfectFast.grade, 'A+')
  assert.equal(perfectFast.message, GRADE_MESSAGES['A+'])
  assert.equal(perfectFast.toneHz, 750)

  // 92% (24/26) with <= 1 dit speed gets A (NOT A+)
  const almostFast = mk(24, 26, 50)
  assert.equal(almostFast.speedScore, 'Excellent')
  assert.equal(almostFast.grade, 'A')
  assert.equal(almostFast.message, 'Excellent work and sub-dit speed! Hit 100% accuracy for A+.')

  // 100% (26/26) with > 1 dit speed gets A (NOT A+)
  const perfectGood = mk(26, 26, 90)
  assert.equal(perfectGood.speedScore, 'Good')
  assert.equal(perfectGood.grade, 'A')
  assert.equal(perfectGood.message, 'Excellent work — 100% accuracy! Bring average correct reaction within 1 dit for A+.')

  // 92% (24/26) with > 1 dit speed gets A with combined message
  const almostGood = mk(24, 26, 120)
  assert.equal(almostGood.speedScore, 'Good')
  assert.equal(almostGood.grade, 'A')
  assert.equal(almostGood.message, 'Excellent work! Hit 100% accuracy within 1 dit for A+.')

  assert.equal(mk(9, 10, 121).speedScore, 'Needs Improvement')
  assert.equal(mk(9, 10, 121).grade, 'A')
  assert.equal(mk(8, 10, 50).grade, 'B')
  assert.equal(mk(7, 10, 50).grade, 'C')
  assert.equal(mk(6, 10, 50).grade, 'D')
  assert.equal(mk(5, 10, 50).grade, 'F')
  assert.equal(mk(0, 5, 0).speedScore, 'Needs Improvement')
  assert.equal(mk(0, 5, 0).grade, 'F')

  // Standard deviation unit checks (0, 1, and multi-trial cases)
  const emptyRes = summarizeResults({ prompts: [], responses: [], reactionMs: [], dotMs: 60 })
  assert.equal(emptyRes.stdDevMs, 0)
  assert.equal(emptyRes.correctStdDevMs, null)

  const singleCorrect = summarizeResults({ prompts: ['A'], responses: [true], reactionMs: [120], dotMs: 60 })
  assert.equal(singleCorrect.stdDevMs, 0)
  assert.equal(singleCorrect.correctStdDevMs, 0)

  const singleIncorrect = summarizeResults({ prompts: ['A'], responses: [false], reactionMs: [120], dotMs: 60 })
  assert.equal(singleIncorrect.stdDevMs, 0)
  assert.equal(singleIncorrect.correctStdDevMs, null)

  const multiSd = summarizeResults({
    prompts: ['A', 'B', 'C', 'D'],
    responses: [true, true, false, false],
    reactionMs: [10, 30, 50, 70],
    dotMs: 60,
  })
  // All rts [10, 30, 50, 70]: mean = 40, sq diffs = [900, 100, 100, 900], var = 500, sd = sqrt(500)
  assert.ok(Math.abs(multiSd.stdDevMs - Math.sqrt(500)) < 1e-9)
  // Correct rts [10, 30]: mean = 20, sq diffs = [100, 100], var = 100, sd = 10
  assert.ok(Math.abs(multiSd.correctStdDevMs - 10) < 1e-9)

  // Calibration mode
  const cal = summarizeResults({
    prompts: ['A', 'B', 'C'],
    responses: [true, true, true],
    reactionMs: [410, 460, 480],
    dotMs: 60,
    calibration: true,
    baselineMs: 500,
  })
  assert.equal(cal.calibration, true)
  assert.equal(cal.baselineMs, 0)
  assert.equal(cal.calibratedBaselineMs, 450)
  assert.ok(Math.abs(cal.stdDevMs - Math.sqrt(((410 - 450) ** 2 + (460 - 450) ** 2 + (480 - 450) ** 2) / 3)) < 1e-9)
})

test('FecrQuiz controller timing: warmup VVV, early answer 0 ms, baseline clamping, calibration, and Escape', async () => {
  let clock = 1000
  const timers = []
  const playedPcms = []
  let stopCount = 0
  let pendingAudio = null
  const audioStates = []
  const store = new Map()
  const storage = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
  }

  const audio = {
    sampleRate: 1000,
    preparedSink: null,
    async prepare(sink) { this.preparedSink = sink },
    play(pcm) {
      playedPcms.push(pcm.length)
      return new Promise((resolve) => {
        pendingAudio = { resolve }
      })
    },
    stop() {
      stopCount++
      if (pendingAudio) {
        const p = pendingAudio
        pendingAudio = null
        p.resolve(false)
      }
    },
  }
  const finishAudio = () => {
    const p = pendingAudio
    pendingAudio = null
    p?.resolve(true)
  }
  const fireTimer = () => {
    while (timers.length) {
      const t = timers.shift()
      if (!t.cancelled) {
        t.fn()
        return
      }
    }
  }

  const quiz = new FecrQuiz({
    prepareOutput: async () => ({ sink: 'usb-headphones' }),
    onAudioActive: (active) => audioStates.push(active),
    audio,
    now: () => clock,
    setTimer: (fn, ms) => { const entry = { fn, ms, cancelled: false }; timers.push(entry); return entry },
    clearTimer: (entry) => { if (entry) entry.cancelled = true },
    rng: makeRng(1),
    storage,
  })

  quiz.set('characters', 'ET')
  quiz.set('trials', 3)
  quiz.set('wpm', 20)
  quiz.set('baselineMs', 500)
  assert.equal(JSON.parse(store.get('quiz')).characters, 'ET')
  assert.equal(JSON.parse(store.get('quiz')).trials, 3)

  // Start normal quiz: plays VVV warmup first
  const startPromise = quiz.start({ calibration: false })
  await Promise.resolve()
  await Promise.resolve()
  assert.equal(audio.preparedSink, 'usb-headphones')
  assert.equal(quiz.phase, 'warmup')
  assert.deepEqual(audioStates, [true])
  assert.equal(playedPcms.length, 1) // VVV = 1980 samples at 1000 Hz
  assert.equal(playedPcms[0], 1980)

  // Finish VVV -> enters 500 ms gap before trial 1
  finishAudio()
  await startPromise
  assert.equal(quiz.phase, 'gap')
  assert.equal(timers[0].ms, 500)

  // Trial 1: answer EARLY while playing -> 0 ms reaction and audio cut off cleanly
  fireTimer()
  assert.equal(quiz.phase, 'playing')
  const prompt0 = quiz.currentPrompt
  const stopsBefore = stopCount
  const fb0 = quiz.submitAnswer(prompt0.toLowerCase())
  assert.equal(fb0.correct, true)
  assert.equal(fb0.reactionMs, 0)
  assert.equal(stopCount, stopsBefore + 1)
  assert.equal(quiz.phase, 'gap')

  // Trial 2: wait for character audio to finish, answer 620 ms later -> 620 - 500 = 120 ms
  fireTimer()
  assert.equal(quiz.phase, 'playing')
  const prompt1 = quiz.currentPrompt
  clock = 2000
  finishAudio()
  await new Promise((r) => setTimeout(r, 0))
  assert.equal(quiz.phase, 'awaiting')
  clock = 2620
  const fb1 = quiz.submitAnswer(prompt1)
  assert.equal(fb1.correct, true)
  assert.equal(fb1.reactionMs, 120)
  assert.equal(quiz.phase, 'gap')

  // Trial 3: wait for audio to finish, answer 200 ms later -> clamped to 0 ms (200 - 500 < 0), wrong key
  fireTimer()
  clock = 3000
  finishAudio()
  await new Promise((r) => setTimeout(r, 0))
  clock = 3200
  const wrongKey = quiz.currentPrompt === 'E' ? 'T' : 'E'
  const fb2 = quiz.submitAnswer(wrongKey)
  assert.equal(fb2.correct, false)
  assert.equal(fb2.reactionMs, 0)

  assert.equal(quiz.phase, 'results')
  assert.equal(quiz.results.total, 3)
  assert.equal(quiz.results.correct, 2)
  assert.equal(quiz.results.incorrect, 1)
  assert.deepEqual(audioStates, [true, false])

  // Calibration mode: skips VVV, plays non-blocking dotMs cue, records raw elapsed without baseline subtraction
  playedPcms.length = 0
  timers.length = 0
  await quiz.start({ calibration: true })
  assert.equal(quiz.phase, 'gap')
  assert.equal(playedPcms.length, 0) // VVV skipped!

  clock = 5000
  fireTimer()
  assert.equal(quiz.phase, 'awaiting')
  assert.equal(playedPcms.length, 1)
  assert.equal(playedPcms[0], 60) // 1 dot cue tone at 20 WPM
  clock = 5412
  const calFb = quiz.submitAnswer(quiz.currentPrompt)
  assert.equal(calFb.correct, true)
  assert.equal(calFb.reactionMs, 412) // no baseline subtracted

  // Early stop with >= 1 completed trial -> transitions to results for completed trials only
  quiz.stop({ showResults: true })
  assert.equal(quiz.phase, 'results')
  assert.equal(quiz.results.total, 1)
  assert.equal(quiz.results.calibratedBaselineMs, 412)

  // Early stop with 0 completed trials -> transitions to idle
  await quiz.start({ calibration: true })
  assert.equal(quiz.phase, 'gap')
  quiz.stop({ showResults: true })
  assert.equal(quiz.phase, 'idle')
})

test('FecrQuiz delayed character hint: hintDelayMs, calibration immediacy, awaiting delay, and clean cancellation', async () => {
  let clock = 1000
  const timers = []
  let pendingAudio = null
  const audio = {
    sampleRate: 1000,
    async prepare() {},
    play() {
      return new Promise((resolve) => {
        pendingAudio = { resolve }
      })
    },
    stop() {
      if (pendingAudio) {
        const p = pendingAudio
        pendingAudio = null
        p.resolve(false)
      }
    },
  }
  const finishAudio = () => {
    const p = pendingAudio
    pendingAudio = null
    p?.resolve(true)
  }
  const activeTimers = () => timers.filter((t) => !t.cancelled && !t.fired)
  const fire = (entry) => {
    entry.fired = true
    entry.fn()
  }

  const quiz = new FecrQuiz({
    prepareOutput: async () => ({ sink: '' }),
    audio,
    now: () => clock,
    setTimer: (fn, ms) => {
      const entry = { fn, ms, cancelled: false, fired: false }
      timers.push(entry)
      return entry
    },
    clearTimer: (entry) => {
      if (entry) entry.cancelled = true
    },
    rng: makeRng(9),
    storage: { getItem: () => null, setItem() {} },
  })

  // 1. hintDelayMs === baselineMs + 2 * dotMs (including baselineMs === 0 -> 2 * dotMs)
  quiz.set('wpm', 20) // dotMs = 60
  quiz.set('baselineMs', 500)
  assert.equal(quiz.hintDelayMs, 620)
  quiz.set('wpm', 30) // dotMs = 40
  quiz.set('baselineMs', 300)
  assert.equal(quiz.hintDelayMs, 380)
  quiz.set('baselineMs', 0)
  assert.equal(quiz.hintDelayMs, 80)
  quiz.set('wpm', 20) // dotMs = 60
  assert.equal(quiz.hintDelayMs, 120)

  // Restore standard timing for trial lifecycle checks
  quiz.set('characters', 'ET')
  quiz.set('trials', 3)
  quiz.set('baselineMs', 500)
  quiz.set('showText', true)
  assert.equal(quiz.hintDelayMs, 620)

  // 2. Calibration mode: hintVisible is false during gap, true immediately upon awaiting, no hint timer
  await quiz.start({ calibration: true })
  assert.equal(quiz.phase, 'gap')
  assert.equal(quiz.hintVisible, false)
  assert.equal(activeTimers().length, 1)
  fire(activeTimers()[0])
  assert.equal(quiz.phase, 'awaiting')
  assert.equal(quiz.hintVisible, true)
  assert.equal(activeTimers().length, 0)
  quiz.submitAnswer(quiz.currentPrompt)
  assert.equal(quiz.phase, 'gap')
  assert.equal(quiz.hintVisible, false)
  quiz.stop({ showResults: false })
  assert.equal(quiz.hintVisible, false)

  // 3. Normal quiz with showText: true
  let changes = 0
  quiz.onchange = () => { changes++ }
  const startPromise = quiz.start({ calibration: false })
  await Promise.resolve()
  await Promise.resolve()
  assert.equal(quiz.phase, 'warmup')
  assert.equal(quiz.hintVisible, false)
  finishAudio()
  await startPromise
  assert.equal(quiz.phase, 'gap')
  assert.equal(quiz.hintVisible, false)

  // Trial 1: stays false through playing and early awaiting, flips true after hintDelayMs
  assert.equal(activeTimers().length, 1)
  const gap1 = activeTimers()[0]
  assert.equal(gap1.ms, 500)
  fire(gap1)
  assert.equal(quiz.phase, 'playing')
  assert.equal(quiz.hintVisible, false)
  assert.equal(activeTimers().length, 0)

  clock = 2000
  finishAudio()
  await new Promise((r) => setTimeout(r, 0))
  assert.equal(quiz.phase, 'awaiting')
  assert.equal(quiz.hintVisible, false)
  assert.equal(activeTimers().length, 1)
  const hint1 = activeTimers()[0]
  assert.equal(hint1.ms, 620)

  const changesBeforeHint = changes
  fire(hint1)
  assert.equal(quiz.hintVisible, true)
  assert.equal(changes, changesBeforeHint + 1)

  quiz.submitAnswer(quiz.currentPrompt)
  assert.equal(quiz.phase, 'gap')
  assert.equal(quiz.hintVisible, false)

  // Trial 2: submitAnswer before hintDelayMs cancels hint timer cleanly without leaking into Trial 3
  assert.equal(activeTimers().length, 1)
  const gap2 = activeTimers()[0]
  assert.equal(gap2.ms, 500)
  fire(gap2)
  assert.equal(quiz.phase, 'playing')
  assert.equal(quiz.hintVisible, false)
  clock = 3000
  finishAudio()
  await new Promise((r) => setTimeout(r, 0))
  assert.equal(quiz.phase, 'awaiting')
  assert.equal(quiz.hintVisible, false)
  assert.equal(activeTimers().length, 1)
  const hint2 = activeTimers()[0]
  assert.equal(hint2.ms, 620)

  clock = 3100
  quiz.submitAnswer(quiz.currentPrompt)
  assert.equal(hint2.cancelled, true)
  assert.equal(quiz.phase, 'gap')
  assert.equal(quiz.hintVisible, false)

  // Stale callback from Trial 2 must not leak into Trial 3 gap or playing/awaiting
  hint2.fn()
  assert.equal(quiz.hintVisible, false)

  // Trial 3: stop() before hintDelayMs cancels hint timer cleanly
  assert.equal(activeTimers().length, 1)
  const gap3 = activeTimers()[0]
  assert.equal(gap3.ms, 500)
  fire(gap3)
  assert.equal(quiz.phase, 'playing')
  assert.equal(quiz.hintVisible, false)
  hint2.fn()
  assert.equal(quiz.hintVisible, false)
  clock = 4000
  finishAudio()
  await new Promise((r) => setTimeout(r, 0))
  assert.equal(quiz.phase, 'awaiting')
  assert.equal(quiz.hintVisible, false)
  assert.equal(activeTimers().length, 1)
  const hint3 = activeTimers()[0]
  assert.equal(hint3.ms, 620)

  quiz.stop({ showResults: true })
  assert.equal(hint3.cancelled, true)
  assert.equal(quiz.phase, 'results')
  assert.equal(quiz.hintVisible, false)
  hint3.fn()
  assert.equal(quiz.hintVisible, false)

  // 4. With showText: false, hintVisible still flips after hintDelayMs without redundant onchange
  quiz.set('showText', false)
  quiz.set('baselineMs', 0)
  const start2 = quiz.start({ calibration: false })
  await Promise.resolve()
  await Promise.resolve()
  finishAudio()
  await start2
  assert.equal(activeTimers().length, 1)
  fire(activeTimers()[0])
  finishAudio()
  await new Promise((r) => setTimeout(r, 0))
  assert.equal(activeTimers().length, 1)
  const hintOff = activeTimers()[0]
  assert.equal(hintOff.ms, 120)
  const changesBeforeSilentHint = changes
  fire(hintOff)
  assert.equal(quiz.hintVisible, true)
  assert.equal(changes, changesBeforeSilentHint)

  quiz.reset()
  assert.equal(quiz.hintVisible, false)
  assert.equal(quiz.phase, 'idle')
})

test('Session prepareOutput gates Digirig adapter and setQuizAudio deafens mic + ducks simulated band', async () => {
  const posted = []
  let sinkDevices = [
    { kind: 'audiooutput', deviceId: 'default', label: 'Digirig Mobile Analog Stereo', groupId: 'g-digi' },
  ]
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
  const saved = {}
  const setG = (k, v) => {
    saved[k] = Object.getOwnPropertyDescriptor(globalThis, k)
    Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true })
  }
  class FakeAudioContext {
    constructor() { return fakeContext }
  }
  FakeAudioContext.prototype.setSinkId = async () => {}

  const idbReq = (result) => { const r = { result }; queueMicrotask(() => r.onsuccess?.()); return r }
  setG('Worker', class { postMessage(msg) { posted.push(msg) } })
  setG('localStorage', { getItem: () => null, setItem() {} })
  setG('indexedDB', { open: () => idbReq({ transaction: () => ({ objectStore: () => ({ getAll: () => idbReq([]) }) }) }) })
  setG('AudioContext', FakeAudioContext)
  setG('AudioWorkletNode', class { constructor() { this.port = { postMessage() {} } } connect() { return this } })
  setG('document', { visibilityState: 'visible', addEventListener() {} })
  setG('navigator', {
    mediaDevices: {
      enumerateDevices: async () => sinkDevices,
      getUserMedia: async () => ({
        getAudioTracks: () => [{
          label: 'Built-in Microphone',
          getSettings: () => ({ groupId: 'g-mic' }),
          stop() {},
        }],
        getTracks: () => [{ stop() {} }],
      }),
      addEventListener() {},
    },
  })

  try {
    const session = new Session()
    await session.findDevices()

    // 1. Digirig output blocks prepareOutput until user clicks 'Play anyway'
    let retried = 0
    const blocked = await session.prepareOutput(() => { retried++ })
    assert.equal(blocked, null)
    assert.ok(session.problem?.text.includes('Digirig Mobile Analog Stereo'))
    assert.equal(session.problem?.action, 'Play anyway')

    // Clicking 'Play anyway' allows the adapter and invokes retry
    session.problem.act()
    assert.equal(retried, 1)
    assert.equal(session.problem, null)
    const allowed = await session.prepareOutput()
    assert.deepEqual(allowed, { sink: '' })

    // 2. setQuizAudio(true) deafens live microphone capture immediately and restores after stop
    posted.length = 0
    await session.start()
    posted.length = 0
    session.setQuizAudio(true)
    assert.ok(posted.some((m) => m.type === 'deaf' && m.on === true))

    posted.length = 0
    session.setQuizAudio(false)
    clearTimeout(session.deafening)
    session.stop()

    // 3. setQuizAudio(true) ducks simulated band monitor gain and restores on false
    sinkDevices = [{ kind: 'audiooutput', deviceId: 'default', label: 'Headphones', groupId: 'g-hp' }]
    await session.findDevices()
    session.choose(SIM)
    await session.start()
    assert.equal(monitorGain.value, 1)
    session.setQuizAudio(true)
    assert.equal(monitorGain.value, 0)
    session.setQuizAudio(false)
    assert.equal(monitorGain.value, 1)
    session.stop()
  } finally {
    for (const [k, desc] of Object.entries(saved)) {
      if (desc) Object.defineProperty(globalThis, k, desc)
      else delete globalThis[k]
    }
  }
})

test('app.js Quiz tab integration: tab switching, Digirig gate, Escape early-stop, and sw.js FILES', async () => {
  // Verify sw.js includes 'quiz.js' in single quotes
  const swText = readFileSync(new URL('../site/sw.js', import.meta.url), 'utf8')
  const match = swText.match(/const FILES = \[([^\]]+)\]/)
  assert.ok(match, 'FILES list not found in sw.js')
  assert.ok(match[1].includes("'quiz.js'"), "sw.js FILES must include 'quiz.js'")

  // Mock DOM modeled after web/test/receive.test.mjs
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
          if (sel === 'tr' ? c.tagName === 'TR' : sel.startsWith('.') ? c.classList.contains(sel.slice(1)) : c.tagName === sel.toUpperCase()) out.push(c)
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

  const saved = {}
  const setG = (k, v) => {
    saved[k] = Object.getOwnPropertyDescriptor(globalThis, k)
    Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true })
  }

  setG('Worker', class { postMessage() {} })
  setG('localStorage', { getItem: (k) => (store.has(k) ? store.get(k) : null), setItem: (k, v) => store.set(k, String(v)) })
  setG('navigator', {
    mediaDevices: {
      enumerateDevices: async () => [{ kind: 'audiooutput', deviceId: 'default', label: 'Digirig Mobile', groupId: 'g1' }],
      addEventListener() {},
    },
  })
  setG('AudioContext', undefined)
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
    await import('../site/app.js?quiz-integration-test')
    flushFrames()

    // Default tab is 'receive'
    assert.equal(document.body.dataset.tab, 'receive')

    // Clicking #open-quiz switches to 'quiz'
    getEl('open-quiz').onclick()
    flushFrames()
    assert.equal(document.body.dataset.tab, 'quiz')
    assert.equal(getEl('quiz-setup').hidden, false)
    assert.equal(getEl('quiz-active').hidden, true)
    assert.equal(getEl('quiz-chars').value, DEFAULTS.characters)

    // Configure single character and 3 trials
    getEl('quiz-chars').value = 'E'
    getEl('quiz-chars').onchange()
    getEl('quiz-trials').value = '3'
    getEl('quiz-trials').onchange()
    flushFrames()
    assert.equal(getEl('quiz-char-count').textContent, '1 character')

    // Starting quiz with Digirig output is blocked by safety gate
    getEl('quiz-calibrate').onclick()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(getEl('quiz-active').hidden, true)
    assert.equal(getEl('problem').hidden, false)
    assert.ok(getEl('problem').firstElementChild.textContent.includes('Digirig Mobile'))
    assert.equal(getEl('act').textContent, 'Play anyway')

    // Clicking 'Play anyway' starts calibration drill cleanly in gap phase (blank prompt, no ellipsis)
    getEl('act').onclick()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(getEl('problem').hidden, true)
    assert.equal(getEl('quiz-active').hidden, false)
    assert.equal(getEl('quiz-mode-badge').textContent, 'Baseline calibration')
    assert.equal(getEl('quiz-prompt').hidden, false)
    assert.equal(getEl('quiz-prompt').textContent, '')

    // Wait for 500 ms inter-trial gap to display trial 1 prompt ('E')
    await new Promise((r) => setTimeout(r, 540))
    flushFrames()
    assert.equal(getEl('quiz-prompt').hidden, false)
    assert.equal(getEl('quiz-prompt').textContent, 'E')

    // Answer trial 1 via keydown ('e'): advances blindly with no per-trial feedback
    const keydowns = listeners.get('keydown') ?? []
    let prevented = false
    for (const fn of keydowns) fn({ key: 'e', repeat: false, ctrlKey: false, metaKey: false, altKey: false, preventDefault: () => { prevented = true } })
    flushFrames()
    assert.equal(prevented, true)
    assert.equal(byId.has('quiz-feedback'), false)
    assert.equal(getEl('quiz-progress').textContent, 'Trial 2 of 3')
    assert.equal(getEl('quiz-prompt').textContent, '')

    // Press Escape after 1 answered trial -> transitions to results view
    for (const fn of keydowns) fn({ key: 'Escape', repeat: false, ctrlKey: false, metaKey: false, altKey: false, preventDefault() {} })
    flushFrames()
    assert.equal(getEl('quiz-active').hidden, true)
    assert.equal(getEl('quiz-results').hidden, false)
    assert.equal(getEl('quiz-tbody').querySelectorAll('tr').length, 1)

    // Back to Receive switches tab cleanly
    getEl('close-quiz').onclick()
    flushFrames()
    assert.equal(document.body.dataset.tab, 'receive')

    // Switching away while a drill is active stops it cleanly
    getEl('open-quiz').onclick()
    getEl('quiz-calibrate').onclick()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(getEl('quiz-active').hidden, false)
    getEl('close-quiz').onclick()
    flushFrames()
    assert.equal(document.body.dataset.tab, 'receive')
    assert.equal(getEl('quiz-active').hidden, true)
    assert.equal(getEl('quiz-setup').hidden, false)

    // Regression #1: clearing numeric inputs on oninput/onchange preserves settings and restores value
    getEl('open-quiz').onclick()
    flushFrames()
    getEl('quiz-baseline').value = '420'
    getEl('quiz-baseline').onchange()
    flushFrames()
    assert.equal(JSON.parse(store.get('quiz')).baselineMs, 420)
    getEl('quiz-baseline').value = ''
    getEl('quiz-baseline').oninput()
    assert.equal(JSON.parse(store.get('quiz')).baselineMs, 420)
    getEl('quiz-baseline').onchange()
    assert.equal(JSON.parse(store.get('quiz')).baselineMs, 420)
    assert.equal(getEl('quiz-baseline').value, '420')
    getEl('quiz-wpm').value = '   '
    getEl('quiz-wpm').oninput()
    getEl('quiz-wpm').onchange()
    assert.equal(JSON.parse(store.get('quiz')).wpm, DEFAULTS.wpm)
    assert.equal(getEl('quiz-wpm').value, String(DEFAULTS.wpm))

    // Regression #2: dropping a file on Quiz tab switches to Receive and stops active drill
    getEl('quiz-calibrate').onclick()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(getEl('quiz-active').hidden, false)
    const drops = listeners.get('drop') ?? []
    for (const fn of drops) {
      fn({
        preventDefault() {},
        dataTransfer: { files: [{ name: 'test.wav', arrayBuffer: async () => new ArrayBuffer(0) }] },
      })
    }
    flushFrames()
    assert.equal(document.body.dataset.tab, 'receive')
    assert.equal(getEl('quiz-active').hidden, true)

    // Regression #2b: clicking #play stops an active quiz cleanly
    getEl('open-quiz').onclick()
    getEl('quiz-calibrate').onclick()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(getEl('quiz-active').hidden, false)
    getEl('play').onclick()
    flushFrames()
    assert.equal(getEl('quiz-active').hidden, true)
    assert.equal(getEl('quiz-setup').hidden, false)
  } finally {
    for (const [k, desc] of Object.entries(saved)) {
      if (desc) Object.defineProperty(globalThis, k, desc)
      else delete globalThis[k]
    }
  }
})

test('FecrQuiz regressions: blank numeric clampInt, async startup cancellation, and audio.play() errors', async () => {
  // 1. Blank/whitespace/null/boolean values keep previous setting instead of clamping to min
  const quiz1 = new FecrQuiz({ storage: { getItem: () => null, setItem() {} } })
  quiz1.set('wpm', 25)
  quiz1.set('toneHz', 750)
  quiz1.set('trials', 40)
  quiz1.set('baselineMs', 350)
  for (const bad of ['', '   ', null, undefined, false, true, NaN]) {
    quiz1.set('wpm', bad)
    quiz1.set('toneHz', bad)
    quiz1.set('trials', bad)
    quiz1.set('baselineMs', bad)
  }
  assert.equal(quiz1.settings.wpm, 25)
  assert.equal(quiz1.settings.toneHz, 750)
  assert.equal(quiz1.settings.trials, 40)
  assert.equal(quiz1.settings.baselineMs, 350)

  // 2. Async startup race: stop() called while prepareOutput() or audio.prepare() is pending cancels start()
  let resolveOut
  const audioStates = []
  let playCalls = 0
  const quiz2 = new FecrQuiz({
    prepareOutput: () => new Promise((r) => { resolveOut = r }),
    onAudioActive: (on) => audioStates.push(on),
    audio: {
      sampleRate: 1000,
      async prepare() {},
      play() { playCalls++; return Promise.resolve(true) },
      stop() {},
    },
    storage: { getItem: () => null, setItem() {} },
  })
  const startPending = quiz2.start({ calibration: false })
  assert.equal(quiz2.active, false)
  // User leaves Quiz tab or changes output while prepareOutput is still pending
  quiz2.stop({ showResults: false })
  resolveOut({ sink: '' })
  assert.equal(await startPending, false)
  assert.equal(quiz2.phase, 'idle')
  assert.equal(playCalls, 0)
  assert.deepEqual(audioStates, [])

  // 3. Unexpected audio.play() rejection during warm-up resets phase to idle, clears audioActive, sets error
  const warmupStates = []
  const quiz3 = new FecrQuiz({
    prepareOutput: async () => ({ sink: '' }),
    onAudioActive: (on) => warmupStates.push(on),
    audio: {
      sampleRate: 1000,
      async prepare() {},
      play() { return Promise.reject(new Error('device lost')) },
      stop() {},
    },
    storage: { getItem: () => null, setItem() {} },
  })
  assert.equal(await quiz3.start({ calibration: false }), false)
  assert.equal(quiz3.phase, 'idle')
  assert.equal(quiz3.active, false)
  assert.match(quiz3.error, /Quiz audio playback failed: device lost/)
  assert.deepEqual(warmupStates, [true, false])

  // 4. Unexpected audio.play() rejection during a trial resets phase to idle, clears audioActive, sets error
  const trialStates = []
  const timers = []
  let callNum = 0
  const quiz4 = new FecrQuiz({
    prepareOutput: async () => ({ sink: '' }),
    onAudioActive: (on) => trialStates.push(on),
    audio: {
      sampleRate: 1000,
      async prepare() {},
      play() {
        callNum++
        if (callNum === 1) return Promise.resolve(true) // VVV warmup succeeds
        return Promise.reject(new Error('context closed')) // Trial 1 fails
      },
      stop() {},
    },
    setTimer: (fn) => { timers.push(fn); return timers.length },
    clearTimer: () => {},
    storage: { getItem: () => null, setItem() {} },
  })
  assert.equal(await quiz4.start({ calibration: false }), true)
  assert.equal(quiz4.phase, 'gap')
  timers.shift()()
  await new Promise((r) => setTimeout(r, 0))
  assert.equal(quiz4.phase, 'idle')
  assert.equal(quiz4.active, false)
  assert.match(quiz4.error, /Quiz audio playback failed: context closed/)
  assert.deepEqual(trialStates, [true, false])
})

test('app.js regression: Digirig Play anyway clicked after leaving Quiz tab does not start off-tab drill', async () => {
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
  const frames = []
  const flushFrames = () => { while (frames.length) frames.shift()() }
  const idbReq = (result) => { const r = { result }; queueMicrotask(() => r.onsuccess?.()); return r }
  const fakeDb = { transaction: () => ({ objectStore: () => ({ getAll: () => idbReq([]) }) }) }

  const saved = {}
  const setG = (k, v) => {
    saved[k] = Object.getOwnPropertyDescriptor(globalThis, k)
    Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true })
  }

  setG('Worker', class { postMessage() {} })
  setG('localStorage', { getItem: () => null, setItem() {} })
  setG('navigator', {
    mediaDevices: {
      enumerateDevices: async () => [{ kind: 'audiooutput', deviceId: 'default', label: 'Digirig Mobile', groupId: 'g1' }],
      addEventListener() {},
    },
  })
  setG('AudioContext', undefined)
  setG('indexedDB', { open: () => idbReq(fakeDb) })
  setG('addEventListener', () => {})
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
    await import('../site/app.js?quiz-offtab-retry-test')
    flushFrames()

    getEl('open-quiz').onclick()
    flushFrames()
    getEl('quiz-calibrate').onclick()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(getEl('problem').hidden, false)
    assert.equal(getEl('act').textContent, 'Play anyway')

    // Leave Quiz tab before clicking 'Play anyway'
    getEl('close-quiz').onclick()
    flushFrames()
    assert.equal(document.body.dataset.tab, 'receive')

    // Clicking 'Play anyway' off-tab dismisses alert without starting a hidden drill
    getEl('act').onclick()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(getEl('problem').hidden, true)
    assert.equal(getEl('quiz-active').hidden, true)
    assert.equal(getEl('quiz-setup').hidden, false)
  } finally {
    for (const [k, desc] of Object.entries(saved)) {
      if (desc) Object.defineProperty(globalThis, k, desc)
      else delete globalThis[k]
    }
  }
})

test('app.js quiz stage is blind and never displays Morse symbols or per-trial feedback until results', async () => {
  const MORSE_OR_ELLIPSIS = /[•—.\-…]/
  const FEEDBACK_LEAK = /[✓✗]|Heard|typed|\bms\b/
  const indexHtml = readFileSync(new URL('../site/index.html', import.meta.url), 'utf8')
  assert.equal(indexHtml.includes('quiz-feedback'), false, 'index.html must not contain #quiz-feedback')
  assert.ok(
    indexHtml.includes('class="quiz-overview"') && indexHtml.includes('physical keyboard'),
    'index.html .quiz-overview must advise using a physical keyboard for most accurate timing',
  )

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
          if (sel === 'tr' ? c.tagName === 'TR' : sel.startsWith('.') ? c.classList.contains(sel.slice(1)) : c.tagName === sel.toUpperCase()) out.push(c)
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
  const idbReq = (result) => { const r = { result }; queueMicrotask(() => r.onsuccess?.()); return r }
  const fakeDb = { transaction: () => ({ objectStore: () => ({ getAll: () => idbReq([]) }) }) }

  const sources = []
  const fakeContext = {
    currentTime: 0,
    state: 'running',
    sinkId: '',
    destination: {},
    sampleRate: 1000,
    createGain: () => ({
      gain: { value: 1, cancelScheduledValues() {}, setValueAtTime(v) { this.value = v }, linearRampToValueAtTime(v) { this.value = v } },
      connect() { return this },
    }),
    createBuffer: (_ch, len) => ({ getChannelData: () => new Float32Array(len) }),
    createBufferSource: () => {
      const node = {
        buffer: null,
        onended: null,
        connect() { return this },
        start() { sources.push(node) },
        stop() {},
      }
      return node
    },
    resume: async () => {},
    setSinkId: async (id) => { fakeContext.sinkId = id },
  }
  class FakeAudioContext {
    constructor() { return fakeContext }
  }

  const saved = {}
  const setG = (k, v) => {
    saved[k] = Object.getOwnPropertyDescriptor(globalThis, k)
    Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true })
  }

  setG('Worker', class { postMessage() {} })
  setG('localStorage', { getItem: () => null, setItem() {} })
  setG('navigator', {
    mediaDevices: {
      enumerateDevices: async () => [{ kind: 'audiooutput', deviceId: 'default', label: 'Headphones', groupId: 'g1' }],
      addEventListener() {},
    },
  })
  setG('AudioContext', FakeAudioContext)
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

  const pressKey = (key) => {
    for (const fn of listeners.get('keydown') ?? []) {
      fn({ key, repeat: false, ctrlKey: false, metaKey: false, altKey: false, preventDefault() {} })
    }
  }
  const assertBlindStage = () => {
    assert.equal(getEl('quiz-results').hidden, true)
    assert.equal(byId.has('quiz-feedback'), false)
    assert.equal(getEl('quiz-prompt').hidden, true)
    assert.equal(getEl('quiz-prompt').textContent, '')
    assert.doesNotMatch(getEl('quiz-prompt').textContent, MORSE_OR_ELLIPSIS)
    assert.equal(getEl('quiz-stage-hint').textContent, 'Listen, then type with your physical keyboard for the best reaction time (or tap below).')
    const stageText = `${getEl('quiz-prompt').textContent} ${getEl('quiz-stage-hint').textContent}`
    assert.doesNotMatch(stageText, FEEDBACK_LEAK)
    assert.doesNotMatch(stageText, /\b[ET]\b/)
  }

  try {
    await import('../site/app.js?quiz-no-morse-prompt-test')
    flushFrames()

    getEl('open-quiz').onclick()
    getEl('quiz-chars').value = 'E'
    getEl('quiz-chars').onchange()
    getEl('quiz-trials').value = '3'
    getEl('quiz-trials').onchange()
    getEl('quiz-show-text').checked = false
    getEl('quiz-show-text').onchange()
    flushFrames()

    // 1. Normal audio-only quiz (showText: false, calibration: false):
    //    warmup -> trial 1 (correct) -> trial 2 (wrong) -> trial 3 -> results
    getEl('quiz-start').onclick()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(getEl('quiz-active').hidden, false)
    assert.equal(sources.length, 1) // VVV warm-up playing
    assert.equal(getEl('quiz-prompt').hidden, false)
    assert.equal(getEl('quiz-prompt').textContent, 'Initializing audio (VVV)')
    assert.doesNotMatch(getEl('quiz-prompt').textContent, MORSE_OR_ELLIPSIS)
    assert.equal(getEl('quiz-stage-hint').textContent, 'Listening check before the first trial.')
    assert.equal(byId.has('quiz-feedback'), false)

    // Trial 1: gap -> playing -> awaiting -> submit CORRECT ('e')
    sources[0].onended()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(getEl('quiz-progress').textContent, 'Trial 1 of 3')
    assertBlindStage()

    await new Promise((r) => setTimeout(r, 540))
    flushFrames()
    assert.equal(sources.length, 2) // Trial 1 playing
    assertBlindStage()

    sources[1].onended()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assertBlindStage()

    pressKey('e')
    flushFrames()
    // Trial 2 (after correct answer): completely blind across gap -> playing -> awaiting
    assert.equal(getEl('quiz-progress').textContent, 'Trial 2 of 3')
    assertBlindStage()

    await new Promise((r) => setTimeout(r, 540))
    flushFrames()
    assert.equal(sources.length, 3) // Trial 2 playing
    assertBlindStage()

    sources[2].onended()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assertBlindStage()

    // Submit WRONG answer ('t') on Trial 2
    pressKey('t')
    flushFrames()
    // Trial 3 (after wrong answer): still completely blind across gap -> playing -> awaiting
    assert.equal(getEl('quiz-progress').textContent, 'Trial 3 of 3')
    assertBlindStage()

    await new Promise((r) => setTimeout(r, 540))
    flushFrames()
    assert.equal(sources.length, 4) // Trial 3 playing
    assertBlindStage()

    sources[3].onended()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assertBlindStage()

    // Submit Trial 3 -> only now transitions to results and reveals scores/errors
    pressKey('e')
    flushFrames()
    assert.equal(getEl('quiz-active').hidden, true)
    assert.equal(getEl('quiz-results').hidden, false)
    assert.equal(byId.has('quiz-feedback'), false)
    assert.equal(getEl('quiz-tbody').querySelectorAll('tr').length, 1)

    // 2. Calibration mode (calibration: true): gap phase is blank (no '…') before target flashes,
    //    and remains blind (no per-trial feedback) after answering
    getEl('quiz-change-settings').onclick()
    flushFrames()
    getEl('quiz-calibrate').onclick()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(getEl('quiz-active').hidden, false)
    assert.equal(byId.has('quiz-feedback'), false)
    assert.equal(getEl('quiz-prompt').hidden, false)
    assert.equal(getEl('quiz-prompt').textContent, '')
    assert.doesNotMatch(getEl('quiz-prompt').textContent, MORSE_OR_ELLIPSIS)
    assert.equal(getEl('quiz-stage-hint').textContent, 'Type the displayed character with your physical keyboard as fast as you can for the best reaction time (or tap below).')

    await new Promise((r) => setTimeout(r, 540))
    flushFrames()
    assert.equal(getEl('quiz-prompt').hidden, false)
    assert.equal(getEl('quiz-prompt').textContent, 'E')
    assert.equal(getEl('quiz-stage-hint').textContent, 'Type the displayed character with your physical keyboard as fast as you can for the best reaction time (or tap below).')

    pressKey('t') // wrong answer in calibration still shows zero feedback in next gap
    flushFrames()
    assert.equal(byId.has('quiz-feedback'), false)
    assert.equal(getEl('quiz-prompt').hidden, false)
    assert.equal(getEl('quiz-prompt').textContent, '')
    assert.doesNotMatch(getEl('quiz-stage-hint').textContent, FEEDBACK_LEAK)

    getEl('quiz-stop').onclick()
    flushFrames()
    assert.equal(getEl('quiz-active').hidden, true)

    // 3. Normal quiz with showText: true: blank during gap, playing, and early awaiting,
    //    then reveals character hint once baselineMs + 2 * dotMs (500 + 120 = 620 ms) elapses
    getEl('quiz-change-settings').onclick()
    getEl('quiz-show-text').checked = true
    getEl('quiz-show-text').onchange()
    flushFrames()
    const sourcesBefore = sources.length
    getEl('quiz-start').onclick()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    sources[sourcesBefore].onended()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(byId.has('quiz-feedback'), false)
    assert.equal(getEl('quiz-prompt').hidden, false)
    assert.equal(getEl('quiz-prompt').textContent, '')
    assert.doesNotMatch(getEl('quiz-prompt').textContent, MORSE_OR_ELLIPSIS)
    assert.equal(getEl('quiz-stage-hint').textContent, 'Type the character you hear with your physical keyboard for the best reaction time (or tap below).')

    // Playing phase: audio is sounding — prompt must stay blank (no visual head start)
    await new Promise((r) => setTimeout(r, 540))
    flushFrames()
    assert.equal(sources.length, sourcesBefore + 2)
    assert.equal(getEl('quiz-prompt').hidden, false)
    assert.equal(getEl('quiz-prompt').textContent, '')
    assert.equal(getEl('quiz-stage-hint').textContent, 'Type the character you hear with your physical keyboard for the best reaction time (or tap below).')

    // Early awaiting phase (right after audio ends, before baselineMs + 2 * dotMs): still blank
    sources[sourcesBefore + 1].onended()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(getEl('quiz-prompt').hidden, false)
    assert.equal(getEl('quiz-prompt').textContent, '')
    assert.equal(byId.has('quiz-feedback'), false)

    // After baselineMs + 2 * dotMs (620 ms) elapses with no response: character hint appears
    await new Promise((r) => setTimeout(r, 660))
    flushFrames()
    assert.equal(getEl('quiz-prompt').hidden, false)
    assert.equal(getEl('quiz-prompt').textContent, 'E')
    assert.equal(byId.has('quiz-feedback'), false)

    getEl('quiz-stop').onclick()
    flushFrames()
    assert.equal(getEl('quiz-active').hidden, true)
  } finally {
    for (const [k, desc] of Object.entries(saved)) {
      if (desc) Object.defineProperty(globalThis, k, desc)
      else delete globalThis[k]
    }
  }
})

test('app.js quiz deep links: initial load (#quiz, #fecr-quiz, ?quiz), pushState, and popstate/hashchange', async () => {
  const createHarness = async (initialLocation, queryTag) => {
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
    const idbReq = (result) => { const r = { result }; queueMicrotask(() => r.onsuccess?.()); return r }
    const fakeDb = { transaction: () => ({ objectStore: () => ({ getAll: () => idbReq([]) }) }) }

    const loc = { pathname: '/code-smore/app/', search: '', hash: '', ...initialLocation }
    const pushed = []
    const applyUrl = (url) => {
      const parsed = new URL(url, 'https://enigmacurry.github.io')
      loc.pathname = parsed.pathname
      loc.search = parsed.search
      loc.hash = parsed.hash
    }
    const fakeHistory = {
      pushState(_state, _title, url) {
        pushed.push(url)
        applyUrl(url)
      },
    }

    const saved = {}
    const setG = (k, v) => {
      saved[k] = Object.getOwnPropertyDescriptor(globalThis, k)
      Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true })
    }

    setG('Worker', class { postMessage() {} })
    setG('localStorage', { getItem: () => null, setItem() {} })
    setG('navigator', {
      mediaDevices: {
        enumerateDevices: async () => [{ kind: 'audiooutput', deviceId: 'default', label: 'Headphones', groupId: 'g1' }],
        addEventListener() {},
      },
    })
    setG('AudioContext', undefined)
    setG('indexedDB', { open: () => idbReq(fakeDb) })
    setG('location', loc)
    setG('history', fakeHistory)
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

    await import(`../site/app.js?${queryTag}`)
    flushFrames()

    return {
      getEl,
      loc,
      pushed,
      listeners,
      flushFrames,
      fire: (type) => { for (const fn of listeners.get(type) ?? []) fn() },
      cleanup: () => {
        for (const [k, desc] of Object.entries(saved)) {
          if (desc) Object.defineProperty(globalThis, k, desc)
          else delete globalThis[k]
        }
      },
    }
  }

  // 1. Initial deep links (#quiz, #FECR-Quiz, ?quiz, ?fecr-quiz, ?tab=quiz, #history)
  for (const [label, init, expected] of [
    ['hash-quiz', { hash: '#quiz' }, 'quiz'],
    ['hash-fecr-quiz', { hash: '#FECR-Quiz' }, 'quiz'],
    ['query-quiz', { search: '?quiz' }, 'quiz'],
    ['query-fecr-quiz', { search: '?fecr-quiz=1' }, 'quiz'],
    ['query-tab-quiz', { search: '?foo=1&tab=quiz' }, 'quiz'],
    ['hash-history', { hash: '#history' }, 'history'],
  ]) {
    const h = await createHarness(init, `quiz-deeplink-${label}`)
    try {
      assert.equal(document.body.dataset.tab, expected, `expected tab=${expected} for ${label}`)
      assert.equal(h.pushed.length, 0, `initial load should not call pushState for ${label}`)
    } finally {
      h.cleanup()
    }
  }

  // 2. pushState navigation (preserving unrelated query params, stripping quiz/tab params)
  //    plus popstate & hashchange stopping an active drill when leaving #quiz
  const h = await createHarness({ pathname: '/code-smore/app/', search: '?foo=bar&tab=receive', hash: '' }, 'quiz-deeplink-nav')
  try {
    assert.equal(document.body.dataset.tab, 'receive')

    // Click #open-quiz -> pushes clean #quiz URL preserving ?foo=bar
    h.getEl('open-quiz').onclick()
    h.flushFrames()
    assert.equal(document.body.dataset.tab, 'quiz')
    assert.deepEqual(h.pushed, ['/code-smore/app/?foo=bar#quiz'])

    // Click #close-quiz -> restores clean base URL without #quiz
    h.getEl('close-quiz').onclick()
    h.flushFrames()
    assert.equal(document.body.dataset.tab, 'receive')
    assert.deepEqual(h.pushed, ['/code-smore/app/?foo=bar#quiz', '/code-smore/app/?foo=bar'])

    // hashchange to #fecr-quiz enters quiz without pushing duplicate history
    const pushesBefore = h.pushed.length
    h.loc.hash = '#fecr-quiz'
    h.fire('hashchange')
    h.flushFrames()
    assert.equal(document.body.dataset.tab, 'quiz')
    assert.equal(h.pushed.length, pushesBefore)

    // Start an active calibration drill, then navigate back via popstate -> stops drill cleanly
    h.getEl('quiz-calibrate').onclick()
    await new Promise((r) => setTimeout(r, 10))
    h.flushFrames()
    assert.equal(h.getEl('quiz-active').hidden, false)

    h.loc.search = ''
    h.loc.hash = ''
    h.fire('popstate')
    h.flushFrames()
    assert.equal(document.body.dataset.tab, 'receive')
    assert.equal(h.getEl('quiz-active').hidden, true)
    assert.equal(h.getEl('quiz-setup').hidden, false)
    assert.equal(h.pushed.length, pushesBefore)

    // popstate forward to #quiz re-opens quiz view without pushState
    h.loc.hash = '#quiz'
    h.fire('popstate')
    h.flushFrames()
    assert.equal(document.body.dataset.tab, 'quiz')
    assert.equal(h.pushed.length, pushesBefore)
  } finally {
    h.cleanup()
  }
})

test('FecrQuiz.playCharacter plays at run dotMs/toneHz, toggles, switches, enforces safety gate, and stops cleanly', async () => {
  const played = []
  const audioStates = []
  let pending = null
  let blockOutput = false
  let savedRetry = null
  let failNextPlay = false
  let changes = 0

  const audio = {
    sampleRate: 1000,
    preparedSink: null,
    async prepare(sink) { this.preparedSink = sink },
    play(pcm) {
      played.push(pcm.length)
      if (failNextPlay) {
        failNextPlay = false
        return Promise.reject(new Error('audio crashed'))
      }
      return new Promise((resolve) => { pending = { resolve } })
    },
    stop() {
      if (pending) {
        const p = pending
        pending = null
        p.resolve(false)
      }
    },
  }
  const finishAudio = () => {
    const p = pending
    pending = null
    p?.resolve(true)
  }

  const quiz = new FecrQuiz({
    prepareOutput: async (retry) => {
      if (blockOutput) {
        savedRetry = retry
        return null
      }
      return { sink: 'hp-out' }
    },
    onAudioActive: (on) => audioStates.push(on),
    audio,
    storage: { getItem: () => null, setItem() {} },
  })
  quiz.onchange = () => { changes++ }

  // Invalid character returns false without touching audio
  assert.equal(await quiz.playCharacter(''), false)
  assert.equal(await quiz.playCharacter('AB'), false)
  assert.equal(await quiz.playCharacter('#'), false)
  assert.equal(played.length, 0)

  // Results with custom dotMs=100 (12 WPM) & toneHz=700 govern preview synthesis
  quiz.results = summarizeResults({
    prompts: ['A', 'T'],
    responses: [true, false],
    reactionMs: [40, 120],
    dotMs: 100,
    toneHz: 700,
  })
  quiz.phase = 'results'

  // Play 'a' (normalized to 'A' = '.-' -> 100 + 100 + 300 = 500 samples at 1000 Hz)
  const pA = quiz.playCharacter('a')
  await Promise.resolve()
  await Promise.resolve()
  assert.equal(audio.preparedSink, 'hp-out')
  assert.equal(quiz.playingChar, 'A')
  assert.deepEqual(audioStates, [true])
  assert.equal(played.at(-1), 500)

  // Clicking same character again toggles/stops playback cleanly
  assert.equal(await quiz.playCharacter('A'), false)
  assert.equal(await pA, false)
  assert.equal(quiz.playingChar, null)
  assert.deepEqual(audioStates, [true, false])

  // Switching rapidly from 'A' to 'T' ('-' = 300 samples at dotMs=100)
  const pA2 = quiz.playCharacter('A')
  await Promise.resolve()
  await Promise.resolve()
  assert.equal(quiz.playingChar, 'A')
  const pT = quiz.playCharacter('T')
  await Promise.resolve()
  await Promise.resolve()
  assert.equal(quiz.playingChar, 'T')
  assert.equal(played.at(-1), 300)
  finishAudio()
  assert.equal(await pT, true)
  assert.equal(await pA2, false)
  assert.equal(quiz.playingChar, null)

  // stop() while previewing clears playingChar, disables audioActive, and notifies onchange
  const pT2 = quiz.playCharacter('T')
  await Promise.resolve()
  await Promise.resolve()
  assert.equal(quiz.playingChar, 'T')
  const changesBeforeStop = changes
  quiz.stop({ showResults: false })
  assert.equal(await pT2, false)
  assert.equal(quiz.playingChar, null)
  assert.equal(changes, changesBeforeStop + 1)

  // Safety gate blocks playback until retry is allowed
  blockOutput = true
  assert.equal(await quiz.playCharacter('A'), false)
  assert.equal(quiz.playingChar, null)
  assert.equal(typeof savedRetry, 'function')
  blockOutput = false
  const retryP = savedRetry()
  await Promise.resolve()
  await Promise.resolve()
  assert.equal(quiz.playingChar, 'A')
  finishAudio()
  assert.equal(await retryP, true)
  assert.equal(quiz.playingChar, null)

  // Audio playback error surfaces quiz.error and resets playingChar/audioActive
  failNextPlay = true
  assert.equal(await quiz.playCharacter('A'), false)
  assert.equal(quiz.playingChar, null)
  assert.match(quiz.error, /Character audio playback failed: audio crashed/)
})

test('app.js results screen: no visual Morse column, clickable audio replay, Std dev, and grading scale legend', async () => {
  // Verify index.html structure: no Morse column header, has #quiz-table-hint and #quiz-scale
  const indexHtml = readFileSync(new URL('../site/index.html', import.meta.url), 'utf8')
  assert.equal(indexHtml.includes('<th>Morse</th>'), false, 'index.html must not contain a Morse column header')
  assert.ok(indexHtml.includes('id="quiz-table-hint"'), 'index.html must include #quiz-table-hint')
  assert.ok(indexHtml.includes('id="quiz-scale"'), 'index.html must include #quiz-scale')
  const styleCss = readFileSync(new URL('../site/style.css', import.meta.url), 'utf8')
  assert.equal(styleCss.includes('td.morse'), false, 'style.css must remove unused td.morse styles')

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
  const collectText = (node) => {
    if (typeof node === 'string') return node
    if (!node) return ''
    return `${node.textContent ?? ''}${node.childNodes.map(collectText).join('')}`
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
  const idbReq = (result) => { const r = { result }; queueMicrotask(() => r.onsuccess?.()); return r }
  const fakeDb = { transaction: () => ({ objectStore: () => ({ getAll: () => idbReq([]) }) }) }

  let outputDevices = [{ kind: 'audiooutput', deviceId: 'default', label: 'Headphones', groupId: 'g1' }]
  const workerMsgs = []
  const createdBuffers = []
  const sources = []
  const fakeContext = {
    currentTime: 0,
    state: 'running',
    sinkId: '',
    destination: {},
    sampleRate: 1000,
    createGain: () => ({
      gain: { value: 1, cancelScheduledValues() {}, setValueAtTime(v) { this.value = v }, linearRampToValueAtTime(v) { this.value = v } },
      connect() { return this },
    }),
    createBuffer: (_ch, len) => {
      const data = new Float32Array(len)
      createdBuffers.push({ len, data })
      return { getChannelData: () => data }
    },
    createBufferSource: () => {
      const node = {
        buffer: null,
        onended: null,
        stopped: false,
        connect() { return this },
        start() { sources.push(node) },
        stop() { node.stopped = true },
      }
      return node
    },
    createMediaStreamSource: () => ({ connect() { return this } }),
    audioWorklet: { addModule: async () => {} },
    resume: async () => {},
    close: async () => {},
    setSinkId: async (id) => { fakeContext.sinkId = id },
  }
  class FakeAudioContext {
    constructor() { return fakeContext }
  }
  FakeAudioContext.prototype.setSinkId = async () => {}

  const saved = {}
  const setG = (k, v) => {
    saved[k] = Object.getOwnPropertyDescriptor(globalThis, k)
    Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true })
  }

  setG('Worker', class { postMessage(msg) { workerMsgs.push(msg) } })
  setG('localStorage', { getItem: () => null, setItem() {} })
  setG('navigator', {
    mediaDevices: {
      enumerateDevices: async () => outputDevices,
      getUserMedia: async () => ({
        getAudioTracks: () => [{ label: 'Built-in Microphone', getSettings: () => ({ groupId: 'g-mic' }), stop() {} }],
        getTracks: () => [{ stop() {} }],
      }),
      addEventListener() {},
    },
  })
  setG('AudioContext', FakeAudioContext)
  setG('AudioWorkletNode', class { constructor() { this.port = { postMessage() {} } } connect() { return this } })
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

  const pressKey = (key) => {
    for (const fn of listeners.get('keydown') ?? []) {
      fn({ key, repeat: false, ctrlKey: false, metaKey: false, altKey: false, preventDefault() {} })
    }
  }

  try {
    await import('../site/app.js?quiz-wa7pge-results-test')
    flushFrames()

    // Start live mic capture first so we can verify setQuizAudio deafens mic during character replay
    getEl('toggle').onclick()
    await new Promise((r) => setTimeout(r, 15))
    flushFrames()

    // Switch to Quiz tab, configure 12 WPM (100 ms dot), tone 700 Hz, chars 'AB', 2 trials
    getEl('open-quiz').onclick()
    getEl('quiz-chars').value = 'AB'
    getEl('quiz-chars').onchange()
    getEl('quiz-wpm').value = '12'
    getEl('quiz-wpm').onchange()
    getEl('quiz-tone').value = '700'
    getEl('quiz-tone').onchange()
    getEl('quiz-trials').value = '2'
    getEl('quiz-trials').onchange()
    flushFrames()

    // Run normal quiz: VVV -> Trial 1 -> Trial 2 -> results
    getEl('quiz-start').onclick()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    sources.at(-1).onended() // end VVV
    await new Promise((r) => setTimeout(r, 540))
    flushFrames()
    sources.at(-1).onended() // end trial 1 audio
    await new Promise((r) => setTimeout(r, 10))
    pressKey('a')
    await new Promise((r) => setTimeout(r, 540))
    flushFrames()
    sources.at(-1).onended() // end trial 2 audio
    await new Promise((r) => setTimeout(r, 10))
    pressKey('b')
    flushFrames()

    assert.equal(getEl('quiz-results').hidden, false)

    // 1. #quiz-metrics displays Std dev
    const metricLabels = getEl('quiz-metrics').querySelectorAll('dt').map((e) => e.textContent)
    assert.ok(metricLabels.includes('Std dev'), `expected Std dev in metrics, got ${metricLabels}`)
    assert.equal(metricLabels[metricLabels.indexOf('Avg reaction') + 1], 'Std dev')

    // 2. #quiz-scale displays grading scale, How scoring works link, and dynamic 12 WPM dit thresholds (100 ms / 200 ms)
    assert.equal(getEl('quiz-scale').hidden, false)
    const scaleText = collectText(getEl('quiz-scale'))
    assert.ok(scaleText.includes('Grading scale'))
    assert.ok(scaleText.includes('How scoring works'))
    assert.ok(scaleText.includes('A+ 100% + Excellent speed'))
    assert.ok(scaleText.includes('≤ 1 dit (≤ 100 ms)'))
    assert.ok(scaleText.includes('≤ 2 dits (≤ 200 ms)'))
    assert.ok(scaleText.includes('> 2 dits (> 200 ms)'))
    assert.doesNotMatch(scaleText, /\bdots?\b/i)

    // 3. #quiz-tbody has 6 cells per row, NO Morse strings anywhere in #quiz-results
    const rows = getEl('quiz-tbody').querySelectorAll('tr')
    assert.equal(rows.length, 2)
    for (const row of rows) {
      assert.equal(row.querySelectorAll('td').length, 6)
    }
    const resultsText = [
      collectText(getEl('quiz-callout')),
      collectText(getEl('quiz-metrics')),
      scaleText,
      collectText(getEl('quiz-tbody')),
    ].join(' ')
    assert.equal(resultsText.includes('.-'), false, 'visual Morse for A must not appear in results')
    assert.equal(resultsText.includes('-...'), false, 'visual Morse for B must not appear in results')

    // 4. Clickable .quiz-char-btn plays audio at run's dotMs (100 ms), deafens mic, toggles .playing
    const charBtns = getEl('quiz-tbody').querySelectorAll('.quiz-char-btn')
    assert.equal(charBtns.length, 2)
    const btnA = charBtns.find((b) => b.dataset.char === 'A')
    assert.ok(btnA, 'expected button for character A')
    assert.equal(btnA.getAttribute('aria-label'), 'Play A')
    assert.equal(btnA.classList.contains('playing'), false)
    assert.equal(btnA.getAttribute('aria-pressed'), 'false')

    workerMsgs.length = 0
    const buffersBefore = createdBuffers.length
    btnA.onclick()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    // 'A' = '.-' at dotMs=100, rate=1000 -> 100 + 100 + 300 = 500 samples
    assert.equal(createdBuffers.length, buffersBefore + 1)
    assert.equal(createdBuffers.at(-1).len, 500)
    assert.equal(btnA.classList.contains('playing'), true)
    assert.equal(btnA.getAttribute('aria-pressed'), 'true')
    assert.ok(workerMsgs.some((m) => m.type === 'deaf' && m.on === true), 'clicking char must deafen live mic')

    // Finishing audio clears .playing
    sources.at(-1).onended()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(btnA.classList.contains('playing'), false)
    assert.equal(btnA.getAttribute('aria-pressed'), 'false')

    // 5. Leaving Quiz tab while a character preview is playing stops it cleanly
    btnA.onclick()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(btnA.classList.contains('playing'), true)
    const activeSrc = sources.at(-1)
    getEl('close-quiz').onclick()
    flushFrames()
    assert.equal(activeSrc.stopped, true)
    assert.equal(btnA.classList.contains('playing'), false)

    // 6. Digirig safety gate blocks character replay until 'Play anyway' is clicked
    getEl('open-quiz').onclick()
    flushFrames()
    outputDevices = [{ kind: 'audiooutput', deviceId: 'default', label: 'Digirig Mobile', groupId: 'g-digi' }]
    // Trigger device refresh by switching output/starting? Simulate via mediaDevices devicechange?
    // Actually re-run in calibration mode first to verify #quiz-scale is hidden on calibration results!
    getEl('quiz-calibrate').onclick()
    await new Promise((r) => setTimeout(r, 560))
    flushFrames()
    pressKey('a')
    getEl('quiz-stop').onclick()
    flushFrames()
    assert.equal(getEl('quiz-results').hidden, false)
    assert.equal(getEl('quiz-scale').hidden, true, 'grading scale must be hidden on calibration results')
    const calMetricLabels = getEl('quiz-metrics').querySelectorAll('dt').map((e) => e.textContent)
    assert.ok(calMetricLabels.includes('Std dev'), 'Std dev must appear on calibration results too')
    assert.ok(calMetricLabels.includes('Dit length'), 'calibration results must label Dit length (not Dot length)')
    assert.equal(calMetricLabels.includes('Dot length'), false)
  } finally {
    for (const [k, desc] of Object.entries(saved)) {
      if (desc) Object.defineProperty(globalThis, k, desc)
      else delete globalThis[k]
    }
  }
})

test('app.js character replay obeys Digirig safety gate on results screen', async () => {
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
  const idbReq = (result) => { const r = { result }; queueMicrotask(() => r.onsuccess?.()); return r }
  const fakeDb = { transaction: () => ({ objectStore: () => ({ getAll: () => idbReq([]) }) }) }

  let deviceChangeHandler = null
  let outputDevices = [{ kind: 'audiooutput', deviceId: 'default', label: 'Headphones', groupId: 'g1' }]
  const sources = []
  const fakeContext = {
    currentTime: 0,
    state: 'running',
    sinkId: '',
    destination: {},
    sampleRate: 1000,
    createGain: () => ({
      gain: { value: 1, cancelScheduledValues() {}, setValueAtTime(v) { this.value = v }, linearRampToValueAtTime(v) { this.value = v } },
      connect() { return this },
    }),
    createBuffer: (_ch, len) => ({ getChannelData: () => new Float32Array(len) }),
    createBufferSource: () => {
      const node = { onended: null, connect() { return this }, start() { sources.push(node) }, stop() {} }
      return node
    },
    resume: async () => {},
    setSinkId: async () => {},
  }
  class FakeAudioContext {
    constructor() { return fakeContext }
  }

  const saved = {}
  const setG = (k, v) => {
    saved[k] = Object.getOwnPropertyDescriptor(globalThis, k)
    Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true })
  }

  setG('Worker', class { postMessage() {} })
  setG('localStorage', { getItem: () => null, setItem() {} })
  setG('navigator', {
    mediaDevices: {
      enumerateDevices: async () => outputDevices,
      addEventListener(ev, fn) { if (ev === 'devicechange') deviceChangeHandler = fn },
    },
  })
  setG('AudioContext', FakeAudioContext)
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
    await import('../site/app.js?quiz-char-digirig-test')
    flushFrames()

    getEl('open-quiz').onclick()
    getEl('quiz-chars').value = 'E'
    getEl('quiz-chars').onchange()
    getEl('quiz-trials').value = '1'
    getEl('quiz-trials').onchange()
    flushFrames()

    // Complete 1-trial calibration on Headphones to reach results
    getEl('quiz-calibrate').onclick()
    await new Promise((r) => setTimeout(r, 540))
    flushFrames()
    for (const fn of listeners.get('keydown') ?? []) {
      fn({ key: 'e', repeat: false, ctrlKey: false, metaKey: false, altKey: false, preventDefault() {} })
    }
    flushFrames()
    assert.equal(getEl('quiz-results').hidden, false)

    // Plug in Digirig as default output before clicking character button
    outputDevices = [{ kind: 'audiooutput', deviceId: 'default', label: 'Digirig Mobile', groupId: 'g-digi' }]
    deviceChangeHandler?.()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()

    const btn = getEl('quiz-tbody').querySelector('.quiz-char-btn')
    const srcCountBefore = sources.length
    btn.onclick()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(sources.length, srcCountBefore, 'Digirig must block character replay')
    assert.equal(btn.classList.contains('playing'), false)
    assert.equal(getEl('problem').hidden, false)
    assert.ok(getEl('problem').firstElementChild.textContent.includes('Digirig Mobile'))
    assert.equal(getEl('act').textContent, 'Play anyway')

    // Clicking 'Play anyway' plays the character
    getEl('act').onclick()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(getEl('problem').hidden, true)
    assert.equal(sources.length, srcCountBefore + 1)
    assert.equal(btn.classList.contains('playing'), true)
    sources.at(-1).onended()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    assert.equal(btn.classList.contains('playing'), false)
  } finally {
    for (const [k, desc] of Object.entries(saved)) {
      if (desc) Object.defineProperty(globalThis, k, desc)
      else delete globalThis[k]
    }
  }
})

test('FECR Quiz aural vernacular (dit/dits), main setup 3-step overview, and live #quiz-info explainer dialog', async () => {
  const indexHtml = readFileSync(new URL('../site/index.html', import.meta.url), 'utf8')
  const quizSectionMatch = indexHtml.match(/<section id="quiz"[\s\S]*?<\/section>/)
  const quizInfoMatch = indexHtml.match(/<dialog id="quiz-info"[\s\S]*?<\/dialog>/)
  assert.ok(quizSectionMatch, 'index.html must contain <section id="quiz">')
  assert.ok(quizInfoMatch, 'index.html must contain <dialog id="quiz-info">')

  const stripTags = (html) => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim()
  const quizVisibleText = stripTags(quizSectionMatch[0])
  const infoVisibleText = stripTags(quizInfoMatch[0])

  // Zero user-visible "dot" / "dots" / "dash" / "dashes" in #quiz or #quiz-info
  assert.doesNotMatch(quizVisibleText, /\bdots?\b/i, '#quiz visible copy must use dit/dits, never dot/dots')
  assert.doesNotMatch(quizVisibleText, /\bdash(?:es)?\b/i, '#quiz visible copy must use dah/dahs, never dash/dashes')
  assert.doesNotMatch(infoVisibleText, /\bdots?\b/i, '#quiz-info visible copy must use dit/dits, never dot/dots')
  assert.doesNotMatch(infoVisibleText, /\bdash(?:es)?\b/i, '#quiz-info visible copy must use dah/dahs, never dash/dashes')
  assert.match(quizVisibleText, /\bdit\b/i)
  assert.match(quizVisibleText, /\bdits\b/i)
  assert.match(infoVisibleText, /\bdit\b/i)
  assert.match(infoVisibleText, /\bdits\b/i)

  // Main #quiz-setup contains the 3-step overview, physical keyboard guidance, and info button
  const setupMatch = quizSectionMatch[0].match(/<div id="quiz-setup">[\s\S]*?<div id="quiz-active"/)
  assert.ok(setupMatch, '#quiz-setup section not found')
  const stepsMatch = setupMatch[0].match(/<ol class="quiz-steps">[\s\S]*?<\/ol>/)
  assert.ok(stepsMatch, '#quiz-setup must include <ol class="quiz-steps">')
  const liCount = (stepsMatch[0].match(/<li>/g) ?? []).length
  assert.equal(liCount, 3, 'main #quiz-setup overview must have 3 steps')
  assert.ok(stepsMatch[0].includes('Calibrate baseline first'))
  assert.ok(stepsMatch[0].includes('physical keyboard'))
  assert.ok(stepsMatch[0].includes('Listen &amp; answer blind'))
  assert.ok(stepsMatch[0].includes('Aim within 1 dit'))
  assert.ok(setupMatch[0].includes('id="open-quiz-info"'))
  assert.ok(quizSectionMatch[0].includes('id="quiz-help"'))
  assert.ok(quizInfoMatch[0].includes('id="quiz-info-live-dit"'))
  assert.ok(quizInfoMatch[0].includes('data-close'))
  const closeInfoBtnMatch = quizInfoMatch[0].match(/<button[^>]*id="close-quiz-info"[^>]*>/)
  assert.ok(closeInfoBtnMatch, '#quiz-info must include top close button #close-quiz-info')
  assert.ok(closeInfoBtnMatch[0].includes('autofocus'), '#close-quiz-info must have autofocus so showModal() starts at top')
  assert.ok(closeInfoBtnMatch[0].includes('data-close'), '#close-quiz-info must have data-close')

  // Also verify GRADE_MESSAGES has zero dot/dots
  for (const msg of Object.values(GRADE_MESSAGES)) {
    assert.doesNotMatch(msg, /\bdots?\b/i)
  }

  // Runtime wiring: #open-quiz-info, #quiz-help, and #quiz-scale-info open #quiz-info;
  // #quiz-info-live-dit and #quiz-dot-ms update dynamically with WPM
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
      this.modalOpens = 0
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
          if (sel.startsWith('#') ? c.id === sel.slice(1) : sel.startsWith('.') ? c.classList.contains(sel.slice(1)) : c.tagName === sel.toUpperCase()) out.push(c)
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
    showModal() { this.modalOpens++ }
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
  const idbReq = (result) => { const r = { result }; queueMicrotask(() => r.onsuccess?.()); return r }
  const fakeDb = { transaction: () => ({ objectStore: () => ({ getAll: () => idbReq([]) }) }) }

  const sources = []
  const fakeContext = {
    currentTime: 0,
    state: 'running',
    sinkId: '',
    destination: {},
    sampleRate: 1000,
    createGain: () => ({
      gain: { value: 1, cancelScheduledValues() {}, setValueAtTime(v) { this.value = v }, linearRampToValueAtTime(v) { this.value = v } },
      connect() { return this },
    }),
    createBuffer: (_ch, len) => ({ getChannelData: () => new Float32Array(len) }),
    createBufferSource: () => {
      const node = { onended: null, connect() { return this }, start() { sources.push(node) }, stop() {} }
      return node
    },
    resume: async () => {},
    setSinkId: async () => {},
  }
  class FakeAudioContext { constructor() { return fakeContext } }

  const saved = {}
  const setG = (k, v) => {
    saved[k] = Object.getOwnPropertyDescriptor(globalThis, k)
    Object.defineProperty(globalThis, k, { value: v, configurable: true, writable: true })
  }

  setG('Worker', class { postMessage() {} })
  setG('localStorage', { getItem: () => null, setItem() {} })
  setG('navigator', {
    mediaDevices: {
      enumerateDevices: async () => [{ kind: 'audiooutput', deviceId: 'default', label: 'Headphones', groupId: 'g1' }],
      addEventListener() {},
    },
  })
  setG('AudioContext', FakeAudioContext)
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
    await import('../site/app.js?quiz-info-explainer-test')
    flushFrames()

    // Default 20 WPM -> 60 ms dit
    assert.equal(getEl('quiz-dot-ms').textContent, '(60 ms dit)')
    assert.equal(
      getEl('quiz-info-live-dit').textContent,
      'At your current 20 WPM setting, 1 dit is 60 ms (Excellent ≤ 60 ms, Good ≤ 120 ms). At 30 WPM, 1 dit tightens to 40 ms; at 15 WPM, it relaxes to 80 ms.',
    )

    // Changing WPM to 30 dynamically updates #quiz-dot-ms and #quiz-info-live-dit
    getEl('quiz-wpm').value = '30'
    getEl('quiz-wpm').onchange()
    flushFrames()
    assert.equal(getEl('quiz-dot-ms').textContent, '(40 ms dit)')
    assert.equal(
      getEl('quiz-info-live-dit').textContent,
      'At your current 30 WPM setting, 1 dit is 40 ms (Excellent ≤ 40 ms, Good ≤ 80 ms). At 30 WPM, 1 dit tightens to 40 ms; at 15 WPM, it relaxes to 80 ms.',
    )

    // #open-quiz-info and #quiz-help open <dialog id="quiz-info"> and reset scrollTop to 0
    const dialog = getEl('quiz-info')
    assert.equal(dialog.modalOpens, 0)
    dialog.scrollTop = 420
    getEl('open-quiz-info').onclick()
    assert.equal(dialog.modalOpens, 1)
    assert.equal(dialog.scrollTop, 0)
    dialog.scrollTop = 923
    getEl('quiz-help').onclick()
    assert.equal(dialog.modalOpens, 2)
    assert.equal(dialog.scrollTop, 0)

    // Results screen #quiz-scale-info also opens <dialog id="quiz-info">
    getEl('open-quiz').onclick()
    getEl('quiz-chars').value = 'E'
    getEl('quiz-chars').onchange()
    getEl('quiz-trials').value = '1'
    getEl('quiz-trials').onchange()
    flushFrames()
    getEl('quiz-start').onclick()
    await new Promise((r) => setTimeout(r, 10))
    flushFrames()
    sources.at(-1).onended() // end VVV
    await new Promise((r) => setTimeout(r, 540))
    flushFrames()
    sources.at(-1).onended() // end trial 1
    await new Promise((r) => setTimeout(r, 10))
    for (const fn of listeners.get('keydown') ?? []) {
      fn({ key: 'e', repeat: false, ctrlKey: false, metaKey: false, altKey: false, preventDefault() {} })
    }
    flushFrames()
    assert.equal(getEl('quiz-results').hidden, false)
    const scaleInfoBtn = getEl('quiz-scale').querySelector('#quiz-scale-info')
    assert.ok(scaleInfoBtn, '#quiz-scale must include #quiz-scale-info button')
    dialog.scrollTop = 310
    scaleInfoBtn.onclick()
    assert.equal(dialog.modalOpens, 3)
    assert.equal(dialog.scrollTop, 0)
  } finally {
    for (const [k, desc] of Object.entries(saved)) {
      if (desc) Object.defineProperty(globalThis, k, desc)
      else delete globalThis[k]
    }
  }
})

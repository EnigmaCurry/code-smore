// A color scheme from four colors: the surface that all is on, the copy, callsigns, and the other of two stations.
// The page is dark or light; what else there is takes a tint of these, or a hue that is far from them. On a light page
// the waterfall is ink on paper: darker as it gets louder.
// The colors are made in OKLCH, where the same lightness looks as light in every hue: https://bottosson.github.io/posts/oklab/

/** What style.css and waterfall.js have when no other is chosen: surface, copy, callsigns, the other station. */
export const USUAL_DARK = ['#0b0c0e', '#90f5b0', '#22e5f5', '#ffc59a']
/** The same for a light page. */
export const USUAL_LIGHT = ['#f5f7fa', '#0b6a41', '#0b57b8', '#a4441c']
export const USUAL = USUAL_DARK
export const isColor = (c) => typeof c === 'string' && /^#[0-9a-f]{6}$/i.test(c)
/** Four colors; or two, as they were chosen before: copy and callsigns. */
export const isTheme = (t) => Array.isArray(t) && (t.length === 2 || t.length === 4) && t.every(isColor)

const READABLE = 4.5            // the contrast that WCAG asks of text
const ALIKE = 0.1               // closer than this, two colors are hard to tell apart in text
const turn = (h) => (h % 360 + 360) % 360

const linear = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((v) => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)

/** {l: 0 to 1, c: 0 to about 0.3, h: degrees} */
export function lch(hex) {
  const [r, g, b] = linear(hex)
  const [l, m, s] = [
    0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
    0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
    0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b,
  ].map(Math.cbrt)
  const x = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s
  const y = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
  return { l: 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s, c: Math.hypot(x, y), h: turn(Math.atan2(y, x) * 180 / Math.PI) }
}

function rgb(l, c, h) {
  const [x, y] = [c * Math.cos(h * Math.PI / 180), c * Math.sin(h * Math.PI / 180)]
  const p = (l + 0.3963377774 * x + 0.2158037573 * y) ** 3
  const q = (l - 0.1055613458 * x - 0.0638541728 * y) ** 3
  const s = (l - 0.0894841775 * x - 1.2914855480 * y) ** 3
  return [4.0767416621 * p - 3.3077115913 * q + 0.2309699292 * s, -1.2684380046 * p + 2.6097574011 * q - 0.3413193965 * s, -0.0041960863 * p - 0.7034186147 * q + 1.7076147010 * s]
}

/** As #rrggbb; with less chroma if a screen cannot show that much of it. */
export function hex(l, c, h) {
  let v = rgb(l, c, h)
  while (c > 0 && v.some((n) => n < -0.0005 || n > 1.0005)) { c = Math.max(0, c - 0.004); v = rgb(l, c, h) }
  return '#' + v.map((n) => Math.max(0, Math.min(1, n))).map((n) => n <= 0.0031308 ? n * 12.92 : 1.055 * n ** (1 / 2.4) - 0.055)
    .map((n) => Math.round(n * 255).toString(16).padStart(2, '0')).join('')
}

const luminance = (color) => { const [r, g, b] = linear(color); return 0.2126 * r + 0.7152 * g + 0.0722 * b }
export function contrast(a, b) {
  const [dark, light] = [luminance(a), luminance(b)].sort((x, y) => x - y)
  return (light + 0.05) / (dark + 0.05)
}

/** How different two colors look. */
export function apart(a, b) {
  const [p, q] = [lch(a), lch(b)]
  const flat = ({ c, h }) => [c * Math.cos(h * Math.PI / 180), c * Math.sin(h * Math.PI / 180)]
  const [[x, y], [u, v]] = [flat(p), flat(q)]
  return Math.hypot(p.l - q.l, x - u, y - v)
}

/** The hue in the middle of the widest gap between these. */
function between(hues) {
  const sorted = [...hues].sort((a, b) => a - b)
  let [at, most] = [0, -1]
  sorted.forEach((h, i) => {
    const gap = (sorted[i + 1] ?? sorted[0] + 360) - h
    if (gap > most) { most = gap; at = h + gap / 2 }
  })
  return turn(at)
}

const clamp = (v, low = 0, high = 1) => Math.max(low, Math.min(high, v))
const isLight = (mode) => mode === 'light'

// how light each thing is, for the darkest and the lightest surface of a mode; cap: the most chroma a surface has
const BANDS = {
  dark: { deep: [0.08, 0.11], back: [0.14, 0.19], panel: [0.19, 0.24], chosen: [0.27, 0.31], line: [0.33, 0.37], dim: [0.70, 0.74], text: [0.97, 0.99],
    cap: 0.04, surface: [0.05, 0.25], ink: [0.74, 0.92], warn: 0.28, mark: 0.82, other: 0.84, loud: [0.26, 0.5, 0.72, 0.89, 0.975] },
  light: { deep: [0.965, 0.985], back: [0.955, 0.98], panel: [0.92, 0.948], chosen: [0.875, 0.905], line: [0.78, 0.83], dim: [0.42, 0.47], text: [0.14, 0.19],
    cap: 0.03, surface: [0.93, 0.99], ink: [0.26, 0.5], warn: 0.9, mark: 0.45, other: 0.44, loud: [0.91, 0.77, 0.61, 0.44, 0.26] },
}

/**
 * This color, or if it cannot be read on all of `backs`, the same hue just light enough for a dark page, or dark enough
 * for a light one.
 */
function readable(color, backs, mode) {
  const { l, c, h } = lch(color)
  const step = isLight(mode) ? -0.01 : 0.01
  const reads = (it) => backs.every((back) => contrast(it, back) >= READABLE)
  for (let light = l + step; !reads(color) && light > -0.01 && light < 1.01; light += step) color = hex(clamp(light), c, h)
  return color.toLowerCase()
}

/** This color, or one as near as there is that reads on `backs` and can be told from `others`. */
function distinct(color, others, backs, mode) {
  color = readable(color, backs, mode)
  const fits = (it) => backs.every((back) => contrast(it, back) >= READABLE) && others.every((other) => apart(it, other) >= ALIKE)
  if (fits(color)) return color
  const { l, c, h } = lch(color)
  for (let by = 0.02; by <= 1; by += 0.02) {
    for (const light of [l + by, l - by]) {
      const it = hex(clamp(light), c, h)
      if (light >= 0 && light <= 1 && fits(it)) return it
    }
  }
  return color
}

/** The most chroma that a screen can show, this light and of this hue. */
function most(l, h) {
  let [low, high] = [0, 0.4]
  for (let i = 0; i < 12; i++) {
    const c = (low + high) / 2
    if (rgb(l, c, h).some((n) => n < -0.0005 || n > 1.0005)) high = c
    else low = c
  }
  return Math.max(low, 0.001)
}

/** Four of two: the surface has a little of the first, the other station a hue far from both. */
export function normalizeTheme(t, mode = 'dark') {
  if (t.length === 4) return [...t]
  const [a, b] = t.map(lch)
  const band = BANDS[isLight(mode) ? 'light' : 'dark']
  const surface = hex((band.back[0] + band.back[1]) / 2, Math.min(0.02, a.c / 5), a.h)
  return [surface, t[0], t[1], hex(band.other, clamp((a.c + b.c) / 2, 0.1, 0.15), between([a.h, b.h]))]
}

/** The same four for the other kind of page: as light as that needs, of the hues that they were. */
export function adaptTheme(t, mode) {
  const [from, to] = isLight(mode) ? [BANDS.dark, BANDS.light] : [BANDS.light, BANDS.dark]
  // what was lightest of its kind is so again, but a surface the other way round: the darkest becomes the lightest.
  // And as vivid as it was, of what a screen can show that light: so that it comes back as it was
  const move = (color, here, there, turned) => {
    const { l, c, h } = lch(color)
    if (turned ? (l > 0.6) === isLight(mode) : (l < 0.58) === isLight(mode)) return color.toLowerCase()         // it is of such a page already
    const at = clamp((l - here[0]) / (here[1] - here[0]))
    const light = there[0] + (turned ? 1 - at : at) * (there[1] - there[0])
    return hex(light, turned ? c : Math.min(1, c / most(l, h)) * most(light, h), h)
  }
  const [surface, ...inks] = normalizeTheme(t, mode)
  const { c, h } = lch(surface)
  return [move(hex(lch(surface).l, Math.min(c, to.cap), h), from.surface, to.surface, true), ...inks.map((ink) => move(ink, from.ink, to.ink, false))]
}

/** {css: custom properties of style.css, by name; stops: for Waterfall.recolor} */
export function scheme(colors, mode = 'dark') {
  const light = isLight(mode)
  const band = BANDS[light ? 'light' : 'dark']
  const chosenColors = normalizeTheme(colors, mode)
  const [s, a, b, o] = chosenColors.map(lch)
  // a surface of the other kind of page says nothing of how light this one is to be
  const at = (s.l < 0.5) === light ? 0.5 : clamp((s.l - band.surface[0]) / (band.surface[1] - band.surface[0]))
  const level = (name) => band[name][0] + at * (band[name][1] - band[name][0])
  // a gray stays gray, and a vivid one is only a tint
  const tint = band.cap * Math.tanh(s.c / 0.05)
  const shade = (name, much, warmer = 0) => hex(level(name), tint * much, s.h + warmer)

  const back = shade('back', 0.55)
  const panel = shade('panel', 0.65, 6)
  // what is chosen has some of the copy in it
  const [sx, sy] = [tint * 0.6 * Math.cos(s.h * Math.PI / 180), tint * 0.6 * Math.sin(s.h * Math.PI / 180)]
  const much = (light ? 0.03 : 0.036) * Math.min(1, a.c / 0.1)
  const [x, y] = [sx + much * Math.cos(a.h * Math.PI / 180), sy + much * Math.sin(a.h * Math.PI / 180)]
  const chosen = hex(level('chosen'), Math.hypot(x, y), turn(Math.atan2(y, x) * 180 / Math.PI))
  const backs = [chosen, panel, back]

  const copy = readable(chosenColors[1], backs, mode)
  const call = distinct(chosenColors[2], [copy], backs, mode)
  const other = distinct(chosenColors[3], [copy, call], backs, mode)
  const hueMark = between([copy, call, other].map((c) => lch(c).h))
  const vivid = clamp((a.c + b.c) / 2, 0.1, 0.15)
  const warn = hex(band.warn, 0.05, hueMark)
  const css = {
    '--back': back, '--panel': panel, '--line': shade('line', 0.85), '--dim': readable(shade('dim', 0.7), [panel, back], mode),
    '--text': readable(shade('text', 0.25), [panel, back], mode), '--deep': shade('deep', 0.8), '--chosen': chosen, '--warn': warn, '--live': copy,
    '--copy': copy, '--call': call, '--other': other, '--mark': readable(hex(band.mark, vivid, hueMark), [back, panel, warn], mode),
    '--red': readable('#ff4b4b', [back, panel], mode),
  }
  // always lighter as it gets louder on a dark page, and darker on a light one, whatever the colors are: from the
  // surface, by an undertone, to the copy, callsigns and the other station
  const away = turn(b.h - a.h) < 180 ? -40 : 40          // on from the copy, away from the callsigns
  const under = s.c > 0.02 ? { c: 0.07, h: s.h } : { c: Math.min(0.07, a.c), h: a.h + away }
  const loud = (l, { c, h }, most) => parseInt(hex(l, Math.min(most, c * 1.5), h).slice(1), 16)
  const [l1, l2, l3, l4, l5] = band.loud
  const stops = [[0, parseInt(css['--deep'].slice(1), 16)], [70, loud(l1, under, light ? 0.035 : 0.09)], [130, loud(l2, a, light ? 0.1 : 0.14)],
    [180, loud(l3, b, 0.15)], [220, loud(l4, o, light ? 0.16 : 0.13)], [256, loud(l5, o, light ? 0.09 : 0.045)]]
  return { css, stops }
}

/**
 * Four colors that go together, for a dark page or a light one: the three inks are a harmony of hues, on a surface that
 * has only a little of a hue of its own. random(any) is for a dark page.
 */
export function random(mode = 'dark', any = Math.random) {
  if (typeof mode === 'function') [mode, any] = ['dark', mode]
  // shown as they are: not those of which one would have to be changed, to be told from another
  for (let tries = 0; ; tries++) {
    const colors = harmony(mode, any)
    const { css } = scheme(colors, mode)
    if (tries === 30 || ['--copy', '--call', '--other'].every((name, i) => apart(css[name], colors[i + 1]) < 0.03)) return colors
  }
}

function harmony(mode, any) {
  const light = isLight(mode)
  const h = any() * 360
  const some = (from, to) => from + any() * (to - from)
  const warm = some(45, 95)             // parchment, ivory, espresso
  const cool = some(215, 275)           // slate, navy
  const isWarm = (hue) => turn(hue) < 110 || turn(hue) > 320
  // [callsigns, the other station, surface], as hues
  const [callHue, otherHue, surfaceHue] = [
    () => [h + some(140, 160), h + some(200, 220), isWarm(h) ? cool : warm],            // split complementary, on the opposite ground
    () => [h + some(45, 60), h - some(45, 60), h + some(150, 210)],                     // a fan of three neighbours, on slate or paper
    () => [h + some(110, 130), h + some(230, 250), any() < 0.5 ? warm : cool],          // triadic
    () => [h + some(80, 100), h + some(170, 190), h + some(260, 280)],                  // tetradic
  ][Math.floor(any() * 4) % 4]()
  const ink = (hue, from, to) => light ? hex(some(0.33, 0.46), some(0.09, 0.17), turn(hue)) : hex(some(from, to), some(0.08, 0.17), turn(hue))
  const surface = light ? hex(some(0.955, 0.985), some(0.005, 0.026), turn(surfaceHue)) : hex(some(0.1, 0.2), some(0.005, 0.026), turn(surfaceHue))
  return [surface, ink(h, 0.8, 0.9), ink(callHue, 0.76, 0.88), ink(otherHue, 0.74, 0.86)]
}

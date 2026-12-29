// A color scheme from two colors: the first is that of the copy, the second that of callsigns. The page stays dark, as the
// waterfall is; what else there is takes a tint of the first, or a hue that is far from both.
// The colors are made in OKLCH, where the same lightness looks as light in every hue: https://bottosson.github.io/posts/oklab/

/** What style.css and waterfall.js have when no other is chosen. */
export const USUAL = ['#90f5b0', '#22e5f5']
export const isColor = (c) => typeof c === 'string' && /^#[0-9a-f]{6}$/i.test(c)
export const isTheme = (t) => Array.isArray(t) && t.length === 2 && t.every(isColor)

const READABLE = 4.5            // the contrast that WCAG asks of text
const ALIKE = 0.12              // closer than this, two colors are hard to tell apart in text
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

/** This color, or if it is too dark to read on `back`, the same hue just light enough. */
function readable(color, back) {
  const { l, c, h } = lch(color)
  for (let light = l; contrast(color, back) < READABLE && light < 1; light += 0.01) color = hex(Math.min(1, light + 0.01), c, h)
  return color.toLowerCase()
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

/** {css: custom properties of style.css, by name; stops: for Waterfall.recolor} */
export function scheme([first, second]) {
  const [a, b] = [lch(first), lch(second)]
  const tint = Math.min(1, a.c / 0.1)           // a gray has no hue to tint with
  const shade = (l, c, h = a.h) => hex(l, c * tint, h)
  const chosen = shade(0.29, 0.045)             // the lightest thing that text is on

  const copy = readable(first, chosen)
  let call = readable(second, chosen)
  if (apart(copy, call) < ALIKE) {
    const { l } = lch(copy)
    call = readable(hex(l > 0.8 ? l - 0.16 : l + 0.16, b.c, b.h), chosen)
  }
  const hueOther = between([a.h, b.h])
  const hueMark = between([a.h, b.h, hueOther])
  const vivid = Math.max(0.1, Math.min(0.15, (a.c + b.c) / 2))
  const css = {
    '--back': shade(0.155, 0.018), '--panel': shade(0.205, 0.022), '--line': shade(0.34, 0.03), '--dim': shade(0.71, 0.025), '--text': shade(0.985, 0.006),
    '--deep': shade(0.09, 0.03), '--chosen': chosen, '--warn': hex(0.29, 0.05, hueMark), '--live': copy,
    '--copy': copy, '--call': call, '--other': hex(0.84, vivid, hueOther), '--mark': hex(0.82, vivid, hueMark),
  }
  // always lighter as it gets louder, whatever the two are
  const loud = (l, { c, h }) => parseInt(hex(l, c, h).slice(1), 16)
  const stops = [[0, parseInt(css['--deep'].slice(1), 16)], [70, loud(0.3, a)], [130, loud(0.54, a)], [180, loud(0.77, b)], [220, loud(0.91, b)], [256, loud(0.98, { c: b.c / 3, h: b.h })]]
  return { css, stops }
}

/** Two bright colors whose hues are well apart. */
export function random(any = Math.random) {
  const h = any() * 360
  const color = (hue) => hex(0.72 + any() * 0.18, 0.1 + any() * 0.1, turn(hue))
  return [color(h), color(h + 60 + any() * 240)]
}

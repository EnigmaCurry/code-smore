// So that it also works without a network: what is new comes from the site, and else from here.
const FILES = ['./', 'app.js', 'capture.js', 'code_smore.wasm', 'decoder.js', 'icon.svg', 'keying.js', 'library.js', 'manifest.webmanifest', 'picker.js', 'player.js',
  'quiz.js', 'recording.js', 'replay.js', 'send.js', 'session.js', 'style.css', 'theme.js', 'transcript.js', 'waterfall.js', 'worker.js']
const CACHE = 'code-smore'
// web.yml writes the commit here and in index.html. With another one this file is another, which is how a page that is open learns of it
const VERSION = '599a8f2d3ea9edebe155285bc5760f6f900a7526'
// the web server lets browsers keep files for a while without asking: always ask whether they are still the same
const ASK = { cache: 'no-cache' }

/** The same, but the browser is to ask here each time: else it keeps scripts in memory, and mixes old ones with new ones. */
function unkept(response) {
  const headers = new Headers(response.headers)
  headers.set('cache-control', 'no-cache')
  for (const name of ['content-encoding', 'content-length']) headers.delete(name)       // it is unpacked already
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers })
}

addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(FILES.map((f) => new Request(f, ASK)))))
  skipWaiting()
})
addEventListener('activate', (e) => e.waitUntil(clients.claim()))
addEventListener('fetch', (e) => {
  if (e.request.method !== 'GET' || !e.request.url.startsWith(registration.scope)) return
  e.respondWith((async () => {
    const cache = await caches.open(CACHE)
    try {
      const fresh = await fetch(e.request, ASK)
      if (!fresh.ok) return fresh
      const given = unkept(fresh)
      e.waitUntil(cache.put(e.request, given.clone()))
      return given
    } catch (why) {
      const kept = await cache.match(e.request, { ignoreSearch: true })
      if (kept) return unkept(kept)
      throw why
    }
  })())
})

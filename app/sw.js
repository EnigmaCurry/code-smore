// So that it also works without a network: what is new comes from the site, and else from here.
const FILES = ['./', 'app.js', 'capture.js', 'code_smore.wasm', 'decoder.js', 'icon.svg', 'keying.js', 'library.js', 'manifest.webmanifest', 'picker.js', 'player.js',
  'recording.js', 'session.js', 'style.css', 'theme.js', 'transcript.js', 'waterfall.js', 'worker.js']
const CACHE = 'code-smore'

addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(FILES)))
  skipWaiting()
})
addEventListener('activate', (e) => e.waitUntil(clients.claim()))
addEventListener('fetch', (e) => {
  if (e.request.method !== 'GET' || !e.request.url.startsWith(registration.scope)) return
  e.respondWith((async () => {
    const cache = await caches.open(CACHE)
    try {
      const fresh = await fetch(e.request)
      if (fresh.ok) e.waitUntil(cache.put(e.request, fresh.clone()))
      return fresh
    } catch (why) {
      const kept = await cache.match(e.request, { ignoreSearch: true })
      if (kept) return kept
      throw why
    }
  })())
})

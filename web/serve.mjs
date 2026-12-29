// Serves the web app to this computer only: node serve.mjs [PORT] [--open]. A page from localhost may use the microphone,
// as one with https may. It serves site/ beside it, or, where there is none, as in the zip of a release, its own directory.
// Without a port it is 8080, or any free one if that is taken; --open shows it in the browser.
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { extname, join, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = fileURLToPath(new URL('.', import.meta.url))
const root = resolve(existsSync(join(here, 'site', 'index.html')) ? join(here, 'site') : here)
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.wasm': 'application/wasm', '.webmanifest': 'application/manifest+json', '.txt': 'text/plain' }
const args = process.argv.slice(2)
const open = args.includes('--open')
const given = args.find((a) => /^\d+$/.test(a))

const server = createServer(async (request, response) => {
  try {
    const path = decodeURIComponent(new URL(request.url, 'http://localhost').pathname)
    const file = resolve(root, '.' + (path.endsWith('/') ? path + 'index.html' : path))
    if (!file.startsWith(root + sep)) throw new Error('outside')
    const body = await readFile(file)
    response.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream', 'cache-control': 'no-cache' }).end(body)
  } catch {
    response.writeHead(404).end('Not found')
  }
})

/** In the browser that this computer has; where there is none, the address is still printed. */
function show(url) {
  const [command, ...its] = { darwin: ['open', url], win32: ['cmd', '/c', 'start', '""', url] }[process.platform] ?? ['xdg-open', url]
  try {
    spawn(command, its, { stdio: 'ignore', detached: true, windowsVerbatimArguments: true }).on('error', () => {}).unref()
  } catch { /* no browser */ }
}

function listen(port, again) {
  server.once('error', (e) => {
    if (again && e.code === 'EADDRINUSE') return listen(0, false)
    console.error(`Cannot serve on port ${port}: ${e.message}`)
    process.exit(1)
  })
  server.listen(port, '127.0.0.1', () => {
    const url = `http://localhost:${server.address().port}/`
    console.log(url)
    if (open) show(url)
  })
}
listen(Number(given ?? 8080), given == null)

import { createServer } from 'node:http'
import { readFile } from 'node:fs/promises'
import { extname } from 'node:path'

const root = new URL('../', import.meta.url)
const port = Number(process.env.PORT ?? 8790)
const types = { '.js': 'text/javascript', '.css': 'text/css', '.html': 'text/html', '.svg': 'image/svg+xml' }
createServer(async (request, response) => {
  const path = new URL(request.url, 'http://localhost').pathname
  if (path === '/' || path === '/demo') return response.writeHead(302, { location: '/demo/' }).end()
  const file = path === '/demo/' ? '/demo/index.html' : path
  if (/^\/(demo|src|src\/shaders)\/[\w-]+\.(js|html|css|svg)$/.test(file)) {
    try {
      const body = await readFile(new URL(file.slice(1), root))
      response.writeHead(200, { 'content-type': types[extname(file)], 'cache-control': 'no-store' })
      return response.end(body)
    } catch { /* Return the same 404 for missing and unknown paths. */ }
  }
  response.writeHead(404).end('Not found')
}).listen(port, '127.0.0.1', () => console.log(`APIC demo at http://127.0.0.1:${port}/demo/`))


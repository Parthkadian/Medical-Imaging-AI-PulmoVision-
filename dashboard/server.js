/**
 * PulmoVision AI - Node.js Clinical Dashboard Server
 * High-performance, zero-dependency medical imaging dashboard server.
 */

const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');

const PORT = parseInt(process.env.PORT || '3000', 10);
const HOST = process.env.HOST || '0.0.0.0';
let API_BASE_URL = (process.env.API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');

const ROOT_DIR = path.resolve(__dirname, '..');
const PUBLIC_DIR = path.resolve(__dirname, 'public');

// MIME types lookup
const MIME_TYPES = {
  '.html': 'text/html; charset=UTF-8',
  '.css': 'text/css; charset=UTF-8',
  '.js': 'application/javascript; charset=UTF-8',
  '.json': 'application/json; charset=UTF-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.gif': 'image/gif',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
  '.webp': 'image/webp',
  '.dcm': 'application/dicom',
  '.csv': 'text/csv; charset=UTF-8',
  '.woff2': 'font/woff2',
  '.woff': 'font/woff',
  '.ttf': 'font/ttf',
};

function sendJSON(res, statusCode, data) {
  const payload = JSON.stringify(data);
  res.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=UTF-8',
    'Content-Length': Buffer.byteLength(payload),
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization',
  });
  res.end(payload);
}

function sendFile(res, filePath, contentType) {
  fs.stat(filePath, (err, stats) => {
    if (err || !stats.isFile()) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=UTF-8' });
      res.end('404 Not Found');
      return;
    }

    const ext = path.extname(filePath).toLowerCase();
    const mime = contentType || MIME_TYPES[ext] || 'application/octet-stream';

    res.writeHead(200, {
      'Content-Type': mime,
      'Content-Length': stats.size,
      'Cache-Control': ext === '.html' ? 'no-cache' : 'public, max-age=3600',
    });

    const stream = fs.createReadStream(filePath);
    stream.on('error', () => {
      if (!res.headersSent) {
        res.writeHead(500, { 'Content-Type': 'text/plain; charset=UTF-8' });
        res.end('500 Internal Server Error');
      }
    });
    stream.pipe(res);
  });
}

function parseCSV(content) {
  const lines = content.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const headers = lines[0].split(',').map((h) => h.trim());
  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(',').map((c) => c.trim());
    if (cols.length !== headers.length) continue;
    const item = {};
    headers.forEach((h, idx) => {
      const num = parseFloat(cols[idx]);
      item[h] = isNaN(num) ? cols[idx] : num;
    });
    rows.push(item);
  }
  return rows;
}

// Read body helper
function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => resolve(Buffer.concat(chunks)));
    req.on('error', reject);
  });
}

const server = http.createServer(async (req, res) => {
  const reqUrl = new URL(req.url, `http://${req.headers.host || 'localhost'}`);
  const pathname = decodeURIComponent(reqUrl.pathname);

  // CORS preflight
  if (req.method === 'OPTIONS') {
    res.writeHead(204, {
      'Access-Control-Allow-Origin': '*',
      'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type, Authorization, X-Requested-With',
    });
    res.end();
    return;
  }

  // --- API Endpoints ---
  if (pathname === '/api/config') {
    if (req.method === 'GET') {
      sendJSON(res, 200, {
        apiBaseUrl: API_BASE_URL,
        port: PORT,
        status: 'online',
        serverTime: new Date().toISOString(),
      });
      return;
    }
    if (req.method === 'POST') {
      try {
        const bodyBuf = await readBody(req);
        const data = JSON.parse(bodyBuf.toString('utf-8'));
        if (data.apiBaseUrl && typeof data.apiBaseUrl === 'string') {
          API_BASE_URL = data.apiBaseUrl.trim().replace(/\/+$/, '');
          sendJSON(res, 200, { ok: true, apiBaseUrl: API_BASE_URL });
          return;
        }
        sendJSON(res, 400, { error: 'Invalid apiBaseUrl string' });
      } catch (err) {
        sendJSON(res, 400, { error: err.message });
      }
      return;
    }
  }

  if (pathname === '/api/health') {
    const start = Date.now();
    try {
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 3500);
      const backendRes = await fetch(`${API_BASE_URL}/health`, { signal: controller.signal });
      clearTimeout(timeout);
      const latency = Date.now() - start;
      if (backendRes.ok) {
        const backendData = await backendRes.json();
        sendJSON(res, 200, {
          dashboard: 'online',
          backend: 'online',
          latencyMs: latency,
          apiBaseUrl: API_BASE_URL,
          backendData,
        });
        return;
      }
      sendJSON(res, 200, {
        dashboard: 'online',
        backend: 'degraded',
        status: backendRes.status,
        latencyMs: latency,
        apiBaseUrl: API_BASE_URL,
      });
    } catch (err) {
      sendJSON(res, 200, {
        dashboard: 'online',
        backend: 'offline',
        error: err.name === 'AbortError' ? 'Connection timed out' : err.message,
        latencyMs: Date.now() - start,
        apiBaseUrl: API_BASE_URL,
      });
    }
    return;
  }

  if (pathname === '/api/model-info') {
    try {
      const resp = await fetch(`${API_BASE_URL}/model-info`);
      const data = await resp.json();
      sendJSON(res, resp.status, data);
    } catch (err) {
      sendJSON(res, 502, { error: `Failed to contact backend: ${err.message}` });
    }
    return;
  }

  if (pathname === '/api/metrics') {
    try {
      const resp = await fetch(`${API_BASE_URL}/metrics`);
      const data = await resp.json();
      sendJSON(res, resp.status, data);
    } catch (err) {
      sendJSON(res, 502, { error: `Failed to contact backend: ${err.message}` });
    }
    return;
  }

  if (pathname === '/api/history') {
    const limit = reqUrl.searchParams.get('limit') || '10';
    try {
      const resp = await fetch(`${API_BASE_URL}/history?limit=${limit}`);
      const data = await resp.json();
      sendJSON(res, resp.status, data);
    } catch (err) {
      sendJSON(res, 502, { error: `Failed to contact backend: ${err.message}` });
    }
    return;
  }

  // Transparent multipart proxy for prediction
  if (pathname === '/api/predict-full') {
    if (req.method !== 'POST') {
      sendJSON(res, 405, { error: 'Method Not Allowed' });
      return;
    }

    try {
      const targetUrl = new URL(`${API_BASE_URL}/predict-full`);
      const proxyReq = http.request(
        {
          hostname: targetUrl.hostname,
          port: targetUrl.port || (targetUrl.protocol === 'https:' ? 443 : 80),
          path: targetUrl.pathname + targetUrl.search,
          method: 'POST',
          headers: {
            ...req.headers,
            host: targetUrl.host,
          },
        },
        (proxyRes) => {
          res.writeHead(proxyRes.statusCode, {
            ...proxyRes.headers,
            'Access-Control-Allow-Origin': '*',
          });
          proxyRes.pipe(res);
        }
      );

      proxyReq.on('error', (err) => {
        sendJSON(res, 502, {
          status: 'error',
          code: 'BACKEND_UNAVAILABLE',
          message: `Cannot connect to AI model backend at ${API_BASE_URL}: ${err.message}`,
        });
      });

      req.pipe(proxyReq);
    } catch (err) {
      sendJSON(res, 500, { error: err.message });
    }
    return;
  }

  // Predict from sample file directly
  if (pathname === '/api/predict-sample') {
    const sampleFilename = reqUrl.searchParams.get('file');
    if (!sampleFilename) {
      sendJSON(res, 400, { error: 'Missing file parameter' });
      return;
    }

    // Locate sample file safely
    const safeName = path.basename(sampleFilename);
    const candidateDirs = [
      path.join(ROOT_DIR, 'data', 'val', 'images'),
      path.join(ROOT_DIR, 'data', 'train', 'images'),
      path.join(ROOT_DIR, 'data', 'raw', 'indiana', 'CXR_png'),
    ];

    let foundPath = null;
    for (const d of candidateDirs) {
      const p = path.join(d, safeName);
      if (fs.existsSync(p)) {
        foundPath = p;
        break;
      }
    }

    if (!foundPath) {
      sendJSON(res, 404, { error: `Sample file "${safeName}" not found.` });
      return;
    }

    try {
      const fileBytes = fs.readFileSync(foundPath);
      const boundary = `----WebKitFormBoundary${Math.random().toString(16).slice(2)}`;
      const prefix = Buffer.from(
        `--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="${safeName}"\r\nContent-Type: image/png\r\n\r\n`
      );
      const suffix = Buffer.from(`\r\n--${boundary}--\r\n`);
      const body = Buffer.concat([prefix, fileBytes, suffix]);

      const resp = await fetch(`${API_BASE_URL}/predict-full`, {
        method: 'POST',
        headers: {
          'Content-Type': `multipart/form-data; boundary=${boundary}`,
          'Content-Length': String(body.length),
        },
        body: body,
      });

      const json = await resp.json();
      sendJSON(res, resp.status, json);
    } catch (err) {
      sendJSON(res, 502, {
        status: 'error',
        message: `Inference proxy failed: ${err.message}`,
      });
    }
    return;
  }

  // Get list of test samples
  if (pathname === '/api/samples') {
    const sampleDirs = [
      path.join(ROOT_DIR, 'data', 'val', 'images'),
      path.join(ROOT_DIR, 'data', 'train', 'images'),
    ];
    const samples = [];
    for (const dir of sampleDirs) {
      if (fs.existsSync(dir)) {
        try {
          const files = fs.readdirSync(dir).filter((f) => /\.(png|jpe?g|dcm)$/i.test(f));
          for (const f of files.slice(0, 8)) {
            const stat = fs.statSync(path.join(dir, f));
            samples.push({
              filename: f,
              sizeBytes: stat.size,
              folder: path.basename(dir),
            });
            if (samples.length >= 10) break;
          }
        } catch (_) {}
      }
      if (samples.length >= 10) break;
    }
    sendJSON(res, 200, { samples });
    return;
  }

  // Serve sample image binary
  if (pathname.startsWith('/api/sample-image/')) {
    const filename = path.basename(pathname.replace('/api/sample-image/', ''));
    const candidateDirs = [
      path.join(ROOT_DIR, 'data', 'val', 'images'),
      path.join(ROOT_DIR, 'data', 'train', 'images'),
      path.join(ROOT_DIR, 'data', 'raw', 'indiana', 'CXR_png'),
    ];

    let foundPath = null;
    for (const d of candidateDirs) {
      const p = path.join(d, filename);
      if (fs.existsSync(p)) {
        foundPath = p;
        break;
      }
    }

    if (!foundPath) {
      res.writeHead(404, { 'Content-Type': 'text/plain' });
      res.end('Sample not found');
      return;
    }

    sendFile(res, foundPath);
    return;
  }

  // Training metrics CSV data
  if (pathname === '/api/training-metrics') {
    const candidates = [
      path.join(ROOT_DIR, 'models', 'training_log.csv'),
      path.join(ROOT_DIR, 'logs', 'training_log.csv'),
      path.join(ROOT_DIR, 'training_log.csv'),
    ];

    for (const p of candidates) {
      if (fs.existsSync(p)) {
        try {
          const csvText = fs.readFileSync(p, 'utf-8');
          const records = parseCSV(csvText);
          sendJSON(res, 200, { source: path.basename(p), epochs: records });
          return;
        } catch (_) {}
      }
    }
    sendJSON(res, 200, { source: null, epochs: [] });
    return;
  }

  // Test metrics JSON data
  if (pathname === '/api/test-metrics') {
    const p = path.join(ROOT_DIR, 'results', 'test_metrics.json');
    if (fs.existsSync(p)) {
      try {
        const data = JSON.parse(fs.readFileSync(p, 'utf-8'));
        sendJSON(res, 200, data);
        return;
      } catch (_) {}
    }
    sendJSON(res, 200, { metrics: {} });
    return;
  }

  // --- Static File Serving ---
  let reqPath = pathname === '/' ? '/index.html' : pathname;
  // Normalize path to prevent path traversal
  const safePath = path.normalize(reqPath).replace(/^(\.\.[\/\\])+/, '').replace(/^[\\\/]+/, '');
  const filePath = path.join(PUBLIC_DIR, safePath);

  if (!filePath.startsWith(PUBLIC_DIR)) {
    res.writeHead(403, { 'Content-Type': 'text/plain' });
    res.end('403 Forbidden');
    return;
  }

  fs.stat(filePath, (err, stats) => {
    if (!err && stats.isFile()) {
      sendFile(res, filePath);
    } else {
      // Fallback for SPA routing only for non-asset routes (no extension)
      const ext = path.extname(reqPath);
      if (!ext) {
        const indexPath = path.join(PUBLIC_DIR, 'index.html');
        if (fs.existsSync(indexPath)) {
          sendFile(res, indexPath, 'text/html; charset=UTF-8');
          return;
        }
      }
      res.writeHead(404, { 'Content-Type': 'text/plain' });
      res.end(`404 Not Found: ${pathname}`);
    }
  });
});

server.listen(PORT, HOST, () => {
  console.log(`\n======================================================`);
  console.log(`  🫁 PulmoVision AI - Node.js Clinical Dashboard`);
  console.log(`  Local URL:   http://localhost:${PORT}`);
  console.log(`  Network URL: http://${HOST}:${PORT}`);
  console.log(`  FastAPI API: ${API_BASE_URL}`);
  console.log(`======================================================\n`);
});

// Shared ONNX Runtime Web bootstrap for the static Spaces.
//
// This file exists because of a real production failure. Both Spaces shipped
// without their ort/ directory — the runtime was fetched by a build script
// that the deployment path never ran — so every page loaded, rendered its
// whole interface, and then reported:
//
//     could not start: onnxruntime-web did not load
//
// That message was useless. It named a symptom (`typeof ort === "undefined"`)
// and not the cause (HTTP 404 on ort/ort.wasm.min.js). The Space showed
// "Running", returned HTTP 200, and did no inference at all.
//
// Two changes follow from that:
//
//   1. The runtime is vendored INTO the payload. A build step that the
//      publishing path can skip is not a dependency, it is a trap.
//   2. Boot is a preflight, not a hope. Every required asset is fetched and
//      checked before the runtime is touched, and whatever fails is named in
//      the page with its URL and HTTP status.
//
// No third-party CDN is required. `OrtBoot.setFallbackCdn()` can register one
// as a last resort, but the local copy is what every normal load uses, and the
// page states which one it ran.

'use strict';

(function (global) {

  const REQUIRED = [
    'ort/ort.wasm.min.js',
    'ort/ort-wasm-simd-threaded.mjs',
    'ort/ort-wasm-simd-threaded.wasm',
  ];

  let fallbackCdn = null;

  function setFallbackCdn(url) { fallbackCdn = url; }

  async function probe(url) {
    // A plain GET with no-store: HEAD is not always answered by static hosts,
    // and a cached 200 from an earlier good deploy would hide a broken one.
    try {
      const r = await fetch(url, {method: 'GET', cache: 'no-store'});
      return {url, ok: r.ok, status: r.status,
              type: r.headers.get('content-type') || '(none)',
              bytes: Number(r.headers.get('content-length') || 0)};
    } catch (e) {
      return {url, ok: false, status: 0, type: '(network error)', bytes: 0,
              error: e.message};
    }
  }

  // Assets the page itself needs, beyond the runtime.
  async function preflight(extraAssets) {
    const list = REQUIRED.concat(extraAssets || []);
    const results = [];
    for (const rel of list) results.push(await probe(new URL(rel, document.baseURI).href));
    const missing = results.filter(r => !r.ok);
    return {results, missing, ok: missing.length === 0};
  }

  function describeMissing(missing) {
    return missing.map(m => {
      const name = m.url.split('/').slice(-1)[0];
      if (m.status === 404) return `${name} is not on the server (404)`;
      if (m.status === 0) return `${name} could not be fetched (${m.error || 'network'})`;
      return `${name} returned HTTP ${m.status}`;
    }).join('; ');
  }

  // A .mjs served as the wrong type breaks the dynamic import inside the
  // runtime with an error that points nowhere useful. Say so up front.
  function mimeWarnings(results) {
    const warn = [];
    for (const r of results) {
      if (!r.ok) continue;
      if (r.url.endsWith('.mjs') && !/javascript|ecmascript/i.test(r.type))
        warn.push(`ort-wasm-simd-threaded.mjs is served as "${r.type}"; a module import needs a JavaScript MIME type`);
      if (r.url.endsWith('.wasm') && !/wasm|octet-stream/i.test(r.type))
        warn.push(`the WebAssembly file is served as "${r.type}"`);
    }
    return warn;
  }

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement('script');
      s.src = src;
      s.onload = () => resolve(src);
      s.onerror = () => reject(new Error(`script tag failed for ${src}`));
      document.head.appendChild(s);
    });
  }

  /**
   * Bring up onnxruntime-web, or explain precisely why not.
   *
   * @param {object} opts
   *   extraAssets  additional files the page needs, checked in the same pass
   *   onProgress   called with human-readable progress lines
   * @returns {Promise<{ort: object, source: string, warnings: string[]}>}
   */
  async function boot(opts) {
    opts = opts || {};
    const say = opts.onProgress || (() => {});

    say('checking deployment assets…');
    const pre = await preflight(opts.extraAssets);
    const warnings = mimeWarnings(pre.results);

    if (!pre.ok) {
      const detail = describeMissing(pre.missing);
      if (!fallbackCdn) {
        throw new Error(
          `deployment is incomplete — ${detail}. ` +
          `The page is served but its runtime was never uploaded, so no ` +
          `inference can run. Re-upload the payload including the ort/ directory.`);
      }
      say(`local runtime incomplete (${detail}); trying the fallback`);
      await loadScript(`${fallbackCdn}/ort.wasm.min.js`);
      if (typeof global.ort === 'undefined') throw new Error('fallback runtime did not define ort');
      global.ort.env.wasm.wasmPaths = `${fallbackCdn}/`;
      global.ort.env.wasm.numThreads = 1;
      warnings.push('running from the fallback CDN, not the vendored copy');
      return {ort: global.ort, source: 'cdn', warnings};
    }

    say('loading the vendored runtime…');
    if (typeof global.ort === 'undefined') {
      await loadScript(new URL('ort/ort.wasm.min.js', document.baseURI).href);
    }
    if (typeof global.ort === 'undefined') {
      throw new Error('ort/ort.wasm.min.js was fetched successfully but defined no `ort` global');
    }

    // Absolute URL, not a bare relative path: the runtime imports its .mjs
    // glue as a module specifier, and a relative string fails to resolve.
    global.ort.env.wasm.wasmPaths = new URL('ort/', document.baseURI).href;
    // Threads need cross-origin isolation (COOP/COEP), which a static Space
    // does not set. One thread always works; asking for more does not.
    global.ort.env.wasm.numThreads = 1;

    return {ort: global.ort, source: 'vendored', warnings};
  }

  /** Confirm the runtime can actually execute a graph, not merely load. */
  async function selfTest(ort, modelUrl, feeds, outputNames) {
    const s = await ort.InferenceSession.create(modelUrl, {executionProviders: ['wasm']});
    const out = await s.run(feeds, outputNames);
    return {session: s, out};
  }

  global.OrtBoot = {boot, preflight, probe, selfTest, setFallbackCdn, REQUIRED};

})(window);

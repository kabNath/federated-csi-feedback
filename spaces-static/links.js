// External links inside a Hugging Face Space.
//
// A Space is embedded in a sandboxed iframe. The sandbox does not grant
// allow-top-navigation, so a bare <a href> has two failure modes, both seen in
// production:
//
//   1. the first click navigates the IFRAME itself, replacing the application
//      with GitHub inside the embed — the app is simply gone;
//   2. every later click does nothing, because the frame already left the page.
//
// target="_blank" fixes both wherever the embedder grants allow-popups, which
// Hugging Face does. Where it does not, window.open returns null and there is
// no way to reach the destination at all — so this also installs a fallback
// that shows the URL, selected and copyable, instead of failing silently.
//
// Applied at load to every anchor pointing off-origin, so a link added later in
// the markup cannot regress: there is no per-link attribute to forget.

'use strict';

(function () {

  function isExternal(a) {
    const href = a.getAttribute('href') || '';
    if (!/^https?:/i.test(href)) return false;
    try { return new URL(href, document.baseURI).origin !== location.origin; }
    catch (e) { return true; }
  }

  let panel = null;

  function showFallback(url) {
    if (!panel) {
      panel = document.createElement('div');
      panel.id = 'link-fallback';
      panel.setAttribute('role', 'dialog');
      panel.setAttribute('aria-label', 'Open this link');
      panel.innerHTML =
        '<div class="lf-box">' +
        '  <div class="lf-head">This page is embedded, so the link could not open a new tab.' +
        '    Copy the address and paste it into your browser.</div>' +
        '  <input class="lf-url" type="text" readonly>' +
        '  <div class="lf-row">' +
        '    <button class="lf-copy" type="button">Copy address</button>' +
        '    <button class="lf-close" type="button">Close</button>' +
        '    <span class="lf-said"></span>' +
        '  </div>' +
        '</div>';
      document.body.appendChild(panel);

      const style = document.createElement('style');
      style.textContent = `
        #link-fallback { position:fixed; inset:0; display:none; z-index:200;
          background:rgba(5,8,12,.68); align-items:center; justify-content:center;
          padding:18px; }
        #link-fallback.on { display:flex; }
        #link-fallback .lf-box { max-width:520px; width:100%; background:#161b22;
          border:1px solid #2a313c; border-radius:11px; padding:18px;
          font:14px/1.55 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
          color:#e6edf3; }
        #link-fallback .lf-head { margin-bottom:12px; }
        #link-fallback .lf-url { width:100%; background:#0b0e13; color:#58a6ff;
          border:1px solid #2a313c; border-radius:7px; padding:9px 11px;
          font:13px ui-monospace,"SF Mono",Menlo,monospace; }
        #link-fallback .lf-row { display:flex; gap:10px; align-items:center;
          margin-top:12px; flex-wrap:wrap; }
        #link-fallback button { background:#1b2430; color:#e6edf3; border:1px solid #2a313c;
          border-radius:7px; padding:8px 14px; font-size:14px; font-weight:600;
          cursor:pointer; }
        #link-fallback .lf-copy { background:#1f6feb; border-color:#1f6feb; }
        #link-fallback .lf-said { font-size:12.5px; color:#3fb950; }`;
      document.head.appendChild(style);

      const close = () => { panel.classList.remove('on'); };
      panel.querySelector('.lf-close').addEventListener('click', close);
      panel.addEventListener('click', e => { if (e.target === panel) close(); });
      document.addEventListener('keydown', e => {
        if (e.key === 'Escape' && panel.classList.contains('on')) close();
      });
      panel.querySelector('.lf-copy').addEventListener('click', async () => {
        const input = panel.querySelector('.lf-url');
        const said = panel.querySelector('.lf-said');
        input.select();
        let ok = false;
        try {
          if (navigator.clipboard && navigator.clipboard.writeText) {
            await navigator.clipboard.writeText(input.value);
            ok = true;
          }
        } catch (e) { /* clipboard can be denied inside a sandbox */ }
        if (!ok) {
          // execCommand is deprecated but still the only path when the async
          // clipboard API is blocked by the embedder's permissions policy.
          try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
        }
        said.textContent = ok ? 'Copied.' : 'Copy blocked here — the address is selected, '
                                          + 'press Ctrl/Cmd+C.';
      });
    }
    const input = panel.querySelector('.lf-url');
    input.value = url;
    panel.querySelector('.lf-said').textContent = '';
    panel.classList.add('on');
    input.focus();
    input.select();
  }

  function harden(a) {
    a.setAttribute('target', '_blank');
    // noopener severs window.opener on the new tab; noreferrer also withholds
    // the Referer header. Both are wanted, and noopener alone is not enough.
    a.setAttribute('rel', 'noopener noreferrer');
    if (!a.getAttribute('title')) a.setAttribute('title', a.href + ' (opens in a new tab)');
    a.addEventListener('click', e => {
      const url = a.href;
      let win = null;
      try { win = window.open(url, '_blank', 'noopener,noreferrer'); } catch (err) { win = null; }
      // A blocked popup gives null (or a window that was closed at once). Either
      // way the user has no route to the destination, so offer the address.
      if (!win || win.closed) {
        e.preventDefault();
        showFallback(url);
      } else {
        // The new tab is open; stop the anchor from also trying to navigate
        // this frame, which is what replaced the app with GitHub in production.
        e.preventDefault();
      }
    });
  }

  function apply() {
    const seen = document.querySelectorAll('a[href]');
    let n = 0;
    for (const a of seen) if (isExternal(a)) { harden(a); n++; }
    return n;
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', apply);
  } else {
    apply();
  }

  // Exposed so a page's own tests can assert the hardening ran.
  window.ExternalLinks = {apply, isExternal, showFallback};

})();

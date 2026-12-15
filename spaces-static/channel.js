// MIMO multipath channel model, ported from fedcsi/channel.py and the dataset
// preprocessing in fedcsi/dataset.py, so the page can generate genuinely new
// channel realisations rather than only replaying the samples shipped with it.
//
//   H[m,n] = Σ_p α_p · exp(-jπ m sin θ_p) · exp(-j2π n τ_p / Nc)
//   α_p ~ CN(0, 1/L)   θ_p ~ Laplace(0, spread)   τ_p ~ Exp(delay spread)
//
// then the unitary 2-D DFT to the angular-delay domain, truncation to the
// first 16 delay bins, stacking as (real, imag), and per-sample normalisation
// by the sample's own maximum absolute value — which is what the trained
// models expect at their input.
//
// The browser's RNG is not NumPy's PCG64, so a sample generated here for a
// given seed is NOT the same sample Python would produce for that seed. It is
// a new draw from the same distribution. The page says so, and holds the
// deterministic part of the pipeline — the DFT, truncation and normalisation —
// to Python through fixed test vectors with the path parameters pinned.

'use strict';

(function (global) {

  // --- seeded RNG: mulberry32, adequate for drawing channel realisations ---
  function rng32(seed) {
    let a = (seed >>> 0) || 1;
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function makeRandoms(seed) {
    const u = rng32(seed);
    let spare = null;
    return {
      uniform: u,
      /** Box-Muller, standard normal. */
      normal() {
        if (spare !== null) { const s = spare; spare = null; return s; }
        let a = 0, b = 0;
        while (a === 0) a = u();
        b = u();
        const r = Math.sqrt(-2 * Math.log(a));
        spare = r * Math.sin(2 * Math.PI * b);
        return r * Math.cos(2 * Math.PI * b);
      },
      /** Laplace(0, scale) by inverse CDF. */
      laplace(scale) {
        const p = u() - 0.5;
        return -scale * Math.sign(p) * Math.log(1 - 2 * Math.abs(p));
      },
      /** Exponential(scale) by inverse CDF. */
      exponential(scale) {
        let p = 0; while (p === 0) p = u();
        return -scale * Math.log(p);
      },
    };
  }

  // --- the deterministic pipeline, held to Python by the shipped vectors ---

  /**
   * Build the frequency-spatial CSI matrix from explicit path parameters.
   * Returns {re, im} as Nt x Nc row-major Float64Arrays.
   */
  function buildH(gainsRe, gainsIm, aodsDeg, delays, Nt, Nc) {
    const L = gainsRe.length;
    const re = new Float64Array(Nt * Nc), im = new Float64Array(Nt * Nc);
    const sinA = new Float64Array(L), dl = new Float64Array(L);
    for (let p = 0; p < L; p++) {
      sinA[p] = Math.sin(Math.max(-60, Math.min(60, aodsDeg[p])) * Math.PI / 180);
      dl[p] = Math.max(0, Math.min(Nc - 1, delays[p]));
    }
    for (let m = 0; m < Nt; m++) {
      for (let n = 0; n < Nc; n++) {
        let sr = 0, si = 0;
        for (let p = 0; p < L; p++) {
          // exp(-jπ m sinθ) · exp(-j2π n τ / Nc), combined phase
          const ph = -Math.PI * m * sinA[p] - 2 * Math.PI * n * dl[p] / Nc;
          const c = Math.cos(ph), s = Math.sin(ph);
          sr += gainsRe[p] * c - gainsIm[p] * s;
          si += gainsRe[p] * s + gainsIm[p] * c;
        }
        re[m * Nc + n] = sr; im[m * Nc + n] = si;
      }
    }
    return {re, im};
  }

  /**
   * H_AD = F_a^H @ H @ F_d^H with unitary DFT matrices, computed directly.
   * F = fft(I)/sqrt(N), so F^H has entries exp(+j2πkl/N)/sqrt(N).
   */
  function toAngularDelay(H, Nt, Nc) {
    // left multiply by F_a^H  ->  T[k,n] = Σ_m exp(+j2π k m/Nt) H[m,n] / sqrt(Nt)
    const tr = new Float64Array(Nt * Nc), ti = new Float64Array(Nt * Nc);
    const sNt = Math.sqrt(Nt);
    for (let k = 0; k < Nt; k++) {
      for (let n = 0; n < Nc; n++) {
        let ar = 0, ai = 0;
        for (let m = 0; m < Nt; m++) {
          const ph = 2 * Math.PI * k * m / Nt;
          const c = Math.cos(ph), s = Math.sin(ph);
          const hr = H.re[m * Nc + n], hi = H.im[m * Nc + n];
          ar += hr * c - hi * s; ai += hr * s + hi * c;
        }
        tr[k * Nc + n] = ar / sNt; ti[k * Nc + n] = ai / sNt;
      }
    }
    // right multiply by F_d^H  ->  A[k,l] = Σ_n T[k,n] exp(+j2π n l/Nc) / sqrt(Nc)
    const ar2 = new Float64Array(Nt * Nc), ai2 = new Float64Array(Nt * Nc);
    const sNc = Math.sqrt(Nc);
    for (let k = 0; k < Nt; k++) {
      for (let l = 0; l < Nc; l++) {
        let br = 0, bi = 0;
        for (let n = 0; n < Nc; n++) {
          const ph = 2 * Math.PI * n * l / Nc;
          const c = Math.cos(ph), s = Math.sin(ph);
          const t1 = tr[k * Nc + n], t2 = ti[k * Nc + n];
          br += t1 * c - t2 * s; bi += t1 * s + t2 * c;
        }
        ar2[k * Nc + l] = br / sNc; ai2[k * Nc + l] = bi / sNc;
      }
    }
    return {re: ar2, im: ai2};
  }

  /**
   * Truncate to the first `keep` delay bins, stack (real, imag), normalise by
   * the sample's own max absolute value. Returns {tensor: Float32Array(2*Nt*keep),
   * scale} — tensor laid out as the model's (2, Nt, keep) input.
   */
  function toModelInput(AD, Nt, Nc, keep) {
    const n = Nt * keep;
    const t = new Float32Array(2 * n);
    for (let k = 0; k < Nt; k++) {
      for (let l = 0; l < keep; l++) {
        t[k * keep + l] = AD.re[k * Nc + l];
        t[n + k * keep + l] = AD.im[k * Nc + l];
      }
    }
    let mx = 0;
    for (let i = 0; i < t.length; i++) { const a = Math.abs(t[i]); if (a > mx) mx = a; }
    const scale = mx + 1e-9;
    for (let i = 0; i < t.length; i++) t[i] /= scale;
    return {tensor: t, scale};
  }

  /** Full generation from physical parameters. */
  function generate(opts) {
    const {numPaths, angularSpreadDeg, rmsDelaySpread, seed,
           Nt = 16, Nc = 32, keep = 16} = opts;
    const r = makeRandoms(seed);
    const L = numPaths;
    const gr = new Float64Array(L), gi = new Float64Array(L);
    const aod = new Float64Array(L), dly = new Float64Array(L);
    const norm = Math.sqrt(2 * L);
    for (let p = 0; p < L; p++) {
      gr[p] = r.normal() / norm;
      gi[p] = r.normal() / norm;
    }
    for (let p = 0; p < L; p++) aod[p] = r.laplace(angularSpreadDeg);
    for (let p = 0; p < L; p++) dly[p] = r.exponential(rmsDelaySpread);

    const H = buildH(gr, gi, aod, dly, Nt, Nc);
    const AD = toAngularDelay(H, Nt, Nc);
    const inp = toModelInput(AD, Nt, Nc, keep);
    return {
      ...inp, H, AD, Nt, Nc, keep,
      paths: Array.from({length: L}, (_, p) => ({
        gain: Math.hypot(gr[p], gi[p]),
        aod_deg: Math.max(-60, Math.min(60, aod[p])),
        delay: Math.max(0, Math.min(Nc - 1, dly[p])),
      })),
    };
  }

  /**
   * Re-run the deterministic pipeline on pinned path parameters and compare
   * against Python's output. This is what makes the port checkable: it removes
   * the RNG from the comparison entirely.
   */
  function verifyAgainstPython(vectors, Nt, Nc, keep) {
    const results = [];
    for (const v of vectors) {
      const H = buildH(v.gains_re, v.gains_im, v.aods_deg, v.delays, Nt, Nc);
      const AD = toAngularDelay(H, Nt, Nc);
      const {tensor, scale} = toModelInput(AD, Nt, Nc, keep);
      let worst = 0;
      for (let i = 0; i < tensor.length; i++) {
        const d = Math.abs(tensor[i] - v.tensor[i]);
        if (d > worst) worst = d;
      }
      results.push({
        num_paths: v.num_paths,
        worst_abs: worst,
        scale_rel: Math.abs(scale - v.scale) / v.scale,
        n: tensor.length,
      });
    }
    return results;
  }

  global.CSIChannel = {generate, buildH, toAngularDelay, toModelInput,
                      verifyAgainstPython, makeRandoms};

})(window);

/* pixelproof's redactor in the browser: the same box growth, width padding and fill as
   pixelproof/redact.py (parity tested by tests/test_js_parity.py), and a check of its own PNG output.
   Images are {w, h, data} with data an RGBA byte array (as canvas ImageData); only RGB is used.
   Nothing here touches the network: the page's CSP has connect-src 'none'. */
(function (root) {
  "use strict";
  var QUANTUM_PER_HEIGHT = 2.0;
  var MAX_GROW = 0.5;
  var LOSSY_MARGIN = 2;
  var FILL = [0, 0, 0];

  function px(img, x, y) {
    var i = (y * img.w + x) * 4;
    return [img.data[i], img.data[i + 1], img.data[i + 2]];
  }

  function clip(b, w, h) {
    var x0 = Math.max(0, b.x), y0 = Math.max(0, b.y);
    var x1 = Math.min(w, b.x + b.w), y1 = Math.min(h, b.y + b.h);
    return { x: x0, y: y0, w: Math.max(0, x1 - x0), h: Math.max(0, y1 - y0) };
  }

  function rowSeg(img, y, xa, xb) { var out = []; for (var x = xa; x < xb; x++) out.push(px(img, x, y)); return out; }
  function colSeg(img, x, ya, yb) { var out = []; for (var y = ya; y < yb; y++) out.push(px(img, x, y)); return out; }

  function ring(img, b) {
    var w = img.w, h = img.h, out = [];
    if (b.y - 1 >= 0) out = out.concat(rowSeg(img, b.y - 1, Math.max(b.x - 1, 0), Math.min(b.x + b.w + 1, w)));
    if (b.y + b.h < h) out = out.concat(rowSeg(img, b.y + b.h, Math.max(b.x - 1, 0), Math.min(b.x + b.w + 1, w)));
    if (b.x - 1 >= 0) out = out.concat(colSeg(img, b.x - 1, b.y, b.y + b.h));
    if (b.x + b.w < w) out = out.concat(colSeg(img, b.x + b.w, b.y, b.y + b.h));
    return out;
  }

  /* the most common colour; ties go to the lexicographically smallest (as numpy.unique + argmax) */
  function background(r) {
    var counts = {}, best = null, bestN = -1;
    r.forEach(function (p) { var k = p.join(","); counts[k] = (counts[k] || 0) + 1; });
    Object.keys(counts).forEach(function (k) {
      var p = k.split(",").map(Number), n = counts[k];
      if (n > bestN || (n === bestN && lexLess(p, best))) { best = p; bestN = n; }
    });
    return best;
  }
  function lexLess(a, b) { for (var i = 0; i < 3; i++) { if (a[i] !== b[i]) return a[i] < b[i]; } return false; }

  function far(p, ref, tol) {
    return Math.abs(p[0] - ref[0]) > tol || Math.abs(p[1] - ref[1]) > tol || Math.abs(p[2] - ref[2]) > tol;
  }

  function ringUniform(img, b, tol) {
    var r = ring(img, b);
    if (!r.length) return true;
    var bg = background(r);
    return r.every(function (p) { return !far(p, bg, tol); });
  }

  function grow(img, b, tol) {
    var w = img.w, h = img.h;
    var limit = Math.max(2, Math.ceil(MAX_GROW * b.h));
    for (var it = 0; it < limit; it++) {
      var r = ring(img, b);
      if (!r.length || ringUniform(img, b, tol)) return b;
      var ref = background(r);
      var bad = function (seg) { return seg.some(function (p) { return far(p, ref, tol); }); };
      var x0 = b.x, y0 = b.y, x1 = b.x + b.w, y1 = b.y + b.h;
      if (y0 > 0 && bad(rowSeg(img, y0 - 1, Math.max(x0 - 1, 0), Math.min(x1 + 1, w)))) y0 -= 1;
      if (y1 < h && bad(rowSeg(img, y1, Math.max(x0 - 1, 0), Math.min(x1 + 1, w)))) y1 += 1;
      if (x0 > 0 && bad(colSeg(img, x0 - 1, y0, y1))) x0 -= 1;
      if (x1 < w && bad(colSeg(img, x1, y0, y1))) x1 += 1;
      var nb = { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
      if (nb.x === b.x && nb.y === b.y && nb.w === b.w && nb.h === b.h) break;
      b = nb;
    }
    return b;
  }

  function roundHalfEven(v) {
    var f = Math.floor(v), d = v - f;
    if (d > 0.5) return f + 1;
    if (d < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
  }

  function padWidth(img, b, quantum, tol) {
    var w = img.w, h = img.h;
    var q = Math.max(1, roundHalfEven(quantum ? quantum : QUANTUM_PER_HEIGHT * b.h));
    var need = Math.ceil(b.w / q) * q - b.w;
    var r = ring(img, b);
    if (need === 0 || !r.length) return { box: b, full: true };
    var bg = background(r);
    var y0 = Math.max(b.y - 1, 0), y1 = Math.min(b.y + b.h + 1, h);
    var clear = function (c) {
      if (c < 0 || c >= w) return true;
      for (var y = y0; y < y1; y++) { if (far(px(img, c, y), bg, tol)) return false; }
      return true;
    };
    var x0 = b.x, x1 = b.x + b.w;
    while (need && x1 < w && clear(x1) && clear(x1 + 1)) { x1 += 1; need -= 1; }
    while (need && x0 > 0 && clear(x0 - 1) && clear(x0 - 2)) { x0 -= 1; need -= 1; }
    return { box: { x: x0, y: b.y, w: x1 - x0, h: b.h }, full: need === 0 };
  }

  function place(img, boxes, quantum, tol) {
    tol = tol || 0;
    return boxes.map(function (b0) {
      var g = grow(img, clip(b0, img.w, img.h), tol);
      if (tol > 0) {  /* lossy source: faint anti-aliased ink within tol of the background sits 1-2 px out */
        g = clip({ x: g.x - LOSSY_MARGIN, y: g.y - LOSSY_MARGIN, w: g.w + 2 * LOSSY_MARGIN, h: g.h + 2 * LOSSY_MARGIN }, img.w, img.h);
      }
      var p = padWidth(img, g, quantum, tol);
      return { box: p.box, inkCleared: ringUniform(img, p.box, tol), widthPadded: p.full };
    });
  }

  function fill(img, boxes, color) {
    color = color || FILL;
    var out = { w: img.w, h: img.h, data: new Uint8ClampedArray(img.data) };
    boxes.forEach(function (b) {
      for (var y = b.y; y < b.y + b.h; y++) {
        for (var x = b.x; x < b.x + b.w; x++) {
          var i = (y * img.w + x) * 4;
          out.data[i] = color[0]; out.data[i + 1] = color[1]; out.data[i + 2] = color[2]; out.data[i + 3] = 255;
        }
      }
    });
    return out;
  }

  /* PNG chunk names, in order (the bytes the page is about to hand the user) */
  function pngChunks(bytes) {
    var sig = [137, 80, 78, 71, 13, 10, 26, 10];
    for (var i = 0; i < 8; i++) { if (bytes[i] !== sig[i]) throw new Error("not a PNG"); }
    var names = [], p = 8;
    while (p + 8 <= bytes.length) {
      var n = ((bytes[p] << 24) >>> 0) + (bytes[p + 1] << 16) + (bytes[p + 2] << 8) + bytes[p + 3];
      var name = String.fromCharCode(bytes[p + 4], bytes[p + 5], bytes[p + 6], bytes[p + 7]);
      names.push(name);
      p += 12 + n;
      if (name === "IEND") break;
    }
    if (p < bytes.length) names.push("<trailing bytes>");
    return names;
  }

  var ALLOWED = { IHDR: 1, PLTE: 1, tRNS: 1, IDAT: 1, IEND: 1 };

  /* the checks of pixelproof verify that apply to the page's own output */
  function verifyOwn(bytes, decoded, boxes, tol) {
    tol = tol || 0;
    var problems = [];
    pngChunks(bytes).forEach(function (n) { if (!ALLOWED[n]) problems.push("PNG chunk " + n); });
    boxes.forEach(function (b) {
      var first = px(decoded, b.x, b.y), solid = true;
      for (var y = b.y; y < b.y + b.h && solid; y++) {
        for (var x = b.x; x < b.x + b.w; x++) { if (far(px(decoded, x, y), first, 0)) { solid = false; break; } }
      }
      if (!solid) problems.push("box at " + b.x + "," + b.y + " is not one solid colour");
      if (!ringUniform(decoded, b, tol)) problems.push("ink touches the box at " + b.x + "," + b.y);
    });
    return { ok: problems.length === 0, problems: problems };
  }

  var api = { place: place, fill: fill, grow: grow, padWidth: padWidth, ringUniform: ringUniform,
              background: background, pngChunks: pngChunks, verifyOwn: verifyOwn, clip: clip };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PixelproofRedact = api;
})(typeof window !== "undefined" ? window : this);

/* The browser redactor page. The image never leaves the browser: it is drawn on a canvas, boxed, filled,
   encoded as a PNG by the canvas (which writes pixel data only), checked, and offered as a download. */
(function () {
  "use strict";
  var E = window.PixelproofRedact;
  var $ = function (id) { return document.getElementById(id); };
  var canvas, ctx, img = null, boxes = [], drag = null, isJpeg = false, outUrl = null, srcName = "image";

  function status(html) { $("report").innerHTML = html; }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }

  function draw() {
    if (!img) return;
    ctx.putImageData(new ImageData(new Uint8ClampedArray(img.data), img.w, img.h), 0, 0);
    ctx.save();
    ctx.lineWidth = Math.max(1, Math.round(img.w / 600));
    ctx.strokeStyle = "#e4572e";
    ctx.fillStyle = "rgba(228,87,46,0.18)";
    boxes.concat(drag && drag.box ? [drag.box] : []).forEach(function (b) {
      ctx.fillRect(b.x, b.y, b.w, b.h);
      ctx.strokeRect(b.x + 0.5, b.y + 0.5, b.w - 1, b.h - 1);
    });
    ctx.restore();
    var list = $("boxes");
    list.innerHTML = boxes.map(function (b, i) {
      return "<li>Box " + (i + 1) + ": x " + b.x + ", y " + b.y + ", " + b.w + " &times; " + b.h + " px</li>";
    }).join("");
    $("redact").disabled = boxes.length === 0;
    $("undo").disabled = boxes.length === 0;
  }

  function point(ev) {
    var r = canvas.getBoundingClientRect();
    var x = (ev.clientX - r.left) * canvas.width / r.width;
    var y = (ev.clientY - r.top) * canvas.height / r.height;
    return { x: Math.max(0, Math.min(canvas.width, Math.round(x))), y: Math.max(0, Math.min(canvas.height, Math.round(y))) };
  }

  function load(file) {
    if (!file) return;
    srcName = file.name.replace(/\.[^.]+$/, "") || "image";
    isJpeg = /jpe?g$/i.test(file.type) || /\.jpe?g$/i.test(file.name);
    createImageBitmap(file).then(function (bmp) {
      canvas.width = bmp.width;
      canvas.height = bmp.height;
      ctx.fillStyle = "#ffffff";  // transparency is flattened onto white, as the CLI does
      ctx.fillRect(0, 0, bmp.width, bmp.height);
      ctx.drawImage(bmp, 0, 0);
      var d = ctx.getImageData(0, 0, bmp.width, bmp.height);
      img = { w: d.width, h: d.height, data: d.data };
      boxes = [];
      if (outUrl) { URL.revokeObjectURL(outUrl); outUrl = null; }
      $("download").hidden = true;
      $("editor").hidden = false;
      status("Loaded " + esc(file.name) + " (" + img.w + " &times; " + img.h + " px). Drag over each secret to box it.");
      draw();
    }).catch(function () { status('<span class="bad">This file could not be read as an image.</span>'); });
  }

  function redact() {
    var tol = isJpeg ? 24 : 0;
    var placed = E.place(img, boxes, null, tol);
    var used = placed.map(function (p) { return p.box; });
    var out = E.fill(img, used, [0, 0, 0]);
    var c = document.createElement("canvas");
    c.width = out.w; c.height = out.h;
    var cx = c.getContext("2d");
    cx.putImageData(new ImageData(out.data, out.w, out.h), 0, 0);
    c.toBlob(function (blob) {
      blob.arrayBuffer().then(function (buf) {
        var bytes = new Uint8Array(buf);
        return createImageBitmap(blob).then(function (bmp) {
          var v = document.createElement("canvas");
          v.width = bmp.width; v.height = bmp.height;
          var vx = v.getContext("2d");
          vx.drawImage(bmp, 0, 0);
          var d = vx.getImageData(0, 0, bmp.width, bmp.height);
          var check = E.verifyOwn(bytes, { w: d.width, h: d.height, data: d.data }, used, tol);
          var lines = placed.map(function (p, i) {
            var notes = [];
            if (!p.inkCleared) notes.push("ink continues past the growth limit: draw a larger box");
            if (!p.widthPadded) notes.push("width not padded: other text follows on the line, so its position shows the width anyway");
            return "Box " + (i + 1) + ": " + p.box.w + " &times; " + p.box.h + " px" + (notes.length ? " (" + notes.join("; ") + ")" : "");
          });
          lines.push(check.ok ? '<span class="ok">Verified: PNG chunks IHDR/IDAT/IEND only, every box one solid colour, no ink at its edge.</span>'
                              : '<span class="bad">Not safe:</span> ' + check.problems.map(esc).join("; "));
          status(lines.join("\n"));
          img = out;
          boxes = [];
          draw();
          if (outUrl) URL.revokeObjectURL(outUrl);
          outUrl = URL.createObjectURL(blob);
          var a = $("download");
          a.href = outUrl;
          a.download = srcName + "-redacted.png";
          a.hidden = !check.ok;
        });
      });
    }, "image/png");
  }

  document.addEventListener("DOMContentLoaded", function () {
    canvas = $("canvas");
    ctx = canvas.getContext("2d", { willReadFrequently: true });
    $("file").addEventListener("change", function (e) { load(e.target.files[0]); });
    var drop = $("drop");
    if (drop) {
      ["dragenter", "dragover"].forEach(function (t) {
        drop.addEventListener(t, function (e) { e.preventDefault(); drop.classList.add("over"); });
      });
      ["dragleave", "drop"].forEach(function (t) {
        drop.addEventListener(t, function (e) { e.preventDefault(); drop.classList.remove("over"); });
      });
      drop.addEventListener("drop", function (e) {
        if (e.dataTransfer && e.dataTransfer.files.length) load(e.dataTransfer.files[0]);
      });
    }
    canvas.addEventListener("pointerdown", function (e) {
      if (!img) return;
      canvas.setPointerCapture(e.pointerId);
      var p = point(e);
      drag = { x0: p.x, y0: p.y, box: null };
    });
    canvas.addEventListener("pointermove", function (e) {
      if (!drag) return;
      var p = point(e);
      drag.box = { x: Math.min(drag.x0, p.x), y: Math.min(drag.y0, p.y), w: Math.abs(p.x - drag.x0), h: Math.abs(p.y - drag.y0) };
      draw();
    });
    canvas.addEventListener("pointerup", function () {
      if (drag && drag.box && drag.box.w >= 2 && drag.box.h >= 2) boxes.push(drag.box);
      drag = null;
      draw();
    });
    $("undo").addEventListener("click", function () { boxes.pop(); draw(); });
    $("redact").addEventListener("click", redact);
  });
})();

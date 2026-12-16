// An orthographic height field. Each column represents one bit, not a token.
(() => {
  const stage = document.querySelector('.share-lab');
  const canvases = [...stage.querySelectorAll('canvas')];
  const contexts = canvases.map(canvas => canvas.getContext('2d'));
  if (!window.crypto?.getRandomValues || contexts.some(ctx => !ctx)) return;

  const css = getComputedStyle(stage);
  const color = name => css.getPropertyValue(`--${name}`).trim();
  const paper = color('bg'), ink = color('ink'), clay = color('brown');
  const sage = color('green'), dark = color('green-strong'), light = color('green-soft');
  const edge = color('brown-strong'), white = color('surface');
  const tilt = stage.querySelector('input');
  const readout = stage.querySelector('output');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const size = 15;
  const secret = [
    '000000000000000', '000001111100000', '000011111110000',
    '000110000011000', '000110000011000', '000110000011000',
    '001111111111100', '001111111111100', '001111000111100',
    '001111000111100', '001111101111100', '001111101111100',
    '001111111111100', '000111111111000', '000000000000000',
  ].join('');
  const boards = contexts.map(() => new Uint8Array(size * size));
  const [a, b, sum] = boards;
  let selected = 7 * size + 4;
  let frame;

  function describe() {
    const row = 1 + Math.floor(selected / size), column = 1 + selected % size;
    readout.textContent = `Row ${row}, column ${column}:  (${a[selected]} + ${b[selected]}) mod 2 = ${sum[selected]}`;
  }

  // Project world (column, row, height) into each square viewport. A fixed
  // azimuth keeps the back-to-front drawing order valid at every elevation.
  const yaw = 0.32;
  const dx = 13 * Math.cos(yaw), dy = 13 * Math.sin(yaw);
  function draw(progress = 1) {
    const pitch = Number(tilt.value) * Math.PI / 180;
    const sy = Math.sin(pitch), sz = 13 * Math.cos(pitch);
    contexts.forEach((ctx, n) => {
      ctx.setTransform(2, 0, 0, 2, 300, 310);
      ctx.clearRect(-150, -155, 300, 300);
      function point(x, y, z) {
        return [dx * x - dy * y, (dy * x + dx * y) * sy - z * sz];
      }
      function box(x, y, side, height, top, right, front) {
        const [u, v] = point(x, y, height);
        const w = dx * side, d = dy * side, h = sz * height;
        ctx.setTransform(2 * w, 2 * d * sy, -2 * d, 2 * w * sy, 300 + 2 * u, 310 + 2 * v);
        ctx.fillStyle = top;
        ctx.fillRect(0, 0, 1, 1);
        if (h < 0.01) return;
        ctx.setTransform(2 * w, 2 * d * sy, 0, 2 * h, 300 + 2 * (u - d), 310 + 2 * (v + w * sy));
        ctx.fillStyle = front;
        ctx.fillRect(0, 0, 1, 1);
        ctx.setTransform(-2 * d, 2 * w * sy, 0, 2 * h, 300 + 2 * (u + w), 310 + 2 * (v + d * sy));
        ctx.fillStyle = right;
        ctx.fillRect(0, 0, 1, 1);
      }
      ctx.save();
      ctx.shadowColor = ink + '38';
      ctx.shadowOffsetY = 15;
      ctx.shadowBlur = 22;
      box(-7.8, -7.8, 15.6, 0, clay, edge, ink);
      ctx.restore();
      box(-7.8, -7.8, 15.6, .48, clay, ink, edge);
      for (let i = 0; i < sum.length; i++) {
        const col = i % size, row = Math.floor(i / size);
        const bit = boards[n][i];
        const phase = n === 2 ? .46 : 0;
        const t = Math.min(1, Math.max(0, (progress - phase - (row + col) / 100) / .26));
        const height = .62 + bit * (1 - (1 - t) ** 3) * 1.16;
        const top = i === selected ? ink : bit ? (n === 2 ? dark : sage) : paper;
        box(col - 7.47, row - 7.47, .94, height, top, bit ? ink : edge, bit ? dark : clay);
        if (i === selected) box(col - 7.26, row - 7.26, .52, height + .02, bit ? light : white, ink, ink);
      }
    });
  }

  function shuffle(animate) {
    crypto.getRandomValues(a);
    for (let i = 0; i < a.length; i++) {
      a[i] &= 1;
      b[i] = Number(secret[i]) ^ a[i];
      sum[i] = (a[i] + b[i]) % 2;
    }
    describe();
    cancelAnimationFrame(frame);
    if (!animate || reduced.matches) return draw();
    const start = performance.now();
    function step(now) {
      const progress = Math.min(1, (now - start) / 790);
      draw(progress);
      if (progress < 1) frame = requestAnimationFrame(step);
    }
    frame = requestAnimationFrame(step);
  }

  function select(index) {
    selected = index;
    cancelAnimationFrame(frame);
    describe();
    draw();
  }
  canvases.forEach((canvas, n) => {
    canvas.addEventListener('click', event => {
      const bounds = canvas.getBoundingClientRect();
      const u = (event.clientX - bounds.left) * 300 / bounds.width - 150;
      const v = (event.clientY - bounds.top) * 300 / bounds.height - 155;
      const pitch = Number(tilt.value) * Math.PI / 180;
      // Hit-test from the front. High columns can obscure their neighbours.
      for (const bit of [1, 0]) {
        const depth = (v + (.62 + bit * 1.16) * 13 * Math.cos(pitch)) / Math.sin(pitch);
        const x = Math.floor((dx * u + dy * depth) / 169 + 7.5);
        const y = Math.floor((dx * depth - dy * u) / 169 + 7.5);
        if (x >= 0 && x < size && y >= 0 && y < size && boards[n][y * size + x] === bit) {
          select(y * size + x);
          return;
        }
      }
    });
    canvas.addEventListener('keydown', event => {
      const delta = {ArrowLeft: -1, ArrowRight: 1, ArrowUp: -size, ArrowDown: size}[event.key];
      if (!delta) return;
      event.preventDefault();
      select(Math.max(0, Math.min(sum.length - 1, selected + delta)));
    });
  });
  stage.querySelector('button').addEventListener('click', () => shuffle(true));
  tilt.addEventListener('input', () => select(selected));
  shuffle(false);
  stage.querySelector('.share-live').hidden = false;
  stage.querySelector('img').hidden = true;
})();

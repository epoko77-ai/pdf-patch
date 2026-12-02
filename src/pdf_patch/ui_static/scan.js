// Scan/image-only PDF inline editor, hit-testing, regional OCR bounding,
// live progress display, and background cancellable OCR preloading.
// Zero external imports so it works standalone in both desktop and browser builds.

const DEFAULT_LINE_HEIGHT = 13;
const MIN_LINE_HEIGHT = 8;
const MAX_LINE_HEIGHT = 36;
const BLANK_WIDTH_PT = 220;
const INK_CHECK_RADIUS_PT = 6;
const MISS_CHECK_RADIUS_PT = 2;
const MIN_READ_HALF_W = 100;
const MIN_READ_HALF_H = 65;
const SLAB_READ_HALF_H = 55;
const GIANT_SLAB_READ_HALF_H = 95;
const MAX_SINGLE_READ_W = 200;
const MAX_SINGLE_READ_H = 130;
const MAX_SLAB_READ_H = 110;
const MAX_GIANT_SLAB_READ_H = 195;
const MAX_VERTICAL_READ_H = 220;
const MAX_MULTI_READ_W = 420;
const MAX_MULTI_READ_H = 180;
const FALLBACK_SAFE_HALF_W = 18;
const FALLBACK_SAFE_HALF_H = 10;
const STALL_TIMEOUT_MS = 8000;
const MAX_OCR_WAIT_MS = 60000;

export function bounds(rects) {
  return [
    Math.min(...rects.map(r => r[0])),
    Math.min(...rects.map(r => r[1])),
    Math.max(...rects.map(r => r[2])),
    Math.max(...rects.map(r => r[3])),
  ];
}

export function rectDistance([x0, y0, x1, y1], [px, py]) {
  return Math.hypot(Math.max(x0 - px, px - x1, 0), Math.max(y0 - py, py - y1, 0));
}

export function clipRect([x0, y0, x1, y1], [w, h]) {
  const cx0 = Math.max(0, Math.min(w, x0));
  const cy0 = Math.max(0, Math.min(h, y0));
  const cx1 = Math.max(0, Math.min(w, x1));
  const cy1 = Math.max(0, Math.min(h, y1));
  return [Math.min(cx0, cx1), Math.min(cy0, cy1), Math.max(cx0, cx1), Math.max(cy0, cy1)];
}

function rectsIntersect(a, b) {
  return a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
}

function rankBlankLine(at, pool) {
  const dx = r => Math.max(0, r[0] - at[0], at[0] - r[2]);
  const dy = r => Math.abs((r[1] + r[3]) / 2 - at[1]);
  const distance = r => dx(r) ** 2 + 4 * dy(r) ** 2;
  const lines = [];
  for (const { rect } of [...pool].sort((a, b) => a.rect[0] - b.rect[0])) {
    const line = lines.find(({ extent }) => {
      const h = Math.min(extent[3] - extent[1], rect[3] - rect[1]);
      return Math.abs(extent[1] + extent[3] - rect[1] - rect[3]) <= 0.8 * h && rect[0] - extent[2] <= 2 * h;
    });
    if (line) {
      line.extent = bounds([line.extent, rect]);
      line.words.push(rect);
    } else {
      lines.push({ extent: rect, words: [rect] });
    }
  }
  const column = lines.filter(({ extent: r }) => {
    const h = r[3] - r[1];
    return dx(r) <= h || (dx(r) <= 3 * h && dy(r) <= h);
  });
  const line = (column.length ? column : lines).reduce((a, b) => distance(a.extent) <= distance(b.extent) ? a : b);
  const best = line.words.reduce((a, b) => distance(a) <= distance(b) ? a : b);
  return { line, best, dist: distance(line.extent), inColumn: column.length > 0 };
}

function sourceWord(at, words) {
  const body = (words || []).filter(({rect: [l, t, r, b]}) => b-t >= 4 && b-t <= 36 && r-l >= .25*(b-t));
  if (!body.length) return null;
  const { best } = rankBlankLine(at, body);
  return body.find(w => w.rect === best);
}

// Work on the displayed page raster, whose axes already include crop and rotation.
// Limit the first pass to the click's neighbourhood. For an empty margin or a
// sparse cover, search a bounded overview for a line elsewhere in the column.
export function pixelBlankReference(sheet, size, at) {
  const img = sheet?.querySelector?.("img");
  if (!img?.complete || !img.naturalWidth || !img.naturalHeight) return null;
  const sx = img.naturalWidth / size[0], sy = img.naturalHeight / size[1];
  function sample(box, limit, point = at) {
    const left = Math.max(0, Math.floor(box[0]*sx)), top = Math.max(0, Math.floor(box[1]*sy));
    const width = Math.min(img.naturalWidth, Math.ceil(box[2]*sx)) - left;
    const height = Math.min(img.naturalHeight, Math.ceil(box[3]*sy)) - top;
    const scale = Math.min(1, limit/Math.max(width, height));
    const w = Math.max(1, Math.round(width*scale)), h = Math.max(1, Math.round(height*scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext?.("2d", {willReadFrequently: true});
    if (!ctx || width <= 0 || height <= 0) return null;
    // Sample source pixels, including their original pigment. Browser
    // resampling filters can otherwise lighten or merge one-pixel stems.
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(img, left, top, width, height, 0, 0, w, h);
    const rgba = ctx.getImageData(0, 0, w, h).data;
    const pointsX = width / (sx*w), pointsY = height / (sy*h);
    const words = pixelRuns(rgba, w, h, pointsX, pointsY);
    for (const word of words) {
      word.rect = word.rect.map((v,i) => i % 2 ? top/sy + v*pointsY : left/sx + v*pointsX);
      word.baseline = top/sy + word.baseline*pointsY;
      word.capHeight *= pointsY;
      word.xHeight *= pointsY;
      word.stroke *= pointsX;
    }
    const complete = words.filter(({rect: r}) =>
      (left === 0 || r[0] > left/sx+.5) && (top === 0 || r[1] > top/sy+.5) &&
      (left+width === img.naturalWidth || r[2] < (left+width)/sx-.5) &&
      (top+height === img.naturalHeight || r[3] < (top+height)/sy-.5));
    const pick = sourceWord(point, complete);
    if (!pick) return null;
    // Other words on the baseline suppress one descender or a damaged letter.
    const sameRow = words.filter(word => word !== pick &&
      Math.abs(word.baseline-pick.baseline) <= .18*pick.capHeight &&
      Math.abs(word.capHeight-pick.capHeight) <= .25*pick.capHeight &&
      Math.max(0, word.rect[0]-pick.rect[2], pick.rect[0]-word.rect[2]) <= 3*pick.capHeight);
    pick.baseline = quantile([pick, ...sameRow].map(word => word.baseline), .5);
    const column = complete.filter(word =>
      Math.max(0, pick.rect[0]-word.rect[2], word.rect[0]-pick.rect[2]) < pick.capHeight &&
      Math.abs(word.capHeight-pick.capHeight) < .25*pick.capHeight);
    const rows = [];
    for (const y of column.map(word => word.baseline).sort((a,b) => a-b))
      if (!rows.length || y-rows.at(-1) > .45*pick.capHeight) rows.push(y);
    const steps = rows.slice(1).map((y,i) => y-rows[i]).filter(d => d>pick.capHeight && d<4*pick.capHeight);
    if (steps.length >= 2) {
      const pitch = quantile(steps, .5);
      if (steps.filter(d => Math.abs(d-pitch)<.12*pitch).length >= 2) {
        const dy = at[1]-(pick.rect[1]+pick.rect[3])/2;
        const shift = Math.round(dy/pitch)*pitch-dy;
        if (Math.abs(shift) <= Math.min(1., .08*pick.capHeight)) pick.gridShift = shift;
      }
    }
    return pick;
  }
  try {
    const local = sample([at[0]-150, at[1]-110, at[0]+150, at[1]+110], 600);
    if (local && (rectDistance(local.rect, at) <= 3*local.capHeight ||
        (local.rect[0]-local.capHeight <= at[0] && at[0] <= local.rect[2]+local.capHeight))) return local;
    const overview = sample([0, 0, ...size], 880);
    if (!overview || (local && rectsIntersect(local.rect, overview.rect))) return local || overview;
    if (local && sourceWord(at, [local, overview]) === local) return local;
    const [l,t,r,b] = overview.rect;
    return sample([l-12, t-12, r+12, b+12], 600, [(l+r)/2,(t+b)/2]) || overview;
  } catch { return null; }
}

function quantile(values, fraction) {
  return values.sort((a,b) => a-b)[Math.round((values.length-1)*fraction)];
}

function pixelRuns(rgba, w, h, px, py) {
  // Estimate the local paper in tiles. Its most frequent brightness works on
  // shaded cells and reverse type as well as on ordinary white scans.
  const lum = new Uint8Array(w*h), mask = new Uint8Array(w*h), contrast = new Uint8Array(w*h);
  for (let i=0; i<lum.length; i++)
    lum[i] = (77*rgba[4*i] + 150*rgba[4*i+1] + 29*rgba[4*i+2]) >> 8;
  const tile = 32, histogram = new Uint16Array(32);
  for (let y=0; y<h; y+=tile) for (let x=0; x<w; x+=tile) {
    histogram.fill(0);
    const right = Math.min(w,x+tile), bottom = Math.min(h,y+tile);
    for (let j=y; j<bottom; j++) for (let i=x; i<right; i++) histogram[lum[j*w+i]>>3]++;
    const peak = Math.max(...histogram);
    if (peak < .18*(right-x)*(bottom-y)) continue;
    const paper = 8*histogram.indexOf(peak) + 4;
    for (let j=y; j<bottom; j++) for (let i=x; i<right; i++) {
      const k = j*w+i;
      contrast[k] = Math.abs(lum[k]-paper);
      mask[k] = contrast[k] >= 40 ? 1 : 0;
    }
  }
  // Suppress long thin rules before they can join otherwise separate letters.
  for (const vertical of [false, true]) {
    const lines = vertical ? w : h, length = vertical ? h : w, step = vertical ? w : 1;
    const threshold = Math.ceil(40 / (vertical ? py : px));
    for (let i=0; i<lines; i++) {
      const start = vertical ? i : i*w;
      let run = 0;
      for (let j=0; j<=length; j++) {
        if (j<length && mask[start+j*step]) { run++; continue; }
        if (run>=threshold) for (let t=j-run; t<j; t++) mask[start+t*step]=0;
        run=0;
      }
    }
  }
  const queue = new Int32Array(w * h);
  const components = [];
  for (let k = 0; k < mask.length; k++) {
    if (mask[k] !== 1) continue;
    mask[k] = 2;
    queue[0] = k;
    let count = 1, l = w, r = 0, t = h, b = 0, core = k, perimeter = 0;
    for (let n = 0; n < count; n++) {
      const p = queue[n], x = p % w, y = (p - x) / w;
      l = Math.min(l, x);
      r = Math.max(r, x + 1);
      t = Math.min(t, y);
      b = Math.max(b, y + 1);
      if (contrast[p] > contrast[core]) core = p;
      if (x === 0 || !mask[p-1]) perimeter++;
      if (x+1 === w || !mask[p+1]) perimeter++;
      if (y === 0 || !mask[p-w]) perimeter++;
      if (y+1 === h || !mask[p+w]) perimeter++;
      for (let j = Math.max(0, y-1); j <= Math.min(h-1, y+1); j++) {
        for (let i = Math.max(0, x-1); i <= Math.min(w-1, x+1); i++) {
          const neighbor = j*w + i;
          if (mask[neighbor] !== 1) continue;
          queue[count++] = neighbor;
          mask[neighbor] = 2;
        }
      }
    }
    const height=b-t, width=r-l;
    if (count<3 || height*py<2 || height*py>36 || width*px>75 ||
        width>6*height || height>11*width || count < .08*width*height) continue;
    const color=Array.from(rgba.subarray(4*core,4*core+3));
    const stroke=2*count/Math.max(1,perimeter);
    components.push({l,r,t,b,height,color,stroke,contrast:contrast[core]});
    if (components.length>5000) return [];
  }
  const runs = [];
  for (const c of components.sort((a, b) => a.l-b.l || a.t-b.t)) {
    let best, bestDistance = Infinity;
    for (let i = runs.length - 1; i >= 0; i--) {
      const run = runs[i], gap = c.l-run.r, height = Math.max(c.height, run.height);
      const baselineDistance = Math.abs(c.b-run.base);
      const overlap = Math.min(c.b, run.b) - Math.max(c.t, run.t);
      if (gap > Math.max(2, .30*height) || gap < -height || baselineDistance > .4*height ||
          overlap < .4*Math.min(c.height, run.height)) continue;
      const distance = baselineDistance + Math.abs(gap)*.2;
      if (distance < bestDistance) {
        best = run;
        bestDistance = distance;
      }
    }
    if (!best) {
      runs.push({...c, base: c.b, chars: [c]});
      continue;
    }
    best.chars.push(c);
    best.r = Math.max(best.r, c.r);
    best.t = Math.min(best.t, c.t);
    best.b = Math.max(best.b, c.b);
    if (c.height >= best.height) {
      best.height = c.height;
      best.base = c.b;
    }
  }
  return runs.filter(run => {
    const bodies = run.chars.filter(c => c.height>=.55*run.height && c.contrast >= 45 &&
      c.stroke/c.height < .35 && c.r-c.l < 3*c.height);
    return bodies.length >= 2 && run.height*py >= 4 && run.r-run.l >= .7*run.height;
  })
    .map(run => {
      const chars=run.chars.filter(c => c.height>=.45*run.height);
      const heights=chars.map(c => c.height), pad=Math.min(1.5/py, .1*run.height);
      return {rect:[Math.max(0,run.l-pad), Math.max(0,run.t-pad), Math.min(w,run.r+pad), Math.min(h,run.b+pad)],
        baseline:quantile(chars.map(c => c.b),.5), capHeight:quantile(heights,.85), xHeight:quantile(heights,.35),
        stroke:quantile(chars.map(c => c.stroke),.5), color:[0,1,2].map(i => quantile(chars.map(c => c.color[i]),.5))};
    });
}

function blankSource(at, context, hits) {
  if (!context) {
    const under = (hits || []).filter(w => !w.outline && rectDistance(w.rect, at) === 0);
    if (under.length) return sourceWord(at, under);
  }
  const raw = sourceWord(at, context?.layer);
  const ink = sourceWord(at, context?.ink);
  const optical = sourceWord(at, context?.words);
  if (raw && (!ink || rectsIntersect(ink.rect, raw.rect) || !optical)) {
    const area = r => Math.max(0, Math.min(r[2], raw.rect[2])-Math.max(r[0], raw.rect[0])) *
      Math.max(0, Math.min(r[3], raw.rect[3])-Math.max(r[1], raw.rect[1]));
    return (hits || []).filter(w => w.text === raw.text && area(w.rect) > 0)
      .sort((a, b) => area(b.rect)-area(a.rect))[0] || raw;
  }
  return optical || sourceWord(at, (hits || []).filter(w => w.text)) || ink ||
    sourceWord(at, (hits || []).filter(w => !w.outline));
}

/**
 * Estimate the reference line height (in PDF points) at a blank click `at`
 * using the same same-column preference and partial-layer fallback as
 * `ui.blank_scan_words` + `ui.blank_reference`.
 */
export function blankLineHeight(at, words) {
  const horizontal = [];
  const plausible = [];
  for (const w of words || []) {
    if (!w?.rect || w.rect.length !== 4) continue;
    const bw = w.rect[2] - w.rect[0];
    const bh = w.rect[3] - w.rect[1];
    if (bh >= 4 && bh <= MAX_LINE_HEIGHT) {
      plausible.push(bh);
      if (bw >= bh * 0.25) horizontal.push(w);
    }
  }
  if (!horizontal.length) {
    if (!plausible.length) return DEFAULT_LINE_HEIGHT;
    plausible.sort((a, b) => a - b);
    return plausible[Math.floor(plausible.length / 2)];
  }
  const pickLine = pool => rankBlankLine(at, pool);
  // Compute vertical clear-paper half-span above/below the click start so unread
  // fragment expansion never collides with adjacent horizontal lines on tight forms.
  const clearFloorH = () => {
    let minHalf = 24 * 0.65;
    for (const w of words || []) {
      if (!w?.rect || w.rect.length !== 4) continue;
      const [wx0, wy0, wx1, wy1] = w.rect;
      if (wx1 < at[0] - 2 || wx0 > at[0] + 72) continue;
      if (wy1 <= at[1] - 1) minHalf = Math.min(minHalf, at[1] - wy1 - 1);
      else if (wy0 >= at[1] + 1) minHalf = Math.min(minHalf, wy0 - at[1] - 1);
    }
    return Math.max(0, minHalf / 0.65);
  };
  const readable = horizontal.filter(w => w.text);
  const atClick = horizontal.filter(w => rectDistance(w.rect, at) === 0);
  // Ignore tiny < 6.5 pt unread ink specks (e.g. cover marks/rules) when larger unread print runs exist.
  const bodyUnread = horizontal.filter(w => !w.text && (w.rect[3] - w.rect[1]) >= 6.5);
  if (atClick.length) {
    const pick = pickLine(atClick);
    return pick.best[3] - pick.best[1];
  }
  if (readable.length) {
    const readPick = pickLine(readable);
    const readH = readPick.best[3] - readPick.best[1];
    // Mirror ui.blank_scan_words: on a partial hidden text layer (e.g. kr-ia-04),
    // when a closer unread printed line exists that does not intersect the text-layer
    // match, grow to at least that unread line's height so the editor never caps OCR text.
    if (bodyUnread.length) {
      const unreadPick = pickLine(bodyUnread);
      const intersectsRead = rectsIntersect(unreadPick.best, readPick.best) ||
        readable.some(w => rectsIntersect(unreadPick.best, w.rect));
      if (!intersectsRead && ((unreadPick.inColumn && !readPick.inColumn) || unreadPick.dist < readPick.dist)) {
        const unreadH = Math.max(
          unreadPick.best[3] - unreadPick.best[1],
          unreadPick.line.extent[3] - unreadPick.line.extent[1],
        );
        return Math.max(readH, unreadH, clearFloorH());
      }
    }
    // In wide-open margins where a small readable word has a drifted taller layer box
    // (e.g. ia-book-06), allow at least 15 pt line room when vertically clear of other words.
    if (readH < 15) {
      return Math.max(readH, Math.min(15, clearFloorH()));
    }
    return readH;
  }
  // Un-OCR'd _ink_words fragments can split tall headings into 8-10 pt pieces;
  // expand into clear vertical space (up to 24 pt line height) so the editor
  // never caps the reference style once OCR resolves the real heading.
  const unreadPick = pickLine(bodyUnread.length ? bodyUnread : horizontal);
  return Math.max(
    unreadPick.best[3] - unreadPick.best[1],
    unreadPick.line.extent[3] - unreadPick.line.extent[1],
    clearFloorH(),
  );
}

/**
 * Size and position a blank-space inline editor from the clicked point and the
 * nearest horizontal printed line's height, keeping vertical centering symmetric
 * even near the top/bottom margins of a page.
 */
export function blankRect(at, words, size, measuredHeight) {
  const [pageW, pageH] = size;
  const lineH = measuredHeight ?? blankLineHeight(at, words);
  const h = Math.min(MAX_LINE_HEIGHT, Math.max(MIN_LINE_HEIGHT, lineH));
  const availHalf = Math.max(0, Math.min(at[1], pageH - at[1]));
  const halfH = Math.min(h * 0.65, availHalf);
  let y0 = at[1] - halfH;
  let y1 = at[1] + halfH;
  if (y1 - y0 < MIN_LINE_HEIGHT) {
    const clampedH = Math.min(MIN_LINE_HEIGHT, pageH);
    y0 = Math.max(0, Math.min(pageH - clampedH, at[1] - clampedH / 2));
    y1 = Math.min(pageH, y0 + clampedH);
  }
  const x0 = Math.max(0, Math.min(Math.max(0, pageW - 1), at[0]));
  const x1 = Math.min(pageW, x0 + BLANK_WIDTH_PT);
  return [x0, y0, Math.max(x0 + 1, x1), y1];
}

/**
 * Override app.css's generic input minimum height/padding on blank editors so
 * the rendered DOM box matches blankRect() without downward drift.
 */
export function styleBlankInput(input, rect, sheetHeight, pageHeight) {
  const fontPx = (rect[3] - rect[1]) * sheetHeight / Math.max(1, pageHeight) * 0.85;
  Object.assign(input.style, {
    minHeight: "0",
    minWidth: "0",
    padding: "0 2px",
    margin: "0",
    boxSizing: "border-box",
    lineHeight: "1",
    fontSize: Math.max(10, fontPx) + "px",
  });
}

/**
 * Un-OCR'd ink bounding runs from _ink_words (or oversized stylized display OCR
 * boxes) can span empty paper along a rule or margin. Verify local ink around
 * the click point before treating the click as printed text.
 */
export function needsInkVerification(first, scan, end) {
  if (!scan || !first || first.native || end) return false;
  if (first.text === null) return true;
  if (String(first.line || "").startsWith("text-")) return false;
  if (first.rect && first.rect.length === 4) {
    const bw = first.rect[2] - first.rect[0];
    const bh = first.rect[3] - first.rect[1];
    if (bh > 36 || bw > 180) return true;
  }
  return false;
}

/**
 * Compute a bounded regional OCR crop around `at`. Guarantees minimum local
 * context for tiny single-glyph fragments (e.g. 'i' inside 'going') and
 * vertical/multi-column merged slabs while capping the crop dimensions so warm
 * regional OCR stays fast (< 2 s) and localized.
 */
export function cappedReadRect(at, rect, contextRects, size, { whole = false, end = null } = {}) {
  const all = [rect, ...(contextRects || [])].filter(r => r && r.length === 4);
  const union = bounds(all.length ? all : [[at[0] - 10, at[1] - 10, at[0] + 10, at[1] + 10]]);
  if (whole || end) {
    let x0 = union[0] - 6, y0 = union[1] - 4, x1 = union[2] + 6, y1 = union[3] + 4;
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    if (x1 - x0 > MAX_MULTI_READ_W) {
      x0 = cx - MAX_MULTI_READ_W / 2;
      x1 = cx + MAX_MULTI_READ_W / 2;
    }
    if (y1 - y0 > MAX_MULTI_READ_H) {
      y0 = cy - MAX_MULTI_READ_H / 2;
      y1 = cy + MAX_MULTI_READ_H / 2;
    }
    return clipRect([x0, y0, x1, y1], size);
  }
  const rw = rect[2] - rect[0];
  const rh = rect[3] - rect[1];
  const isVerticalCol = rh > 2.2 * Math.max(1, rw) && rw <= 40;
  const isGiantSlab = rw > 500 && rh > 45;
  const isMergedSlab = !isGiantSlab && ((rw > 160 && rh > 24) || (rh > 2.2 * Math.max(1, rw) && !isVerticalCol));
  const minHalfH = isGiantSlab
    ? GIANT_SLAB_READ_HALF_H
    : (isMergedSlab ? SLAB_READ_HALF_H : (isVerticalCol ? Math.max(MIN_READ_HALF_H, rh / 2 + 8) : MIN_READ_HALF_H));
  const maxSingleH = isVerticalCol
    ? MAX_VERTICAL_READ_H
    : (isGiantSlab ? MAX_GIANT_SLAB_READ_H : (isMergedSlab ? MAX_SLAB_READ_H : MAX_SINGLE_READ_H));
  const maxHalfW = MAX_SINGLE_READ_W / 2;
  const maxHalfH = maxSingleH / 2;

  // Keep single-word crops centered around `at` with enough horizontal and
  // vertical context for both boxed stamps and tall vertical CJK columns,
  // without letting wide neighbor runs drag the crop off-center.
  const baseRect = (rw <= MAX_SINGLE_READ_W && rh <= maxSingleH) ? rect : [at[0], at[1], at[0], at[1]];
  let x0 = Math.min(baseRect[0], at[0] - MIN_READ_HALF_W);
  let x1 = Math.max(baseRect[2], at[0] + MIN_READ_HALF_W);
  if (x1 - x0 > MAX_SINGLE_READ_W) {
    x0 = Math.max(x0, at[0] - maxHalfW);
    x1 = Math.min(x1, at[0] + maxHalfW);
    if (x1 - x0 > MAX_SINGLE_READ_W) {
      x0 = at[0] - maxHalfW;
      x1 = at[0] + maxHalfW;
    }
  }

  let y0 = Math.min(baseRect[1], at[1] - minHalfH);
  let y1 = Math.max(baseRect[3], at[1] + minHalfH);
  if (y1 - y0 > maxSingleH) {
    y0 = Math.max(y0, at[1] - maxHalfH);
    y1 = Math.min(y1, at[1] + maxHalfH);
    if (y1 - y0 > maxSingleH) {
      y0 = at[1] - maxHalfH;
      y1 = at[1] + maxHalfH;
    }
  }
  return clipRect([x0, y0, x1, y1], size);
}

/**
 * Pick recognized word(s) matching the click target without snapping to a
 * distant word or keeping an oversized merged ink slab.
 */
export function pickRecognizedWord(found, at, initialRect, { whole = false, end = null, size = null } = {}) {
  const valid = (found || []).filter(w => w?.rect && w.rect.length === 4 && typeof w.text === "string" && w.text.length);
  const clip = r => (size ? clipRect(r, size) : r);
  const shrinkFallback = () => {
    const iw = initialRect[2] - initialRect[0];
    const ih = initialRect[3] - initialRect[1];
    if (iw <= 150 && ih <= 60) return clip(initialRect);
    const local = [
      Math.max(initialRect[0], at[0] - FALLBACK_SAFE_HALF_W),
      Math.max(initialRect[1], at[1] - FALLBACK_SAFE_HALF_H),
      Math.min(initialRect[2], at[0] + FALLBACK_SAFE_HALF_W),
      Math.min(initialRect[3], at[1] + FALLBACK_SAFE_HALF_H),
    ];
    if (local[2] - local[0] < 4 || local[3] - local[1] < 4) {
      return clip([at[0] - FALLBACK_SAFE_HALF_W, at[1] - FALLBACK_SAFE_HALF_H,
                   at[0] + FALLBACK_SAFE_HALF_W, at[1] + FALLBACK_SAFE_HALF_H]);
    }
    return clip(local);
  };

  if (whole || end) {
    if (!valid.length) return { text: "", rect: shrinkFallback(), matched: false };
    return {
      text: valid.map(w => w.text).join(" "),
      rect: clip(bounds(valid.map(w => w.rect))),
      matched: true,
    };
  }

  const candidates = [];
  for (const w of valid) {
    const [x0, y0, x1, y1] = w.rect;
    const bw = Math.max(0, x1 - x0);
    const bh = Math.max(0, y1 - y0);
    const d = rectDistance(w.rect, at);
    const tol = Math.max(4, 0.35 * Math.min(bw, bh));
    if (d <= tol) {
      candidates.push({ w, d, area: bw * bh, centerD: Math.hypot((x0 + x1) / 2 - at[0], (y0 + y1) / 2 - at[1]) });
    }
  }
  if (!candidates.length) {
    const iw = initialRect[2] - initialRect[0];
    const ih = initialRect[3] - initialRect[1];
    if (iw <= 150 && ih <= 60) {
      for (const w of valid) {
        const [x0, y0, x1, y1] = w.rect;
        const bw = Math.max(0, x1 - x0);
        const bh = Math.max(0, y1 - y0);
        const cx = (x0 + x1) / 2;
        const cy = (y0 + y1) / 2;
        if (cx < initialRect[0] - 2 || cx > initialRect[2] + 2 || cy < initialRect[1] - 2 || cy > initialRect[3] + 2) {
          continue;
        }
        const dx = Math.max(x0 - at[0], at[0] - x1, 0);
        const dy = Math.max(y0 - at[1], at[1] - y1, 0);
        if (dy <= Math.max(4, 0.25 * bh) && dx <= Math.max(12, 0.75 * bh)) {
          candidates.push({ w, d: Math.hypot(dx, dy), area: bw * bh, centerD: Math.hypot(cx - at[0], cy - at[1]) });
        }
      }
    }
  }
  if (!candidates.length) {
    // Vertical column same-column fallback: when clicking inside a vertical column
    // whose recognized word sits just above/below the click point along the same column.
    for (const w of valid) {
      const [x0, y0, x1, y1] = w.rect;
      const bw = Math.max(0, x1 - x0);
      const bh = Math.max(0, y1 - y0);
      if (bh <= 1.3 * Math.max(1, bw)) continue;
      const dx = Math.max(x0 - at[0], at[0] - x1, 0);
      const dy = Math.max(y0 - at[1], at[1] - y1, 0);
      if (dx <= Math.max(3, 0.35 * bw) && dy <= Math.max(18, 1.25 * bh)) {
        candidates.push({
          w, d: Math.hypot(dx, dy), area: bw * bh,
          centerD: Math.hypot((x0 + x1) / 2 - at[0], (y0 + y1) / 2 - at[1]),
        });
      }
    }
  }
  if (!candidates.length) {
    return { text: "", rect: shrinkFallback(), matched: false };
  }
  candidates.sort((a, b) => {
    const aContains = a.d === 0 ? 0 : 1;
    const bContains = b.d === 0 ? 0 : 1;
    if (aContains !== bContains) return aContains - bContains;
    if (aContains === 0) {
      if (Math.abs(a.area - b.area) > 1) return a.area - b.area;
      return a.centerD - b.centerD;
    }
    if (Math.abs(a.d - b.d) > 1e-4) return a.d - b.d;
    return a.centerD - b.centerD;
  });
  const best = candidates[0].w;
  let pickedRect = best.rect;
  // Never let a coarse single-line fallback box blow up a small clicked ink box
  // into the full regional OCR crop (e.g. border strips or isolated engravings),
  // while still letting a same-cross-axis multi-character word expand past a split
  // letter or vertical CJK syllable.
  const iw = initialRect[2] - initialRect[0];
  const ih = initialRect[3] - initialRect[1];
  if (iw > 0 && ih > 0 && iw <= 150 && ih <= 120) {
    const bw = pickedRect[2] - pickedRect[0];
    const bh = pickedRect[3] - pickedRect[1];
    const isVerticalMulti = bh > 1.3 * Math.max(1, bw) && best.text.length >= 2;
    const crossBlowup = ih <= 100 && (isVerticalMulti
      ? bw > Math.max(iw * 2.0, iw + 14)
      : bh > Math.max(ih * (ih > 60 ? 1.45 : 1.65), ih + (ih > 60 ? 25 : 14)));
    const singleCharBlowup = best.text.length <= 1 && (
      bw > Math.max(iw * 2.5, iw + 24) || bh > Math.max(ih * 2.5, ih + 24)
    );
    const areaBlowup = singleCharBlowup ? (bw * bh > 2.0 * iw * ih) : (bw * bh > (ih > 60 ? 1.45 : 3.5) * iw * ih);
    if (areaBlowup && (crossBlowup || singleCharBlowup)) {
      const clamped = [
        Math.max(pickedRect[0], initialRect[0] - 1),
        Math.max(pickedRect[1], initialRect[1] - 1),
        Math.min(pickedRect[2], initialRect[2] + 1),
        Math.min(pickedRect[3], initialRect[3] + 1),
      ];
      if (clamped[2] - clamped[0] >= 4 && clamped[3] - clamped[1] >= 4) {
        pickedRect = clamped;
      }
    }
  }
  return { text: best.text, rect: clip(pickedRect), matched: true };
}

/**
 * Format OCR model download/initialization progress for the inline editor
 * placeholder and status line (e.g. "글자 읽는 중… 23/35 MB").
 */
export function formatOcrProgress(progress, lang = "ko", fallback = "") {
  const isEn = String(lang || "ko").toLowerCase().startsWith("en");
  const base = (fallback || (isEn ? "Reading text…" : "글자 읽는 중…")).trim();
  if (!progress || typeof progress !== "object") return base;
  const stage = progress.stage || "download";
  if (stage === "download" && progress.total > 0) {
    const totalMbRaw = progress.total / 1e6;
    const doneMbRaw = Math.max(0, Math.min(progress.total, progress.done || 0)) / 1e6;
    const decimals = totalMbRaw >= 5 ? 0 : 1;
    const totalStr = totalMbRaw.toFixed(decimals);
    const doneStr = Math.min(Number(totalStr), Number(doneMbRaw.toFixed(decimals))).toFixed(decimals);
    return `${base} ${doneStr}/${totalStr} MB`;
  }
  if (stage === "init") {
    const suffix = isEn ? "preparing model" : "모델 준비 중";
    if (progress.total > 0 && progress.done > 0) {
      return `${base} ${suffix} (${Math.min(progress.done, progress.total)}/${progress.total})`;
    }
    return `${base} ${suffix}`;
  }
  if (stage === "detect" || stage === "recognize" || stage === "reading") {
    if (progress.total > 0 && progress.done > 0) {
      return `${base} (${Math.min(progress.done, progress.total)}/${progress.total})`;
    }
    return base;
  }
  return base;
}

/**
 * Extract live OCR download/init progress from the browser shell's #load-meter
 * DOM as a zero-coupling fallback even when web/app.mjs does not emit custom
 * progress events.
 */
export function readDomOcrProgress(doc) {
  if (!doc?.getElementById) return null;
  const meter = doc.getElementById("load-meter");
  if (!meter || meter.hidden) return null;
  const caption = doc.getElementById("load-caption");
  const text = caption?.textContent || "";
  if (!text) return null;
  if (/글자 인식 시작|Starting text recognition/i.test(text)) {
    return { stage: "init" };
  }
  if (/글자 인식 모델|Loading text recognition/i.test(text)) {
    const bar = doc.getElementById("load-progress");
    const max = Number(bar?.max || 0);
    const hasVal = typeof bar?.hasAttribute === "function" ? bar.hasAttribute("value") : bar?.value !== undefined;
    if (max > 0 && hasVal) {
      return { stage: "download", done: Number(bar.value || 0), total: max };
    }
    const m = text.match(/(\d+(?:\.\d+)?)\s*\/\s*(\d+(?:\.\d+)?)\s*MB/i);
    if (m) {
      return { stage: "download", done: Number(m[1]) * 1e6, total: Number(m[2]) * 1e6 };
    }
    return { stage: "download", done: 0, total: 0 };
  }
  return null;
}

export function createScan({
  state,
  post,
  t,
  action,
  commitEditor,
  openField,
  changed,
  status,
  lang = () => "ko",
  transport = () => (typeof window !== "undefined" ? window.pdfPatchTransport : null),
  stallTimeoutMs = STALL_TIMEOUT_MS,
  maxWaitMs = MAX_OCR_WAIT_MS,
  measurePixels = pixelBlankReference,
  blankCopy = null,
  outlineCopy = () => t("ui.editSelection"),
}) {
  let draft = null;
  let pendingClick = null;
  let latestProgress = null;
  let preloadDoc = null;
  const progressListeners = new Set();
  const pageEditors = new Map();
  const cachedWordsByPage = new Map();
  const blankWordsByPage = new Map();
  let cachedWordsRev = "";

  function cachePageWords(rev, page, pageWordList) {
    if (cachedWordsRev !== rev) {
      cachedWordsByPage.clear();
      cachedWordsRev = rev;
    }
    cachedWordsByPage.set(page, pageWordList);
    if (draft?.page === page && !draft.input.value) draft.updateReference?.({words: pageWordList});
  }

  function getTransport() {
    return typeof transport === "function" ? transport() : transport;
  }

  function getLang() {
    return typeof lang === "function" ? lang() : lang;
  }

  function notifyProgress(info) {
    latestProgress = info && info.stage === "ready" ? null : info;
    for (const fn of progressListeners) {
      try { fn(info); } catch {}
    }
  }

  function onProgressEvent(e) {
    if (e?.detail) notifyProgress(e.detail);
  }
  if (typeof document !== "undefined" && document.addEventListener) {
    document.addEventListener("pdf-patch-ocr-progress", onProgressEvent);
  }

  function cancelPreload() {
    preloadDoc = null;
    try {
      getTransport()?.cancelOcrPreload?.();
    } catch {}
  }

  /**
   * Start loading OCR assets in the background as soon as a scanned/image-only
   * PDF is opened. Automatically cancels any previous document's preload.
   */
  function onDocumentOpen(info) {
    const needsOcr = !!(
      info?.loaded &&
      info.allow_ocr !== false &&
      ((info.scanned_pages && info.scanned_pages.length) || (info.ocr_pages && info.ocr_pages.length))
    );
    if (!needsOcr) {
      cancelPreload();
      return false;
    }
    if (preloadDoc === info.doc_id) return true;
    preloadDoc = info.doc_id;
    const tr = getTransport();
    if (tr?.preloadOcr) {
      Promise.resolve(tr.preloadOcr()).catch(() => {});
      return true;
    }
    return false;
  }

  function clearActions() {
    const el = typeof document !== "undefined" ? document.getElementById?.("edit-actions") : null;
    if (el) { el.replaceChildren(); el.hidden = true; }
  }

  function recovery(choices) {
    clearActions();
    const el = typeof document !== "undefined" ? document.getElementById?.("edit-actions") : null;
    if (!el) return;
    for (const [label, fn] of choices) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = t(label);
      button.setAttribute("aria-describedby", "status");
      button.onclick = () => action(fn);
      el.append(button);
    }
    el.hidden = false;
  }

  function position(el, [x, y, right, bottom], [width, height]) {
    Object.assign(el.style, {
      left: 100 * x / width + "%",
      top: 100 * y / height + "%",
      width: 100 * (right - x) / width + "%",
      height: 100 * (bottom - y) / height + "%",
    });
  }

  function close() {
    clearTimeout(pendingClick);
    clearActions();
    draft?.cleanup?.();
    draft?.element?.remove();
    draft = null;
  }

  function dirty() {
    return !!draft && !draft.loading && draft.input.value !== draft.original;
  }

  function prefetchBlankWords(page) {
    const { info } = state();
    if (!info?.allow_ocr || !info.scanned_pages?.includes(page)) return;
    const revision = info.doc_id + "/" + info.version;
    if (blankWordsByPage.get(page)?.revision === revision) return blankWordsByPage.get(page).pending;
    const slot = { revision };
    blankWordsByPage.set(page, slot);
    if (blankWordsByPage.size > 8) blankWordsByPage.delete(blankWordsByPage.keys().next().value);
    slot.pending = post("blank-words?prefetch=1", { page }).then(result => {
      if (!result.stale && result.words) {
        slot.context = result;
        if (blankWordsByPage.get(page) === slot && draft?.page === page) draft.updateReference?.(result);
      }
      else if (blankWordsByPage.get(page) === slot) blankWordsByPage.delete(page);
    }).catch(() => {
      if (blankWordsByPage.get(page) === slot) blankWordsByPage.delete(page);
    });
    return slot.pending;
  }

  function openBlank(sheet, page, at, rect, size, { label, note, words: passedWords } = {}) {
    close();
    const curRev = state().info ? state().info.doc_id + "/" + state().info.version : "";
    const cached = curRev === cachedWordsRev ? cachedWordsByPage.get(page) : null;
    const observed = blankWordsByPage.get(page);
    const context = observed?.revision === curRev ? observed.context : null;
    const knownWords = passedWords?.length ? passedWords : cached?.length ? cached : null;
    const pixels = measurePixels(sheet, size, at);
    const known = blankSource(at, context, knownWords);
    // Recognition refines a corresponding printed run. A distant word from a
    // partial layer must not replace a measured local line.
    const native = !state().info?.scanned_pages?.includes(page);
    const reference = pixels && (!known?.text || !native && !rectsIntersect(pixels.rect, known.rect)) ? pixels : known;
    const backdrop = native && state().info?.backdrop_pages?.includes(page);
    function draftRect(selected) {
      const lines = selected ? [selected] : knownWords;
      const inkHeight = !native && selected?.capHeight ?
        Math.max(selected.rect[3]-selected.rect[1], selected.capHeight/.72) : undefined;
      const area = lines?.length ? blankRect(at, lines, size, inkHeight) : rect;
      if (!backdrop || Math.abs((area[1]+area[3])/2-at[1]) >= .5) return area;
      const lineHeight = selected ? selected.rect[3]-selected.rect[1] : blankLineHeight(at, lines);
      const half = Math.min(at[1], size[1]-at[1], 24.5, Math.max((area[3]-area[1])/2, .72*lineHeight));
      return [area[0], at[1]-half, area[2], at[1]+half];
    }
    rect = draftRect(reference);
    const input = document.createElement("input");
    input.type = "text";
    input.value = "";
    input.className = "printed-entry";
    const textLabel = label || t("ui.blankText");
    input.placeholder = textLabel;
    input.setAttribute("aria-label", textLabel);
    input.setAttribute("aria-describedby", "status");
    input.maxLength = 4096;
    position(input, rect, size);
    const sheetHeight = sheet.getBoundingClientRect().height;
    styleBlankInput(input, rect, sheetHeight, size[1]);
    if (pixels) {
      const scale = sheetHeight / size[1];
      const fontPx = Math.max(8, Math.min(pixels.capHeight / .72, pixels.xHeight / .5) * scale);
      input.style.fontSize = fontPx + "px";
      const inkOffset = pixels.baseline - (pixels.rect[1]+pixels.rect[3])/2 + (pixels.gridShift || 0);
      input.style.paddingTop = Math.max(0, 2*(inkOffset*scale - .35*fontPx)) + "px";
      input.style.color = "rgb(" + pixels.color.join(",") + ")";
      input.style.fontWeight = pixels.stroke > .18 * pixels.capHeight ? "bold" : "normal";
    }
    const current = draft = {
      page, rect, scope: "blank", at, fit: "auto",
      layerRect: null, input, element: input, loading: false, original: "",
      reference, pixels,
      updateReference(context) {
        const selected = blankSource(at, context, knownWords);
        if (!selected?.text || input.value || (!native && pixels && !rectsIntersect(pixels.rect, selected.rect)) || !sheet.isConnected || draft !== current) return;
        current.reference = selected;
        current.rect = draftRect(selected);
        position(input, current.rect, size);
        styleBlankInput(input, current.rect, sheet.getBoundingClientRect().height, size[1]);
      },
    };
    const isEnabled = () => state().mode === 1 && !state().info.issued &&
      !document.body.classList.contains("draw-mode") && sheet.isConnected;
    const apply = () => action(() => draft === current && isEnabled() && commit(), true);
    input.onkeydown = e => {
      if (e.isComposing || e.keyCode === 229) return;
      if (e.key === "Enter" || e.key === "Escape") {
        e.stopPropagation();
        e.preventDefault();
        if (e.key === "Enter") apply();
        else { close(); status(t("ui.canceled")); }
      }
    };
    sheet.append(input);
    input.focus({ preventScroll: true });
    input.select();
    status(note || t("ui.printedKeys"));
    return input;
  }

  async function commit() {
    if (!draft) return;
    if (draft.loading) { close(); return; }
    if (dirty()) {
      const { page, rect, input, layerRect, scope, at, fit } = draft;
      draft.updateReference = null;
      const waiting = scope === "blank" ? null : setTimeout(() => {
        if (draft?.input === input) status(t("ui.waitingEdit"));
      }, 4500);
      try {
        let result;
        if (scope === "blank") {
          // Inset vertical/right edges minimally inside the displayed blank box so
          // CSS subpixel rounding cannot spill rendered ink outside editorRect without
          // shrinking fitted text below the ±8% reference-height envelope.
          status(t("ui.waitingEdit"));
          const padY = Math.min(0.25, Math.max(0, (rect[3] - rect[1] - 6) * 0.25));
          const padR = Math.min(0.75, Math.max(0, (rect[2] - rect[0] - 8) * 0.1));
          const midY = (rect[1] + rect[3]) / 2;
          const symmetric = Math.abs(midY - at[1]) < 1e-6;
          const safeHalfY = Math.max(1, (rect[3] - rect[1]) / 2 - padY);
          const safeRect = [
            rect[0],
            symmetric ? at[1] - safeHalfY : Math.min(at[1] - 1, rect[1] + padY),
            Math.max(at[0] + 4, rect[2] - padR),
            symmetric ? at[1] + safeHalfY : Math.max(at[1] + 1, rect[3] - padY),
          ];
          const payload = { page, x: at[0], y: at[1], rect: safeRect, value: input.value };
          payload.pixel_reference = draft.pixels?.rect || null;
          if (draft.pixels?.gridShift) payload.grid_shift = draft.pixels.gridShift;
          if (draft.reference?.text) payload.reference = draft.reference.rect;
          try {
            result = await post("blank", payload);
          } catch (blankErr) {
            if (blankErr?.code === "no_room") {
              // Single-line blank writer refused; fall back to wrapping inside the blank rect.
              result = await post("edit-text", { page, rect: safeRect, value: input.value, scope: "fixed" });
            } else {
              throw blankErr;
            }
          }
        } else {
          result = await post("edit-text", { page, rect, value: input.value, layer_rect: layerRect, scope, fit });
        }
        close();
        changed(result, page);
        status(t(result.edit_overflow ? "ui.editOverflow" : "ui.applied"));
      } catch (error) {
        const options = [[error.code === "no_room" ? "ui.editShorter" : "ui.chooseWord", () => {
          if (error.code === "no_room") { input.focus(); input.select(); clearActions(); }
          else close();
        }]];
        if (error.code === "no_room" && ["paragraph", "page"].includes(scope)) {
          for (const mode of ["shrink", "extend"])
            options.push(["ui." + mode, () => { draft.fit = mode; return commit(); }]);
          options.push(["ui.cancel", close]);
        }
        recovery(options);
        throw error;
      } finally {
        clearTimeout(waiting);
      }
    } else close();
  }

  /**
   * Determine the clicked target on a scanned page:
   * - Verifies local ink on un-OCR'd ink-* hits to eliminate false printed hits on blank paper.
   * - Sizes blank clicks via blankRect(at, words, size).
   */
  async function resolveTarget({ page, at, end, whole, words, size, scan, first, selected, scope }) {
    let resolvedScope = scope;
    let resolvedSelected = selected;
    let missed = !resolvedSelected.length;

    if (!missed && needsInkVerification(first, scan, end)) {
      // Segmented image contours often include an empty edge next to a
      // decorative border. Ink farther inside that contour is not at the click.
      const [l, t, r, b] = first.rect;
      const coarseEdge = first.text === null && b-t > 36 &&
        Math.min(at[0]-l, r-at[0], at[1]-t, b-at[1]) < INK_CHECK_RADIUS_PT;
      const radius = coarseEdge ? MISS_CHECK_RADIUS_PT : INK_CHECK_RADIUS_PT;
      const probe = clipRect([
        at[0] - radius, at[1] - radius, at[0] + radius, at[1] + radius,
      ], size);
      const { ink } = await post("hit", { page, rect: probe });
      if (!ink) {
        resolvedScope = "blank";
        resolvedSelected = [{ rect: blankRect(at, words, size), text: "" }];
        return {
          scope: resolvedScope,
          selected: resolvedSelected,
          missed: false,
          blankKind: first.text === null ? "paper" : "coarse-ocr",
        };
      }
    }

    if (missed) {
      const probe = clipRect([
        at[0] - MISS_CHECK_RADIUS_PT, at[1] - MISS_CHECK_RADIUS_PT,
        at[0] + MISS_CHECK_RADIUS_PT, at[1] + MISS_CHECK_RADIUS_PT,
      ], size);
      let ink = scan && (end || (await post("hit", { page, rect: probe })).ink);
      // Wide-tracked digits/letters (e.g. "16") can split into adjacent ink runs whose
      // center sits in the narrow inter-character crack between them. Confirm nearby ink
      // before demoting an intra-word crack to blank paper.
      if (!ink && scan && !end) {
        let leftEdge = -Infinity, rightEdge = Infinity, leftH = 0, rightH = 0;
        for (const w of words || []) {
          if (!w?.rect || w.rect.length !== 4) continue;
          const [wx0, wy0, wx1, wy1] = w.rect;
          const bh = wy1 - wy0;
          if (bh < 3 || bh > 48 || at[1] < wy0 - 1.5 || at[1] > wy1 + 1.5) continue;
          if (wx1 <= at[0] && wx1 > leftEdge) { leftEdge = wx1; leftH = bh; }
          if (wx0 >= at[0] && wx0 < rightEdge) { rightEdge = wx0; rightH = bh; }
        }
        const gap = rightEdge - leftEdge;
        if (Number.isFinite(gap) && gap >= 0 && gap <= Math.max(8, 0.85 * Math.max(leftH, rightH))) {
          const wideProbe = clipRect([
            at[0] - INK_CHECK_RADIUS_PT, at[1] - INK_CHECK_RADIUS_PT,
            at[0] + INK_CHECK_RADIUS_PT, at[1] + INK_CHECK_RADIUS_PT,
          ], size);
          ink = (await post("hit", { page, rect: wideProbe })).ink;
        }
      }
      if (!ink) {
        resolvedScope = "blank";
        resolvedSelected = [{ rect: blankRect(at, words, size), text: "" }];
        return { scope: resolvedScope, selected: resolvedSelected, missed, blankKind: "paper" };
      } else {
        const region = clipRect(
          end ? bounds([[...at, ...at], [...end, ...end]]) : [at[0] - 42, at[1] - 10, at[0] + 42, at[1] + 10],
          size,
        );
        if (region[2] - region[0] < 1 || region[3] - region[1] < 1) {
          throw new Error(t("ui.editSelection"));
        }
        resolvedSelected = [{ rect: region, text: null }];
      }
    }
    return { scope: resolvedScope, selected: resolvedSelected, missed };
  }

  /**
   * Build a visible inline OCR progress indicator (`<progress>` + live text)
   * attached inside the inline word editor so both desktop and web show clear
   * progress within < 1 s of clicking any scanned region.
   */
  function createInlineProgress(initialLabel) {
    if (typeof document === "undefined" || !document.createElement) return null;
    const box = document.createElement("div");
    box.className = "printed-ocr-progress";
    box.setAttribute("role", "status");
    box.setAttribute("aria-live", "polite");
    Object.assign(box.style, {
      display: "flex",
      alignItems: "center",
      gap: "6px",
      padding: "2px 6px",
      fontSize: "12px",
      lineHeight: "1.3",
      color: "#126a87",
      background: "#eef7fa",
      border: "1px solid #126a87",
      borderTop: "0",
      borderRadius: "0 0 2px 2px",
      whiteSpace: "nowrap",
      boxSizing: "border-box",
    });
    const bar = document.createElement("progress");
    bar.className = "printed-ocr-progress-bar";
    Object.assign(bar.style, {
      width: "56px",
      height: "8px",
      flex: "none",
      accentColor: "#126a87",
    });
    const label = document.createElement("span");
    label.className = "printed-ocr-progress-text";
    label.textContent = initialLabel || "";
    box.append(bar, label);
    return {
      el: box,
      bar,
      label,
      update(msg, info) {
        label.textContent = msg;
        if (info && info.total > 0 && (info.stage === "download" || info.stage === "recognize" || info.stage === "init")) {
          bar.max = info.total;
          bar.value = Math.max(0, Math.min(info.total, info.done || 0));
        } else {
          bar.removeAttribute?.("value");
        }
      },
      remove() {
        box.remove();
      },
    };
  }

  /**
   * Run bounded regional OCR while streaming live download/init progress into
   * the inline editor and resetting the stall timer whenever bytes advance.
   */
  function readRegion({
    page, at, rect, contextRects, size, whole, end, input, current, isCurrent,
    onPosition, onSized, progressUi = null,
  }) {
    const readRect = cappedReadRect(at, rect, contextRects, size, { whole, end });
    const baseLabel = t("ui.readingText");
    let readError = "";
    let stallTimer = null;
    let maxTimer = null;
    let observer = null;
    let done = false;

    const renderProgress = info => {
      if (done || !isCurrent() || !current.loading) return;
      const msg = formatOcrProgress(info, getLang(), baseLabel);
      input.placeholder = msg;
      progressUi?.update(msg, info);
      status(msg);
      resetStall();
    };

    const failRead = () => {
      if (done || !isCurrent() || !current.loading) return;
      current.loading = input.readOnly = false;
      progressUi?.remove();
      input.placeholder = t("ui.typePrinted");
      status(t("ui.ocr_unavailable") || t("ui.retryRead"), true);
    };

    const resetStall = () => {
      clearTimeout(stallTimer);
      stallTimer = setTimeout(failRead, stallTimeoutMs);
    };

    const cleanup = () => {
      done = true;
      clearTimeout(stallTimer);
      clearTimeout(maxTimer);
      progressListeners.delete(renderProgress);
      observer?.disconnect();
      observer = null;
    };
    current.cleanup = cleanup;

    progressListeners.add(renderProgress);
    const initialProgress = latestProgress || (typeof document !== "undefined" ? readDomOcrProgress(document) : null);
    renderProgress(initialProgress);
    maxTimer = setTimeout(failRead, maxWaitMs);

    if (typeof MutationObserver !== "undefined" && typeof document !== "undefined") {
      const meter = document.getElementById?.("load-meter");
      if (meter) {
        observer = new MutationObserver(() => {
          const domInfo = readDomOcrProgress(document);
          if (domInfo) renderProgress(domInfo);
        });
        observer.observe(meter, { attributes: true, childList: true, subtree: true, characterData: true });
      }
    }

    return post("read-region", { page, rect: readRect }).then(({ words: found }) => {
      if (!isCurrent() || input.value !== current.original) return;
      const picked = pickRecognizedWord(found, at, rect, { whole, end, size });
      current.rect = picked.rect;
      onPosition?.(current.rect);
      current.original = input.value = picked.text;
      onSized?.();
    }).catch(error => {
      readError = error.message || t("ui.retryRead");
    }).finally(() => {
      cleanup();
      progressUi?.remove();
      if (!isCurrent()) return;
      current.loading = input.readOnly = false;
      input.placeholder = current.original ? "" : t("ui.typePrinted");
      status(
        readError || t(current.original ? "ui.printedKeys" : "ui.typePrinted"),
        !!readError,
      );
      if (isCurrent() && typeof document !== "undefined" && document.activeElement === input) input.select();
    });
  }

  function bindPage(sheet, page) {
    const size = state().info.sizes[page - 1];
    const hover = document.createElement("div");
    hover.className = "word-hover";
    hover.hidden = true;
    sheet.append(hover);
    let key, request, prefetchRequest, prefetchWasHover = false, wordsLoaded = false, words = [], start, last, dragging = false;
    let hoverTimer = null, hoverInFlight = false, hoverRegionRect = null, hoverRegionWords = [];
    const enabled = () => state().mode === 1 && !state().info.issued &&
      !document.body.classList.contains("draw-mode") && sheet.isConnected;
    const revision = () => state().info.doc_id + "/" + state().info.version;

    function cancelHoverProbe() {
      clearTimeout(hoverTimer);
      hoverTimer = null;
    }

    function targets({ prefetch = false, hover: isHover = false } = {}) {
      if (key !== revision()) {
        key = revision();
        words = [];
        wordsLoaded = false;
        request = null;
        prefetchRequest = null;
        prefetchWasHover = false;
        hoverRegionRect = null;
        hoverRegionWords = [];
        cancelHoverProbe();
      }
      if (wordsLoaded) return Promise.resolve();
      const expected = key;
      if (prefetch) {
        if (request) return request;
        if (prefetchRequest && (!isHover || prefetchWasHover)) return prefetchRequest;
        const route = isHover ? "words?prefetch=1&hover=1" : "words?prefetch=1";
        prefetchWasHover = !!isHover;
        const req = post(route, { page }).then(r => {
          if (expected === revision() && !r?.stale && Array.isArray(r?.words)) {
            words = r.words;
            wordsLoaded = true;
            cachePageWords(expected, page, words);
            prefetchBlankWords(page);
            cancelHoverProbe();
            if (last) highlight(last);
          } else if (expected === key && prefetchRequest === req) {
            prefetchRequest = null;
            prefetchWasHover = false;
            if (request === req) request = null;
          }
        }).catch(error => {
          if (expected === key) {
            if (prefetchRequest === req) {
              prefetchRequest = null;
              prefetchWasHover = false;
            }
            if (request === req) request = null;
          }
          // Background prefetch superseded by a user edit or doc switch is benign.
          if (expected !== revision() || error?.code === "edit_stale") return;
          throw error;
        });
        prefetchRequest = req;
        return req;
      }
      if (!request) {
        const req = post("words", { page }).then(r => {
          if (expected === revision()) {
            words = r.words;
            wordsLoaded = true;
            cachePageWords(expected, page, words);
            prefetchBlankWords(page);
            cancelHoverProbe();
            if (last) highlight(last);
          }
        }).catch(error => {
          if (expected === key && request === req) request = null;
          throw error;
        });
        request = req;
      }
      return request;
    }

    function point(e) {
      const b = sheet.getBoundingClientRect();
      return [(e.clientX - b.left) * size[0] / b.width, (e.clientY - b.top) * size[1] / b.height];
    }

    function wordTier(w) {
      if (w.native) return -2;
      if (w.outline) return -1;
      const line = String(w?.line || "");
      if (line.startsWith("text-")) return 0;
      if (w?.text !== null && w?.text !== undefined) return 1;
      return 2;
    }

    function hit(p) {
      let best = null;
      let bestTier = Infinity;
      let bestArea = Infinity;
      let bestDist = Infinity;
      for (const w of words) {
        const [x, y, r, b] = w.rect;
        if (p[0] < x || p[0] > r || p[1] < y || p[1] > b) continue;
        const tier = wordTier(w);
        const area = Math.max(0, r - x) * Math.max(0, b - y);
        const dist = Math.hypot((x + r) / 2 - p[0], (y + b) / 2 - p[1]);
        if (
          tier < bestTier ||
          (tier === bestTier && (area < bestArea - 1 || (Math.abs(area - bestArea) <= 1 && dist < bestDist)))
        ) {
          best = w;
          bestTier = tier;
          bestArea = area;
          bestDist = dist;
        }
      }
      return best;
    }

    function range(first, end, whole) {
      if (!first) return [];
      if (!whole && !end) return [first];
      const lo = Math.min(first.rect[0], end?.[0] ?? Infinity);
      const hi = Math.max(first.rect[2], end?.[0] ?? -Infinity);
      return words.filter(w => w.line === first.line && (whole || (w.rect[2] >= lo && w.rect[0] <= hi)));
    }

    function highlight(p) {
      const selected = dragging ? range(hit(start), p, false) : range(hit(p));
      hover.hidden = !selected.length || !enabled();
      if (!hover.hidden) position(hover, bounds(selected.map(w => w.rect)), size);
    }

    function interactive(el) {
      return el === sheet || el.tagName === "IMG" || !!el.closest(".field-target");
    }

    async function open(at, end, whole, field, scope = "word") {
      await commitEditor();
      if (!enabled()) return;
      if (scope !== "page" && (key !== revision() || !wordsLoaded)) {
        // Show an immediate loading inline editor with a visible progress node
        // before awaiting /api/words so cold scans never leave the UI silent.
        const initRect = at
          ? clipRect([at[0] - 42, at[1] - 10, at[0] + 42, at[1] + 10], size)
          : clipRect([10, 10, 120, 30], size);
        const prelimEl = document.createElement("div");
        prelimEl.className = "printed-inline-editor";
        Object.assign(prelimEl.style, {
          position: "absolute",
          zIndex: "5",
          display: "flex",
          flexDirection: "column",
          alignItems: "stretch",
        });
        const prelimInput = document.createElement("input");
        prelimInput.type = "text";
        prelimInput.className = "printed-entry printed-word";
        prelimInput.readOnly = true;
        prelimInput.setAttribute("aria-label", t("ui.printedText"));
        Object.assign(prelimInput.style, { position: "static", width: "100%", fontSize: "16px", boxSizing: "border-box" });
        const baseMsg = formatOcrProgress(latestProgress, getLang(), t("ui.readingText"));
        prelimInput.placeholder = baseMsg;
        const prelimProgress = createInlineProgress(baseMsg);
        prelimProgress?.update(baseMsg, latestProgress);
        prelimEl.append(prelimInput);
        if (prelimProgress) prelimEl.append(prelimProgress.el);
        position(prelimEl, initRect, size);
        const prelim = draft = {
          page, rect: initRect, scope: "word", at, fit: "auto",
          layerRect: null, input: prelimInput, element: prelimEl, loading: true, original: "",
        };
        const onPrelimProgress = info => {
          if (draft !== prelim) return;
          const msg = formatOcrProgress(info, getLang(), t("ui.readingText"));
          prelimInput.placeholder = msg;
          prelimProgress?.update(msg, info);
          status(msg);
        };
        progressListeners.add(onPrelimProgress);
        prelim.cleanup = () => progressListeners.delete(onPrelimProgress);
        sheet.append(prelimEl);
        hover.hidden = true;
        status(baseMsg);
        prelimInput.onkeydown = e => {
          if (e.key === "Escape") {
            e.stopPropagation();
            e.preventDefault();
            close();
            status(t("ui.canceled"));
          }
        };
        try {
          await targets();
        } catch (err) {
          if (draft === prelim) close();
          throw err;
        }
        if (draft !== prelim) return;
        close();
      }
      if (!enabled()) return;
      const first = at && hit(at);
      if (first?.outline) {
        close();
        status(outlineCopy());
        return;
      }
      const scan = !first?.native && state().info.scanned_pages.includes(page) &&
        (!first || !!first.layer_rect || String(first.line || "").startsWith("ocr-") || (first.text === null && !first.native));
      const lastWord = end && hit(end);
      if (!scan && first && end && (lastWord ? lastWord.line !== first.line :
          end[1] < first.rect[1] || end[1] > first.rect[3])) scope = "paragraph";
      if (scope === "paragraph" && scan) scope = "word";
      const multi = scope === "paragraph" || scope === "page";
      let selected = range(first, end, whole);
      let original;
      if (multi) {
        const { blocks } = await post("blocks", { page });
        if (!enabled()) return;
        selected = scope === "page" ? blocks : blocks.filter(b => rectDistance(b.rect, at) === 0).slice(0, 1);
        if (!selected.length) throw new Error(t("ui.noBlocks"));
        original = selected.map(b => b.text).join("\n\n");
      }
      if (!selected.length && field) { openField(field); return; }

      let missed = !selected.length;
      let blankKind = null;
      if (!multi) {
        const resolved = await resolveTarget({ page, at, end, whole, words, size, scan, first, selected, scope });
        if (!enabled()) return;
        scope = resolved.scope;
        selected = resolved.selected;
        missed = resolved.missed;
        blankKind = resolved.blankKind || null;
        if (scope === "blank" && field) { openField(field); return; }
      }

      const rect = bounds(selected.map(w => w.rect));
      if (scope === "blank") {
        hover.hidden = true;
        const copy = typeof blankCopy === "function" ? blankCopy(blankKind) : null;
        openBlank(sheet, page, at, rect, size, { ...copy, words });
        return;
      }
      const layers = selected.map(w => w.layer_rect).filter(Boolean);
      const loading = selected.some(w => w.text === null);
      const input = document.createElement(multi ? "textarea" : "input");
      input.className = "printed-entry" + (multi ? " printed-block" : scope === "word" ? " printed-word" : "");
      if (!multi) input.type = "text";
      input.maxLength = multi ? 131072 : 4096;
      input.setAttribute("aria-label", t(multi ? (scope === "page" ? "ui.allText" : "ui.paragraph") :
        scope === "blank" ? "ui.blankText" : "ui.printedText"));
      const wrapWord = !multi && scope === "word";
      const element = (multi || wrapWord) ? document.createElement("div") : input;
      let progressUi = null;
      if (multi) {
        element.className = "printed-block-editor";
        element.append(input);
      } else if (wrapWord) {
        element.className = "printed-inline-editor";
        Object.assign(element.style, {
          position: "absolute",
          zIndex: "5",
          display: "flex",
          flexDirection: "column",
          alignItems: "stretch",
        });
        Object.assign(input.style, {
          position: "static",
          width: "100%",
          boxSizing: "border-box",
        });
        element.append(input);
        if (loading) {
          progressUi = createInlineProgress(t("ui.readingText"));
          if (progressUi) element.append(progressUi.el);
        }
      }
      position(element, rect, size);
      const sheetHeight = sheet.getBoundingClientRect().height;
      if (scope === "blank") {
        styleBlankInput(input, rect, sheetHeight, size[1]);
      } else {
        const fontPx = (multi ? 13 : rect[3] - rect[1]) * sheetHeight / size[1] * 0.85;
        input.style.fontSize = Math.max(16, fontPx) + "px";
      }
      const current = draft = {
        page, rect, scope, at, fit: "auto",
        layerRect: layers.length ? bounds(layers) : null,
        input, element, loading,
        original: original ?? (loading ? "" : selected.map(w => w.text).join(" ")),
      };
      const apply = () => action(() => draft === current && enabled() && commit(), true);
      if (multi) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "primary";
        button.textContent = t("ui.apply");
        button.onclick = apply;
        element.append(button);
      }
      sheet.append(element);
      hover.hidden = true;
      input.readOnly = loading;
      input.value = current.original;

      function sizeWord() {
        if (scope !== "word") return;
        const width = sheet.getBoundingClientRect().width;
        const scale = width / size[0];
        const targetEl = wrapWord ? element : input;
        if (wrapWord) {
          input.style.width = "1px";
          const desired = Math.min(width, Math.max(200, (input.scrollWidth || 0) + 8,
            (current.rect[2] - current.rect[0]) * scale));
          input.style.width = "100%";
          targetEl.style.width = 100 * desired / width + "%";
          targetEl.style.left = 100 * Math.min(current.rect[0] * scale, width - desired) / width + "%";
        } else {
          input.style.width = "1px";
          const desired = Math.min(width, Math.max(200, (input.scrollWidth || 0) + 8,
            (current.rect[2] - current.rect[0]) * scale));
          input.style.width = 100 * desired / width + "%";
          input.style.left = 100 * Math.min(current.rect[0] * scale, width - desired) / width + "%";
        }
      }
      sizeWord();
      input.oninput = sizeWord;
      input.placeholder = loading ? t("ui.readingText") : scope === "blank" ? t("ui.blankText") : "";
      input.focus({ preventScroll: true });
      input.select();
      status(t(multi ? "ui.blockKeys" : "ui.printedKeys"));
      input.onkeydown = e => {
        if (e.isComposing || e.keyCode === 229) return;
        if (e.key === "Enter" || e.key === "Escape") {
          e.stopPropagation();
          if (e.key === "Enter" && multi && !e.ctrlKey && !e.metaKey) return;
          e.preventDefault();
          if (e.key === "Enter" && current.loading) { status(input.placeholder || t("ui.readingText")); return; }
          if (e.key === "Enter") apply();
          else { close(); status(t("ui.canceled")); }
        }
      };
      if (!multi && scope !== "blank") {
        input.ondblclick = e => {
          if (dirty()) return;
          e.preventDefault();
          close();
          action(() => open(at, null, true, null));
        };
        const opened = Date.now();
        input.onclick = e => {
          if ((e.detail < 3 && !(whole && Date.now() - opened < 450)) || scan || dirty()) return;
          close();
          action(() => open(at, null, true, null, "paragraph"));
        };
      }
      if (!loading) return;

      const context = !missed && !whole && !end ? words.filter(w =>
        w.line === selected[0].line && w.text === null &&
        Math.max(rect[0] - w.rect[2], w.rect[0] - rect[2]) < rect[3] - rect[1]
      ) : [];
      readRegion({
        page, at, rect, contextRects: context.map(w => w.rect), size, whole, end,
        input, current,
        isCurrent: () => draft === current,
        onPosition: r => position(element, r, size),
        onSized: sizeWord,
        progressUi,
      });
    }

    // Prefetch word targets for the first two scanned pages immediately in the background
    // so hover highlights AND blank-space line sizing are ready before the first click.
    if (page <= 2 && typeof sheet.querySelector === "function") {
      const img = sheet.querySelector("img");
      if (img) {
        const startPrefetch = () => {
          if (!enabled() || wordsLoaded) return;
          targets({ prefetch: true }).catch(() => {});
        };
        if ((img.complete && img.naturalWidth > 0) || page === 1 || !transport()) {
          startPrefetch();
        } else if (typeof img.addEventListener === "function") {
          img.addEventListener("load", startPrefetch, { once: true });
        }
      }
    }

    function highlightFromList(list, p) {
      let best = null;
      let bestArea = Infinity;
      let bestDist = Infinity;
      for (const w of list || []) {
        if (!w?.rect || w.rect.length !== 4) continue;
        const [x, y, r, b] = w.rect;
        if (p[0] < x || p[0] > r || p[1] < y || p[1] > b) continue;
        const area = Math.max(0, r - x) * Math.max(0, b - y);
        const dist = Math.hypot((x + r) / 2 - p[0], (y + b) / 2 - p[1]);
        if (area < bestArea - 1 || (Math.abs(area - bestArea) <= 1 && dist < bestDist)) {
          best = w;
          bestArea = area;
          bestDist = dist;
        }
      }
      hover.hidden = !best || !enabled();
      if (!hover.hidden) position(hover, best.rect, size);
    }

    function scheduleRegionalHover(p, rev) {
      if (!getTransport() || state().info?.allow_ocr === false || wordsLoaded || dragging || !enabled()) return;
      if (hoverRegionRect && p[0] >= hoverRegionRect[0] + 10 && p[0] <= hoverRegionRect[2] - 10 &&
          p[1] >= hoverRegionRect[1] + 10 && p[1] <= hoverRegionRect[3] - 10) {
        highlightFromList(hoverRegionWords, p);
        return;
      }
      cancelHoverProbe();
      hoverTimer = setTimeout(() => {
        hoverTimer = null;
        if (wordsLoaded || hoverInFlight || !last || rev !== revision() || dragging || !enabled()) return;
        const probeAt = [...last];
        const crop = clipRect([
          probeAt[0] - MIN_READ_HALF_W, probeAt[1] - MIN_READ_HALF_H,
          probeAt[0] + MIN_READ_HALF_W, probeAt[1] + MIN_READ_HALF_H,
        ], size);
        hoverInFlight = true;
        post("read-region", { page, rect: crop }).then(r => {
          if (rev !== revision() || wordsLoaded) return;
          hoverRegionRect = crop;
          hoverRegionWords = Array.isArray(r?.words) ? r.words : [];
          if (last && enabled() && !dragging) highlightFromList(hoverRegionWords, last);
        }).catch(() => {}).finally(() => {
          hoverInFlight = false;
        });
      }, 350);
    }

    sheet.addEventListener("pointermove", e => {
      if (!enabled() || !interactive(e.target)) { cancelHoverProbe(); hover.hidden = true; return; }
      last = point(e);
      if (start && e.buttons && Math.hypot(last[0] - start[0], last[1] - start[1]) > 2) dragging = true;
      if (key !== revision() || !wordsLoaded) {
        const rev = revision();
        targets({ prefetch: true, hover: true })
          .then(() => { if (last && rev === revision()) highlight(last); })
          .catch(err => {
            if (rev === revision() && err?.code !== "edit_stale") status(err.message, true);
          });
        scheduleRegionalHover(last, rev);
      } else highlight(last);
    });
    sheet.addEventListener("pointerleave", () => { cancelHoverProbe(); last = null; hover.hidden = true; });
    sheet.addEventListener("pointerdown", e => {
      if (!enabled() || e.button !== 0 || !interactive(e.target)) return;
      cancelHoverProbe();
      start = point(e);
      dragging = false;
      targets().catch(() => {});
    });
    sheet.addEventListener("pointercancel", () => { cancelHoverProbe(); start = null; dragging = false; });
    sheet.addEventListener("click", e => {
      if (!enabled() || !e.detail || !interactive(e.target)) return;
      cancelHoverProbe();
      const at = start || point(e), end = dragging ? point(e) : null, whole = e.detail >= 2;
      const field = e.target.closest(".field-target");
      start = null;
      dragging = false;
      if (field && (field.closest(".filled") || (key === revision() && words.length && !hit(at)))) return;
      e.stopPropagation();
      clearTimeout(pendingClick);
      const scope = e.detail >= 3 ? "paragraph" : "word";
      pendingClick = setTimeout(() => action(() => open(at, end, whole, field, scope)), whole || end ? 0 : 275);
    }, true);
    if (page === 1) pageEditors.clear();
    pageEditors.set(page, () => open(null, null, false, null, "page"));
  }

  /**
   * Wrap createPrinted(...) so scanned pages use scan.js automatically while
   * non-scanned native pages continue delegating untouched to printed.js.
   */
  function wrap(basePrinted) {
    return {
      bind(sheet, page) {
        if (page === 1) pageEditors.clear();
        const info = state().info;
        if (info?.scanned_pages?.includes(page)) {
          bindPage(sheet, page);
        } else {
          basePrinted.bind(sheet, page);
          // Prefetch words on backdrop-image design pages (e.g. cards/posters) so openBlank()
          // knows the nearby heading/body line height even before the first click.
          if (
            page <= 2 &&
            info?.backdrop_pages?.includes(page) &&
            typeof sheet?.querySelector === "function" &&
            sheet.querySelector("img")
          ) {
            const rev = info.doc_id + "/" + info.version;
            if (rev !== cachedWordsRev) {
              cachedWordsRev = rev;
              cachedWordsByPage.clear();
            }
            if (!cachedWordsByPage.has(page)) {
              post("words?prefetch=1", { page }).then(r => {
                if (state().info && state().info.doc_id + "/" + state().info.version === rev && Array.isArray(r?.words)) {
                  cachedWordsByPage.set(page, r.words);
                }
              }).catch(() => {});
            }
          }
        }
      },
      close() {
        close();
        basePrinted.close();
      },
      async commit() {
        if (draft) await commit();
        else await basePrinted.commit();
      },
      dirty() {
        return dirty() || basePrinted.dirty();
      },
      editPage(page) {
        if (pageEditors.has(page)) return pageEditors.get(page)();
        return basePrinted.editPage(page);
      },
    };
  }

  function dispose() {
    close();
    cancelPreload();
    progressListeners.clear();
    if (typeof document !== "undefined" && document.removeEventListener) {
      document.removeEventListener("pdf-patch-ocr-progress", onProgressEvent);
    }
  }

  return {
    onDocumentOpen,
    cancelPreload,
    cachePageWords,
    prefetchBlankWords,
    resolveTarget,
    readRegion,
    bindPage,
    openBlank,
    wrap,
    close,
    commit,
    dirty,
    dispose,
    notifyProgress,
  };
}

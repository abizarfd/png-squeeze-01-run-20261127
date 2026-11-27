// png-squeeze: rewrite each 1280x720 RGBA screenshot as the smallest lossless PNG
// it can. One run answers a whole set of 8 in /input/<id>/image.png, writing
// /output/<id>/image.png. Node 22, standard library only, no network, no clock:
// every choice is fixed by the image data, so two runs write identical bytes.
//
// How it squeezes: for each image it tries every colour form that holds it
// exactly (palette when it has at most 256 colours, grey / grey+alpha when
// every pixel is grey, RGB when opaque or keyable by one transparent value,
// RGBA otherwise), and for each form every filter plan (one fixed filter,
// or per-row by minimum-sum, fewest distinct byte pairs, or brute force
// weighed by zlib). Plans are ranked by a level-6 deflate; the best two are
// then tried at level 9 / level 6, default and filtered strategy, and with
// sync-flush block splits, and the smallest file wins. A fixed-paeth RGBA
// fallback guarantees every instance is still answered if a plan fails.

import { createDeflate, deflateSync, inflateSync, constants } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------- PNG low level ----------

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

const CRC_TABLE = (() => {
  const table = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c;
  }
  return table;
})();

function crc32(bytes: Uint8Array, start = 0, end = bytes.length): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function pngOf(chunks: Array<[string, Uint8Array]>): Uint8Array {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    for (let i = 0; i < 4; i++) out[at + 4 + i] = type.charCodeAt(i);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width: number, height: number, colourType: number): Uint8Array {
  const data = new Uint8Array(13);
  const view = new DataView(data.buffer);
  view.setUint32(0, width);
  view.setUint32(4, height);
  data[8] = 8;
  data[9] = colourType;
  return data;
}

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

interface Decoded { width: number; height: number; rgba: Uint8Array; }

/** Decode any PNG the contest reads (bit depth 8, types 0/2/3/4/6) to RGBA. */
function decodePng(bytes: Uint8Array): Decoded {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = SIGNATURE.length;
  let header: { width: number; height: number; colourType: number } | null = null;
  let palette: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idat: Uint8Array[] = [];
  while (at + 8 <= bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), colourType: data[9] };
    } else if (type === 'PLTE') palette = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
  }
  if (header === null) throw new Error('no IHDR');
  const { width, height, colourType } = header;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat));
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (filter === 0) {
      samples.set(raw.subarray(src, src + stride), o);
    } else if (filter === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (filter === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (filter === 3) {
      for (let i = 0; i < stride; i++) {
        samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  const count = width * height;
  const rgba = new Uint8Array(count * 4);
  if (colourType === 6) {
    rgba.set(samples);
  } else if (colourType === 2) {
    for (let i = 0, s = 0, d = 0; i < count; i++, s += 3, d += 4) {
      rgba[d] = samples[s]; rgba[d + 1] = samples[s + 1]; rgba[d + 2] = samples[s + 2]; rgba[d + 3] = 255;
    }
  } else if (colourType === 0) {
    for (let i = 0, d = 0; i < count; i++, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[i]; rgba[d + 3] = 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < count; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s]; rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = (palette as Uint8Array).length / 3;
    for (let i = 0, d = 0; i < count; i++, d += 4) {
      const e = samples[i] * 3;
      rgba[d] = (palette as Uint8Array)[e];
      rgba[d + 1] = (palette as Uint8Array)[e + 1];
      rgba[d + 2] = (palette as Uint8Array)[e + 2];
      rgba[d + 3] = trns !== null && samples[i] < trns.length ? trns[samples[i]] : 255;
    }
  }
  return { width, height, rgba };
}

// ---------- image analysis ----------

interface Colour { r: number; g: number; b: number; a: number; word: number; count: number; }
interface Analysis { opaque: boolean; grey: boolean; colours: Colour[] | null; }

function analyse(rgba: Uint8Array): Analysis {
  const n = rgba.length >>> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  let opaque = true;
  let grey = true;
  const counts = new Map<number, number>();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = words[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  let colours: Colour[] | null = null;
  if (!many) {
    colours = [...counts.keys()].map((c) => {
      const bytes = new Uint8Array(Uint32Array.of(c).buffer);
      return { r: bytes[0], g: bytes[1], b: bytes[2], a: bytes[3], word: c, count: counts.get(c) as number };
    });
  }
  return { opaque, grey, colours };
}

/**
 * The one fully transparent value an image may key by tRNS instead of an
 * alpha channel: every non-opaque pixel is alpha 0 of that exact value, and
 * no opaque pixel shares it. Null when there is none.
 */
function transparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

// ---------- colour forms ----------

interface Form {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  tag: string;
}

function samplesOf(rgba: Uint8Array, colourType: number): Uint8Array {
  const n = rgba.length >>> 2;
  if (colourType === 6) return rgba;
  const channels = colourType === 0 ? 1 : colourType === 4 ? 2 : 3;
  const out = new Uint8Array(n * channels);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += channels) {
    if (colourType === 0) out[s] = rgba[d];
    else if (colourType === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
  }
  return out;
}

function paletteForm(rgba: Uint8Array, colours: Colour[], order: string): Form {
  const luminance = (c: Colour) => 299 * c.r + 587 * c.g + 114 * c.b;
  const entries = [...colours].sort((x, y) => {
    const transparentX = x.a === 255 ? 1 : 0;
    const transparentY = y.a === 255 ? 1 : 0;
    if (transparentX !== transparentY) return transparentX - transparentY;
    if (transparentX === 0 && x.a !== y.a) return x.a - y.a;
    if (order === 'luminance') return luminance(x) - luminance(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.r; plte[i * 3 + 1] = c.g; plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.a);
  const n = rgba.length >>> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(words[i]) as number;
  return { colourType: 3, bpp: 1, samples: indices, plte, trns, tag: 'pal-' + order };
}

function formsOf(rgba: Uint8Array): Form[] {
  const { opaque, grey, colours } = analyse(rgba);
  const forms: Form[] = [];
  if (colours !== null) {
    forms.push(paletteForm(rgba, colours, 'count'));
    forms.push(paletteForm(rgba, colours, 'luminance'));
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let colourType: number;
  let trns: Uint8Array | null = null;
  if (grey) {
    colourType = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    colourType = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[colourType] as number;
  forms.push({
    colourType, bpp, samples: samplesOf(rgba, colourType), plte: null, trns,
    tag: 'ct' + colourType + (key !== null ? '+key' : ''),
  });
  return forms;
}

function chunkOverhead(form: Form): number {
  return (form.plte !== null ? 12 + form.plte.length : 0) + (form.trns !== null ? 12 + form.trns.length : 0);
}

// ---------- filters ----------

function filterRow(type: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
  } else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

function signedSum(row: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

type FilterChoice = number | 'minsum' | 'pairs' | 'brute';

/**
 * Filter every row of `samples` by `choice` into one raw buffer (each row
 * behind its filter byte). 'brute' weighs each row's five filters by a
 * level-4 deflate of the row after the 32 KiB written before it.
 */
function filtered(samples: Uint8Array, width: number, height: number, bpp: number, choice: FilterChoice): Uint8Array {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  if (typeof choice === 'number') {
    for (let y = 0; y < height; y++) {
      const cur = samples.subarray(y * stride, (y + 1) * stride);
      const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
      const at = y * (stride + 1);
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
    }
    return raw;
  }
  const trial = Array.from({ length: 5 }, () => new Uint8Array(stride));
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    const before = raw.subarray(Math.max(0, at - 32768), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t]);
      let cost: number;
      if (choice === 'minsum') {
        cost = signedSum(trial[t]);
      } else if (choice === 'pairs') {
        stamp++;
        let distinct = 0;
        for (let i = 1; i < trial[t].length; i++) {
          const pair = (trial[t][i - 1] << 8) | trial[t][i];
          if (seen[pair] !== stamp) { seen[pair] = stamp; distinct++; }
        }
        cost = distinct;
      } else {
        const probe = Buffer.concat([Buffer.from([t]), Buffer.from(trial[t])]);
        const options = before.length === 0
          ? { level: 4, memLevel: 9 }
          : { level: 4, memLevel: 9, dictionary: before };
        cost = deflateSync(probe, options).length;
      }
      if (cost < best) { best = cost; type = t; }
    }
    raw[at] = type;
    raw.set(trial[type], at + 1);
  }
  return raw;
}

// ---------- deflate trials ----------

// One zlib stream of `data` with a sync flush every `every` bytes, so the
// Huffman tables adapt to each stretch of the image. Streaming only: the
// synchronous API offers no flush points.
function deflateFlushed(data: Uint8Array, every: number, level: number, strategy: number): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const stream = createDeflate({ level, memLevel: 9, strategy });
    const chunks: Buffer[] = [];
    stream.on('data', (c: Buffer) => chunks.push(c));
    stream.on('error', reject);
    stream.on('end', () => resolve(Buffer.concat(chunks)));
    let at = 0;
    const step = (): void => {
      while (at < data.length) {
        const end = Math.min(data.length, at + every);
        const ok = stream.write(data.subarray(at, end));
        at = end;
        if (at < data.length) stream.flush(constants.Z_SYNC_FLUSH, () => undefined);
        if (!ok) { stream.once('drain', step); return; }
      }
      stream.end();
    };
    step();
  });
}

interface Candidate { form: Form; choice: string; data: Uint8Array; rankBytes: number; rankStream: Buffer; }

const FILTER_PLANS: FilterChoice[] = [0, 1, 2, 4, 'minsum', 'pairs', 'brute'];
// Palette rows are one byte a pixel and highly repetitive: brute force's
// per-row zlib weighing costs more than it ever saves there, so palette
// forms skip it (filter 0 won every palette case in practice testing).
const PALETTE_PLANS: FilterChoice[] = [0, 1, 2, 4, 'minsum', 'pairs'];
const RANK = { level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };

/** The smallest PNG of one image: screen every form and filter plan, then
 *  try the best two plans under the strongest deflate settings. */
async function encodeImage(rgba: Uint8Array, width: number, height: number): Promise<Uint8Array> {
  const forms = formsOf(rgba);
  const candidates: Candidate[] = [];
  for (const form of forms) {
    const overhead = chunkOverhead(form) + 57; // signature + IHDR + IDAT header + IEND
    const plans = form.colourType === 3 ? PALETTE_PLANS : FILTER_PLANS;
    for (const plan of plans) {
      const data = filtered(form.samples, width, height, form.bpp, plan);
      const stream = deflateSync(data, RANK);
      const rankBytes = stream.length + overhead;
      candidates.push({ form, choice: String(plan), data, rankBytes, rankStream: stream });
    }
  }
  // Cheapest first; the fixed iteration order breaks ties, so this is stable.
  candidates.sort((a, b) => a.rankBytes - b.rankBytes);
  const finalists = candidates.slice(0, 2);
  let best: { file: Uint8Array; bytes: number } | null = null;
  for (const cand of finalists) {
    const trials: Array<Buffer | Promise<Buffer>> = [
      cand.rankStream,
      deflateSync(cand.data, { level: 9, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY }),
      deflateSync(cand.data, { level: 9, memLevel: 9, strategy: constants.Z_FILTERED }),
      deflateFlushed(cand.data, 262144, 9, constants.Z_DEFAULT_STRATEGY),
      deflateFlushed(cand.data, 262144, 9, constants.Z_FILTERED),
    ];
    for (const trial of trials) {
      const stream = await trial;
      const bytes = stream.length + chunkOverhead(cand.form) + 57;
      if (best === null || bytes < best.bytes) {
        const chunks: Array<[string, Uint8Array]> = [['IHDR', ihdrOf(width, height, cand.form.colourType)]];
        if (cand.form.plte !== null) chunks.push(['PLTE', cand.form.plte]);
        if (cand.form.trns !== null) chunks.push(['tRNS', cand.form.trns]);
        chunks.push(['IDAT', new Uint8Array(stream)]);
        chunks.push(['IEND', new Uint8Array(0)]);
        best = { file: pngOf(chunks), bytes };
      }
    }
  }
  return (best as { file: Uint8Array }).file;
}

/** Fixed-paeth RGBA at level 9: the fallback that always answers. */
function fallbackPng(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const stride = width * 4;
  const raw = new Uint8Array(height * (stride + 1));
  for (let y = 0; y < height; y++) {
    const cur = rgba.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : rgba.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    raw[at] = 4;
    filterRow(4, cur, prev, 4, raw.subarray(at + 1, at + 1 + stride));
  }
  const stream = deflateSync(raw, { level: 9, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY });
  return pngOf([
    ['IHDR', ihdrOf(width, height, 6)],
    ['IDAT', new Uint8Array(stream)],
    ['IEND', new Uint8Array(0)],
  ]);
}

// ---------- driver ----------

/**
 * Round-trip guard: decode the bytes we are about to write and check they
 * reproduce the screenshot pixel for pixel. If anything about the chosen
 * form is wrong (a palette slip, a tRNS edge), the fixed-paeth fallback
 * answers instead, so a bug costs bytes, never the whole instance.
 */
function isExact(png: Uint8Array, image: Decoded): boolean {
  try {
    const back = decodePng(png);
    return back.width === image.width && back.height === image.height &&
      Buffer.from(back.rgba).equals(Buffer.from(image.rgba));
  } catch {
    return false;
  }
}

for (const id of readdirSync(INPUT).sort()) {
  const image = decodePng(new Uint8Array(readFileSync(join(INPUT, id, 'image.png'))));
  let out: Uint8Array;
  try {
    out = await encodeImage(image.rgba, image.width, image.height);
  } catch {
    out = fallbackPng(image.rgba, image.width, image.height);
  }
  if (!isExact(out, image) || out.length > 4194304) {
    out = fallbackPng(image.rgba, image.width, image.height);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'image.png'), out);
}

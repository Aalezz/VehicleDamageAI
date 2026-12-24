// The same steps as app/ml/pipeline.py: find the damaged parts, then rate the photo.
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

// Fit the photo into a grey square, as YOLO does. Returns the tensor values and how to map boxes back.
export function letterbox({ data, width, height }, size = 640) {
  const scale = Math.min(size / width, size / height);
  const w = Math.round(width * scale);
  const h = Math.round(height * scale);
  const left = Math.round((size - w) / 2 - 0.1);
  const top = Math.round((size - h) / 2 - 0.1);
  const values = new Float32Array(3 * size * size).fill(114 / 255);
  for (let y = 0; y < h; y += 1) {
    const sy = Math.min(height - 1, Math.max(0, ((y + 0.5) * height) / h - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(height - 1, y0 + 1);
    for (let x = 0; x < w; x += 1) {
      const sx = Math.min(width - 1, Math.max(0, ((x + 0.5) * width) / w - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(width - 1, x0 + 1);
      for (let c = 0; c < 3; c += 1) {
        const at = (yy, xx) => data[(yy * width + xx) * 4 + c];
        const upper = at(y0, x0) + (at(y0, x1) - at(y0, x0)) * (sx - x0);
        const lower = at(y1, x0) + (at(y1, x1) - at(y1, x0)) * (sx - x0);
        values[c * size * size + (y + top) * size + x + left] = (upper + (lower - upper) * (sy - y0)) / 255;
      }
    }
  }
  return { values, size, scale, left, top };
}

const overlap = (a, b) => {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  const area = (box) => (box[2] - box[0]) * (box[3] - box[1]);
  return (w * h) / (area(a) + area(b) - w * h);
};

// Turn YOLO's raw output (4 box values and one score per part, for each candidate) into separate boxes.
export function readBoxes(output, parts, { scale, left, top }, { width, height }, minimum, sameBox = 0.5) {
  const candidates = output.length / (4 + parts);
  const found = [];
  for (let i = 0; i < candidates; i += 1) {
    let part = 0;
    for (let p = 1; p < parts; p += 1) if (output[(4 + p) * candidates + i] > output[(4 + part) * candidates + i]) part = p;
    const confidence = output[(4 + part) * candidates + i];
    if (confidence <= minimum) continue;
    const [cx, cy, w, h] = [0, 1, 2, 3].map((k) => output[k * candidates + i]);
    found.push({ part, confidence, box: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2] });
  }
  found.sort((a, b) => b.confidence - a.confidence);
  const kept = [];
  for (const item of found) {
    if (!kept.some((other) => other.part === item.part && overlap(other.box, item.box) > sameBox)) kept.push(item);
  }
  const limit = (value, max) => Math.min(max, Math.max(0, value));
  return kept.map(({ part, confidence, box }) => ({
    part, confidence,
    box: [limit((box[0] - left) / scale, width), limit((box[1] - top) / scale, height),
      limit((box[2] - left) / scale, width), limit((box[3] - top) / scale, height)],
  }));
}

// Shrink one direction the way Pillow does, averaging every source pixel that falls under the new one.
function shrink(source, length, lines, target) {
  const ratio = length / target;
  const reach = Math.max(1, ratio);
  const result = new Float32Array(target * lines * 3);
  for (let i = 0; i < target; i += 1) {
    const centre = (i + 0.5) * ratio;
    const from = Math.max(0, Math.floor(centre - reach + 0.5));
    const to = Math.min(length, Math.floor(centre + reach + 0.5));
    const weights = [];
    for (let j = from; j < to; j += 1) weights.push(Math.max(0, 1 - Math.abs((j + 0.5 - centre) / reach)));
    const total = weights.reduce((a, b) => a + b, 0);
    for (let line = 0; line < lines; line += 1) {
      for (let c = 0; c < 3; c += 1) {
        let sum = 0;
        for (let j = from; j < to; j += 1) sum += weights[j - from] * source[(line * length + j) * 3 + c];
        // Written with rows and columns swapped, so calling this twice handles both directions.
        result[(i * lines + line) * 3 + c] = Math.round(sum / total);
      }
    }
  }
  return result;
}

export function severityInput({ data, width, height }, size = 224) {
  const rgb = new Float32Array(width * height * 3);
  for (let i = 0; i < width * height; i += 1) for (let c = 0; c < 3; c += 1) rgb[i * 3 + c] = data[i * 4 + c];
  const small = shrink(shrink(rgb, width, height, size), height, size, size);
  const values = new Float32Array(3 * size * size);
  for (let i = 0; i < size * size; i += 1) {
    for (let c = 0; c < 3; c += 1) values[c * size * size + i] = (small[i * 3 + c] / 255 - MEAN[c]) / STD[c];
  }
  return values;
}

export async function analyse(ort, sessions, parts, minimum, photo) {
  const fitted = letterbox(photo);
  const run = async (session, values, size) => {
    const result = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', values, [1, 3, size, size]) });
    return result[session.outputNames[0]].data;
  };
  const damages = readBoxes(await run(sessions.detector, fitted.values, 640), parts, fitted, photo, minimum);
  const levels = Array.from(await run(sessions.severity, severityInput(photo), 224));
  return { damages, levels };
}

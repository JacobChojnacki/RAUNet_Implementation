// Runs both networks. The image is prepared exactly as in training: grey values and a bicubic
// resize to 128 x 128, with the same rounding as the Python library Pillow.

const VERSION = "1.31.1";
const CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${VERSION}/dist/`;
export const SIZE = 128;
export const CLASSES = ["normal", "benign", "malignant"];

let sessions;

export function loadNetworks() {
  sessions ??= (async () => {
    const ort = await import(`${CDN}ort.wasm.min.mjs`);
    ort.env.wasm.wasmPaths = CDN;
    ort.env.wasm.numThreads = 1;
    const [segmentation, classification] = await Promise.all(
      ["segmentation", "classification"].map((name) =>
        ort.InferenceSession.create(`models/${name}.onnx`, { executionProviders: ["wasm"] }),
      ),
    );
    return { ort, segmentation, classification };
  })();
  sessions.catch(() => (sessions = undefined)); // allow another try
  return sessions;
}

function toGrey({ data, width, height }) {
  const grey = new Uint8Array(width * height);
  for (let i = 0; i < grey.length; i++) {
    const [r, g, b] = [data[4 * i], data[4 * i + 1], data[4 * i + 2]];
    grey[i] = (r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16;
  }
  return grey;
}

function cubic(x) {
  x = Math.abs(x);
  if (x < 1) return (1.5 * x - 2.5) * x * x + 1;
  if (x < 2) return ((-0.5 * x + 2.5) * x - 4) * x + 2;
  return 0;
}

// For each output pixel: the first input pixel and the weights, as whole numbers.
function weights(from, to) {
  const scale = from / to;
  const stretch = Math.max(scale, 1);
  return Array.from({ length: to }, (_, i) => {
    const center = (i + 0.5) * scale;
    const start = Math.max(0, Math.trunc(center - 2 * stretch + 0.5));
    const end = Math.min(from, Math.trunc(center + 2 * stretch + 0.5));
    const raw = [];
    for (let x = start; x < end; x++) raw.push(cubic((x + 0.5 - center) / stretch));
    const sum = raw.reduce((a, b) => a + b, 0);
    const whole = raw.map((w) => {
      const value = (w / sum) * 2 ** 22;
      return Math.trunc(value + (value < 0 ? -0.5 : 0.5));
    });
    return { start, whole };
  });
}

function resizeRows(input, width, height, to) {
  const table = weights(width, to);
  const output = new Uint8Array(to * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < to; x++) {
      const { start, whole } = table[x];
      let sum = 2 ** 21;
      for (let k = 0; k < whole.length; k++) sum += input[y * width + start + k] * whole[k];
      output[y * to + x] = Math.min(255, Math.max(0, Math.floor(sum / 2 ** 22)));
    }
  }
  return output;
}

function transpose(input, width, height) {
  const output = new Uint8Array(input.length);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) output[x * height + y] = input[y * width + x];
  return output;
}

export function prepare(image) {
  const { width, height } = image;
  const narrow = resizeRows(toGrey(image), width, height, SIZE);
  const small = resizeRows(transpose(narrow, SIZE, height), height, SIZE, SIZE);
  return Float32Array.from(transpose(small, SIZE, SIZE), (value) => value / 255);
}

export async function analyse(image) {
  const { ort, segmentation, classification } = await loadNetworks();
  const input = { image: new ort.Tensor("float32", prepare(image), [1, 1, SIZE, SIZE]) };
  const outline = await segmentation.run(input);
  const classes = await classification.run(input);
  return {
    mask: outline.probability.data,
    attention: outline.attention.data,
    classes: Array.from(classes.probability.data),
  };
}

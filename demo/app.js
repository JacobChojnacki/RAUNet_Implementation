import { analyse, CLASSES, loadNetworks, SIZE } from "./model.js";

// None of these images was used to train the classifier. The last one is a known mistake.
const EXAMPLES = [
  { file: "examples/benign.png", label: "benign" },
  { file: "examples/malignant.png", label: "malignant" },
  { file: "examples/normal.png", label: "normal" },
  { file: "examples/mistake.png", label: "malignant", title: "a mistake" },
];
const MAX_SIDE = 900;

const find = (selector) => document.querySelector(selector);
const canvas = find("#canvas");
const status = find("#status");
const state = { picture: null, result: null, view: "outline", turn: 0 };

const bars = CLASSES.map((name) => {
  const row = document.createElement("li");
  row.innerHTML = `<span>${name}</span><span class="track"><span class="fill" style="display:block"></span></span><span class="share"></span>`;
  find("#bars").append(row);
  return row;
});

const examples = EXAMPLES.map((example) => {
  const button = document.createElement("button");
  button.type = "button";
  button.setAttribute("aria-pressed", "false");
  button.innerHTML = `<img src="${example.file}" alt="" /><span>${example.title ?? example.label}</span>`;
  button.addEventListener("click", async () => {
    const response = await fetch(example.file);
    open(await response.blob(), example.label, button);
  });
  find("#examples").append(button);
  return button;
});

// Value of a 128 x 128 map between its pixels.
function sample(map, x, y) {
  const clamp = (value) => Math.min(SIZE - 1, Math.max(0, value));
  const [x0, y0] = [Math.floor(x), Math.floor(y)];
  const [dx, dy] = [x - x0, y - y0];
  const at = (column, row) => map[clamp(row) * SIZE + clamp(column)];
  return (
    (at(x0, y0) * (1 - dx) + at(x0 + 1, y0) * dx) * (1 - dy) +
    (at(x0, y0 + 1) * (1 - dx) + at(x0 + 1, y0 + 1) * dx) * dy
  );
}

function draw() {
  const { picture, result, view } = state;
  if (!picture) return;
  const { width, height } = picture;
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(picture, 0, 0);
  if (!result || view === "image") return;

  const map = view === "outline" ? result.mask : result.attention;
  const values = new Float32Array(width * height);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++)
      values[y * width + x] = sample(map, ((x + 0.5) * SIZE) / width - 0.5, ((y + 0.5) * SIZE) / height - 0.5);

  const image = context.getImageData(0, 0, width, height);
  const paint = (pixel, [r, g, b], share) => {
    [r, g, b].forEach((value, channel) => {
      const index = 4 * pixel + channel;
      image.data[index] += (value - image.data[index]) * share;
    });
  };
  if (view === "attention") {
    values.forEach((value, pixel) => paint(pixel, [255, 138, 76], 0.75 * value));
  } else {
    const reach = Math.max(1, Math.round(Math.max(width, height) / 300));
    const inside = (x, y) => x >= 0 && y >= 0 && x < width && y < height && values[y * width + x] >= 0.5;
    for (let y = 0; y < height; y++)
      for (let x = 0; x < width; x++) {
        if (!inside(x, y)) continue;
        const edge = !(inside(x - reach, y) && inside(x + reach, y) && inside(x, y - reach) && inside(x, y + reach));
        paint(y * width + x, [255, 138, 76], edge ? 1 : 0.12);
      }
  }
  context.putImageData(image, 0, 0);
}

function describe(label) {
  const { mask, classes } = state.result;
  const best = classes.indexOf(Math.max(...classes));
  bars.forEach((row, index) => {
    row.classList.toggle("top", index === best);
    row.querySelector(".fill").style.width = `${classes[index] * 100}%`;
    row.querySelector(".share").textContent = `${Math.round(classes[index] * 100)}%`;
  });
  const area = mask.reduce((sum, value) => sum + (value >= 0.5), 0) / mask.length;
  find("#summary").textContent = area
    ? `Outlined area: ${(area * 100).toFixed(1)}% of the image.`
    : "No tumour outlined.";
  const truth = find("#truth");
  truth.textContent = "";
  if (label) {
    const correct = CLASSES[best] === label;
    const verdict = document.createElement("span");
    verdict.className = correct ? "right" : "wrong";
    verdict.textContent = correct ? "Correct." : "Wrong, although it looks sure.";
    truth.append(`Dataset label: ${label}. `, verdict);
  }
}

function clearResult() {
  state.result = null;
  find("#summary").textContent = "";
  find("#truth").textContent = "";
  bars.forEach((row) => {
    row.classList.remove("top");
    row.querySelector(".fill").style.width = "0";
    row.querySelector(".share").textContent = "";
  });
}

function read(bitmap, scale) {
  const surface = document.createElement("canvas");
  surface.width = Math.max(1, Math.round(bitmap.width * scale));
  surface.height = Math.max(1, Math.round(bitmap.height * scale));
  const context = surface.getContext("2d", { willReadFrequently: true });
  context.fillRect(0, 0, surface.width, surface.height);
  context.drawImage(bitmap, 0, 0, surface.width, surface.height);
  return surface;
}

async function open(blob, label, button) {
  const turn = ++state.turn;
  examples.forEach((other) => other.setAttribute("aria-pressed", String(other === button)));
  clearResult();
  try {
    let bitmap;
    try {
      bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none" });
    } catch {
      status.textContent = "This file is not an image that the browser can open. Try PNG or JPEG.";
      return;
    }
    if (turn !== state.turn) return;
    const longest = Math.max(bitmap.width, bitmap.height);
    state.picture = read(bitmap, Math.min(1, MAX_SIDE / longest));
    draw();
    status.textContent = "Working…";
    // Very large photos are reduced first, to save memory. Ultrasound images are smaller.
    const full = read(bitmap, Math.min(1, 3000 / longest));
    const pixels = full.getContext("2d").getImageData(0, 0, full.width, full.height);
    const result = await analyse(pixels);
    if (turn !== state.turn) return; // another image was opened meanwhile
    state.result = result;
    status.textContent = "";
    draw();
    describe(label);
  } catch (error) {
    console.error(error);
    if (turn === state.turn) status.textContent = "The networks did not load. Check the connection and try again.";
  }
}

document.querySelectorAll("[data-view]").forEach((button) =>
  button.addEventListener("click", () => {
    state.view = button.dataset.view;
    document.querySelectorAll("[data-view]").forEach((other) =>
      other.setAttribute("aria-pressed", String(other === button)),
    );
    draw();
  }),
);

find("#file").addEventListener("change", (event) => {
  if (event.target.files[0]) open(event.target.files[0]);
  event.target.value = "";
});

const stage = find("#stage");
addEventListener("dragover", (event) => {
  event.preventDefault();
  stage.classList.add("drop");
});
addEventListener("dragleave", () => stage.classList.remove("drop"));
addEventListener("drop", (event) => {
  event.preventDefault();
  stage.classList.remove("drop");
  if (event.dataTransfer.files[0]) open(event.dataTransfer.files[0]);
});

loadNetworks().catch(() => {});
examples[0].click();

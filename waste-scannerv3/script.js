import {
  AutoTokenizer, AutoProcessor, CLIPTextModelWithProjection,
  CLIPVisionModelWithProjection, RawImage
}
  from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1';

const MODEL = 'Xenova/clip-vit-base-patch32';
const MIN_CONFIDENCE = 0.3;
const CLIP_EVERY_MS = 600;

// Add your own items to any list, separated by commas.
const WASTE = {
  'Biodegradable': 'banana peel, fruit, vegetable, leftover food, eggshell, dry leaves, grass cuttings, twig, coconut shell, fish bones, used tissue paper, coffee grounds',
  'Recyclable': 'plastic bottle, glass bottle, glass jar, aluminum can, tin can, cardboard box, sheet of paper, newspaper, notebook, book, plastic container, scrap metal',
  'Non-biodegradable': 'candy wrapper, snack chip bag, plastic sachet, styrofoam container, plastic straw, plastic bag, plastic spoon or fork, toothbrush, ballpoint pen, rubber slipper, broken ceramic, face mask',
  'Hazardous': 'battery, light bulb, fluorescent tube, mobile phone, charger or cable, laptop, remote control, medicine pills, syringe, aerosol spray can, paint can, pesticide bottle, lighter'
};
const IGNORE = ['empty table', 'plain wall', 'room', 'floor', "person's face", 'human hand'];

// Quick answers used until the larger model has finished loading.
const QUICK = {
  bottle: 'Recyclable', 'wine glass': 'Recyclable', book: 'Recyclable',
  banana: 'Biodegradable', apple: 'Biodegradable', orange: 'Biodegradable', carrot: 'Biodegradable',
  fork: 'Non-biodegradable', spoon: 'Non-biodegradable', toothbrush: 'Non-biodegradable',
  'cell phone': 'Hazardous', laptop: 'Hazardous', remote: 'Hazardous'
};

const items = Object.entries(WASTE).flatMap(([category, list]) =>
  list.split(', ').map((name) => ({ name, category })));
items.push(...IGNORE.map((name) => ({ name, category: '' })));

const $ = (id) => document.getElementById(id);
const video = $('video'), overlay = $('overlay'), result = $('result');
const hint = $('hint'), button = $('start');
const ctx = overlay.getContext('2d');
const crop = document.createElement('canvas');
crop.width = crop.height = 224;
const cropCtx = crop.getContext('2d');

let detector, processor, vision, textVectors, clipReady = false;
let status = 'Place one item in view.';
let lastClip = 0, pending = null, confirmed = null, shown = null;

function showProgress(p) {
  if (p.status === 'progress' && p.file.endsWith('.onnx')) {
    status = `Improving accuracy: ${Math.round(p.progress)}%`;
  }
}

async function loadClip() {
  try {
    const tokenizer = await AutoTokenizer.from_pretrained(MODEL);
    const text = await CLIPTextModelWithProjection.from_pretrained(MODEL,
      { dtype: 'q8', progress_callback: showProgress });
    processor = await AutoProcessor.from_pretrained(MODEL);
    vision = await CLIPVisionModelWithProjection.from_pretrained(MODEL,
      { dtype: 'q8', progress_callback: showProgress });
    const prompts = items.map((i) => `a photo of a ${i.name}`);
    const { text_embeds } = await text(tokenizer(prompts, { padding: true, truncation: true }));
    textVectors = text_embeds.normalize(2, -1).tolist();
    clipReady = true;
    status = 'Place one item in view.';
  } catch (error) {
    console.error(error);
    status = 'Basic mode only (13 items).';
  }
}

button.addEventListener('click', async () => {
  button.disabled = true;
  try {
    result.textContent = 'Starting...';
    video.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' } }
    });
    await video.play();
    detector = await cocoSsd.load({ base: 'lite_mobilenet_v2' });
    button.hidden = true;
    loop();
    loadClip(); // keeps loading in the background while scanning already works
  } catch (error) {
    console.error(error);
    result.textContent = 'Could not start';
    hint.textContent = error.message;
    button.disabled = false;
  }
});

async function identify([x, y, w, h]) {
  const side = Math.min(Math.max(w, h) * 1.15, video.videoWidth, video.videoHeight);
  const sx = Math.min(Math.max(x + w / 2 - side / 2, 0), video.videoWidth - side);
  const sy = Math.min(Math.max(y + h / 2 - side / 2, 0), video.videoHeight - side);
  cropCtx.drawImage(video, sx, sy, side, side, 0, 0, 224, 224);

  const inputs = await processor(RawImage.fromCanvas(crop).rgb());
  const { image_embeds } = await vision(inputs);
  const image = image_embeds.normalize(2, -1).tolist()[0];
  const scores = textVectors.map((v) =>
    Math.exp(100 * v.reduce((sum, n, i) => sum + n * image[i], 0)));
  const total = scores.reduce((a, b) => a + b, 0);
  const top = scores.indexOf(Math.max(...scores));
  const found = items[top];
  const sure = found.category && scores[top] / total >= MIN_CONFIDENCE;

  // Accept a result only when two scans in a row agree, to stop flickering.
  const candidate = sure ? found : null;
  if ((candidate && candidate.name) === (pending && pending.name)) confirmed = candidate;
  pending = candidate;
  return confirmed;
}

function drawCorners([x, y, w, h]) {
  const len = Math.min(w, h) * 0.25;
  ctx.lineWidth = Math.max(4, overlay.width / 110);
  ctx.lineCap = 'round';
  ctx.strokeStyle = '#fff';
  ctx.shadowColor = 'rgba(0,0,0,.6)';
  ctx.shadowBlur = 6;
  ctx.beginPath();
  [[x, y, 1, 1], [x + w, y, -1, 1], [x, y + h, 1, -1], [x + w, y + h, -1, -1]]
    .forEach(([cx, cy, dx, dy]) => {
      ctx.moveTo(cx + dx * len, cy);
      ctx.lineTo(cx, cy);
      ctx.lineTo(cx, cy + dy * len);
    });
  ctx.stroke();
}

async function loop() {
  try {
    const vw = video.videoWidth, vh = video.videoHeight;
    overlay.width = vw;
    overlay.height = vh;

    // The largest object is the one closest to the camera.
    const objects = (await detector.detect(video))
      .filter((d) => d.class !== 'person' && d.score >= 0.4)
      .sort((a, b) => b.bbox[2] * b.bbox[3] - a.bbox[2] * a.bbox[3]);
    const side = Math.min(vw, vh) * 0.6;
    const box = objects[0] ? objects[0].bbox
      : [(vw - side) / 2, (vh - side) / 2, side, side];

    let found = null;
    if (clipReady) {
      if (performance.now() - lastClip > CLIP_EVERY_MS) {
        lastClip = performance.now();
        await identify(box);
      }
      found = confirmed;
    } else if (objects[0] && QUICK[objects[0].class]) {
      found = { name: objects[0].class, category: QUICK[objects[0].class] };
    }

    if (found) {
      shown = shown ? shown.map((v, i) => v + (box[i] - v) * 0.5) : box;
      drawCorners(shown);
      document.body.className = found.category.toLowerCase();
      result.textContent = found.name[0].toUpperCase() + found.name.slice(1);
      hint.textContent = found.category;
    } else {
      shown = null;
      document.body.className = '';
      result.textContent = 'No item identified';
      hint.textContent = status;
    }
  } catch (error) {
    console.error(error);
  }
  setTimeout(loop, 50);
}

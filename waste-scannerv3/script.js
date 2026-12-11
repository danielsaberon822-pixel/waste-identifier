import { AutoTokenizer, AutoProcessor, CLIPTextModelWithProjection,
  CLIPVisionModelWithProjection, RawImage }
  from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1';

const MODEL = 'Xenova/clip-vit-base-patch32';
const MIN_CONFIDENCE = 0.3;

// Add your own items to any list, separated by commas.
const WASTE = {
  'Biodegradable': 'banana peel, fruit, vegetable, leftover food, eggshell, dry leaves, grass cuttings, twig, coconut shell, fish bones, used tissue paper, coffee grounds',
  'Recyclable': 'plastic bottle, glass bottle, glass jar, aluminum can, tin can, cardboard box, sheet of paper, newspaper, notebook, book, plastic container, scrap metal',
  'Non-biodegradable': 'candy wrapper, snack chip bag, plastic sachet, styrofoam container, plastic straw, plastic bag, plastic spoon or fork, toothbrush, ballpoint pen, rubber slipper, broken ceramic, face mask',
  'Hazardous': 'battery, light bulb, fluorescent tube, mobile phone, charger or cable, laptop, remote control, medicine pills, syringe, aerosol spray can, paint can, pesticide bottle, lighter'
};
// Things that are not waste, so they are not forced into a category.
const IGNORE = ['empty table', 'plain wall', 'room', 'floor', "person's face", 'human hand'];

const items = Object.entries(WASTE).flatMap(([category, list]) =>
  list.split(', ').map((name) => ({ name, category })));
items.push(...IGNORE.map((name) => ({ name, category: '' })));

const $ = (id) => document.getElementById(id);
const video = $('video'), result = $('result'), hint = $('hint'), button = $('start');
const canvas = document.createElement('canvas');
canvas.width = canvas.height = 224;
const ctx = canvas.getContext('2d');
let processor, vision, textVectors, previous;

async function loadModel() {
  const tokenizer = await AutoTokenizer.from_pretrained(MODEL);
  const text = await CLIPTextModelWithProjection.from_pretrained(MODEL, { dtype: 'q8' });
  processor = await AutoProcessor.from_pretrained(MODEL);
  vision = await CLIPVisionModelWithProjection.from_pretrained(MODEL, { dtype: 'q8' });
  const prompts = items.map((i) => `a photo of a ${i.name}`);
  const { text_embeds } = await text(tokenizer(prompts, { padding: true, truncation: true }));
  textVectors = text_embeds.normalize(2, -1).tolist();
}

button.addEventListener('click', async () => {
  button.disabled = true;
  try {
    result.textContent = 'Loading...';
    video.srcObject = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' } }
    });
    await video.play();
    await loadModel();
    button.hidden = true;
    scan();
  } catch (error) {
    console.error(error);
    result.textContent = 'Could not start. Check your internet and camera permission.';
    button.disabled = false;
  }
});

async function identify() {
  const side = Math.min(video.videoWidth, video.videoHeight);
  ctx.drawImage(video, (video.videoWidth - side) / 2, (video.videoHeight - side) / 2,
    side, side, 0, 0, 224, 224);
  const inputs = await processor(RawImage.fromCanvas(canvas).rgb());
  const { image_embeds } = await vision(inputs);
  const image = image_embeds.normalize(2, -1).tolist()[0];

  const scores = textVectors.map((v) =>
    Math.exp(100 * v.reduce((sum, n, i) => sum + n * image[i], 0)));
  const total = scores.reduce((a, b) => a + b, 0);
  const top = scores.indexOf(Math.max(...scores));
  return { ...items[top], confidence: scores[top] / total };
}

async function scan() {
  try {
    const found = await identify();
    const sure = found.category && found.confidence >= MIN_CONFIDENCE;
    const current = sure ? found.name : '';

    // Update only when two scans agree, to stop flickering.
    if (current === previous) {
      document.body.className = sure ? found.category.toLowerCase() : '';
      result.textContent = sure ? current[0].toUpperCase() + current.slice(1) : 'No item identified';
      hint.textContent = sure ? found.category : 'Place one item in the middle of the frame.';
    }
    previous = current;
  } catch (error) {
    console.error(error);
  }
  setTimeout(scan, 400);
}

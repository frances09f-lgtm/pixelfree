import { AutoModel, AutoProcessor, RawImage, pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6';
env.allowLocalModels = false;
let bgModel, bgProc, upPipe, segPipe;
const post = (m, t) => self.postMessage(m, t || []);
function prog(label) {
  const files = {};
  return p => {
    if (p.status === 'progress' && p.total) {
      files[p.file] = { l: p.loaded, t: p.total };
      let l = 0, t = 0; for (const k in files) { l += files[k].l; t += files[k].t; }
      post({ type: 'prog', label, pct: Math.round(100 * l / t), mb: (l/1048576).toFixed(1), total: (t/1048576).toFixed(0) });
    }
  };
}
async function retry(fn, n = 3) {
  let err;
  for (let i = 0; i < n; i++) { try { return await fn(); } catch (e) { err = e; post({ type: 'status', text: 'Download failed, retrying (' + (i+1) + '/' + n + ')...' }); await new Promise(r => setTimeout(r, 1500)); } }
  throw err;
}
let bgKind;
async function loadBg(kind) {
  if (bgModel && bgKind === kind) return;
  bgModel = null; bgProc = null; bgKind = kind;
  post({ type: 'status', text: 'Downloading AI model (first time only)...' });
  if (kind === 'fast') {
    bgModel = await retry(() => AutoModel.from_pretrained('Xenova/modnet', { dtype: 'q8', device: 'wasm', progress_callback: prog('model') }));
    bgProc = await AutoProcessor.from_pretrained('Xenova/modnet');
  } else {
    bgModel = await retry(() => AutoModel.from_pretrained('briaai/RMBG-1.4', { dtype: kind === 'hq16' ? 'fp16' : 'q8', device: 'wasm', config: { model_type: 'custom' }, progress_callback: prog('model') }));
    bgProc = await AutoProcessor.from_pretrained('briaai/RMBG-1.4', { config: {
      do_normalize: true, do_pad: false, do_rescale: true, do_resize: true, image_mean: [0.5,0.5,0.5],
      feature_extractor_type: 'ImageFeatureExtractor', image_std: [1,1,1], resample: 2,
      rescale_factor: 0.00392156862745098, size: { width: 1024, height: 1024 } } });
  }
}
async function doBg(d) {
  await loadBg(d.kind);
  post({ type: 'status', text: 'Removing background... keep this tab open.' });
  const raw = new RawImage(new Uint8ClampedArray(d.rgba), d.w, d.h, 4).rgb();
  const { pixel_values } = await bgProc(raw);
  const { output } = await bgModel({ input: pixel_values });
  const mask = await RawImage.fromTensor(output[0].mul(255).to('uint8')).resize(d.w, d.h);
  const m = new Uint8Array(mask.data);
  post({ type: 'bgdone', mask: m.buffer }, [m.buffer]);
}
async function loadUp() {
  if (upPipe) return;
  post({ type: 'status', text: 'Downloading AI model (first time only)...' });
  upPipe = await retry(() => pipeline('image-to-image', 'Xenova/swin2SR-lightweight-x2-64', { dtype: 'q8', device: 'wasm', progress_callback: prog('model') }));
}
async function doUpTile(d) {
  await loadUp();
  const raw = new RawImage(new Uint8ClampedArray(d.rgba), d.w, d.h, 4).rgb();
  const res = await upPipe(raw);
  const r = Array.isArray(res) ? res[0] : res;
  const rgba = r.channels === 4 ? r : r.rgba();
  const buf = new Uint8ClampedArray(rgba.data).buffer;
  post({ type: 'tile', id: d.id, w: r.width, h: r.height, rgba: buf }, [buf]);
}
async function doSeg(d) {
  if (!segPipe) {
    post({ type: 'status', text: 'Downloading the face-protection model (first time only)...' });
    segPipe = await retry(() => pipeline('image-segmentation', 'Xenova/segformer_b2_clothes', { dtype: 'q8', device: 'wasm', progress_callback: prog('model') }));
  }
  post({ type: 'status', text: 'Keeping your face from the original...' });
  const raw = new RawImage(new Uint8ClampedArray(d.rgba), d.w, d.h, 4).rgb();
  const res = await segPipe(raw);
  const keep = new Set(d.labels);
  const m = new Uint8Array(d.w * d.h);
  for (const r of res) {
    if (!keep.has(r.label)) continue;
    let mk = r.mask; if (mk.width !== d.w || mk.height !== d.h) mk = await mk.resize(d.w, d.h);
    const md = mk.data, ch = mk.channels || 1;
    for (let i = 0; i < m.length; i++) if (md[i * ch] > 127) m[i] = 255;
  }
  post({ type: 'segdone', mask: m.buffer }, [m.buffer]);
}
self.onmessage = async e => {
  try {
    if (e.data.type === 'bg') await doBg(e.data);
    else if (e.data.type === 'seg') await doSeg(e.data);
    else if (e.data.type === 'tile') await doUpTile(e.data);
    else if (e.data.type === 'warm') { e.data.what === 'bg' ? await loadBg(e.data.size) : await loadUp(); post({ type: 'warm' }); }
  } catch (err) { post({ type: 'error', text: String(err && err.message || err) }); }
};
post({ type: 'ready' });

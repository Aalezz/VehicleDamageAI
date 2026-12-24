import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs';
import { analyse } from './vision.js';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
ort.env.wasm.numThreads = 1;
let sessions;

self.onmessage = async ({ data }) => {
  try {
    if (data.load) {
      const open = (file) => ort.InferenceSession.create(new URL(file, import.meta.url).href, { executionProviders: ['wasm'] });
      const [detector, severity] = await Promise.all([open('detector.onnx'), open('severity.onnx')]);
      sessions = { detector, severity };
      self.postMessage({ ready: true });
    } else {
      self.postMessage({ id: data.id, result: await analyse(ort, sessions, data.parts, data.minimum, data.photo) });
    }
  } catch (error) {
    self.postMessage({ id: data.id, error: String(error?.message || error) });
  }
};

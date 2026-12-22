// The deployed Keras export consumes normalized NHWC float32 RGB, padded to 128x128.
export const SIZE = 128;
const VERSION = '1.22.0';
const CDN = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${VERSION}/dist/`;

function triangleWeights(source, destination) {
  const scale = source / destination;
  const radius = Math.max(1, scale);
  return Array.from({length: destination}, (_, out) => {
    const center = (out + 0.5) * scale - 0.5;
    const low = Math.max(0, Math.ceil(center - radius));
    const high = Math.min(source - 1, Math.floor(center + radius));
    const values = [];
    let total = 0;
    for (let i = low; i <= high; i++) {
      const weight = Math.max(0, 1 - Math.abs(i - center) / radius);
      if (weight) { values.push([i, weight]); total += weight; }
    }
    return values.map(([i,w]) => [i, w / total]);
  });
}

// Antialiased, separable bilinear filter with black padding and pixel-center sampling.
// This mirrors the TensorFlow resize_with_pad training preprocessing, without browser-dependent canvas downscaling.
export function resizeRgbWithPad(rgba, width, height, size = SIZE) {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 || rgba.length !== width * height * 4) throw new Error('Invalid RGBA image.');
  const ratio = Math.max(width / size, height / size);
  const floatWidth = width / ratio, floatHeight = height / ratio;
  const rw = Math.max(1, Math.min(size, Math.floor(floatWidth + 1e-9)));
  const rh = Math.max(1, Math.min(size, Math.floor(floatHeight + 1e-9)));
  const left = Math.max(0, Math.floor((size - floatWidth) / 2));
  const top = Math.max(0, Math.floor((size - floatHeight) / 2));
  const weightsX = triangleWeights(width, rw), weightsY = triangleWeights(height, rh);
  const horizontal = new Float32Array(height * rw * 3);
  for (let y = 0; y < height; y++) for (let x = 0; x < rw; x++) {
    const dest = (y * rw + x) * 3;
    for (const [i, weight] of weightsX[x]) {
      const src = (y * width + i) * 4;
      const factor = rgba[src + 3] / (255 * 255) * weight;
      for (let c = 0; c < 3; c++) horizontal[dest+c] += rgba[src+c] * factor;
    }
  }
  const result = new Float32Array(size * size * 3);
  for (let y=0; y<rh; y++) for(let x=0; x<rw; x++) {
    const dest = ((top+y)*size + left+x) * 3;
    for(const [j, weight] of weightsY[y]) {
      const src = (j*rw+x)*3;
      for (let c=0;c<3;c++) result[dest+c] += horizontal[src+c]*weight;
    }
  }
  for (let i=0;i<result.length;i++) result[i] = Math.max(0, Math.min(1,result[i]));
  return result;
}

export function preprocessImage(image) {
  const width=image.naturalWidth, height=image.naturalHeight;
  if (!width || !height || width>4096 || height>4096 || width*height>12_000_000) throw new Error('Use an image smaller than 4,096 pixels on each side (12 megapixels maximum).');
  const surface=document.createElement('canvas'); surface.width=width; surface.height=height;
  const context=surface.getContext('2d',{willReadFrequently:true});
  context.drawImage(image,0,0);
  return resizeRgbWithPad(context.getImageData(0,0,width,height).data,width,height);
}

// For GAP -> Dense(ReLU) -> Dense(sigmoid), the derivative of the class logit
// with respect to each spatial feature can be evaluated exactly by the chain rule.
// Using logit derivatives avoids sigmoid saturation for confident predictions.
export function classGradCam(features, shape, weights, predictedLabel) {
  const [h,w,channels]=shape, area=h*w;
  const units=weights.dense_bias.length;
  if (features.length!==area*channels || weights.dense_kernel.length!==channels || weights.output_kernel.length!==units) throw new Error('Invalid feature map or classifier head shape.');
  const pooled=new Float64Array(channels), alpha=new Float64Array(channels);
  for(let i=0;i<area;i++) for(let c=0;c<channels;c++) pooled[c]+=features[i*channels+c]/area;
  let logit=weights.output_bias;
  for(let j=0;j<units;j++) {
    let z=weights.dense_bias[j];
    for(let c=0;c<channels;c++) z+=pooled[c]*weights.dense_kernel[c][j];
    if(z>0) {
      logit+=z*weights.output_kernel[j];
      const derivative=weights.output_kernel[j]*(predictedLabel===1 ? 1 : -1)/area;
      for(let c=0;c<channels;c++) alpha[c]+=weights.dense_kernel[c][j]*derivative;
    }
  }
  const heat=new Float32Array(area); let peak=0;
  for(let i=0;i<area;i++) {
    let score=0;
    for(let c=0;c<channels;c++) score+=features[i*channels+c]*alpha[c];
    heat[i]=Math.max(0,score); peak=Math.max(peak,heat[i]);
  }
  if(peak>1e-12) for(let i=0;i<area;i++) heat[i]/=peak;
  const headProbability=1/(1+Math.exp(-logit));
  return {heat,h,w,nonzero:peak>1e-12,headProbability};
}

function heatAt(map,x,y,size) {
  const fx=Math.max(0,Math.min(map.w-1,(x+.5)*map.w/size-.5));
  const fy=Math.max(0,Math.min(map.h-1,(y+.5)*map.h/size-.5));
  const x0=Math.floor(fx),x1=Math.min(x0+1,map.w-1),y0=Math.floor(fy),y1=Math.min(y0+1,map.h-1);
  const dx=fx-x0,dy=fy-y0;
  return (1-dy)*((1-dx)*map.heat[y0*map.w+x0]+dx*map.heat[y0*map.w+x1])+dy*((1-dx)*map.heat[y1*map.w+x0]+dx*map.heat[y1*map.w+x1]);
}

// Jet-style colors for presentation. Feature weights are computed from the actual inference output.
function jet(value) {
  const clip=x=>Math.max(0,Math.min(1,x));
  return [clip(1.5-Math.abs(4*value-3)),clip(1.5-Math.abs(4*value-2)),clip(1.5-Math.abs(4*value-1))];
}

export function drawTensor(canvas,tensor,heat=null) {
  const size=SIZE; canvas.width=size;canvas.height=size;
  const ctx=canvas.getContext('2d'),image=ctx.createImageData(size,size);
  for(let y=0;y<size;y++) for(let x=0;x<size;x++) {
    const i=y*size+x, color=heat?.nonzero ? jet(heatAt(heat,x,y,size)) : null;
    for(let c=0;c<3;c++) image.data[4*i+c]=Math.round(255*(color? .6*tensor[3*i+c]+.4*color[c] : tensor[3*i+c]));
    image.data[4*i+3]=255;
  }
  ctx.putImageData(image,0,0);
}

async function sha256(buffer) {
  if(!globalThis.crypto?.subtle) throw new Error('Use HTTPS or localhost to verify the model checksum.');
  const digest=await crypto.subtle.digest('SHA-256',buffer);
  return Array.from(new Uint8Array(digest),n=>n.toString(16).padStart(2,'0')).join('');
}

async function loadOrt() {
  const local = new URL('./runtime/',document.baseURI).href;
  let base=local;
  try {
    const check=await fetch(local+'ort.wasm.min.mjs',{method:'HEAD'});
    if(!check.ok || !/javascript|ecmascript/.test(check.headers.get('content-type')||'')) throw new Error('runtime not installed locally');
  } catch { base=CDN; }
  const ort=await import(base+'ort.wasm.min.mjs');
  ort.env.wasm.numThreads=1;
  ort.env.wasm.wasmPaths=base;
  return ort;
}

let enginePromise;
async function createEngine(exportInfo) {
  const [ort,modelResponse,weightsResponse]=await Promise.all([
    loadOrt(),fetch('assets/model/malaria_mobile.onnx'),fetch('assets/model/gradcam_head_weights.json')
  ]);
  if (!modelResponse.ok || !weightsResponse.ok) throw new Error('Model assets are missing.');
  const bytes=await modelResponse.arrayBuffer();
  if(await sha256(bytes)!==exportInfo.formats.onnx.sha256) throw new Error('ONNX file checksum does not match the verified export.');
  const bytesWeights=await weightsResponse.arrayBuffer();
  if(exportInfo.gradcam_head_sha256 && await sha256(bytesWeights)!==exportInfo.gradcam_head_sha256) throw new Error('Grad-CAM classifier weights failed checksum verification.');
  const weights=JSON.parse(new TextDecoder().decode(bytesWeights));
  const session=await ort.InferenceSession.create(bytes,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
  return {ort,session,weights};
}

export async function infer(tensor,exportInfo,onStatus=()=>{}) {
  if(!enginePromise) { onStatus('loading'); enginePromise=createEngine(exportInfo).catch(err=>{enginePromise=undefined;throw err;}); }
  const {ort,session,weights}=await enginePromise;
  onStatus('ready');
  const start=performance.now();
  const output=await session.run({[session.inputNames[0]]:new ort.Tensor('float32',tensor,[1,SIZE,SIZE,3])});
  const duration=performance.now()-start;
  const values=Object.values(output), pTensor=values.find(t=>t.dims.length===2&&t.dims[1]===1), featureTensor=values.find(t=>t.dims.length===4&&t.dims[3]===576);
  if(!pTensor || !featureTensor) throw new Error('Unexpected model outputs.');
  const probability=Number(pTensor.data[0]);
  if(!Number.isFinite(probability)||probability<0||probability>1) throw new Error('Invalid prediction from model.');
  const label=probability>=exportInfo.threshold?1:0;
  const map=classGradCam(featureTensor.data,featureTensor.dims.slice(1),weights,label);
  if(!Number.isFinite(map.headProbability)||Math.abs(map.headProbability-probability)>1e-3) throw new Error('Classifier head does not match model probability.');
  return {probability,label,confidence:label?probability:1-probability,heatmap:map,duration};
}

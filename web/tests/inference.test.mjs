import test from 'node:test';
import assert from 'node:assert/strict';
import {resizeRgbWithPad,classGradCam} from '../inference.js';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';

test('resize preserves normalized RGB, pads black, and handles aspect ratio',()=>{
  const rgba=new Uint8Array([255,0,0,255,0,255,0,255]);
  const out=resizeRgbWithPad(rgba,2,1,2);
  assert.deepEqual(Array.from(out),[1,0,0,0,1,0,0,0,0,0,0,0]);
});
test('downsampling constant RGB and transparent pixels',()=>{
  const opaque=new Uint8Array(Array.from({length:16},()=>[255,128,0,255]).flat());
  const out=resizeRgbWithPad(opaque,4,4,2);
  for(let i=0;i<out.length;i+=3){assert.ok(Math.abs(out[i]-1)<1e-6);assert.ok(Math.abs(out[i+1]-128/255)<1e-6);assert.equal(out[i+2],0);}
  assert.deepEqual(Array.from(resizeRgbWithPad(new Uint8Array([255,255,255,0]),1,1,1)),[0,0,0]);
});
test('Grad-CAM differentiates each class logit using classifier-head weights',()=>{
  const weights={dense_bias:[0],dense_kernel:[[2]],output_kernel:[3],output_bias:0};
  const features=new Float32Array([1,3]);
  const pos=classGradCam(features,[1,2,1],weights,1);assert.ok(pos.nonzero);assert.equal(pos.heat[1],1);assert.ok(Math.abs(pos.heat[0]-1/3)<1e-6);
  assert.ok(Math.abs(pos.headProbability-1/(1+Math.exp(-12)))<1e-10);
  assert.equal(classGradCam(features,[1,2,1],weights,0).nonzero,false);
});
test('web model exactly matches verified Colab export and data',()=>{
  const data=JSON.parse(readFileSync(new URL('../assets/research.json',import.meta.url)));
  const model=readFileSync(new URL('../assets/model/malaria_mobile.onnx',import.meta.url));
  assert.equal(createHash('sha256').update(model).digest('hex'),data.export.formats.onnx.sha256);
  const head=readFileSync(new URL('../assets/model/gradcam_head_weights.json',import.meta.url));
  assert.equal(createHash('sha256').update(head).digest('hex'),data.export.gradcam_head_sha256);
  assert.equal(data.test.test_images,4148);assert.equal(data.export.formats.onnx.status,'verified');
  assert.equal(data.test.deployment_candidate_locked_on_validation,'mobilenetv3_small');
  assert.equal(data.samples.length,4);
});

test('research supplements remain separate validation experiments',()=>{
  const data=JSON.parse(readFileSync(new URL('../assets/research.json',import.meta.url)));
  const {sparse,attention,paired}=data.supplements;
  assert.equal(sparse.validation_images,4155);
  assert.equal(attention.validation_images,4155);
  assert.equal(paired.n_validation,4155);
  assert.equal(sparse.classification.sparse_denoised.accuracy.toFixed(4),'0.9372');
  assert.ok(sparse.reconstruction.sparse_denoised.mse<sparse.reconstruction.ordinary_denoised.mse);
  assert.equal(attention.classification.attention.accuracy,attention.classification.control.accuracy);
  for(const file of ['sparse_reconstruction.png','latent_sparsity.png','spatial_attention.png','paired_validation_effects.png']) assert.ok(readFileSync(new URL('../assets/charts/'+file,import.meta.url)).length>0);
});

test('main dashboard links to supplemental experiments and paper',()=>{
    const html=readFileSync(new URL('../index.html',import.meta.url),'utf8');
    const js=readFileSync(new URL('../app.js',import.meta.url),'utf8');
    assert.match(html,/id="research-overview"/);
    assert.match(html,/Research gap and study design/);
    assert.match(html,/Malaria_Cell_Classification_Research_Paper\.pdf/);
    assert.match(js,/Matched control:/);
});

test('analysis workflow starts without an assumed sample or prediction',()=>{
  const html=readFileSync(new URL('../index.html',import.meta.url),'utf8');
  const js=readFileSync(new URL('../app.js',import.meta.url),'utf8');
  assert.match(html,/id="upload-placeholder"/);
  assert.match(html,/id="selected-image"[^>]*hidden/);
  assert.match(html,/id="analyze-button" disabled/);
  assert.match(html,/id="result-class">No analysis yet/);
  assert.match(js,/clearResult\(\);setBusy\(false\);/);
  for (const id of new Set([...js.matchAll(/\$\('([^']+)'\)/g)].map(m=>m[1]))) {
    assert.ok(html.includes('id="'+id+'"'), 'missing UI element '+id);
  }
});

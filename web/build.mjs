import {cpSync,copyFileSync,existsSync,mkdirSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const root=path.dirname(fileURLToPath(import.meta.url)),out=path.join(root,'dist');
const runtime=path.join(root,'node_modules','onnxruntime-web','dist');
if(!existsSync(path.join(runtime,'ort.wasm.min.mjs')))throw new Error('Run npm install in web/ before building the deployment.');
mkdirSync(out,{recursive:true});mkdirSync(path.join(out,'runtime'),{recursive:true});
for(const name of ['index.html','app.js','inference.js','styles.css'])copyFileSync(path.join(root,name),path.join(out,name));
cpSync(path.join(root,'assets'),path.join(out,'assets'),{recursive:true});
for(const name of ['ort.wasm.min.mjs','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm']){
  const src=path.join(runtime,name);if(!existsSync(src))throw new Error('Missing runtime asset: '+name);
  copyFileSync(src,path.join(out,'runtime',name));
}
const license=path.join(root,'node_modules','onnxruntime-web','LICENSE');
if(existsSync(license))copyFileSync(license,path.join(out,'runtime','LICENSE'));
console.log('Built self-contained MalariaLab in web/dist with browser ONNX Runtime.');

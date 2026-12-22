import http from 'node:http';
import {createReadStream,existsSync,statSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const root=path.dirname(fileURLToPath(import.meta.url));
const runtime=path.join(root,'node_modules','onnxruntime-web','dist');
const types={'.html':'text/html; charset=utf-8','.css':'text/css; charset=utf-8','.js':'text/javascript; charset=utf-8','.mjs':'text/javascript; charset=utf-8','.json':'application/json','.png':'image/png','.onnx':'application/octet-stream','.wasm':'application/wasm'};
const port=Number(process.env.PORT||4173);
const server=http.createServer((req,res)=>{
  try{
    const url=new URL(req.url,'http://localhost');
    const route=decodeURIComponent(url.pathname);
    const inRuntime=route.startsWith('/runtime/');
    const base=inRuntime?runtime:root;
    const name=inRuntime?route.slice('/runtime/'.length):route==='/'?'index.html':route.slice(1);
    const file=path.resolve(base,name);
    if(!file.startsWith(base+path.sep) || !Object.hasOwn(types,path.extname(file)) || (!inRuntime&&!['index.html','app.js','inference.js','styles.css'].includes(name)&&!name.startsWith('assets/')) || !existsSync(file) || !statSync(file).isFile()){
      res.writeHead(404,{'Content-Type':'text/plain'});res.end('Not found');return;
    }
    res.writeHead(200,{'Content-Type':types[path.extname(file)],'Content-Length':statSync(file).size,'Cache-Control':'no-cache','X-Content-Type-Options':'nosniff'});
    if(req.method==='HEAD')res.end();else createReadStream(file).pipe(res);
  }catch{res.writeHead(400);res.end('Bad request');}
});
server.listen(port,'127.0.0.1',()=>console.log(`MalariaLab running at http://localhost:${port}`));

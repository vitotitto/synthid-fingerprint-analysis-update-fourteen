"use strict";
importScripts("./coefficients.js","./runtime/pyodide.js");

let ready;
const status = text => postMessage({status:text});
async function start() {
  await codecReady;
  status("Loading the local analysis tools (about 31 MiB on first use)…");
  const runtime=new URL("./runtime/",self.location.href).href;
  const py=await loadPyodide({indexURL:runtime,packageBaseUrl:runtime});
  const folder="/home/pyodide/detector/";
  py.FS.mkdirTree(folder);
  const files=["__init__.py","_engine.py","_jpeg.py","fourteen.npz","evidence.py","browser.py",
               "ring.py","ring.npz","lattice.py","grid.npy","dual.py"];
  await Promise.all([py.loadPackage(["numpy","pillow","scipy"]), ...files.map(async file=>{
    const response=await fetch("./detector/"+file);
    if(!response.ok) throw Error("Detector unavailable");
    py.FS.writeFile(folder+file,new Uint8Array(await response.arrayBuffer()));
  })]);
  status("Preparing Fourteen and Ring…");
  py.runPython("from detector import dual");
  return py;
}
self.onmessage=async({data})=>{
    try{
        if(!ready)ready=start().catch(e=>{ready=null;throw e});
        const py=await ready;
        const path='/tmp/input';
        status('Measuring both phase patterns…');
        py.FS.writeFile(path,new Uint8Array(data.bytes));
        try {
            const report=JSON.parse(py.runPython("dual.analyse('/tmp/input')"));
            postMessage({report});
        } finally {
            py.FS.unlink(path);
        }
    }catch(e){
        const msg=String(e.message);
        console.error(msg.slice(-1400));
        const issue=/contrast|finite score/.test(msg) ? 'Too little image detail to measure a fingerprint.' :
          /transparent image/.test(msg) ? 'Choose a JPEG or an opaque PNG. Transparent pixels can distort the measurement.' :
          /size limit|DecompressionBomb/.test(msg) ? 'Choose an image up to 24 megapixels.' :
          /identify|truncated|still image|broken data|unsupported image|not a PNG/.test(msg) ? 'Choose an intact, single-frame JPEG or PNG.' :
          'Analysis stopped. Check your connection or try a smaller image in a recent browser.';
        postMessage({error:issue});
    }
};

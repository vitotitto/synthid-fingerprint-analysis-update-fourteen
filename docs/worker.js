"use strict";
importScripts("./coefficients.js","./runtime/pyodide.js");

let loading;
const status = text => postMessage({status:text});
async function start() {
  await codecReady;
  status("Loading the local analysis tools (about 31 MiB on first use)…");
  const py=await loadPyodide({indexURL:new URL("./runtime/",self.location.href).href});
  const folder="/home/pyodide/detector/";
  py.FS.mkdirTree(folder);
  const files=["__init__.py","_engine.py","_jpeg.py","fourteen.npz","evidence.py","browser.py"];
  await Promise.all([py.loadPackage(["numpy","pillow","scipy"]), ...files.map(async file=>{
    const response=await fetch("./detector/"+file);
    if(!response.ok) throw Error("Detector unavailable");
    py.FS.writeFile(folder+file,new Uint8Array(await response.arrayBuffer()));
  })]);
  status("Preparing Fourteen…");
  py.runPython("from detector import browser");
  return py;
}
async function measure(bytes) {
  if(!loading) loading=start();
  const py=await loading;
  const path="/tmp/frame";
  py.FS.writeFile(path,new Uint8Array(bytes));
  try {
    status("Finding the alignment and measuring 120 frequencies…");
    return JSON.parse(py.runPython("browser.measure('/tmp/frame')"));
  } finally {py.FS.unlink(path);}
}
self.onmessage=async ({data})=>{
  try {
    if(data.bytes.byteLength>24*1024*1024) throw Error("File too large");
    postMessage({report:await measure(data.bytes)});
  } catch(err) {
    const reason=String(err.message);
    const message=reason.includes("contrast") || reason.includes("finite score")
      ? "There isn’t enough variation in this image to measure a fingerprint."
      : /size limit|DecompressionBomb/.test(reason)
      ? "Choose a picture of 24 megapixels or less."
      : /cannot identify|truncated|still image|broken data|unsupported image|not a PNG/.test(reason)
      ? "Please choose an intact, single-frame JPEG or PNG."
      : "Analysis stopped. Check your connection and try again in a current desktop browser.";
    postMessage({error:message});
  }
};

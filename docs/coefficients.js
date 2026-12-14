"use strict";
// libjpeg-turbo 3.1.4.1, compiled for WASI. No host files or environment.
const codecReady=fetch(new URL("./runtime/jpeg.wasm",self.location.href))
  .then(r=>r.arrayBuffer()).then(b=>WebAssembly.compile(b)).then(module=>{
    globalThis.jpegCodec=(op,src,w,h)=>{
      const denied=()=>8;
      const api=new WebAssembly.Instance(module,{wasi_snapshot_preview1:{
        environ_get:()=>0,environ_sizes_get:(n,size)=>{
          const view=new DataView(api.memory.buffer);
          view.setUint32(n,0,true); view.setUint32(size,0,true); return 0;
        },fd_close:denied,fd_seek:denied,fd_write:denied,
        proc_exit:()=>{throw Error("unsupported image");}
      }}).exports;
      api._initialize();
      const n=src.byteLength, p=api.malloc(n);
      if(!p) throw Error("size limit");
      new Uint8Array(api.memory.buffer,p,n).set(src);
      let out,size;
      try {
        if(op==="RGB" || op==="CMYK") {out=api.decode(p,n,w,h,op.length);size=w*h*op.length;}
        if(op==="encode" && n===3000000) {out=api.encode(p);size=api.length();}
        if(op==="coefficients") {out=api.coefficients(p,n);size=(125*125+2*63*63)*128;}
        if(!out || !size) throw Error();
        return new Uint8Array(api.memory.buffer,out,size).slice();
      } catch {throw Error("unsupported image");}
    };
  });

"use strict";
const $=id=>document.getElementById(id);
const examples=[
  ["ladybird.jpg","Ladybird"],["retriever.jpg","Retriever"],["chelsea.png","Chelsea"],
  ["coffee.png","Coffee"],["rose_original.jpeg","Rose"],["rose_blurred.jpg","Blurred"],
  ["rose_regenerated.png","Regenerated"]
];
const teal="#006f62",rust="#c85b30";
const tone=v=>v>=0?teal:rust;
const num=(v,d=2)=>v.toFixed(d).replace("-","−");
const signed=v=>(v>0?"+":"")+num(v);
const label=site=>"("+site.map(v=>String(v).replace("-","−")).join(", ")+")";
const sum=values=>values.reduce((a,b)=>a+b,0);
const route={free:"Free crop",centre:"Centred",full:"Full frame"};
let report, selected=null, map=false, serial=0, worker, pending, activeURL, timer;
const cache=new Map();
for(const [file,title] of examples) {
  const button=document.createElement("button");
  button.className="sample";
  button.type="button";
  button.dataset.file=file;
  button.setAttribute("aria-pressed","false");
  const img=new Image();
  img.alt="";
  img.src="examples/"+file;
  button.append(img,title);
  button.addEventListener("click",()=>openExample(file));
  $("gallery").append(button);
}
function stop(){
  serial++;
  clearTimeout(timer);
  worker?.terminate();
  worker=undefined;
  pending=false;
  $("notice").hidden=true;
  $("drop").hidden=true;
}
function notice(message,error=false){
  $("notice").classList.toggle("error",error);
  $("message").textContent=message;
  $("cancel").textContent=error?"Dismiss":"Cancel";
  $("notice").hidden=false;
}
function fail(msg){stop();notice(msg,true);}
$("cancel").onclick=stop;
async function openExample(file){
  stop();
  const id=serial;
  try{
    if(!cache.has(file)){
      const response=await fetch("examples/"+file.split(".")[0]+".json");
      if(!response.ok) throw Error();
      cache.set(file,await response.json());
    }
    if(id===serial) await display(cache.get(file),file,"examples/"+file,true,id);
  }catch{if(id===serial) fail("Couldn’t open this example. Serve the app from a web address and try again.");}
}
async function openLocal(file){
  if(!file) return;
  if(pending) stop();
  const id=++serial;
  if(file.size>24*1024*1024) return fail("Choose a file of 24 MiB or less.");
  if(!window.WebAssembly || !window.Worker) return fail("This browser needs WebAssembly and Web Workers for local analysis.");
  pending=true;
  notice("Reading your image locally…");
  try {
    const bytes=await file.arrayBuffer();
    if(id!==serial) return;
    const a=new Uint8Array(bytes);
    const type=a[0]===255 && a[1]===216 ? "image/jpeg" :
      a[0]===137 && a[1]===80 && a[2]===78 && a[3]===71 ? "image/png" : null;
    if(!type) return fail("Please choose a JPEG or PNG.");
    if(!worker) {
      worker=new Worker("./worker.js");
      notice("Loading Fourteen on your device…");
    }
    worker.onerror=()=>{if(id===serial)fail("Couldn’t load Fourteen. Try a current desktop browser and check your connection.");};
    worker.onmessage=async ({data})=>{
      if(id!==serial) return;
      if(data.error) return fail(data.error);
      if(data.status) return notice(data.status);
      clearTimeout(timer);
      const url=URL.createObjectURL(new Blob([file],{type}));
      try{
        await display(data.report,file.name,url,false,id);
        if(id===serial){worker.onmessage=null;pending=false;}
      }catch{
        URL.revokeObjectURL(url);
        if(id===serial)fail("The image could not be displayed.");
      }
    };
    timer=setTimeout(()=>{if(id===serial)fail("Analysis timed out. Try a smaller picture or a desktop browser.");},150000);
    worker.postMessage({bytes},[bytes]);
  }catch{if(id===serial)fail("Couldn’t read this file. Choose a JPEG or PNG.");}
}
$("choose").onclick=()=>$("input").click();
$("input").onchange=e=>{const f=e.target.files[0];e.target.value="";openLocal(f);};
document.addEventListener("dragover",e=>{
  if(!e.dataTransfer.types.includes("Files"))return;
  e.preventDefault();$("drop").hidden=false;
});
document.addEventListener("dragleave",e=>{if(!e.relatedTarget)$("drop").hidden=true;});
document.addEventListener("drop",e=>{
  e.preventDefault();$("drop").hidden=true;
  const list=e.dataTransfer.files;
  if(list.length!==1) return fail("Drop one JPEG or PNG at a time.");
  openLocal(list[0]);
});
async function display(data,file,url,example,id){
  const img=new Image();
  img.src=url;
  await img.decode();
  if(id!==serial){if(!example)URL.revokeObjectURL(url);return;}
  if(activeURL)URL.revokeObjectURL(activeURL);
  activeURL=example?null:url;
  report=data;
  $("photo").src=url;
  $("photo").alt=example?examples.find(x=>x[0]===file)[1]:"Selected image";
  $("filename").textContent=file;
  $("size").textContent=data.width+" × "+data.height+" px";
  $("verdict").textContent=data.match?"Possible Gemini pipeline":"No clear match";
  $("verdict").parentElement.classList.toggle("negative",!data.match);
  $("score").textContent=num(data.score);
  $("threshold").textContent=num(data.threshold);
  $("route").textContent=route[data.route];
  $("comparison").hidden=!data.google;
  $("comparison").textContent=data.google?"Recorded Google check · SynthID "+data.google+". Compare the original, blurred and regenerated rose. All three pass Fourteen’s threshold.":"";
  for(const el of $("gallery").children) el.setAttribute("aria-pressed",String(example&&el.dataset.file===file));
  $("report").hidden=false;
  $("notice").hidden=true;
  fit();
  drawTile();
  $("picker").replaceChildren(new Option("All 120 frequencies",""));
  const indices=data.sites.map((_,i)=>i).sort((a,b)=>data.sites[a][0]-data.sites[b][0]||data.sites[a][1]-data.sites[b][1]);
  for(const i of indices) $("picker").add(new Option(label(data.sites[i])+"   "+signed(data.vectors[i][0]),String(i)));
  select(null);
}
function fit(){
  if(!report)return;
  const scale=Math.min($("stage").clientWidth/report.width,$("stage").clientHeight/report.height);
  $("frame").style.width=(report.width*scale)+"px";
  $("frame").style.height=(report.height*scale)+"px";
}
new ResizeObserver(fit).observe($("stage"));
function drawTile(){
  const c=$("tile"),ctx=c.getContext("2d"),n=c.height;
  const im=ctx.createImageData(n,n), a=new Float64Array(n*n);
  let peak=1e-10;
  for(let k=0;k<11;k++){
    const [fy,fx]=report.sites[k], [re,imag]=report.observed[k];
    const cos=[],sin=[];
    for(let x=0;x<n;x++){
      const t=2*Math.PI*((x+.5)/n-.5)*fx/14;
      cos.push(Math.cos(t));sin.push(Math.sin(t));
    }
    for(let y=0;y<n;y++){
      const t=2*Math.PI*((y+.5)/n-.5)*fy/14;
      const p=re*Math.cos(t)-imag*Math.sin(t),q=re*Math.sin(t)+imag*Math.cos(t);
      for(let x=0;x<n;x++)a[y*n+x]+=2*(p*cos[x]-q*sin[x]);
    }
  }
  for(const v of a)peak=Math.max(peak,Math.abs(v));
  a.forEach((v,i)=>{
    const b=127.5*(1+v/peak);
    im.data.set([b,b,b,255],4*i);
  });
  c.width=n*3;
  for(let i=0;i<3;i++)ctx.putImageData(im,i*n,0);
}
function grid(){return selected===null?report.grid:report.maps[selected];}
function mapHint(){
  $("hint").textContent=(selected===null?"All frequencies":label(report.sites[selected]))+" · "+signed(sum(grid().flat()))+" total";
}
function showMap(enabled){
  map=enabled;
  $("overlay").hidden=$("hint").hidden=!map;
  $("original").setAttribute("aria-pressed",String(!map));
  $("heat").setAttribute("aria-pressed",String(map));
  if(!map)return;
  const g=grid(),limit=Math.max(1e-8,...g.flat().map(Math.abs)),ctx=$("overlay").getContext("2d");
  ctx.clearRect(0,0,1000,1000);
  for(let y=0;y<10;y++)for(let x=0;x<10;x++){
    const v=g[y][x];
    ctx.globalAlpha=.09+.78*Math.sqrt(Math.abs(v)/limit);
    ctx.fillStyle=tone(v);
    ctx.fillRect(100*x,100*y,100,100);
    ctx.globalAlpha=.44;
    ctx.strokeStyle="white";
    ctx.strokeRect(100*x,100*y,100,100);
  }
  ctx.globalAlpha=1;mapHint();
}
$("overlay").onpointermove=e=>{
  const x=Math.max(0,Math.min(9,Math.floor(10*e.offsetX/e.currentTarget.clientWidth)));
  const y=Math.max(0,Math.min(9,Math.floor(10*e.offsetY/e.currentTarget.clientHeight)));
  $("hint").textContent="Row "+(y+1)+" · Column "+(x+1)+" · "+signed(grid()[y][x]);
};
$("overlay").onpointerleave=mapHint;
$("original").onclick=()=>showMap(false);
$("heat").onclick=()=>showMap(true);
$("picker").onchange=e=>select(e.target.value===""?null:Number(e.target.value),true);
$("reset").onclick=()=>select(null);
function select(i,user=false){
  selected=i;
  $("tooltip").hidden=true;
  $("picker").value=i===null?"":String(i);
  $("selection").hidden=i===null;
  if(i!==null){
    const [fy,fx]=report.positions[i];
    $("choice").textContent=label(report.sites[i])+"   ·   "+signed(report.vectors[i][0])+" score units   ·   Fitted cycles down "+num(fy)+", across "+num(fx);
  }
  showMap(i!==null);
  spectrum();phase();bars();
  if(user&&i!==null&&$("stage").getBoundingClientRect().top<-120)
    $("stage").scrollIntoView({behavior:matchMedia("(prefers-reduced-motion: reduce)").matches?"instant":"smooth",block:"center"});
}
function plotEl(parent,name,attrs={},text){
  const el=document.createElementNS("http://www.w3.org/2000/svg",name);
  for(const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
  if(text!==undefined)el.textContent=text;
  parent.append(el);
  return el;
}
function line(root,x1,y1,x2,y2,stroke="#d9e1de",width=1){
  return plotEl(root,"line",{x1,y1,x2,y2,stroke,"stroke-width":width});
}
function point(el,k){
  el.classList.add("target");
  el.onpointermove=e=>{
    const tip=$("tooltip");
    tip.textContent=label(report.sites[k])+"   ·   "+signed(report.vectors[k][0]);
    tip.hidden=false;
    tip.style.left=Math.max(4,Math.min(innerWidth-tip.offsetWidth-5,e.clientX+10))+"px";
    tip.style.top=Math.max(4,e.clientY-40)+"px";
  };
  el.onpointerleave=()=>{$("tooltip").hidden=true;};
  el.onclick=()=>select(k===selected?null:k,true);
}
function spectrum(){
  const root=$("spectrum");root.replaceChildren();
  const X=f=>181+f*.46,Y=f=>13+f*.35;
  for(const value of [-280,-140,0,140,280]){
    const x=X(value);
    line(root,x,10,x,190,value?"#e0e7e5":"#a1b6b0");
    plotEl(root,"text",{x,y:207},num(value,0));
  }
  for(const value of [0,98,196,294,392,490]){
    const y=Y(value);
    line(root,50,y,312,y);
    plotEl(root,"text",{x:32,y:y+4},value);
  }
  plotEl(root,"text",{x:181,y:230},"Cycles across");
  plotEl(root,"text",{transform:"translate(7 100) rotate(-90)"},"Down");
  const peak=Math.max(1e-8,...report.vectors.map(v=>Math.abs(v[0])));
  report.sites.forEach(([down,across],i)=>{
    const v=report.vectors[i][0],cx=X(across),cy=Y(down);
    const r=1.65+3*Math.sqrt(Math.abs(v)/peak);
    if(i===selected)plotEl(root,"circle",{cx,cy,r:r+3,stroke:"#102327","stroke-width":1.5,fill:"none"});
    point(plotEl(root,"circle",{cx,cy,r,fill:tone(v),opacity:(selected===null||selected===i) ? .92 : .38}),i);
  });
}
function phase(){
  const root=$("phase");root.replaceChildren();
  const cx=165,cy=116,R=91;
  for(const r of [R/2,R])plotEl(root,"circle",{cx,cy,r,stroke:"#d0dcd8"});
  line(root,cx-R,cy,cx+R,cy);line(root,cx,cy-R,cx,cy+R);
  for(const [x,y,t] of [[cx,14,"90°"],[cx,228,"−90°"],[cx+R+20,120,"0°"],[cx-R-23,120,"180°"]])plotEl(root,"text",{x,y},t);
  const indices=selected===null?Array.from({length:11},(_,i)=>i):[selected];
  const scale=R/Math.max(1e-8,...indices.map(k=>Math.hypot(...report.vectors[k])));
  for(const k of indices.sort((a,b)=>Math.hypot(...report.vectors[b])-Math.hypot(...report.vectors[a]))){
    const [v,w]=report.vectors[k],x=cx+v*scale,y=cy-w*scale;
    line(root,cx,cy,x,y,tone(v),1.65);
    point(plotEl(root,"circle",{cx:x,cy:y,r:4.1,fill:tone(v),stroke:"white","stroke-width":1.1}),k);
  }
  plotEl(root,"circle",{cx,cy,r:3,fill:"#192a28"});
  $("phaseNote").textContent=selected===null?"11 search frequencies · Right adds to the score":label(report.sites[selected])+" · "+num(Math.atan2(report.vectors[selected][1],report.vectors[selected][0])*180/Math.PI,1)+"°";
}
function bars(){
  const list=$("bars");list.replaceChildren();
  const rows=report.vectors.map((v,i)=>[v[0],i]).sort((a,b)=>Math.abs(b[0])-Math.abs(a[0])).slice(0,7);
  for(const [v,i] of rows){
    const btn=document.createElement("button");
    btn.className="bar";
    btn.style.setProperty("--tone",tone(v));
    btn.setAttribute("aria-pressed",String(selected===i));
    const name=document.createElement("span"),value=document.createElement("span"),track=document.createElement("span"),fill=document.createElement("i");
    name.textContent=label(report.sites[i]);
    value.textContent=signed(v);
    track.className="track";track.append(fill);
    fill.style.width=100*Math.abs(v)/Math.max(1e-8,Math.abs(rows[0][0]))+"%";
    btn.append(name,track,value);
    btn.onclick=()=>select(selected===i?null:i,true);
    list.append(btn);
  }
}
function breakdown(){
  const title=document.createElement("h2");title.textContent="Score breakdown";
  const rows=document.createElement("div");
  const parts=[["11 search frequencies",report.core],["109 other frequencies",report.rest],["Intercept",report.bias]];
  if(report.route==="free")parts.push(["18 crop adjustments",sum(Object.values(report.adjustments))]);
  parts.push(["Fourteen score",report.score]);
  for(const [name,value] of parts){
    const line=document.createElement("div"),v=document.createElement("b");line.className="scoreLine";
    v.textContent=(name==="Fourteen score"?num(value,4):signed(value));
    line.append(name,v);rows.append(line);
  }
  const note=document.createElement("p");
  note.textContent="The decision uses the unrounded score and a threshold of "+num(report.threshold,4)+". Only the first two rows appear on the contribution map.";
  $("content").append(title,rows,note);
}
for(const b of document.querySelectorAll("[data-open]"))b.onclick=()=>{
  $("content").replaceChildren();
  const id=b.dataset.open;
  if(id==="numbers")breakdown();
  else $("content").append($(id).content.cloneNode(true));
  $("modal").setAttribute("aria-label",$("content").querySelector("h2").textContent);
  $("modal").showModal();
};
$("modal").onclick=e=>{if(e.target===$("modal")) {
  const rect=$("modal").getBoundingClientRect();
  if(e.clientX<rect.left||e.clientX>rect.right||e.clientY<rect.top||e.clientY>rect.bottom)$("modal").close();
}};
openExample(examples[0][0]);

"use strict";
const $=id=>document.getElementById(id);
function createEngine(){return new Worker('./analysis-worker.js?v=4')}
async function example(item){
 stop();
 const id=epoch;
 try{
  if(!item.report){
   notify('Loading the saved example…');
   const response=await fetch(item.data);
   if(!response.ok)throw Error('Unavailable');
   item.report=await response.json();
  }
  if(id!==epoch)return;
  $('status').hidden=true;
  show(item)
 }catch(e){
  if(id===epoch)notify('Could not load this example. Check your connection and try again.',true)
 }
}
const icon=id=>'<svg aria-hidden="true"><use href="#'+id+'"/></svg>';
const fmt=(x,k=3)=>x==null?'—':x.toFixed(k).replace('-','−');
const signed=(x,k=3)=>(x>0?'+':'')+fmt(x,k);
const labels={f:'Fourteen',r:'Ring',m:'Multichannel',d:'Diamond'};
// These describe the reference sets. Scores do not identify an image's creator.
const providers={f:'Google',r:'OpenAI',m:'OpenAI',d:'OpenAI'};
const families={f:'Gemini and Imagen',r:'GPT Image 2',m:'GPT Image',d:'GPT Image 2'};
const glyphs={f:'wave',r:'circle',m:'channels',d:'diamond'};
const maps={f:'fourMap',r:'ringMap',d:'diamondMap'};
const keys=Object.keys(labels);
const routes={free:'Free alignment',centre:'Centred',full:'Full frame'};
let active,report,model='f',view='',points=[],chosen=null,worker=null,epoch=0,items=[],busy=false,stopTimer;
const tone=v=>v<0?'#ce713b':'#00685e';
const attr=(id,on)=>$(id).setAttribute('aria-pressed',String(on));
function matchedProviders(d){
 return [...new Set(keys.filter(k=>d[k].match).map(k=>providers[k]))];
}
function contextLine(d){
 const sources=matchedProviders(d);
 if(sources.length>1)return 'Patterns match both Google and OpenAI examples. Origin unclear.';
 if(sources.length)return 'Similar to '+sources[0]+' examples. Origin unconfirmed.';
 if(keys.some(k=>d[k].match==null))return 'Some checks need a larger or more detailed image.';
 return 'Provider labels show where each pattern was observed.';
}
function summary(d){
 const hits=keys.filter(k=>d[k].match);
 if(hits.length>1)return hits.length+' fingerprints matched';
 if(hits.length)return labels[hits[0]]+' match';
 return keys.some(k=>d[k].match==null)?'Partial result':'No fingerprint match';
}
function displayed(k,d){
 if(k==='m'&&d.phaseMatch&&!d.channelMatch){
  return d.phase2>=.065?[d.phase2,.065,'Phase']:[d.phase15,.032,'Supported phase'];
 }
 return [d.score,d.threshold,labels[k]];
}
function card(k){
 const d=report[k], [score,cut,name]=displayed(k,d);
 const precision=k==='m'&&name===labels[k]?3:4;
 const outcome=d.match==null?'Unavailable':d.match?'Match':'Below cutoff';
 const lo=Math.min(0,score??0),hi=Math.max(cut*1.4,score??0);
 const pct=x=>100*(x-lo)/(hi-lo);
 const a=pct(score),b=pct(0);
 const track=score==null?'':('<span class="track" aria-hidden="true"><i style="left:'+Math.min(a,b)+'%;width:'+Math.abs(b-a)+'%"></i><span style="left:'+a+'%"></span><em style="left:'+pct(cut)+'%"></em></span>');
 return '<button class="model '+k+(d.match?' yes':'')+'" data-model="'+k+'" aria-haspopup="dialog">'+
  '<span class="row"><b>'+icon(glyphs[k])+'<span>'+labels[k]+' <span class="provider">'+providers[k]+'</span></span></b><span class="outcome">'+(d.match?icon('check'):'')+outcome+'</span>'+icon('more')+'</span>'+
  (score==null?'':('<span class="measurement"><strong>'+fmt(score,precision)+'</strong>'+track+'<span>Cutoff '+fmt(cut,precision)+'</span></span>'))+'</button>';
}
function details(k){
 const d=report[k], t=fmt(d.threshold,4);
 const reference='<div class="numline"><span>Seen in</span><b>'+providers[k]+' · '+families[k]+'</b></div>';
 if(d.score==null)return modal(labels[k],reference+'<p>'+(d.reason==='contrast'?'Insufficient detail.':'Try a larger image.')+'</p>');
 const rows={
  f:()=>[['Alignment',routes[d.route]],['Frequencies','120']],
  r:()=>[['Frequencies',d.count.toLocaleString('en-GB')]],
  m:()=>[['Main score',fmt(d.score,4)],['Phase A · cutoff 0.065',fmt(d.phase2,4)],['Phase B · cutoff 0.032',fmt(d.phase15,4)],['B support · minimum 0.70',fmt(d.support,4)]],
  d:()=>Object.entries(d.scores).map(([s,x])=>[s[0].toUpperCase()+s.slice(1),fmt(x,5)])
 }[k]();
 const note={f:'Checks a repeating pattern at several alignments.',r:'Compares phase across the frame.',m:'The main score or either phase check can match. Phase B needs support.',d:'The highest of three reference scores counts.'};
 const main=k==='m'?'Main cutoff':'Cutoff';
 modal(labels[k],reference+'<p>'+note[k]+'</p>'+rows.concat([[main,t]]).map(([s,x])=>'<div class="numline"><span>'+s+'</span><b>'+x+'</b></div>').join('')+
  (k==='m'?'':'<button id="seeMap" class="primary">View map</button>'));
 if(k!=='m')$('seeMap').onclick=()=>{$('modal').close();setModel(k);setView(k);$('stage').scrollIntoView({block:'center'})};
}
$('results').onclick=e=>{const b=e.target.closest('[data-model]');if(b)details(b.dataset.model)};
function show(item){
 active=item;report=item.report;
 const {f,g}=report;
 $('photo').src=item.uri;$('photo').alt=item.name||'Local image';
 $('filename').textContent=item.file;
 $('size').textContent=f.width+' × '+f.height+' · '+report.format;
 $('sampleTitle').textContent=item.name||'';
 for(let i=0;i<samples.length;i++)$('gallery').children[i].setAttribute('aria-pressed',String(item===samples[i]));
 $('verdict').textContent=summary(report);
 $('resultType').textContent=item.name?'Example results':'Your image';
 $('detail').textContent=contextLine(report);
 $('results').innerHTML=keys.map(card).join('');
 $('gridValue').textContent=g.score==null?'Unavailable':(g.match?'Match':'Below cutoff')+' · '+fmt(g.score);
 for(const [k,id] of Object.entries(maps))$(id).disabled=$(k+'Tab').disabled=report[k].score==null;
 setView('');setModel(Object.keys(maps).find(k=>report[k].match)||'f');fit();table();
}

function fit(){
 if(!report)return;
 const {width:w,height:h}=report.f,s=Math.min($('stage').clientWidth/w,$('stage').clientHeight/h);
 $('frame').style.width=Math.floor(w*s)+'px';$('frame').style.height=Math.floor(h*s)+'px';
}
new ResizeObserver(fit).observe($('stage'));
function mapGrid(){return view==='f'&&model==='f'&&chosen!==null?report.f.maps[chosen]:report[view].grid}
function mapLabel(){
 if(view)$('mapinfo').textContent=labels[view]+(view==='f'&&chosen!==null?' · One frequency':'')+' · Teal adds, orange subtracts'
}
function setView(k){
 view=k;attr('original',!view);for(const [key,id] of Object.entries(maps))attr(id,key===k);
 $('heat').hidden=$('mapinfo').hidden=!k;if(!k)return;
 const data=mapGrid(),peak=Math.max(1e-10,...data.flat().map(Math.abs)),ctx=$('heat').getContext('2d');
 ctx.clearRect(0,0,1000,1000);
 data.forEach((row,y)=>row.forEach((v,x)=>{
 ctx.globalAlpha=.12+.76*Math.sqrt(Math.abs(v)/peak);ctx.fillStyle=tone(v,k);ctx.fillRect(x*100,y*100,100,100);
 ctx.globalAlpha=.55;ctx.strokeStyle='white';ctx.strokeRect(x*100,y*100,100,100);
 }));ctx.globalAlpha=1;mapLabel()
}
$('heat').onpointermove=e=>{
 const c=e.target.getBoundingClientRect(),x=Math.floor(10*(e.clientX-c.x)/c.width),y=Math.floor(10*(e.clientY-c.y)/c.height);
 if(x>=0&&x<10&&y>=0&&y<10&&view)$('mapinfo').textContent='Row '+(y+1)+' · Column '+(x+1)+' · '+signed(mapGrid()[y][x],5)+' score units';
};
$('heat').onpointerleave=mapLabel;
$('original').onclick=()=>setView('');
for(const [k,id] of Object.entries(maps)){
 $(k+'Tab').onclick=()=>setModel(k);
 $(id).onclick=()=>{setModel(k);setView(k)}
}
function setModel(k){
 model=k;chosen=null;
 for(const key of Object.keys(maps))attr(key+'Tab',k===key);
 if(view)setView(k);
 const d=report[k],r=k!=='f';
 $('note').textContent=(k==='d'?'Showing the '+d.template+' reference. ':'')+'Teal raises the score. Orange lowers it.';
 $('phaseLabel').textContent=r?'Phase difference':'Weighted phase';
 $('polarNote').textContent=r?'Rightward peaks indicate closer alignment.':'Each line represents one frequency.';
 const rows=k==='d'?[['Square',fmt(d.scores.square,5)],['Landscape',fmt(d.scores.landscape,5)],['Portrait',fmt(d.scores.portrait,5)],['Cutoff',fmt(d.threshold,4)]]:
 r?[['Frequencies',d.count.toLocaleString('en-GB')],['Mean cosine',fmt(d.score,5)],['Cutoff',fmt(d.threshold)],['Margin',signed(d.score-d.threshold,4)]]:
 [['Core frequencies',signed(d.core)],['Other frequencies',signed(d.rest)],['Adjustment',signed(d.bias+Object.values(d.adjustments).reduce((s,x)=>s+x,0))],['Total score',fmt(d.score,4)]];
 $('numbers').innerHTML=rows.map(([a,b])=>'<div class="numline"><span>'+a+'</span><b>'+b+'</b></div>').join('');
 info(null);draw()
}
function siteAt(d,i){return model==='r'?sites[d.indices?.[i]??i]:d.sites[i]}
function cosine(d,i){return d.cosines?d.cosines[i]/1000:Math.cos(d.angles[i]*Math.PI/180)}
function info(i){
 const el=$('inspect');el.replaceChildren();const d=report[model];
 if(i==null){el.textContent={r:'Ring averages the phase agreement.',f:'Select a dot to map one frequency.',d:'Diamond uses the highest weighted score.'}[model];return}
 const site=siteAt(d,i);
 el.textContent='('+site.join(', ')+') · '+(model!=='f'?'Phase '+d.angles[i]+'° · Cosine '+signed(cosine(d,i)):signed(d.vectors[i][0],5)+' score units · Fitted at '+d.positions[i].map(v=>fmt(v,1)).join(', '));
 if(chosen!=null){
 const clear=document.createElement('button');clear.textContent='Clear selection ×';clear.onclick=()=>{chosen=null;info(null);draw();if(view)setView(view)};el.append(document.createElement('br'),clear);
 }
}
function draw(){
 const d=report[model],r=model!=='f',a=$('scatter').getContext('2d'),b=$('polar').getContext('2d');
 const line=(ctx,x,y,X,Y,col='#dae1e9',lw=1.5)=>{ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(X,Y);ctx.lineWidth=lw;ctx.strokeStyle=col;ctx.stroke()};
 const dot=(c,x,y,s,col)=>{c.beginPath();c.arc(x,y,s,0,2*Math.PI);c.fillStyle=col;c.fill()};
 const label=(c,x,y,s)=>{c.fillStyle='#63748a';c.textAlign='center';c.font='21px Segoe UI, sans-serif';c.fillText(s,x,y)};
 for(const c of [a,b]){c.clearRect(0,0,640,476);c.globalAlpha=1}
 const span=r?360:500,lim=span+8;
 const xy=(y,x)=>[329+x*199/lim,222+y*199/lim];
 for(let j=-2;j<=2;j++){
 const f=j*span/2,[x,y]=xy(f,f),colour=j?'#dfe5ed':'#a4b1c3';
 line(a,x,23,x,422,colour);line(a,130,y,528,y,colour);
 label(a,95,y+7,f);label(a,x,454,f);
 }
 points=[];
 const max=r?1:Math.max(1e-6,...d.vectors.map(z=>Math.abs(z[0])));
 for(let i=0;i<(r?d.count:120);i++){
 const [y,x]=siteAt(d,i),v=r?cosine(d,i):d.vectors[i][0];
 const radius=r?1.45:3.3+4*Math.sqrt(Math.abs(v)/max);
 for(const sign of [1,-1]){
 const [xx,yy]=xy(y*sign,x*sign);points.push([xx,yy,i]);a.globalAlpha=r?.25+.56*Math.abs(v):.85;dot(a,xx,yy,radius,tone(v));
 }}
 a.globalAlpha=1;
 if(chosen!=null)for(const [x,y,i] of points)if(i===chosen){dot(a,x,y,10,'#15203b');dot(a,x,y,6,'white')}
 const cx=318,cy=231;
 for(const rad of [57,114,172]){b.beginPath();b.arc(cx,cy,rad,0,Math.PI*2);b.lineWidth=1.5;b.strokeStyle='#dae1e9';b.stroke()}
 line(b,123,cy,513,cy);line(b,cx,42,cx,420);
 label(b,539,cy+7,'0°');label(b,92,cy+7,'180°');label(b,cx,30,'90°');label(b,cx,455,'−90°');
 if(r){
 const hist=new Array(48).fill(0);for(const a of d.angles)hist[Math.round((a+360)/7.5)%48]++;
 const peak=Math.max(...hist);for(let i=0;i<48;i++){
 const theta=i*Math.PI/24;const radius=172*hist[i]/peak;
 b.beginPath();b.moveTo(cx,cy);b.arc(cx,cy,radius,-theta-.056,-theta+.056);b.fillStyle=tone(Math.cos(theta));b.globalAlpha=.86;b.fill()
 }
 }else{
 const hi=Math.max(.001,...d.vectors.map(v=>Math.hypot(...v)));
 d.vectors.forEach(([u,v],i)=>{const x=cx+172*u/hi,y=cy-172*v/hi;b.globalAlpha=chosen==null||i===chosen?.75:.2;line(b,cx,cy,x,y,tone(u),i===chosen?5:2);dot(b,x,y,4,tone(u))})
 }
 b.globalAlpha=1;
}
function nearest(e){
 const c=$('scatter').getBoundingClientRect(),x=640*(e.clientX-c.x)/c.width,y=476*(e.clientY-c.y)/c.height;
 let min=400,id=null;
 for(const [u,v,i] of points){const dist=(x-u)**2+(y-v)**2;if(dist<min){id=i;min=dist}}
 return id;
}
$('scatter').onpointermove=e=>{if(chosen==null)info(nearest(e))};
$('scatter').onpointerleave=()=>info(chosen);
$('scatter').onclick=e=>{const v=nearest(e);chosen=v===chosen?null:v;draw();info(chosen);if(model==='f'){setView('f');if(chosen!=null)$('stage').scrollIntoView({block:'center'})}};
function table(){
 $('history').hidden=items.length===0;
 $('rows').replaceChildren();
 for(const item of items){
 const row=$('rows').insertRow();if(item===active)row.className='active';
 const button=document.createElement('button');button.textContent=item.file;button.title=item.file;button.onclick=()=>{stop();show(item);$('stage').scrollIntoView({block:'center'})};row.insertCell().append(button);
 for(const k of ['f','r','m','d','g']){
  const d=item.report[k],cell=row.insertCell();
  cell.textContent=fmt(displayed(k,d)[0],4)+(d.match?' ✓':'');
  if(k==='m'&&d.phaseMatch&&!d.channelMatch)cell.title='Phase score';
 }
 row.insertCell().textContent=summary(item.report);
 row.insertCell().textContent=matchedProviders(item.report).join(', ')||'—'
 }
}
function stop(){epoch++;clearTimeout(stopTimer);if(busy){worker?.terminate();worker=null}busy=false;$('status').hidden=true;$('drop').hidden=true}
function notify(text,err=false){
 $('status').hidden=false;$('status').classList.toggle('error',err);$('progress').textContent=text;$('cancel').textContent=err?'Dismiss':'Cancel'
}
function run(bytes,progress){
 return new Promise((resolve,reject)=>{
  if(!worker)worker=createEngine();
  worker.onmessage=({data})=>{
    if(data.status){notify(progress+' · '+data.status);return}
    clearTimeout(stopTimer);data.report?resolve(data.report):reject(Error(data.error))
  };
  const fail=()=>{clearTimeout(stopTimer);worker?.terminate();worker=null;reject(Error('Analysis stopped. Try a smaller file.'))};
  worker.onerror=fail;stopTimer=setTimeout(fail,150000);worker.postMessage({bytes},[bytes])
 })
}
async function openFiles(files){
 if(!files.length)return;stop();busy=true;
 const id=epoch,failures=[];
 for(let i=0;i<files.length;i++){
  const f=files[i],str=(i+1)+' of '+files.length+' · '+f.name;
  notify(str+' · Reading locally…');
  try{
   if(f.size>24*1024*1024)throw Error('Choose an image under 24 MiB.');
   const buffer=await f.arrayBuffer();if(id!==epoch)return;
   const a=new Uint8Array(buffer);
   if(!((a[0]===255&&a[1]===216)||(a[0]===137&&a[1]===80&&a[2]===78&&a[3]===71)))throw Error('Choose a JPEG or PNG file.');
   const data=await run(buffer,str);if(id!==epoch)return;
   const uri=URL.createObjectURL(new Blob([f],{type:'image/'+data.format.toLowerCase()}));
   const item={report:data,file:f.name,uri};
   items.push(item);show(item)
  }catch(e){if(id!==epoch)return;failures.push(f.name+' — '+e.message)}
 }
 if(id!==epoch)return;
 busy=false;$('status').hidden=true;
 if(failures.length)notify(failures.length+' skipped. '+failures.slice(0,2).join('  '),true)
}
$('choose').onclick=()=>$('file').click();
$('file').onchange=e=>{const files=[...e.target.files];e.target.value='';openFiles(files)};
$('cancel').onclick=stop;
$('clear').onclick=()=>{stop();for(const item of items)URL.revokeObjectURL(item.uri);items=[];worker?.terminate();worker=null;show(samples[0])};
document.addEventListener('dragover',e=>{if(e.dataTransfer.types.includes('Files')){e.preventDefault();$('drop').hidden=false}});
document.addEventListener('dragleave',e=>{if(!e.relatedTarget)$('drop').hidden=true});
document.addEventListener('drop',e=>{e.preventDefault();$('drop').hidden=true;openFiles([...e.dataTransfer.files])});
document.addEventListener('paste',e=>{if(e.clipboardData.files.length)openFiles([...e.clipboardData.files])});
function modal(title,html){
 $('modalTitle').textContent=title;$('contents').innerHTML=html;$('modal').showModal();$('contents').scrollTop=0
}
$('evidence').onclick=()=>modal('Test results',$('study').innerHTML);
$('shut').onclick=()=>$('modal').close();
$('modal').onclick=e=>{if(e.target===$('modal')&&(e.clientX<$('modal').getBoundingClientRect().left||e.clientX>$('modal').getBoundingClientRect().right||e.clientY<$('modal').getBoundingClientRect().top||e.clientY>$('modal').getBoundingClientRect().bottom))$('modal').close()};
$('credits').onclick=()=>modal('Sources & licences',$('sources').innerHTML);
$('gridInfo').onclick=()=>modal('Pixel grid','<p>This grid appears in some OpenAI images. It does not affect the result.</p><p>Cutoff 0.250 · 480–2,400 px per side.</p>');
$('help').onclick=()=>modal('How it works',$('about').innerHTML);
function download(filename,body,type){
 const url=URL.createObjectURL(new Blob([body],{type})),a=document.createElement('a');a.href=url;a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(url),15000);
}
function exportCSV(){
 const cell=v=>'"'+String(v??'').replace(/"/g,'""')+'"';
 const rows=[['file','width','height','ring','ring_match','fourteen','fourteen_match','grid','grid_match','result','multichannel','multichannel_match','phase_a','phase_b','support','phase_match','diamond','diamond_match','square','landscape','portrait','matched_reference_providers']];
 for(const {file,report:d} of (items.length?items:[active]))rows.push([/^[\s=+@-]/.test(file)?"'"+file:file,d.f.width,d.f.height,d.r.score,d.r.match,d.f.score,d.f.match,d.g.score,d.g.match,summary(d),
  d.m.score,d.m.match,d.m.phase2,d.m.phase15,d.m.support,d.m.phaseMatch,
  d.d.score,d.d.match,d.d.scores?.square,d.d.scores?.landscape,d.d.scores?.portrait,matchedProviders(d).join(', ')]);
 download('Fourteen.csv',rows.map(r=>r.map(cell).join(',')).join('\r\n'),'text/csv;charset=utf-8')
}
$('csv').onclick=exportCSV;
$('export').onclick=()=>{
 modal('Export results','<button id="json" class="primary">Selected image · JSON</button><button id="download" class="outline">'+(items.length?'Session':'Example')+' · CSV</button>');
 $('download').onclick=exportCSV;
 $('json').onclick=()=>download('Fourteen.json',JSON.stringify({version:'2.0',file:active.file,result:summary(report),
  referenceProviders:Object.fromEntries(keys.map(k=>[labels[k],providers[k]])),
  matchedReferenceProviders:matchedProviders(report),report,ringFrequencies:sites,units:'Ring cosines are scaled by 1000 and angles are in degrees.'}),'application/json');
};
for(const item of samples){
 const b=document.createElement('button'),img=new Image();img.src=item.thumb;img.alt=item.name;b.title=item.name;b.append(img);b.onclick=()=>example(item);$('gallery').append(b);
}
for(const id of ['help','choose','export','evidence'])$(id).setAttribute('aria-label',$(id).textContent);
show(samples[0]);

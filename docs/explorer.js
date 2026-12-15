"use strict";
const $=id=>document.getElementById(id);
function createEngine(){return new Worker('./dual-worker.js')}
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
function summary(d){
 if(d.r.match && d.f.match)return 'Both fingerprints match';
 if(d.f.match && d.g.match)return 'Fourteen and grid match';
 if(d.f.match)return 'Fourteen fingerprint match';
 if(d.r.match)return 'Ring fingerprint match';
 if(d.r.score==null)return 'Partial result';
 return d.g.match?'Grid match only':'No fingerprint match';
}
const caps=[
 'This GPT Image 2 seahorse meets the Ring threshold. Try the ladybird to see a Fourteen match.',
 'This Gemini image matches Fourteen. Compare the two frequency maps to see how the models differ.',
 'The Highland calf came from GPT Image 2. It matches both fingerprints, so a match alone cannot identify its source.',
 'This photograph comes from the scikit-image collection. It has too few pixels for Ring.',
 'This OpenAI example matches Ring. Compare its score with the seahorse and Highland calf.',
 'This is the original rose. Select the next two images to compare the Fourteen scores.',
 'Blurring the rose lowered the Fourteen score from 54.46 to 6.26. It still clears the threshold.',
 'The regenerated rose also matches Fourteen. The original scored 54.46 and this version scored 6.68.'
];
const routes={free:'Free alignment',centre:'Centred',full:'Full frame'};
let active,report,model='r',view='',points=[],chosen=null,worker=null,epoch=0,items=[],busy=false,stopTimer;
const tone=(v,key=model)=>v<0?'#dd6931':key==='r'?'#354de1':'#00816c';
const attr=(id,on)=>$(id).setAttribute('aria-pressed',String(on));
function card(k){
 const d=report[k],r=k==='r',cut=fmt(d.threshold,r?3:4);
 const lo=r?Math.min(-.10,Math.floor(d.score*10)/10):Math.min(-2,Math.floor(d.score)),hi=r?Math.max(.5,Math.ceil(d.score*10)/10):Math.max(10,Math.ceil(d.score/5)*5);
 const pos=x=>Math.max(0,Math.min(100,100*(x-lo)/(hi-lo)));
 const status=d.match==null?'Unavailable':d.match?icon('check')+'Match':'Below cutoff';
 let el='<div class="model '+k+(d.match?' yes':'')+'"><div class="row"><div class="modelTitle">'+icon(r?'circle':'wave')+'<div><b>'+(r?'Ring':'Fourteen')+'</b><span>'+(r?'OpenAI':'Gemini')+'</span></div></div><span class="badge">'+status+'</span></div>';
 if(d.score==null)return el+'<p style="font-size:13px;margin-top:12px">'+(d.reason==='contrast'?'Not enough usable frequencies.':'Try a higher-resolution image.')+'</p></div>';
 const value=fmt(d.score,r?4:3);
 const a=pos(d.score),b=pos(0);
 return el+'<div class="score"><strong>'+value+'</strong><span>Threshold &nbsp;<b>'+cut+'</b></span></div><div class="track" aria-hidden="true"><i style="left:'+Math.min(a,b)+'%;width:'+Math.abs(b-a)+'%;'+(a<b?'transform:rotate(180deg)':'')+'"></i><em style="left:'+pos(d.threshold)+'%"></em></div><div class="scale"><span>'+fmt(lo,r?1:0)+'</span><span>'+(r?d.count.toLocaleString('en-GB')+' frequencies':'120 frequencies · '+routes[d.route])+'</span><span>'+fmt(hi,r?1:0)+'</span></div></div>';
}
function show(item){
 active=item;report=item.report;
 const {f,r,g}=report;
 $('photo').src=item.uri;$('photo').alt=item.name||'Local image';$('filename').textContent=item.file;
 $('size').textContent=f.width+' × '+f.height+' · '+report.format;
 $('sampleTitle').textContent=item.name||'';
 for(let i=0;i<samples.length;i++)$('gallery').children[i].setAttribute('aria-pressed',String(item===samples[i]));
 $('verdict').textContent=summary(report);
 $('resultType').textContent=item.name?'Example results':'Your image';
 $('detail').textContent=f.match&&r.match?'The image shares both statistical patterns. Each model reached its own threshold.':
  f.match&&g.match?'Fourteen flagged its fingerprint. The separate grid check also found a repeating pattern.':
  f.match?'Fourteen found a pattern seen in Gemini and Imagen reference images.':
  r.match?'Ring found a pattern seen in the GPT Image 2 reference images.':
  r.match==null?'Fourteen fell below its threshold. Ring could not assess this file.':
  g.match?'Only the separate grid check reached its threshold. Neither fingerprint matched.':
  'Both scores fell below their thresholds. This result leaves the source of the image open.';
 $('results').innerHTML=card('r')+card('f');
 $('gridValue').textContent=g.score==null?'Unavailable':(g.match?'Grid match':'Below cutoff')+' · '+fmt(g.score);
 const idx=samples.indexOf(item);
 $('exampleInfo').textContent=idx>=0?caps[idx]:'Each score has its own scale. A match indicates a shared statistical pattern and cannot establish the source of an image.';
 $('ringMap').disabled=$('rTab').disabled=r.score==null;
 setView('');setModel(r.score!=null&&(r.match||!f.match)?'r':'f');fit();table();
}
function fit(){
 if(!report)return;
 const {width:w,height:h}=report.f,s=Math.min($('stage').clientWidth/w,$('stage').clientHeight/h);
 $('frame').style.width=Math.floor(w*s)+'px';$('frame').style.height=Math.floor(h*s)+'px';
}
new ResizeObserver(fit).observe($('stage'));
function mapGrid(){return view==='f'&&model==='f'&&chosen!==null?report.f.maps[chosen]:report[view].grid}
function mapLabel(){if(view)$('mapinfo').textContent=(view==='r'?'Ring':'Fourteen')+(view==='f'&&model==='f'&&chosen!==null?' · One frequency':'')+' · '+(view==='r'?'Blue':'Teal')+' raises the score, orange lowers it'}
function setView(k){
 view=k;attr('original',!view);attr('ringMap',k==='r');attr('fourMap',k==='f');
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
for(const k of ['r','f']){
 $(k+'Tab').onclick=()=>setModel(k);
 $(k==='f'?'fourMap':'ringMap').onclick=()=>{setModel(k);setView(k)}
}
function setModel(k){
 model=k;chosen=null;attr('rTab',k==='r');attr('fTab',k==='f');
 if(view)setView(k);
 const d=report[k],r=k==='r';
 $('note').textContent=r?'Ring compares the phase of brightness waves across the frame. Blue points agree with the reference. Orange points oppose it.':'Fourteen measures a repeating lattice. Teal points raise its score. Orange points lower it. Select a point to map its contribution.';
 $('phaseLabel').textContent=r?'Phase difference':'Weighted phase';
 $('polarNote').textContent=r?'More points to the right indicate closer alignment.':'Each vector shows a weighted frequency contribution.';
 const rows=r?[['Measured sites',d.count.toLocaleString('en-GB')],['Mean cosine',fmt(d.score,5)],['Match threshold',fmt(d.threshold)],['Margin',signed(d.score-d.threshold,4)]]:
 [['Core frequencies',signed(d.core)],['Other frequencies',signed(d.rest)],['Adjustment',signed(d.bias+Object.values(d.adjustments).reduce((s,x)=>s+x,0))],['Total score',fmt(d.score,4)]];
 $('numbers').innerHTML=rows.map(([a,b])=>'<div class="numline"><span>'+a+'</span><b>'+b+'</b></div>').join('');
 info(null);draw()
}
function info(i){
 const el=$('inspect');el.replaceChildren();const d=report[model];
 if(i==null){el.textContent=model==='r'?'The cutoff uses the average over all measured sites. One strongly aligned wave cannot establish a match.':'Select a dot on the map to see its fitted position and contribution to the Fourteen score.';return}
 const r=model==='r',site=r?sites[d.indices?.[i]??i]:d.sites[i];
 el.textContent='('+site.join(', ')+') · '+(r?'Phase offset '+d.angles[i]+'° · Cosine '+signed(d.cosines[i]/1000):signed(d.vectors[i][0],5)+' score units · Fitted at '+d.positions[i].map(v=>fmt(v,1)).join(', '));
 if(chosen!=null){
 const clear=document.createElement('button');clear.textContent='Clear selection ×';clear.onclick=()=>{chosen=null;info(null);draw();if(view)setView(view)};el.append(document.createElement('br'),clear);
 }
}
function draw(){
 const d=report[model],r=model==='r',a=$('scatter').getContext('2d'),b=$('polar').getContext('2d');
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
 const [y,x]=r?sites[d.indices?.[i]??i]:d.sites[i],v=r?d.cosines[i]/1000:d.vectors[i][0];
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
 for(const k of ['r','f','g'])row.insertCell().textContent=fmt(item.report[k].score,4);
 row.insertCell().textContent=summary(item.report)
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
  const fail=()=>{clearTimeout(stopTimer);worker?.terminate();worker=null;reject(Error('The analysis stopped. Check your connection and try a smaller file or another browser.'))};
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
$('evidence').onclick=()=>modal('Fingerprint test results',$('study').innerHTML);
$('shut').onclick=()=>$('modal').close();
$('modal').onclick=e=>{if(e.target===$('modal')&&(e.clientX<$('modal').getBoundingClientRect().left||e.clientX>$('modal').getBoundingClientRect().right||e.clientY<$('modal').getBoundingClientRect().top||e.clientY>$('modal').getBoundingClientRect().bottom))$('modal').close()};
$('credits').onclick=()=>modal('Sources & licences',"<h3>Fourteen + Ring</h3><p><a href=\"https://github.com/vitotitto/synthid-fingerprint-analysis-update-fourteen\" target=\"_blank\" rel=\"noopener\">Project and source code</a> by vitotitto. <a href=\"./notices.txt\" target=\"_blank\" rel=\"noopener\">Fourteen example credits and software licences</a>.</p><h3>OpenAI examples</h3><p>Mark Adams, <a href=\"https://huggingface.co/datasets/bigdatamark/synthid-research/tree/af707a1b8823b277f260a1ebfbae3c9877d3d897\" target=\"_blank\" rel=\"noopener\">SynthID Research Set</a>, 2026. Prompt curation and dataset metadata under <a href=\"https://creativecommons.org/licenses/by/4.0/\" target=\"_blank\" rel=\"noopener\">CC BY 4.0</a>.</p><p>Seahorse and Highland calf come from gpt-image-2/072.png and gpt-image-2/095.png. Fox comes from gpt-image-2.5-flare/1.png. Display names are shortened and gallery thumbnails are reduced. Scores use the original files.</p>");
const aboutGrid='<p>The grid check measures 112 repeating frequencies in brightness and two colour differences. It follows the pixel dimensions of the image. A score of 0.250 or higher resembles the grid learned from GPT Image 2.</p><p>This extra check looks for a regular grid of pixels. It stays separate from the two fingerprint scores. Only images at least 480 pixels on each side and no more than 2,400 pixels on the long side are scored.</p><h3>What the new test showed</h3><p>Ring matched 200 of 200 held-out images from the original GPT collection, then 5 of 15 new OpenAI generations. The grid matched 12 of the 15 originals and none after resizing to 1,000 × 1,000. One forest image also crossed Fourteen’s threshold. Use original files when possible.</p>';
$('gridInfo').onclick=()=>modal('Rendering grid',aboutGrid);
$('help').onclick=()=>modal('How it works','<p>Choose <b>Upload your images</b>, drop files onto the page or paste an image. Use JPEG or opaque PNG files. Select several to compare them. On first use, your browser downloads about 31 MiB of analysis tools from this site. Your images are analysed locally in this tab. Examples use saved results from the same models.</p><h3>Ring · OpenAI</h3><p>Ring measures phase agreement at 8,192 frequencies learned from 196 GPT Image 2 images. The score is a mean cosine, from −1 to 1. A match starts at 0.050. Edits can weaken the pattern. Ring may be unable to score small images.</p><h3>Fourteen · Gemini</h3><p>The original model measures 120 frequencies after a resize and JPEG pass. It tries several alignments. The selected score must exceed 3.66856565. It can also match images from other sources.</p><p><a href="./classic.html">Open the original Fourteen explorer</a> for the wave reconstruction and rose comparison.</p><h3>Reading the result</h3><p>The app flags a fingerprint when its score meets the model’s matching rule. The dark tick marks the threshold. Compare each score with its own threshold. The scores use different scales and cannot tell you the probability that a particular tool made the image.</p><h3>Reading the maps</h3><p>Colour shows which areas raise or lower the score, with other model choices fixed. These maps do not locate edits. The frequency plot mirrors each point because the input is real. Ring shows a histogram of phase differences, with perfect agreement pointing right. Fourteen shows weighted contributions.</p><h3>Rendering grid</h3>'+aboutGrid+'<h3>Limits and privacy</h3><p>Use one-frame files up to 24 megapixels and 24 MiB. The site receives requests for app files and examples. Your selected images stay in the browser. Clear the session or close the tab to release images. Only exported files persist.</p>');
function download(filename,body,type){
 const url=URL.createObjectURL(new Blob([body],{type})),a=document.createElement('a');a.href=url;a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(url),15000);
}
function exportCSV(){
 const cell=v=>'"'+String(v??'').replace(/"/g,'""')+'"';
 const rows=[['file','width','height','ring','ring_match','fourteen','fourteen_match','grid','grid_match','result']];
 for(const {file,report:d} of (items.length?items:[active]))rows.push([/^[\s=+@-]/.test(file)?"'"+file:file,d.f.width,d.f.height,d.r.score,d.r.match,d.f.score,d.f.match,d.g.score,d.g.match,summary(d)]);
 download('Fourteen-Ring.csv',rows.map(r=>r.map(cell).join(',')).join('\r\n'),'text/csv;charset=utf-8')
}
$('csv').onclick=exportCSV;
$('export').onclick=()=>{
 modal('Export results','<p>The JSON includes the selected image’s scores, frequencies and contribution maps. The CSV contains '+(items.length?'all '+items.length+' local session results':'the current example')+'. Neither export includes image pixels.</p><button id="json" class="primary">Selected image · JSON</button><button id="download" class="outline">Scores · CSV</button>');
 $('download').onclick=exportCSV;
 $('json').onclick=()=>download('Fourteen-Ring.json',JSON.stringify({version:'1.0',file:active.file,result:summary(report),report,ringFrequencies:sites,units:'Ring cosines are scaled by 1000 and angles are in degrees.'}),'application/json');
};
for(const item of samples){
 const b=document.createElement('button'),img=new Image();img.src=item.thumb;img.alt=item.name;b.title=item.name;b.append(img);b.onclick=()=>example(item);$('gallery').append(b);
}
for(const id of ['help','choose','export'])$(id).setAttribute('aria-label',$(id).textContent);
show(samples[0]);

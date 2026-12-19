
'use strict';
const byId=id=>document.getElementById(id);
const $=s=>document.querySelector(s);
const git='https://github.com/Hanyu-Meng/ChoirTrace';
const dir=git+'/tree/main/';
const color={S:'#bb9bff',A:'#55d9d0',T:'#ffbf6e',B:'#81b5ff'};
const families=Object.keys(color);
const icons={
  down:'M6 9l6 6 6-6', arrow:'M4 12h16m-6-6 6 6-6 6',out:'M6 18 18 6M6 6h12v12',
  reload:'M20 5v6h-6M4 19v-6h6M5 9a8 8 0 0 1 14-2l1 4M4 13l1 4a8 8 0 0 0 14-2',
  cloud:'M7 18H6a4 4 0 0 1-1-7.9A7 7 0 0 1 18.7 9 4.5 4.5 0 0 1 18 18h-1m-5 2V10m-4 4 4-4 4 4',
  chip:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  flask:'M9 3h6m-5 0v7L4 19q-1 2 2 2h12q3 0 2-2l-6-9V3M8 14h8',
  shield:'M12 2 4 5v6q0 7 8 11 8-4 8-11V5zM8.5 12l2.5 2.5 5-5',
  clock:'M12 7v5l4 2M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0',
  play:'M7 4v16l13-8Z', pause:'M8 5v14m8-14v14',music:'M3 11v2m4-7v12m5-15v18m5-14v10m4-7v4',
  zoom:'M10 7v6m-3-3h6m2.6 5.6 5.4 5.4M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0',
  check:'M5 12l4 4L19 6',list:'M4 6h2m4 0h10M4 12h2m4 0h10M4 18h2m4 0h10',
  download:'M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4'
};
const ic=(k,s=17)=>`<svg aria-hidden="true" width="${s}" height="${s}" viewBox="0 0 24 24" fill="${k==='play'?'currentColor':'none'}" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[k]}"/></svg>`;
const escapeText=x=>String(x??'').replace(/[<>&"']/g,c=>({'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;',"'":'&#39;'}[c]));
let en=localStorage.getItem('choirtrace-lang')==='en';
const tr=(zh,eng)=>en?eng:zh;
// Keep the existing results available even if an optional asset has not reached the CDN.
const review = typeof recoveryUI === 'undefined' ? {
 heading:()=>`<div class="heading"><h1>${tr('制谱数据','Score data')}</h1><button id="refresh">${tr('重新载入','Reload')}</button></div>`,
 page:()=>`<section class="card panel"><p>${tr('图表暂时未加载。请重新载入，或先阅读数据摘要。','Diagrams are unavailable. Reload or read the summary.')}</p>
  <a class="more" href="${git}/blob/main/${en?'README.md':'README.zh-CN.md'}">${tr('查看摘要','Read summary')} ${ic('out')}</a></section>`,
 link:()=>'',reset:()=>{},bind:()=>{byId('refresh').onclick=()=>location.reload();}
} : recoveryUI;
const n=x=>Number(x).toLocaleString('en-US');
const fmt=(v,d=3)=>Number.isFinite(v)?v.toFixed(d):'—';
const gb=b=>(b/1e9).toFixed(2);
const pc=(num,den)=>Math.min(100,num*100/den);
const familiesText=()=>[tr('女高音','Soprano'),tr('女低音','Alto'),tr('男高音','Tenor'),tr('男低音','Bass')];
let data,roll,voices,page,fold='val',filter='all',span=30,start=0,selected=new Set(families),playAt=0;
const navNames=()=>({overview:tr('概览','Overview'),experiments:tr('实验追踪','Experiments'),results:tr('结果分析','Results'),recovery:tr('制谱数据','Score data'),method:tr('研究方法','Method')});
const arms=['A1','A2','B1','B2','C1','C2','D1','D2'];
const decoders={A:'TCN + FiLM',B:'Conformer + FiLM',C:'MuScriptor',D:'MERT-v2 × MuScriptor'};
const runState=s=>({running:tr('训练中','Running'),done:tr('已完成','Complete'),failed:tr('未成功','Failed'),planned:tr('待训练','Planned')})[s];
const foldLabels=()=>({val:tr('合成验证','Synthetic validation'),you:'YouChorale',test:tr('内部测试','Internal test')});
const badge=(s,txt)=>`<span class="badge ${s}"><i></i>${txt}</span>`;
const intro=()=> {
 if(page==='recovery')return review.heading(voices?.recovery);
 const heading={overview:tr('研究概览','Research overview'),experiments:tr('实验追踪','Experiment tracker'),results:tr('结果与分析','Results & analysis'),method:tr('研究方法','Research method')}[page];
 const sub={overview:tr('从合唱混音中识别每个音符的声部、音高与起止时间。','Tracing each note in a choral mix to its voice, pitch, onset and release.'),
  experiments:tr('四条模型路径，八组配对实验。展开查看每次运行的参数和损失曲线。','Four model families and eight study arms. Open a row for runs, seeds and loss curves.'),
  results:tr('分声部转录看演唱时间，制谱看小节、拍位和时值。','Transcription measures performed time. Notation measures bars, beats and written duration.'),
  method:tr('训练时利用分轨提供监督，推理时只给模型一条混音。','Teach with isolated vocal stems. Transcribe from a single mix.')}[page];
 const when=data.updatedAt.replace('T',' ').slice(0,16)+' UTC';
 return `<div class="heading"><div><h1>${heading}</h1><p>${sub}</p></div><div class="stamp">${ic('clock',15)}<span>${tr('训练快照','Training snapshot')} <time datetime="${data.updatedAt}">${when}</time></span><button id="refresh" aria-label="${tr('刷新进度','Refresh progress')}" title="${tr('刷新进度','Refresh progress')}">${ic('reload',15)}</button></div></div>`;
};
function summary(){
 const t=data.transfer;
 const pct=pc(t.received,t.total);
 const core=data.runs.filter(isCore);
 const done=new Set(core.filter(r=>r.state==='done').map(r=>r.arm)).size;
 const running=data.runs.filter(r=>!r.smoke&&r.state==='running').length;
 const line=(f)=>`<div class="line"><span style="width:${f}%"></span></div>`;
 const col=(id,icon,label,big,end,foot)=>`<div class="stat ${id}"><div class="stat-key">${ic(icon,18)}${label}</div><div class="stat-val">${big}<small>${end}</small></div><div class="stat-desc">${foot}</div></div>`;
 return `<section class="summary card">
 ${col('transfer','cloud',tr('数据传输','Data transfer'),(t.approximate?'≈ ':'')+(t.verified?100:Math.min(99.9,Math.floor(pct*10)/10)).toFixed(1)+'%',line(pct),`${gb(t.received)} / ${gb(t.total)} GB · ${t.verified?tr('已校验','Verified'):t.approximate?tr('估算','Est.'):t.received>=t.total?tr('待校验','Verifying'):tr('已接收','Received')}`)}
 ${col('model','chip',tr('预训练权重','Pretrained models'),'2 <i>/ 2</i>',ic('check',16),'MERT-v2 · MuScriptor-small')}
 ${col('tests','shield',tr('本地代码测试','Local checks'),'197 <i>/ 197</i>',ic('check',16),tr('含基线、制谱与调度','Includes notation & scheduling'))}
 ${col('training','flask',tr('主实验完成','Study arms complete'),done+' <i>/ 8</i>','',running?`${running} ${tr(done===8?'项对照训练中':'项训练中',done===8?'controls running':'running')}`:done===8?tr('八组主实验已完成','All study arms complete'):!t.verified?tr('等待数据验收','Awaiting data verification'):!data.split?tr('等待作品分组','Grouping works'):!data.qaSongs?tr('等待标签质检','Checking labels'):tr('查看实验追踪','See experiment tracker'))}
 </section>`;
}

function piano(){
 const desc=tr('基于合成四声部正弦信号，尚未微调。','Synthetic SATB tones before adaptation.');
 return `<div class="feature"><article class="roll card">
 <div class="rolltop"><div class="rolltitle">${ic('music',22)}<h2>${tr('声部钢琴卷帘','Voice piano roll')}</h2><span>D2</span></div>
 <div class="range">${[30,5].map(x=>`<button data-span="${x}" aria-pressed="${span===x}">${x+' s'}</button>`).join('')}</div></div>
 <div class="controls"><div class="legend">${families.map((f,i)=>`<button class="part" data-part="${f}" aria-pressed="${selected.has(f)}" title="${familiesText()[i]}" style="--voice:${color[f]}"><i></i>${f} <span>${familiesText()[i]}</span></button>`).join('')}</div>
 <div class="windows" ${span===30?'hidden':''}><button id="left" aria-label="${tr('前一窗','Previous')}">‹</button><b id="window"></b><button id="right" aria-label="${tr('后一窗','Next')}">›</button></div></div>
 <div id="chart" role="img" aria-label="${tr('按 MIDI 音高和时间对照参考与预测','Reference and predicted notes by time and MIDI pitch')}"><canvas id="roll"></canvas><span id="cursor"></span><div id="tip" hidden></div></div>
 <div class="player"><button id="play">${ic('play',14)}${tr('试听参考','Play reference')}</button><span id="timer"></span><span class="explain">${desc}</span></div>
 </article>
 <aside class="diagnosis card"><div class="between"><div class="kicker">${tr('微调前诊断','Before fine-tuning')}</div><span class="chip">D2</span></div>
 <h2>${tr('音高对了，声部呢？','Right notes, wrong voices')}</h2>
 <p>${tr('首个和弦的四个音高全部检出，却都被分给了女低音 A2。','All four pitches of the opening chord were detected. Every one was assigned to alto A2.')}</p>
 <div class="chord">${roll.reference.slice(0,4).map(([v,p])=>`<div><b>${p}</b><span class="v${v[0]}">${v}</span>${ic('arrow',15)}<span class="vA">${roll.predicted.find(e=>e[1]===p&&e[2]<.05)?.[0]||'—'}</span></div>`).join('')}</div>
 <div class="compare"><div><b>60</b><small>${tr('参考音符','Reference')}</small></div><div><b>1,061</b><small>${tr('预测音符','Predicted')}</small></div><div><b>30<em> ms</em></b><small>${tr('预测时长中位数','Median length')}</small></div></div>
 <a class="more" href="${page==='overview'?'#results':'https://github.com/Hanyu-Meng/ChoirTrace/blob/main/experiments/d2/standard.json'}">${page==='overview'?tr('查看错误分析','Inspect errors'):tr('查看原始诊断','Raw diagnostic')}${ic('arrow',15)}</a></aside></div>`;
}


let bounds,hits=[],ac,t0,raf,master;
const seconds=t=>String(Math.floor(t/60)).padStart(2,'0')+':'+String(Math.floor(t%60)).padStart(2,'0');
function draw(){
 const c=byId('roll'); if(!c||!roll)return;
 const w=c.clientWidth,h=c.clientHeight,k=window.devicePixelRatio||1;
 c.width=Math.round(w*k);c.height=Math.round(h*k);
 const g=c.getContext('2d');g.scale(k,k);
 const l=w<470?31:39,r=w-11,mid=Math.floor((h-22)/2),a=30,b=mid+27,hh=mid-33;
 const x=t=>l+(t-start)/span*(r-l),y=(p,top)=>top+(98-p)/70*hh;
 bounds={l,r};hits=[];
 function text(str,x,y,size=11,col='#aaaec4',align='left',bold='400'){
  g.font=`${bold} ${size}px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif`;g.fillStyle=col;g.textAlign=align;g.fillText(str,x,y);
 }
 const tick=w<420&&span===30?10:span===30?5:1;
 for(const [id,top,title] of [['reference',a,tr('参考','Reference')],['predicted',b,tr('预测','Prediction')]]){
  const notes=roll[id].filter(([v,p,on,off])=>selected.has(v[0])&&on<start+span&&off>start);
  text(title+'   '+n(notes.length),0,top-9,12,'#e9eaf8','left','550');
  for(const p of [36,48,60,72,84,96]){
   const ty=y(p,top);text('C'+(p/12-1),0,ty+3,10);
   g.fillStyle='#ffffff10';g.fillRect(l,Math.round(ty),r-l,1);
  }
  for(let t=start;t<=start+span;t+=tick){
   g.fillStyle='#ffffff17';g.fillRect(Math.round(x(t)),top,1,hh);
   if(id==='predicted')text(t+'s',x(t),h-4,10,'#bbbed4','center');
  }
  for(const [v,p,on,off] of notes){
   const left=Math.max(l,x(on)),width=Math.max(1.7,Math.min(r,x(off))-left-1.2);
   const yy=y(p,top);const bh=id==='reference'?5:3.4;
   g.globalAlpha=id==='reference' ? .96 : .84;g.fillStyle=color[v[0]];
   g.beginPath();g.roundRect(left,yy-bh/2,width,bh,Math.min(width/2,2));g.fill();g.globalAlpha=1;
   hits.push({x:left,y:yy,w:width,v,p,on,off,title});
  }
 }
 if(span===5){
  byId('left').disabled=start===0;byId('right').disabled=start+span>=30;byId('window').textContent=`${start}–${start+span} s`;
 }
 position(playAt);
}
function position(t){
 playAt=t;
 if(!byId('timer')||!bounds)return;
 byId('timer').textContent=seconds(t)+' / '+seconds(start+span);
 byId('cursor').style.opacity=(master||t>start)?'1':'0';byId('cursor').style.left=(bounds.l+(bounds.r-bounds.l)*Math.max(0,(t-start)/span))+'px';
}
function stopAudio(reset=false){
 review.reset();
 if(ac&&master){master.gain.setTargetAtTime(0,ac.currentTime,.008);for(const osc of master.nodes)osc.stop(ac.currentTime+.04);master=null;}
 cancelAnimationFrame(raf);
 if(byId('play'))byId('play').innerHTML=ic('play',14)+tr('试听参考','Play reference');
 if(reset)position(start);
}
async function play(){
 if(master){stopAudio();return;}
 try{
  ac??=new AudioContext();await ac.resume();
  if(!byId('play')||master)return;
  if(playAt>=start+span-.01)position(start);
  const now=ac.currentTime+.04; t0=now-playAt;
  master=ac.createGain();master.nodes=[];master.gain.value=.18;master.connect(ac.destination);
  for(const [v,p,on,off] of roll.reference){
   if(!selected.has(v[0])||off<=playAt||on>=start+span)continue;
   const begin=Math.max(now,t0+on),end=Math.min(t0+off,t0+start+span);
   const gain=ac.createGain(),osc=ac.createOscillator();
   gain.connect(master);osc.connect(gain);osc.frequency.value=440*Math.pow(2,(p-69)/12);
   gain.gain.setValueAtTime(0,begin);gain.gain.linearRampToValueAtTime(.56,Math.min(begin+.05,end));
   gain.gain.linearRampToValueAtTime(.001,end);osc.start(begin);osc.stop(end);master.nodes.push(osc);
  }
  byId('play').innerHTML=ic('pause',14)+tr('暂停','Pause');
  function step(){if(!master)return;const t=ac.currentTime-t0;if(t>=start+span){stopAudio(true);return;}position(Math.max(start,t));raf=requestAnimationFrame(step);}
  step();
 }catch{stopAudio();notice(tr('当前浏览器无法播放音频','Audio unavailable in this browser'));}
}
function initRoll(){
 if(!byId('roll'))return;
 draw();byId('play').onclick=play;
 const change=async fn=>{const active=!!master;stopAudio();fn();draw();if(active)await play();};
 document.querySelectorAll('[data-part]').forEach(btn=>btn.onclick=()=>{
  const v=btn.dataset.part;
  if(selected.has(v)&&selected.size===1){notice(tr('至少保留一个声部','Keep at least one part'));return;}
  change(()=>{if(selected.has(v))selected.delete(v);else selected.add(v);btn.setAttribute('aria-pressed',selected.has(v));});
 });
 document.querySelectorAll('[data-span]').forEach(btn=>btn.onclick=()=>change(()=>{
  span=Number(btn.dataset.span);start=span===30?0:Math.min(25,Math.floor(playAt/5)*5);
  document.querySelectorAll('[data-span]').forEach(x=>x.setAttribute('aria-pressed',Number(x.dataset.span)===span));
  $('.windows').hidden=span===30;
 }));
 for(const [k,sign] of [['left',-1],['right',1]])byId(k).onclick=()=>change(()=>{playAt=start=Math.min(25,Math.max(0,start+sign*5));});
 const c=byId('roll'),tip=byId('tip');
 c.onclick=e=>change(()=>{playAt=start+span*Math.max(0,Math.min(.999,(e.offsetX-bounds.l)/(bounds.r-bounds.l)));});
 c.onpointermove=e=>{
  const x=e.offsetX,y=e.offsetY;
  const best=hits.filter(t=>x>=t.x-2&&x<t.x+t.w+2&&Math.abs(t.y-y)<5).sort((a,b)=>Math.abs(a.y-y)-Math.abs(b.y-y))[0];
  tip.hidden=!best;if(!best)return;
  tip.textContent=`${best.title} · ${best.v} · MIDI ${best.p} · ${best.on.toFixed(2)}–${best.off.toFixed(2)} s`;
  tip.style.left=Math.max(0,Math.min(x+5,c.clientWidth-tip.offsetWidth))+'px';tip.style.top=Math.max(0,y-40)+'px';
 };
 c.onpointerleave=()=>tip.hidden=true;
}
const modes=()=>({base:tr('仅转录','Transcription'),aligned:tr('对齐分轨','Aligned stem'),mixture:tr('混音目标','Mixture'),shifted:tr('错时分轨','Shifted'),anonymous:tr('匿名查询','Anonymous'),unmasked:tr('无掩码','Unmasked')});
function miniChart(samples){
 if(!samples?.length)return '';
 const l=samples.map(p=>p.loss),mi=Math.min(...l),ma=Math.max(...l);
 const points=samples.map(({step,loss},i)=>`${5+490*(step-samples[0].step)/(samples.at(-1).step-samples[0].step||1)},${5+60*(ma-loss)/(ma-mi||1)}`).join(' ');
 return `<div class="loss"><div>${tr('训练损失','Training loss')} · ${fmt(l[0])} → ${fmt(l.at(-1))}</div><svg viewBox="0 0 500 70" role="img" aria-label="loss"><polyline points="${points}" stroke="#6647d6" fill="none" stroke-width="2" stroke-linecap="round"/></svg><div class="between"><span>${samples[0].step}</span><span>${samples.at(-1).step} ${tr('步','steps')}</span></div></div>`;
}
function runBlock(r){
 const label=r.smoke?tr('试跑','Pilot'):modes()[r.mode];
 return `<article class="run"><div><b>${displayRun(r)}</b> ${badge(r.state,runState(r.state))}<p>${label} · seed ${r.seed??'—'} · ${r.step??'—'} / ${r.steps} ${tr('步','steps')}</p></div>${miniChart(r.curve)}</article>`;
}
function table(){
 const count=arms.filter(a=>data.runs.some(r=>r.arm===a)).length;
 const kinds={all:tr('全部','All'),active:tr('有运行记录','With runs'),jepa:'JEPA'};
 return `<section class="card panel"><div class="between sectiontitle"><h2>${tr('实验矩阵','Experiment matrix')}<small>8</small></h2>
 <div class="seg">${Object.entries(kinds).map(([k,v])=>`<button data-filter="${k}" aria-pressed="${filter===k}">${v}</button>`).join('')}</div></div>
 <div class="gridrow cols"><span>ID</span><span>${tr('模型架构','Architecture')}</span><span>${tr('训练目标','Objective')}</span><span>${tr('主实验状态','Main study')}</span><span>${tr('训练步数','Steps')}</span></div>
 ${filter==='active'&&!count?`<p class="blank">${tr('暂时没有训练记录，数据验收后先做小规模试跑。','No training logs yet. Pilots follow data verification.')}</p>`:''}
 ${arms.filter(a=>filter==='all'||(filter==='jepa'?a[1]==='2':data.runs.some(r=>r.arm===a))).map(a=>{
  const list=data.runs.filter(r=>r.arm===a);
  const official=list.filter(isCore);
  const r=official.find(r=>r.state==='running')||official.find(r=>r.state==='done')||official.at(-1);
  const title=a[1]==='2'?'Voice-aware JEPA':tr('仅转录','Transcription');
  const extra={A:tr('轻量并行解码基线。','Lightweight parallel decoding baseline.'),B:tr('检验局部自注意力与卷积的贡献。','Evaluate local attention and convolution.'),C:tr('主比较。推理阶段只保留 Mel 音频前缀。','Primary contrast with only the Mel prefix at inference.'),D:tr('在 Mel 前缀上叠加 MERT 上下文，另测推理开销。','Add MERT context to the Mel prefix and measure its cost.')}[a[0]];
  return `<details><summary class="gridrow"><span class="tag ${a[0]}">${a}</span><b>${decoders[a[0]]}</b><span>${title}</span>${badge(r?.state||'planned',runState(r?.state||'planned'))}<span>${r?`${r.step??'—'} / ${r.steps}`:'—'}</span>${ic('down')}</summary><div class="detail"><p>${extra} ${tr('配对组','Pair')} ${a[0]}1 ↔ ${a[0]}2</p>${list.map(runBlock).join('')||`<p>${tr('尚无训练记录。','No recorded runs.')}</p>`}</div></details>`;
 }).join('')}</section>`;
}


function timeline(){
 const t=data.transfer;
 const stages=[
  [tr('数据打包','Packaging'),`${gb(t.packed)} / ${gb(t.source)} GB`,t.packed>=t.source],
  [tr('上传与校验','Upload & verify'),`${gb(t.received)} / ${gb(t.total)} GB`,t.verified],
  [tr('作品划分','Split by work'),data.split?`${data.split.train} / ${data.split.val} / ${data.split.test}`:tr('等待验收','Awaiting verification'),!!data.split],
  [tr('标签质检','Label QA'),data.qaSongs!=null?`${n(data.qaSongs)} ${tr('首可用','eligible songs')}`:tr('仅训练集','Training set only'),data.qaSongs!=null],
  [tr('训练与验证','Fit & evaluate'),`${data.runs.length} ${tr('次运行','runs')}`,arms.every(a=>data.runs.some(r=>r.arm===a&&r.results.some(s=>s.fold==='you')&&!r.smoke&&['base','aligned'].includes(r.mode)))]
 ];
 const first=stages.findIndex(s=>!s[2]);
 return `<section class="card panel trail"><h2>${tr('数据与训练流程','Data & training pipeline')}</h2><div>${stages.map(([name,text,done],i)=>`<div class="${done?'passed':(i===first||(i===1&&t.received>0))?'current':''}"><span>${done?ic('check',15):i+1}</span><b>${name}</b><small>${text}</small></div>`).join('')}</div></section>`;
}
const validF1=v=>Number.isFinite(v)&&v>=0&&v<=1;
const pctF1=v=>validF1(v)?`${(v*100).toFixed(2)}%`:'—';
// A seed and objective alone cannot distinguish fine-tuning from the frozen baseline.
const originalRuns={A1:'base01',A2:'aligned01',B1:'cfbase01',B2:'cfaligned01',C1:'c101',C2:'c201',D1:'d101',D2:'d201'};
const isCore=r=>!r.smoke&&r.seed===6416&&originalRuns[r.arm]===r.id&&r.mode===(r.arm[1]==='1'?'base':'aligned');
// Opaque IDs generated by the existing aggregate exporter. Keep private run paths off the site.
const isAdapted=r=>r.arm==='A1'&&r.mode==='base'&&r.seed===6416&&
 r.id===(r.smoke?'A1-46fcd551ae28':'A1-f68b45bb2f58');
const displayRun=r=>isAdapted(r)?(r.smoke?tr('E4 试跑','E4 pilot'):'E4 · MERT-v2'):escapeText(r.id);
function adaptationPanel(){
 const fit=data.runs.find(r=>!r.smoke&&isAdapted(r));
 if(!fit)return '';
 const strict=r=>r?.state==='done'?r.results.find(s=>s.fold==='val'&&s.preset==='strict'&&s.recordings===98):null;
 const a=strict(coreRun('A1')),b=strict(fit);
 const delta=(k)=>{
  if(!validF1(a?.[k])||!validF1(b?.[k]))return '—';
  const d=(b[k]-a[k])*100;
  return (d>0?'+':'')+d.toFixed(2)+tr(' 个百分点',' pp');
 };
 const row=(title,k)=>`<tr><th scope="row">${title}</th><td>${pctF1(a?.[k])}</td><td>${pctF1(b?.[k])}</td><td>${delta(k)}</td></tr>`;
 return `<section class="card panel exploration" id="mert-adaptation">
  <div class="between sectiontitle"><h2>${tr('E4 · 微调 MERT-v2 能改善转录吗？','E4 · Does tuning MERT-v2 help?')}</h2>
  ${badge(fit.state,runState(fit.state)+' · '+n(fit.step??0)+' / '+n(fit.steps))}</div>
  <div class="line"><span style="width:${pc(fit.step??0,fit.steps)}%"></span></div>
  <p>${tr('两组使用相同的 732 条训练录音和 TCN + FiLM 解码器。A1 冻结编码器，E4 同时更新 MERT-v2 第 17、18 层和解码器。','Both use the same 732 training recordings and TCN + FiLM decoder. A1 freezes the encoder. E4 updates MERT-v2 blocks 17 and 18 alongside the decoder.')}</p>
  <div class="scroll"><table><thead><tr>${[tr('合成验证','Synthetic validation'),tr('A1 冻结','A1 frozen'),tr('E4 微调','E4 tuned'),tr('变化','Change')].map(x=>`<th scope="col">${x}</th>`).join('')}</tr></thead>
   <tbody>${row(tr('起音宏 F1','Onset macro F1'),'macroF1')}${row(tr('含止音宏 F1','With offset'),'offsetF1')}</tbody></table></div>
  ${b&&fit.id==='A1-f68b45bb2f58'?`<p><strong>${tr('97 部作品中，71 部起音宏 F1 上升，26 部下降。','Onset macro F1 rose for 71 of 97 works and fell for 26.')}</strong> ${tr('男低音提升最大（+0.89 个百分点）。整体起音变化的 95% 作品配对区间为 [+0.10, +0.62] 个百分点。结果仅覆盖一个训练种子。','Bass improved most (+0.89 pp). The 95% work-paired interval for the overall onset change is [+0.10, +0.62] pp for this single seed.')}</p>`:''}
  <p>${tr('固定 strict 阈值，按声部评分，使用 98 条合成验证录音。','Fixed strict thresholds, scored by voice on 98 synthetic validation recordings.')} ${b?'':tr('横线表示还没有通过核验的分数。','A dash means the verified score is pending.')}</p>
 </section>`;
}
const modelTag=a=>`<span class="tag ${a[0]}">${a}</span>`;
const modelLabel=a=>`${modelTag(a)}<span class="modelname">${decoders[a[0]]}${a[1]==='2'?' + JEPA':''}</span>`;

// Keep the eight original runs and their selected decoders separate from pilots,
// ablations and the additional seeds. Never select a preset on YouChorale.
function coreScores(split){
 if(!['val','you'].includes(split))return [];
 return arms.flatMap(arm=>{
  const run=data.runs.find(r=>r.arm===arm&&isCore(r)&&r.state==='done');
  const preset='AB'.includes(arm[0])?'strict':'greedy';
  const result=run?.results.find(s=>s.fold===split&&s.preset===preset);
  if(!validF1(result?.macroF1))return [];
  const parts=voices?.[split]?.[arm];
  const values=families.map(f=>parts?.[f]);
  // Accept full precision or four-decimal fractions, never recompute the reported macro.
  const consistent=values.every(validF1)&&Math.abs(values.reduce((a,b)=>a+b,0)/4-result.macroF1)<0.000051;
  return [{arm,...result,parts:consistent?parts:null}];
 });
}
const bestOnset=rows=>rows.reduce((best,r)=>!best||r.macroF1>best.macroF1?r:best,null);
const controls=[
 ['c2mixture01','c2shifted01','c2anonymous01','c2unmasked01','d2mixture01','d2shifted01','d2anonymous01','d2unmasked01'],
 ['mixture01','shifted01','cfmixture01','cfshifted01'],
 ['c102','c202','d102','d202','c103','c203','d103','d203']
];
function scoredControls(runs){
 // Include every recorded decoding preset. A held-out result belongs only on the test tab.
 const split=fold==='you'?'you':'val';
 const scored=runs.flatMap(r=>r.results.filter(z=>z.fold===split&&validF1(z.macroF1)).map(z=>[r,z]));
 if(!scored.length)return '';
 return `<details class="controls-help">
  <summary>${foldLabels()[split]} · ${tr('查看已评分的对照','View scored controls')} (${scored.length})</summary>
  <div class="scroll" tabindex="0"><table><thead><tr><th scope="col">${tr('对照实验','Control')}</th><th scope="col">${tr('解码','Preset')}</th><th scope="col">${tr('录音','N')}</th><th scope="col">Macro F1</th><th scope="col">${tr('含止音','+ Offset')}</th></tr></thead>
  <tbody>${scored.map(([r,z])=>`<tr><th scope="row">${escapeText(r.id)}</th><td>${escapeText(z.preset)}</td><td>${n(z.recordings)}</td><td>${pctF1(z.macroF1)}</td><td>${pctF1(z.offsetF1)}</td></tr>`).join('')}</tbody></table></div>
 </details>`;
}
function controlProgress(){
 const labels=[tr('C / D 分轨对照','C / D stem controls'),tr('A / B 分轨对照','A / B stem controls'),tr('训练种子复核','Additional seeds')];
 const groups=controls.map(ids=>data.runs.filter(r=>!r.smoke&&ids.includes(r.id)));
 const trained=rows=>rows.filter(r=>r.state==='done').length;
 const all=groups.flat(),active=all.filter(r=>r.state==='running');
 return `<section class="card panel exploration">
  <div class="between sectiontitle"><h2>${tr('探索性对照','Exploratory runs')}<small>${tr('训练完成','Trained')} ${trained(all)} / ${controls.flat().length}</small></h2>
   <div class="active-pair">${active.map(r=>badge('running',`${escapeText(r.id)} · ${n(r.step)} / ${n(r.steps)}`)).join('')}</div>
  </div>
  <div class="study-progress">${groups.map((g,i)=>`<div>
   <div class="between"><b>E${i+1} · ${labels[i]}</b><span>${trained(g)} / ${controls[i].length}</span></div>
   <div class="line"><span style="width:${pc(trained(g),controls[i].length)}%"></span></div>
  </div>`).join('')}</div>
  <p>${tr('E1 和 E2 检验混音目标、分轨错时等训练条件，E3 更换训练种子复核。每批训练后统一验证，试跑不计数。','E1 and E2 vary supervision, including mixture and time-shifted targets. E3 repeats training with new seeds. Validation follows each batch. Pilots are excluded.')} ${tr('已有合成验证结果','Synthetic scores available')} ${all.filter(r=>r.results.some(s=>s.fold==='val')).length} · YouChorale ${all.filter(r=>r.results.some(s=>s.fold==='you')).length}</p>
  ${fold==='test'?'':scoredControls(all)}
  ${pairTiming()}
  <details class="controls-help"><summary>${tr('看懂对照实验名称','How to read control names')}</summary>
   <p>${tr('mixture 改为预测混音表征。shifted 将分轨目标平移半个片段。anonymous 让各声部共用一个查询。unmasked 让模型听到原本被遮住的音频。它们分别检验分轨、时间对齐、声部身份和遮挡的作用。','Mixture predicts mixture features. Shifted displaces the stem target by half a clip. Anonymous shares one query across voices. Unmasked restores the hidden audio. These controls test stem specificity, timing, voice identity and masking.')}</p></details>
 </section>`;
}

function highlights(){
 const splits=['val','you'].map(split=>({split,rows:coreScores(split)}));
 if(!splits.every(s=>s.rows.length===arms.length))return '';
 return `<section class="card panel highlights">
  <div><div class="kicker">${tr('单个训练种子','One training seed')}</div>
   <h2>${tr('首轮起音 Macro F1','First-round macro F1')}</h2></div>
  ${splits.map(({split,rows})=>{
   const top=bestOnset(rows);
   return `<div><p>${foldLabels()[split]} · ${top.recordings} ${tr('条录音','recordings')}</p>
    <div class="leader">${modelTag(top.arm)} <b>${pctF1(top.macroF1)}</b>${tr('最高','highest')}</div></div>`;
  }).join('')}
  <a class="more" href="#results" data-open-scores>${tr('转录与制谱结果','MIDI & score results')}${ic('arrow',16)}</a>
  ${voices?.dettato?.recordings===98&&voices?.score?.works===19?`<a class="summary-compare" href="#results" data-open-scores>
   <span>${tr('合成混音 · 98 条','Synthetic mixes · 98')} &nbsp; Dettato + Post-VA <b>${pctF1(voices.dettato.raw?.macroF1)}</b></span>
   <span>${tr('制谱 · 19 首','Notation · 19')} &nbsp; D2 + CT-Score v1 <b>${pctF1(voices.score.duration?.macroF1)}</b></span>
  </a>`:''}
 </section>`;
}

function partTable(rows,caption){
 const columns=[...families,'macroF1','offsetF1'];
 const value=(r,key)=>families.includes(key)?r.parts?.[key]:r[key];
 const maxima=columns.map(k=>Math.max(...rows.map(r=>value(r,k)).filter(validF1)));
 const headers=families.map((f,i)=>`<th scope="col" aria-label="${familiesText()[i]}"><span class="v${f}">${f}</span><span class="partname">${familiesText()[i]}</span></th>`).join('');
 return `<div class="scroll" tabindex="0" role="region" aria-label="${caption}">
  <table class="satb" aria-label="${caption}"><thead><tr><th scope="col">${tr('模型','Model')}</th>${headers}
   <th scope="col">Macro<span class="partname"> F1</span></th><th scope="col">${tr('含止音','+ Offset')}</th></tr></thead>
  <tbody>${rows.map(r=>`<tr><th scope="row"><button class="inspect-arm" data-arm-select="${r.arm}" aria-controls="model-explainer" title="${tr('查看设置','View settings')}">${modelLabel(r.arm)}${ic('arrow',13)}</button></th>${columns.map((k,i)=>{
   const v=value(r,k);
   const win=validF1(v)&&v===maxima[i]&&rows.every(row=>validF1(value(row,k)));
   const number=pctF1(v).replace('%','<span class="score-unit">%</span>');
   return `<td${k==='macroF1'?' class="macro"':''}>${win?`<strong title="${tr('本列最高','Column leader')}">${number}</strong>`:number}</td>`;
  }).join('')}</tr>`).join('')}</tbody></table></div>`;
}

function metricGuide(example){
 const exampleText=families.every(f=>validF1(example.parts?.[f]))?
  `<p><b>${tr('以','Example ·')} ${example.arm} ${tr('为例','')}</b> (${families.map(f=>pctF1(example.parts[f])).join(' + ')}) ÷ 4 ≈ ${pctF1(example.macroF1)}</p>`:'';
 return `<div class="metric-guide">
  <h3>${tr('Macro F1 怎么算？','How is macro F1 calculated?')}</h3>
  <p>${tr('每条录音内，声部和音高相同、起音相差不超过 50 ms 的音符一对一匹配。每个声部跨录音累计命中、误报和漏报。','Match notes one to one within each recording. A hit needs the same voice and pitch, with onsets within 50 ms. Pool hits, false positives and misses across recordings for each voice.')}</p>
  <div class="formulas">
   <b>${tr('声部 F1 = 2 × 命中 ÷ (2 × 命中 + 误报 + 漏报)','Voice F1 = 2 × hits ÷ (2 × hits + false positives + misses)')}</b>
   <b>Macro F1 = (F1<sub>S</sub> + F1<sub>A</sub> + F1<sub>T</sub> + F1<sub>B</sub>) ÷ 4</b>
  </div>
  ${exampleText}
  <p>${tr('每个声部各占 25%。例如，把女低音独唱的一个音记到女高音，会给女低音增加一次漏报，给女高音增加一次误报。Micro F1 先汇总各声部的计数，再算一次 F1。含止音一列还要求止音误差不超过 50 ms 和参考音长 20% 中的较大值。','Each voice has 25% weight. Labeling an alto note as soprano adds an alto miss and a soprano false positive. Micro F1 pools counts across voices before computing one F1. The offset column also requires the release to fall within 50 ms or 20% of the reference duration, whichever is larger.')}</p>
 </div>`;
}

function meterStudy(q,link){
 const v=voices?.scoreV2;
 if(v?.works!==q.works||v.exports!==q.exports||v.parsed!==q.parsed||
    v.train!==151||v.draws!==2000||!Number.isFinite(v.barMAE)||v.barMAE<0||
    !Array.isArray(v.strict42)||![v.position,v.duration,...v.strict42].every(validF1)||
    v.strict42.length!==2||v.strict42[0]!==v.strict42[1]||v.duration>v.position||!Array.isArray(v.ci95)||v.ci95.length!==2||
    !v.ci95.every(x=>Number.isFinite(x)&&Math.abs(x)<=1))return '';
 const meters=['2/2','4/4','3/4','4/2'];
 const pairs=meters.map(m=>v.byMeter?.[m]);
 if(!pairs.every(r=>r&&[r.works,r.v1,r.v2].every(Number.isInteger)&&r.works>0&&
     r.v1>=0&&r.v1<=r.works&&r.v2>=0&&r.v2<=r.works))return '';
 const total=key=>pairs.reduce((sum,r)=>sum+r[key],0);
 if(total('works')!==q.works||total('v1')!==q.meterCorrect||total('v2')!==v.meterCorrect)return '';
 const delta=v.duration-q.duration.macroF1;
 if(!(v.ci95[0]<=delta&&delta<=v.ci95[1]))return '';
 const pp=x=>fmt(100*x,2).replace('-','−');
 const ci='['+v.ci95.map(pp).join(', ')+']';
 const overall=[
  [tr('拍号正确 ↑','Correct meter ↑'),q.meterCorrect+'/'+q.works,v.meterCorrect+'/'+v.works],
  [tr('小节数平均绝对误差 ↓','Bar count MAE ↓'),fmt(q.barMAE,2),fmt(v.barMAE,2)],
  [tr('谱位 F1 ↑','Bar & beat F1 ↑'),pctF1(q.position.macroF1),pctF1(v.position)],
  [tr('严格 F1 ↑','Strict F1 ↑'),pctF1(q.duration.macroF1),pctF1(v.duration)]
 ];
 const byMeter=pairs.map((r,i)=>[meters[i],r.v1+'/'+r.works,r.v2+'/'+r.works]);
 const table=(title,rows)=>`<div class="scroll" tabindex="0" role="region" aria-label="${title}">
  <table aria-label="${title}"><thead><tr><th scope="col">${title}</th><th scope="col">v1</th><th scope="col">v2</th></tr></thead>
  <tbody>${rows.map(([label,a,b])=>`<tr><th scope="row">${label}</th><td>${a}</td><td>${b}</td></tr>`).join('')}</tbody></table></div>`;
 return `<section class="card panel meter-study">
  <div class="kicker">CT-Score v1 → v2 · ${tr('探索性验证','Exploratory validation')}</div>
  <h2>${tr(`拍号多认对 1 首，严格 F1 下降 ${pp(-delta)} 个百分点`,`One more correct meter, ${pp(-delta)} points lower strict F1`)}</h2>
  <p>${tr(`两版使用同一批 D2 · d201 / greedy 音符。v2 用 ${v.train} 首训练曲目的 MIDI 校准，比较 6 种拍号和 3 档速度（半速、原速、倍速）。两版均成功回读 ${v.parsed}/${v.exports} 份 MusicXML，只比较同样的 ${v.works} 部合格作品。`,`Both versions use identical D2 · d201 / greedy notes. V2 uses MIDI from ${v.train} training pieces to rank six meters at half, original and double tempo. Both versions read back ${v.parsed}/${v.exports} MusicXML files. We score the same ${v.works} eligible works.`)}</p>
  <div class="meter-tables">${table(tr('制谱指标','Score metric'),overall)}${table(tr('分拍号命中数','Correct by meter'),byMeter)}</div>
  <p>${tr('谱位 F1 要求声部、音高、小节和拍位一致。严格 F1 还要求时值一致。两项均取四声部平均。','Bar & beat F1 matches voice, pitch, bar and beat. Strict F1 also requires duration. Both average the four voice F1 scores.')}</p>
  <div class="meter-reading">
   <p><b>${tr('保留 v1 作为基线。','Keep v1 as the baseline.')}</b> ${tr(`v2 多认对 3 首 2/2，却少认对 2 首 4/4。3 首 4/2 仍全部认错，两版严格 F1 都只有 ${pctF1(v.strict42[0])}。一首 4/4 误选半速，把 21 小节写成了 11 小节。`,`V2 gained three correct 2/2 predictions and lost two in 4/4. Both versions missed all three 4/2 meters and scored ${pctF1(v.strict42[0])} strict F1 on that subset. A half-tempo error turned 21 bars into 11 in one 4/4 work.`)}</p>
   <p>${tr(`严格 F1 差值（v2 − v1）为 ${pp(delta)} 个百分点。按作品配对重采样 ${n(v.draws)} 次，95% 区间为 ${ci} 个百分点。样本较少，区间包含零。`,`Strict F1 changed by ${pp(delta)} percentage points (v2 − v1). The 95% interval from ${n(v.draws)} paired bootstrap samples of whole works is ${ci} points. The sample is small and the interval includes zero.`)}</p>
  </div>
  ${meterPilot(voices.scoreV3Train)}
  ${review.link(voices.recovery)}
  <div class="source-links">${link('ct_score','CT-Score v1')}${link('ct_score_v2','CT-Score v2')}${link('ct_score_v3','v3 · TCN')}${link('ct_score_v4',tr('v4 · 联合损失','v4 · Joint loss'))}</div>
 </section>`;
}

function meterPilot(s){
 if(!s||s.works!==130||s.meters?.[5]!=='4/2'||s.confusion?.length!==6||
    !s.confusion.every(row=>Array.isArray(row)&&row.length===6&&row.every(n=>Number.isInteger(n)&&n>=0))||
    ![s.hits,s.majority].every(n=>Number.isInteger(n)&&n>=0&&n<=s.works))return '';
 const count=s.confusion[5].reduce((a,b)=>a+b,0);
 return `<h3>${tr('v3 · 训练集内三折拍号实验','v3 · Three-fold meter probe on training works')}</h3>
  <p>${tr(`冻结 MERT-v2，用混音特征预测拍号。共答对 ${s.hits}/${s.works}（${pctF1(s.hits/s.works)}），始终猜 4/4 会对 ${s.majority} 首。4/2 仅对 ${s.confusion[5][5]}/${count}。训练标注用于选段。这里只测拍号，不能与上面 19 首的制谱结果直接比较。`,`A meter classifier on frozen MERT-v2 mix features got ${s.hits}/${s.works} correct (${pctF1(s.hits/s.works)}). Always guessing 4/4 got ${s.majority}. Only ${s.confusion[5][5]}/${count} works in 4/2 were identified. Training labels guided cropping. This probe uses a separate cohort and evaluates meter alone.`)}</p>
  <p><b>${tr('v4 · 联合损失原型','v4 · Joint loss prototype')}</b> · ${tr('已通过 5 项模拟测试。需先核验演唱时间与谱位的对应关系，尚未用曲目做联合训练。','Five synthetic checks passed. Joint training on recordings awaits verified links between audio time and written beats.')}</p>`;
}

function reviewedResults(d2){
 const b=voices?.baseline,x=voices?.dettato,q=voices?.score;
 const ok=r=>r&&families.every(f=>validF1(r[f]))&&validF1(r.macroF1)&&
  Math.abs(families.reduce((sum,f)=>sum+r[f],0)/4-r.macroF1)<.000051;
 if(!d2?.parts||b?.recordings!==98||x?.recordings!==d2.recordings||x.works!==97||
    q?.exports!==98||q.parsed!==98||q.works!==19||!Array.isArray(x.ci95)||x.ci95.length!==2||
    ![x.raw,x.repair,b.postVA,b.pawct,q.midi,q.release,q.position,q.duration].every(ok)||
    Math.abs(x.raw.macroF1-d2.macroF1-x.rawMinusD2)>.000051)return '';
 const lead=tr('Dettato 原始','Dettato raw'),edit=tr('Dettato 修复','Dettato repaired');
 const a=[[lead,x.raw],[edit,x.repair],['D2',{...d2,...d2.parts}],['PagCT + Post-VA',b.postVA],['PawCT',b.pawct]];
 const s=[[tr('MIDI · 起音','MIDI · Onset'),q.midi],[tr('MIDI · 含止音','MIDI · + Offset'),q.release],
  [tr('谱面 · 小节与拍位','Score · Bar & beat'),q.position],[tr('谱面 · 含时值','Score · + Duration'),q.duration]];
 const bars=rows=>`<div class="compare-bars">${rows.map(([label,r])=>`<div><span>${label}</span><div class="line"><span style="width:${r.macroF1*100}%"></span></div><b>${pctF1(r.macroF1)}</b></div>`).join('')}</div>`;
 const parts=(rows,title,unit)=>`<div class="scroll" tabindex="0" role="region" aria-label="${title}"><table aria-label="${title}">
  <thead><tr><th scope="col">${unit} (%)</th>${families.map((f,i)=>`<th scope="col" aria-label="${familiesText()[i]}">${f}</th>`).join('')}</tr></thead>
  <tbody>${rows.map(([l,r])=>`<tr><th scope="row">${l}</th>${families.map(f=>`<td>${fmt(100*r[f],2)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
 const link=(path,txt)=>`<a class="more" href="${dir}experiments/${path}/">${txt}${ic('out',13)}</a>`;
 const voicesLabel=tr('各声部成绩与评分规则','Voice scores & protocol');
 return `<div class="compare-grid">
  <section class="card panel compare-notes">
   <div class="kicker">Audio → MIDI <span>· ${x.recordings} ${tr('条合成混音','synthetic mixes')}</span></div>
   <h2>${tr('哪个声部在何时唱了什么音？','Which part sang each note, and when?')}</h2>
   <p>${tr('起音允许相差 50 毫秒，四个声部的 F1 取平均。两版 Dettato 均由 Post-VA 分配声部。','Mean F1 across four parts, with onsets within 50 ms. Both Dettato versions use Post-VA to assign voices.')}</p>
   ${bars(a)}
   <p class="takeaway">${tr(`原始版比 D2 高 ${fmt(x.rawMinusD2*100,2)} 个百分点。修复后单轨识别更准，分声部得分却降低了 ${fmt((x.raw.macroF1-x.repair.macroF1)*100,2)} 个百分点。`,`Raw beats D2 by ${fmt(x.rawMinusD2*100,2)} points. Repair improves merged notes but lowers SATB F1 by ${fmt((x.raw.macroF1-x.repair.macroF1)*100,2)} points.`)}</p>
   <details><summary>${voicesLabel}</summary>
    ${parts(a,voicesLabel,tr('起音','Onset'))}
    <p>${tr(`原始 → 修复，单轨起音 Micro F1 从 ${pctF1(x.raw.merged)} 升至 ${pctF1(x.repair.merged)}。分声部含止音 Macro F1 分别为 ${pctF1(x.raw.offsetF1)} 和 ${pctF1(x.repair.offsetF1)}。`,`Raw → repaired, merged onset micro F1 rises from ${pctF1(x.raw.merged)} to ${pctF1(x.repair.merged)}. SATB offset-aware macro F1 is ${pctF1(x.raw.offsetF1)} and ${pctF1(x.repair.offsetF1)}, respectively.`)}</p>
    <p>${tr('Post-VA 用预训练的双向 LSTM 分配声部。Dettato 2.0.1 在修复模式下会调整音符。各系统训练数据和预算不同，不能据此推断在真实录音上的排名。','Post-VA assigns parts using a pretrained BiLSTM. Dettato 2.0.1 can optionally edit notes. Training sets and budgets differ, so this comparison cannot establish rankings on real recordings.')}</p>
    <p>${tr('原始版与 D2 相差的百分点，按 97 部作品配对重采样 2,000 次，95% 区间为','Raw minus D2 in points, 95% interval from 2,000 paired resamples of 97 works')} [${x.ci95.map(v=>fmt(v*100,2)).join(', ')}]</p>
    <div class="source-links">${link('dettato','Dettato')}${link('legacy','PagCT / PawCT')}</div>
   </details>
  </section>
  <section class="card panel compare-score">
   <div class="kicker">Audio → Score <span>· ${q.works} ${tr('首合成作品','synthetic works')}</span></div>
   <h2>${tr('写到哪一拍，记多长？','Where does the note go, and for how long?')}</h2>
   <p>${tr('D2 转录 MIDI，CT-Score v1 按规则写成四声部谱。下列均为同一批作品的四声部 Macro F1。','D2 transcribes MIDI and CT-Score v1 writes the parts. The four macro F1 scores use the same subset.')}</p>
   ${bars(s)}
   <p class="takeaway">${tr(`v1 拍号只认对 ${q.meterCorrect} / ${q.works} 首。v1 只选 3/4 或 4/4，容易把 4/2 的一个小节拆成两个。`,`V1 got only ${q.meterCorrect} of ${q.works} meters right. Choosing only 3/4 or 4/4 can split a 4/2 bar in two.`)}</p>
   <details><summary>${tr('各声部成绩与选曲规则','Voice scores & selection')}</summary>
    ${parts(s,tr('D2 同一批作品','Matched D2 subset'),tr('指标','Metric'))}
    <p>${tr(`成功导出并回读 ${q.parsed} 份 MusicXML。77 份参考谱超出首版结构范围，2 份与分轨 MIDI 不够一致。只给其余 19 份打分，因此这里的 MIDI 成绩与全部 98 条混音的成绩不同。`,`All ${q.parsed} MusicXML exports parsed. We excluded 77 structurally complex references and 2 with low stem-MIDI agreement. The MIDI result here covers the same 19 works, unlike the full 98-mix table.`)}</p>
    <p>${tr('MIDI 比演唱时间。制谱要求声部、音高、小节和拍位一致，最后一行还要写对时值。CT-Score v1 是规则基线，使用项目自定义指标。','MIDI measures performed time. Score F1 requires matching voice, pitch, bar and beat. The last row also requires notated duration. CT-Score v1 uses rule-based quantization and project-specific metrics.')}</p>
    <div class="source-links">${link('ct_score','CT-Score v1')}</div>
   </details>
  </section></div>
  ${meterStudy(q,link)}`;
}

function pairTiming(){
 const p=voices?.timing;
 if(!p||!(p.serial>p.paired&&p.paired>0&&p.steps===20))return '';
 const saved=fmt(100*(1-p.paired/p.serial),1);
 return `<div class="timing"><b>${tr('并行测速','Timing pilot')} · ${tr(`节省 ${saved}%`,`${saved}% less time`)}</b>
 ${tr(`C2 unmasked 与 D2 mixture 各跑 20 步，串行 ${fmt(p.serial,2)} 秒，并行 ${fmt(p.paired,2)} 秒。仅计训练循环。`,`20 steps each for C2 unmasked and D2 mixture. Training loops took ${fmt(p.serial,2)} s serially and ${fmt(p.paired,2)} s in parallel.`)}
 <a class="more" href="${dir}experiments/e1_duo/">${tr('测速代码','Timing code')}${ic('out',13)}</a></div>`;
}

function baselineCard(d2){
 const base=voices?.baseline?.recordings===d2.recordings?voices.baseline:null;
 const complete=r=>validF1(r?.macroF1)&&validF1(r?.offsetF1)&&validF1(r?.agnosticF1)&&
  families.every(f=>validF1(r[f]))&&Math.abs(families.reduce((sum,f)=>sum+r[f],0)/4-r.macroF1)<0.000051;
 const post=complete(base?.postVA)?base.postVA:null;
 const paw=complete(base?.pawct)?base.pawct:null;
 const d={...d2.parts,macroF1:d2.macroF1,offsetF1:d2.offsetF1,agnosticF1:d2.agnosticF1};
 const rows=[['macroF1','Macro F1'],...families.map((f,i)=>[f,`<span class="v${f}">${f}</span> ${familiesText()[i]}`]),
             ['offsetF1',tr('含止音','+ Offset')],['agnosticF1',tr('忽略声部','Agnostic')]];
 const pp=v=>(v>=0?'+':'−')+Math.abs(v*100).toFixed(2);
 const interval=(name,r)=>{
  const ci=r?.d2MinusCI95;
  if(!Array.isArray(ci)||ci.length!==2||!ci.every(v=>Number.isFinite(v)&&Math.abs(v)<=1)||ci[1]<ci[0])return '';
  return `<span><b>D2 − ${name}</b> ${pp(d.macroF1-r.macroF1)} &nbsp; [${ci.map(pp).join(', ')}]</span>`;
 };
 const comparisons=interval('(PagCT + Post-VA)',post)+interval('PawCT',paw);
 const pending=tr('待评','Pending');
 const single=base?.pagct?.agnosticF1;
 return `<section class="card panel reports baseline">
  <div class="between sectiontitle"><h2>${tr('旧模型复测','Historical baselines')} · PagCT / PawCT</h2>
   <span class="chip">${foldLabels().val} · ${d2.recordings} ${tr('条录音','recordings')}</span></div>
  <p>${tr('PagCT 输出一条合并音轨。Post-VA 用已有的 BiLSTM 给预测音符分配声部。PawCT 直接输出四个声部。','PagCT emits one merged track. Post-VA uses a pretrained BiLSTM to label those notes. PawCT predicts the four voices directly.')}</p>
  ${validF1(single)?`<p class="plain-score"><b>PagCT</b> · ${tr('忽略声部的起音 Micro F1','Voice-agnostic onset micro F1')} <b>${pctF1(single)}</b> &nbsp; · &nbsp; D2 <b>${pctF1(d.agnosticF1)}</b></p>`:''}
  <div class="scroll"><table class="legacy-table" aria-label="${tr('旧模型与 D2 的合成验证成绩','Synthetic validation scores for historical models and D2')}">
   <thead><tr><th scope="col">${tr('指标','Metric')}</th><th scope="col">PagCT<br>+ Post-VA</th><th scope="col">PawCT<br>base</th><th scope="col">D2</th></tr></thead>
   <tbody>${rows.map(([k,title])=>`<tr><th scope="row">${title}</th>${[post,paw,d].map(r=>`<td>${r?pctF1(r[k]):k==='macroF1'?pending:'—'}</td>`).join('')}</tr>`).join('')}</tbody>
  </table></div>
  ${comparisons?`<div class="legacy-ci">${comparisons}</div><p>${tr('上方为起音 Macro F1 差值和 95% 区间，单位为百分点。按 97 部作品配对重采样 2,000 次。','Onset macro F1 differences and 95% intervals in percentage points, based on 2,000 paired bootstrap draws over 97 works.')}</p>`:''}
  ${paw?`<p class="plain-score"><b>${tr('PawCT 多报明显','PawCT overpredicts notes')}</b> · ${tr('98 条录音中有 96 条的预测数超过参考。共预测 88,258 个音符，参考为 44,874 个。按声部正确匹配 6,877 个，精确率 7.79%，召回率 15.33%。女低音预测 31,918 个，参考 9,506 个。即使忽略声部，起音 F1 仍低，值得先检查起音和音高。','PawCT predicted more notes than the reference on 96 of 98 recordings. Of 88,258 predictions against 44,874 references, 6,877 matched the correct part, pitch and onset. Precision was 7.79% and recall 15.33%. Alto alone had 31,918 predictions against 9,506 references. Low voice-agnostic F1 also warrants checking pitch and onset detection.')}</p>`:''}
  <p>${tr('均采用第 299,999 步权重，未微调。帧、起音、止音阈值依次为 PagCT 0.07 / 0.03 / 0.003，PawCT 0.05 / 0.01 / 0.01。旧模型使用过 YouChorale 训练，训练数据和预算与首轮不同，尚无法完全排除作品重叠。忽略声部一行使用起音 Micro F1，保留跨声部的同音同起参考。','Both use step 299,999 without fine-tuning. Frame / onset / offset thresholds are 0.07 / 0.03 / 0.003 for PagCT and 0.05 / 0.01 / 0.01 for PawCT. They trained on YouChorale under different budgets from the study arms. Repertoire overlap cannot be ruled out. Voice-agnostic onset micro F1 retains simultaneous unison references across parts.')}</p>
 </section>`;
}

function findings(rows){
 const real=fold==='you';
 const c1=rows.find(r=>r.arm==='C1'),c2=rows.find(r=>r.arm==='C2');
 const diff=(c2.macroF1-c1.macroF1)*100;
 const delta=(diff>=0?'+':'−')+Math.abs(diff).toFixed(real?3:2);
 const interval=real?'[−1.542, −0.078]':'[−2.06, +5.13]';
 const works=real?24:97;
 return `<div class="findings">
  <article class="card panel"><div class="kicker">${tr('主对照','Primary comparison')} · C2 − C1</div>
   <h3>${delta} ${tr('个百分点','percentage points')}</h3>
   <p>${tr(`按 ${works} 部作品配对重采样 2,000 次，95% 区间为 ${interval} 个百分点。`,`The 95% interval is ${interval} percentage points across 2,000 paired bootstrap draws from ${works} works. `)}
   ${real?tr('在这次真实录音验证中，加入分轨 JEPA 后得分下降。','Stem JEPA reduced the score on this set of real recordings.'):tr('区间包含零，尚无法确认分轨 JEPA 能稳定提高得分。','The interval includes zero. A consistent benefit from stem JEPA remains uncertain.')}
   ${tr('区间仅反映作品差异。','This interval captures variation across works only.')}</p>
  </article>
  <article class="card panel"><div class="kicker">${tr('真实合唱的难点','Transfer to live choirs')} · D2</div>
   <h3>${tr('不看声部，音符也很难对上','Even ignoring voice, few notes match')}</h3>
   <p>${tr('忽略声部，只按音高和起音匹配，D2 的 Micro F1 从合成集的 80.15% 降到真实录音的 6.88%。只改声部分配无法补回全部损失，需要排查时间对齐、音高检出和跨窗解码。','Matching pitch and onset without checking voice, D2 micro F1 falls from 80.15% on synthetic audio to 6.88% on real choirs. Voice assignment alone cannot explain the gap. Check timing alignment, pitch detection and window transitions.')}</p>
  </article>
 </div>`;
}
function scoreTabs(){
 return `<div class="seg" role="group" aria-label="${tr('选择数据集','Choose split')}">${Object.entries(foldLabels()).map(([f,t])=>`<button data-fold="${f}" aria-pressed="${fold===f}">${t}</button>`).join('')}</div>`;
}
let guideArm='D2';
const coreRun=arm=>data.runs.find(r=>isCore(r)&&r.arm===arm);
const presetRows=[
 ['default',.50,.50,.30,.50,.40],['sensitive',.30,.35,.20,.40,.35],['strict',.60,.65,.45,.60,.50]
];
function armGuide(arm){
 const run=coreRun(arm),group=arm[0],aux=arm[1]==='2',frames='AB'.includes(group);
 const method={
  A:tr('冻结的 MERT-v2 混音特征与局部频谱一起输入五层时间卷积网络（TCN）。FiLM 根据声部调整特征，同一时刻可以预测多个声部的音符。','A five-layer temporal convolutional network combines frozen MERT-v2 mixture features with a local spectrum. FiLM adjusts features for each part so several voices can sing at once.'),
  B:tr('输入是冻结的 MERT-v2 混音特征和局部频谱。四层 Conformer 把局部自注意力和卷积结合起来，再由 FiLM 为不同声部调整特征。','The inputs are frozen MERT-v2 mixture features and a local spectrum. Four Conformer blocks combine local self-attention and convolution. FiLM then adjusts the features for each part.'),
  C:tr('MuScriptor-small 读取 5 秒混音的 Mel 频谱，依次生成声部、时间、音高及开关音等事件。推理时只用这条混音的 Mel 特征。','MuScriptor-small reads a five-second Mel spectrogram and generates part, time, pitch and note-on/off events. Its only audio input at inference is the mixture Mel spectrogram.'),
  D:tr('MuScriptor-small 读取 5 秒 Mel 频谱，同时融入 MERT-v2 从 30 秒混音中提取的上下文。它同时改变了特征来源和可用上下文长度。','MuScriptor-small combines a five-second Mel input with MERT-v2 context computed from 30 seconds of the mixture. This changes both the feature source and available context.')
 }[group];
 const objective=aux?tr('分声部转录 + Voice-aware JEPA。训练时遮住一段混音信息，给定声部和时刻，预测对应分轨的 MERT 表征。辅助损失权重为 0.05，推理时移除辅助分支。','Transcription plus voice-aware JEPA. During training, part and time guide the prediction of isolated-stem MERT features from a masked mixture. The auxiliary loss weight is 0.05. Inference drops this branch.'):tr('只训练分声部转录。监督标签已经包含声部信息，不加分轨表征预测损失。','Voice-aware transcription only. Note labels already identify the part. There is no stem-prediction loss.');
 const decode=frames?tr('每 10 ms 并行输出各声部、各音高的概率。先融合重叠的 30 秒窗口，再用阈值组成音符。三种设置共用同一份权重。','Predict each part and pitch in parallel every 10 ms. Blend overlapping 30-second windows before thresholding. Three presets reuse the same trained weights.'):tr('greedy 表示贪心解码。每一步只选符合音符语法且得分最高的符号。每个 5 秒窗口最多 2,000 个符号，跨窗延音来自上一窗的预测。','Greedy decoding selects the highest-scoring valid token at each step. Each five-second window has a 2,000-token budget. Held notes carry over from the previous prediction.');
 const config=frames?tr('732 首可用训练曲目 · 学习率 0.0005','732 eligible training tracks · Learning rate 0.0005'):tr('659 首可用，实际训练 648 首 · 学习率 0.0002 · LoRA 秩 8','648 of 659 eligible tracks sampled · Learning rate 0.0002 · LoRA rank 8');
 const chosen=frames?'strict':'greedy';
 const score=run.results.find(x=>x.fold===fold&&x.preset===chosen);
 const matched=run.results.filter(x=>x.fold===fold);
 const info=[[tr('输入与模型','Input and model'),method],[tr('训练目标','Training objective'),objective],[tr('音符解码','Decoding'),decode]];
 return `<div class="guide-summary">
   <div><h3>${modelLabel(arm)}</h3><p>${config}</p></div>
   <div><b>${arm} · ${escapeText(run.id)} / ${chosen}</b><p>${foldLabels()[fold]} · Macro F1 <b>${pctF1(score?.macroF1)}</b></p></div>
  </div>
  <div class="guide-explain">${info.map(([title,desc])=>`<div><b>${title}</b><p>${desc}</p></div>`).join('')}</div>
  ${frames?`<div class="scroll"><table class="thresholds" aria-label="${tr('逐帧解码阈值','Frame thresholds')}"><thead><tr>
   ${[tr('预设','Preset'),tr('起音','Onset'),tr('帧激活','Frame'),tr('释放','Release'),tr('止音','Offset'),tr('声部存在','Presence'),'Macro F1'].map(t=>`<th scope="col">${t}</th>`).join('')}</tr></thead>
   <tbody>${presetRows.map(([p,...xs])=>`<tr class="${p===chosen?'chosen':''}"><th scope="row">${p}</th>${xs.map(v=>`<td>${v.toFixed(2)}</td>`).join('')}<td>${pctF1(matched.find(x=>x.preset===p)?.macroF1)}</td></tr>`).join('')}</tbody></table></div>
   <p class="guide-note">${tr('default 为默认值。sensitive 降低门槛，更容易检出弱音，也可能增加误报。strict 提高门槛，四个逐帧模型都在合成验证集上选中它。YouChorale 只评选定的设置。','Default uses the standard thresholds. Sensitive lowers them, which can recover quiet notes and add false positives. Strict raises them and scored highest on synthetic validation for all four frame models. Only the chosen preset ran on YouChorale.')}</p>
   <p class="guide-note">${tr('起音和止音用于找音符边界。如果没有起音峰，帧激活可补找起点。释放阈值控制延音能否持续。声部存在阈值用于筛掉整首歌都不活跃的分部。','Onset and offset locate boundaries. Frame activation can recover a start without an onset peak. Release controls how long the note sustains. Presence filters inactive parts over the whole recording.')}</p>`:
   `<p class="guide-note">${tr('MuScriptor-small 有 14 层、12 个注意力头和 768 维隐藏状态。LoRA 用少量参数适配冻结的主干。5 秒是窗口长度，音符可以跨窗延续。','MuScriptor-small uses 14 layers, 12 attention heads and a hidden width of 768. LoRA adapts the frozen backbone with low-rank updates. Notes may span multiple five-second windows.')}</p>`}`;
}
function guide(){
 return `<section class="card panel models-guide" id="models-guide">
  <div class="between sectiontitle"><h2>${tr('模型与解码设置','Models and decoding')}</h2><span class="chip">${tr('首轮 · 每组 2,000 步','First round · 2,000 steps per arm')}</span></div>
  <p>${tr('字母 A–D 代表四种架构。数字 1 表示只训练转录，2 表示加入分轨 JEPA。中间的编号标识训练记录，斜杠后是解码方式。','Letters A–D identify the architecture. A final 1 means transcription alone and 2 adds stem JEPA. The run ID comes next, followed by the decoding preset after the slash.')}</p>
  <div class="arm-picker" role="group" aria-label="${tr('选择一个模型查看设置','Inspect a model')}">${arms.map(a=>`<button data-arm-select="${a}" aria-pressed="${guideArm===a}" aria-controls="model-explainer">${a}<small>${escapeText(coreRun(a).id)}</small></button>`).join('')}</div>
  <div id="model-explainer" aria-live="polite">${armGuide(guideArm)}</div>
  <p class="guide-foot">${tr('推理时只输入一条混音，输出的 12 个分部标签按 S/A/T/B 汇总。首轮随机种子为 6416，每累积两段的梯度就更新一次权重。要看 JEPA 的作用，可对比同一字母下的两组，例如 A1 和 A2。跨架构时还要考虑训练曲目和片段长度差异。','All eight take one mixture at inference. Twelve part labels map to four SATB families. Seed 6416, two clips per update. Compare matched pairs such as A1 and A2 to study JEPA. Eligible training tracks and clip lengths vary across architectures.')}</p>
 </section>`;
}
function wireGuide(){
 const target=byId('model-explainer');
 if(!target)return;
 document.querySelectorAll('[data-arm-select]').forEach(b=>b.onclick=()=>{
   guideArm=b.dataset.armSelect;
   target.innerHTML=armGuide(guideArm);
   document.querySelectorAll('.arm-picker button').forEach(btn=>btn.setAttribute('aria-pressed',btn.dataset.armSelect===guideArm));
   if(!b.closest('.arm-picker')){
    document.querySelector('.arm-picker [aria-pressed=true]').focus({preventScroll:true});
    byId('models-guide').scrollIntoView({block:'start'});
   }
 });
}
function scoreDetail(items){
 const expand=x=>{
  const name=`${escapeText(x.arm)} · ${displayRun(x)} / ${escapeText(x.preset)}`;
  if(!arms.includes(x.arm)||coreRun(x.arm)?.id!==x.id)return name;
  const setting=presetRows.find(([p])=>x.preset===p);
  const title=decoders[x.arm[0]]+(x.arm.endsWith('2')?' + JEPA':'');
  const spec=setting?
    tr('起音 / 帧激活 / 释放 / 止音 / 声部存在','Onset / frame / release / offset / presence')+' · '+setting.slice(1).map(n=>n.toFixed(2)).join(' / '):
    tr('5 秒窗。每步选符合音符语法且得分最高的符号。','Five-second windows. Choose the highest-scoring valid token at each step.');
  return `<details class="run-info"><summary>${name}</summary><b>${title}</b><p>${spec}</p></details>`;
 };
 const codebook=items.some(x=>x.id==='d201')?`<p class="codebook"><b>D2 · d201 / greedy</b> &nbsp; ${tr('展开行首编号可看设置。D2 使用 MERT-v2、MuScriptor 和声部 JEPA。d201 是这一组的第 1 次正式训练。greedy 表示贪心解码，每步在符合音符语法的选项中选分数最高的符号。','Expand a run label for its settings. D2 combines MERT-v2, MuScriptor and voice-aware JEPA. Run d201 is its first full training run. Greedy decoding selects the highest-scoring valid token at each step.')}</p>`:'';
 const fields=[tr('运行与设置','Run / preset'),tr('录音','N'),'Macro F1',tr('含止音','+ Offset'),tr('声部存在','Presence'),tr('忽略声部','Agnostic'),'RTF','MiB'];
 return `${codebook}<div class="scroll"><table><thead><tr>${fields.map(x=>`<th scope="col">${x}</th>`).join('')}</tr></thead><tbody>${items.map(x=>`<tr><th scope="row">${expand(x)}</th><td>${n(x.recordings)}</td>${[x.macroF1,x.offsetF1,x.presenceF1,x.agnosticF1].map(v=>`<td>${pctF1(v)}</td>`).join('')}<td>${fmt(x.rtf)}</td><td>${fmt(x.peakMiB,0)}</td></tr>`).join('')}</tbody></table></div>
  <p>${tr('声部存在 F1 只看每条录音中是否有这个声部。忽略声部使用起音 Micro F1。RTF 是推理时长除以音频时长，例如 0.05 表示处理 100 秒音频约需 5 秒。MiB 是评测时 PyTorch 分配的峰值显存。','Presence F1 checks whether each voice occurs in a recording. Agnostic uses onset micro F1 without matching voices. RTF is inference time divided by audio duration. At 0.05, 100 seconds takes about 5 seconds. MiB reports peak GPU memory allocated by PyTorch during evaluation.')}</p>`;
}
function scores(){
 const items=data.runs.filter(r=>!r.smoke).flatMap(r=>r.results.filter(s=>s.fold===fold).map(s=>({...s,arm:r.arm,id:r.id,mode:r.mode,seed:r.seed})));
 const rows=coreScores(fold);
 if(page!=='results'||rows.length!==arms.length){
  const empty={
   val:tr('在合成验证集上选择设置。','Choose settings on synthetic validation.'),
   you:tr('内部选择结束后，评估 24 部作品的 40 条真实录音。','After internal selection, evaluate 40 real recordings of 24 works.'),
   test:tr('候选模型冻结后才打开内部测试集。','Internal test remains sealed until model selection is frozen.')
  };
  return `<section class="card panel reports"><div class="between sectiontitle"><h2>${tr('正式评测','Evaluation')}</h2>${scoreTabs()}</div>
   ${items.length?scoreDetail(items):`<div class="empty">${ic(fold==='test'?'shield':'flask',24)}<div><b>${tr('尚无正式评分','No scores yet')}</b><p>${empty[fold]}</p></div></div>`}</section>`;
 }
 const real=fold==='you',best=bestOnset(rows),d2=rows.find(r=>r.arm==='D2');
 const caption=tr('分声部起音 F1','Onset F1 by voice');
 return `<div class="between split-switch"><h2>${tr('选择验证集','Validation set')}</h2>${scoreTabs()}</div>
 ${real?'':reviewedResults(d2)}
 <section class="card panel reports">
  <div class="between sectiontitle voice-header"><h2>${tr('首轮八组','Eight study arms')} · ${caption}<span class="mobile-unit"> (%)</span></h2></div>
  <div class="between score-heading">
   <div><div class="leader">${modelTag(best.arm)}<b>${pctF1(best.macroF1)}</b>${tr('首轮起音 Macro F1 最高','Best onset macro F1 of eight')}</div>
    <p>${best.recordings} ${tr('条录音','recordings')} · ${real?24:97} ${tr('部作品','works')} · ${tr('首轮单种子','Single training seed')} 6416</p></div>
   <p>${real?tr('D2 从合成验证的 57.93% 降至 4.54%。忽略声部后，八组的起音 Micro F1 仍均低于 10%。','D2 fell from 57.93% on synthetic validation to 4.54%. Even ignoring voice, all eight onset micro F1 scores were under 10%.'):tr('D2 在女低音、男高音和男低音上领先，女高音由 D1 领先。D2 比 D1 高 0.36 个百分点，95% 作品区间 [−0.71, +1.48]。','D2 leads on alto, tenor and bass. D1 leads on soprano. D2 exceeds D1 by 0.36 percentage points, with a 95% interval across works of [−0.71, +1.48].')}</p>
  </div>
  ${partTable(rows,caption)}
  <p class="table-note">${tr('点模型名查看设置。高亮为各列最高分。A/B 用 strict，C/D 用 greedy。只有编号 2 加入分轨 JEPA。','Select a model to see its settings. Highlights mark the column leaders. A/B use strict and C/D use greedy. Arms ending in 2 add stem JEPA.')}</p>
  ${rows.every(r=>r.parts)?'':`<p>${tr('缺少匹配的声部数据，暂以横线标注。','Dashes indicate unavailable voice scores.')}</p>`}
  ${real?'':`<p class="table-note">${tr('合成验证折有 101 条录音，统一排除 3 条未通过质检的录音，余下 98 条共 44,874 个参考音符。','Three of 101 recordings failed quality checks. All systems use the same 98 eligible recordings and 44,874 reference notes.')}</p>`}
  ${metricGuide(best)}
 </section>
 ${guide()}
 ${real?'':`<details class="card panel all-scores"><summary class="between"><h3>${tr('历史模型复测与误差','Historical models & errors')} · PagCT / PawCT</h3>${ic('down')}</summary>${baselineCard(d2)}</details>`}
 ${findings(rows)}
 ${typeof diagnosisPanel==="function"?diagnosisPanel(tr):""}
 ${real?'':adaptationPanel()}
 ${controlProgress()}
 <details class="card panel reports all-scores"><summary class="between"><h3>${tr('全部运行与解码设置','All runs and decoding presets')} · ${foldLabels()[fold]}</h3>${ic('down')}</summary>${scoreDetail(items)}</details>`;
}
function analysis(){
 const bins=Array.from({length:6},(_,i)=>roll.predicted.filter(row=>Math.floor(row[2]/5)===i).length);
 return `<section class="card panel"><div class="sectiontitle between"><h2>${tr('音符过度预测','Excess note predictions')}</h2><span class="chip">${tr('合成诊断','Synthetic probe')} · 30 s</span></div><div class="errors"><div>${bins.map((count,i)=>`<div class="bar"><span>${i*5}–${i*5+5} s</span><div><div style="width:${100*count/Math.max(...bins)}%"></div></div><b>${count}</b></div>`).join('')}</div>
 <div><h3>${tr('短音符集中在两个窗口','Short bursts dominate two windows')}</h3><p>${tr('按起音时间分组，5–10 秒和 25–30 秒共生成 849 个音符。全段有 895 个预测音符不超过 50 ms。提高事件上限消除了截断，仍有明显多报。','The 5–10 s and 25–30 s windows contain 849 predicted onsets. Across the clip, 895 notes last at most 50 ms. Raising the token cap removed truncation but left substantial overprediction.')}</p><p>${tr('微调后复测相同信号，检查短音符、跨窗延音与声部归属。真实录音的评分另行报告。','After adaptation, repeat this check for short notes, ties and voice assignment. Real-recording scores are reported separately.')}</p><a class="more" href="${dir}experiments">${tr('实验记录与复现','Evidence & replay')}${ic('out',14)}</a></div></div></section>`;
}
function methods(){
 const split=data.split;
 const figures=[['03-muscriptor',tr('自回归转录主干','Autoregressive backbone')],['04-stem-supervision',tr('分轨监督','Stem supervision')],['01-transcription',tr('并行转录路径','Parallel decoding')],['02-masked-stem',tr('掩码预测','Masked prediction')]];
 return `<section class="card panel text"><h2>${tr('同一条混音，哪一部在唱？','Which part sings each note?')}</h2>
 <p>${tr('合成合唱提供混音、分声部 MIDI 和对应分轨。模型从混音预测带声部的音符。训练时，辅助分支先把混音中的一段遮住，再根据声部和时刻预测冻结 MERT-v2 提取的分轨表征。推理时移除辅助分支。','Synthetic choirs provide a mixture, part-labeled MIDI and synchronized stems. The transcriber predicts notes from the mix. A separate masked branch predicts frozen MERT-v2 stem features for a specified part and time. This branch is removed at inference.')}</p>
 <p>${tr('主比较 C2 − C1 检查训练时额外分轨监督的价值。D2 − D1 在加入混音 MERT 上下文后复核同一问题。D2 − C2 还改变了推理上下文长度，需要同时报告速度和显存。','C2 − C1 tests the added stem objective. D2 − D1 repeats the comparison with MERT mixture context. D2 − C2 also changes context length, so report speed and memory alongside accuracy.')}</p>
 <h3>${tr('作品隔离与真实录音','Work-level splits and real recordings')}</h3><p>${split?tr(`最终划分为训练 ${split.train}、验证 ${split.val}、测试 ${split.test}、排除 ${split.excluded}。`,`Final split: ${split.train} train, ${split.val} validation, ${split.test} test and ${split.excluded} excluded.`):tr('1,000 个合成曲目编号暂按 800 / 100 / 100 规划。最终按作品、来源和乐谱去重，排除与外部作品疑似重合的组。','The provisional split is 800 / 100 / 100 out of 1,000 source IDs. The final split groups works, sources and matching scores, then excludes suspected external overlap.')}${tr('只用合成验证集选模型。YouChorale 的 40 条录音仅用于外部验证，另 39 条封存。',' Select models on synthetic validation. Use 40 YouChorale recordings for external validation and keep the other 39 sealed.')}</p>
 <a class="more" href="${dir}protocols">${tr('查看评测协议','Evaluation protocol')}${ic('out',14)}</a></section>
 <section class="card panel text"><h2>${tr('训练谱质检','Score quality checks')}</h2>
 ${review.link(voices?.recovery)}
 <p>${tr('792 份训练谱均与历史校验值一致。637 份可用清单直接核实，另 155 份由旧版构建记录核实。文件一致只说明版本可靠。首版制谱要求四声部结构明确，并与分轨 MIDI 对齐，共 151 份通过。其余作品保留。','All 792 training scores match recorded file digests, 637 through current manifests and 155 through earlier build records. Version checks alone do not verify musical alignment. The first score screen accepted 151 clear SATB scores with matching stem MIDI. The others are retained.')}</p>
 <p>${tr('外部数据筛查 · ChoralSynth 的 20 首中有 5 首为标准 SATB，1 首与训练作品重合。其余 4 首待复核，尚未评分。','ChoralSynth screening · Of 20 pieces, five have standard SATB parts. One matches training material. Four await review. No scores have been computed on this collection.')}</p>
 <div class="source-links"><a class="more" href="${dir}experiments/ct_score/">CT-Score v1 ${ic('out',14)}</a><a class="more" href="${dir}experiments/ct_score_v2/">CT-Score v2 ${ic('out',14)}</a></div></section>
 <div class="figures">${figures.map(([file,title])=>`<button class="card" data-figure="${file}"><div class="between"><h3>${title}</h3>${ic('zoom',18)}</div><img src="./figures/${file}.svg" alt="${title}"></button>`).join('')}</div>`;
}
function render(){
 stopAudio();document.documentElement.lang=en?'en':'zh-Hans';
 page=Object.hasOwn(navNames(),location.hash.slice(1))?location.hash.slice(1):'overview';
 document.title=navNames()[page]+' · ChoirTrace';
 byId('nav').innerHTML=Object.entries(navNames()).map(([k,v])=>`<a href="#${k}" ${k===page?'aria-current="page"':''}>${v}</a>`).join('');
 byId('lang').textContent=en?'中文':'EN';
 byId('main').innerHTML=intro()+({
  overview:()=>highlights()+review.link(voices?.recovery)+summary()+piano()+timeline()+table(),
  experiments:()=>timeline()+adaptationPanel()+controlProgress()+table()+scores(),
  results:()=>scores()+(fold==='test'?'':piano()+analysis()),
  recovery:()=>review.page(voices?.recovery),
  method:()=>methods()
 })[page]();
 byId('foot').innerHTML=`<div><b>ChoirTrace</b><span>·</span>${tr('每小时检查，有变化时更新','Checked hourly, published on change')}</div><div><a href="./progress.json" download>${ic('download',14)}${tr('进度数据','Snapshot')}</a><a href="${dir}experiments">${tr('实验档案','Evidence')}${ic('out',13)}</a></div>`;
 byId('refresh').onclick=()=>load(true);
 document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>{filter=b.dataset.filter;render();});
 document.querySelectorAll('[data-open-scores]').forEach(link=>link.onclick=()=>{fold='val';});
 document.querySelectorAll('[data-fold]').forEach(b=>b.onclick=()=>{
  fold=b.dataset.fold;render();
  $('[data-fold="'+fold+'"]').focus({preventScroll:true});
 });
 document.querySelectorAll('[data-figure]').forEach(b=>b.onclick=()=>{byId('diagram').src=b.querySelector('img').src;byId('diagram').alt=b.querySelector('img').alt;byId('figure').showModal();});
 wireGuide();
 if(page==='recovery')review.bind(voices?.recovery);
 initRoll();
}
let delay;
function notice(str){
 const el=byId('message');el.textContent=str;el.classList.add('open');clearTimeout(delay);delay=setTimeout(()=>el.classList.remove('open'),2900);
}
async function load(manual=false){
 try{
  const get=async p=>{const r=await fetch(p,{cache:'no-store'});if(!r.ok)throw Error();return r.json();};
  const [snapshot,probe,parts]=await Promise.all([get('./progress.json'),roll||get('./roll.json'),get('./voices.json').catch(()=>voices)]);
  if(!data||data.updatedAt!==snapshot.updatedAt||JSON.stringify(parts)!==JSON.stringify(voices)){
   const previous=data,previousVoices=voices;
   data=snapshot;roll=probe;voices=parts;
   try{render();}catch(e){data=previous;voices=previousVoices;throw e;}
   if(manual)notice(tr('进度已更新','Snapshot refreshed'));
  }
  else if(manual)notice(tr('已是最新发布的快照','Latest published snapshot loaded'));
 }catch(e){
  if(!data)byId('main').innerHTML='<p class="blank">无法载入快照，请通过 HTTP 打开。Serve this directory over HTTP to load the snapshot.</p>';
  else notice(tr('刷新失败，保留上次快照','Refresh failed. Keeping previous snapshot.'));
  console.error(e);
 }
}
byId('close').onclick=()=>byId('figure').close();
byId('lang').onclick=()=>{byId('message').classList.remove('open');en=!en;localStorage.setItem('choirtrace-lang',en?'en':'zh');if(data)render();};
window.addEventListener('hashchange',()=>{if(data){render();window.scrollTo(0,0);}});
window.addEventListener('resize',draw);
window.addEventListener('pagehide',()=>stopAudio());
setInterval(()=>{if(!document.hidden&&!master)load();},300000);
load();


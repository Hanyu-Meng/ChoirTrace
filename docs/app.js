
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
const n=x=>Number(x).toLocaleString('en-US');
const fmt=(v,d=3)=>Number.isFinite(v)?v.toFixed(d):'—';
const gb=b=>(b/1e9).toFixed(2);
const pc=(num,den)=>Math.min(100,num*100/den);
const familiesText=()=>[tr('女高音','Soprano'),tr('女低音','Alto'),tr('男高音','Tenor'),tr('男低音','Bass')];
let data,roll,page,fold='val',filter='all',span=30,start=0,selected=new Set(families),playAt=0;
const navNames=()=>({overview:tr('概览','Overview'),experiments:tr('实验追踪','Experiments'),results:tr('结果分析','Results'),method:tr('研究方法','Method')});
const arms=['A1','A2','B1','B2','C1','C2','D1','D2'];
const decoders={A:'TCN + FiLM',B:'Conformer + FiLM',C:'MuScriptor',D:'MERT-v2 × MuScriptor'};
const runState=s=>({running:tr('训练中','Running'),done:tr('已完成','Complete'),failed:tr('未成功','Failed'),planned:tr('待训练','Planned')})[s];
const foldLabels=()=>({val:tr('合成验证','Synthetic validation'),you:'YouChorale',test:tr('内部测试','Internal test')});
const badge=(s,txt)=>`<span class="badge ${s}"><i></i>${txt}</span>`;
const intro=()=> {
 const heading={overview:tr('研究概览','Research overview'),experiments:tr('实验追踪','Experiment tracker'),results:tr('结果与分析','Results & analysis'),method:tr('研究方法','Research method')}[page];
 const sub={overview:tr('从合唱混音中识别每个音符的声部、音高与起止时间。','Tracing each note in a choral mix to its voice, pitch, onset and release.'),
  experiments:tr('四条模型路径，八组配对实验。展开查看每次运行的参数和损失曲线。','Four model families and eight study arms. Open a row for runs, seeds and loss curves.'),
  results:tr('按数据划分查看音符级指标，单独检查合成信号上的错误。','Explore note-level scores by split and inspect synthetic diagnostics separately.'),
  method:tr('训练时利用分轨提供监督，推理时只给模型一条混音。','Teach with isolated vocal stems. Transcribe from a single mix.')}[page];
 const when=data.updatedAt.replace('T',' ').slice(0,16)+' UTC';
 return `<div class="heading"><div><h1>${heading}</h1><p>${sub}</p></div><div class="stamp">${ic('clock',15)}<span>${tr('快照','Snapshot')} <time datetime="${data.updatedAt}">${when}</time></span><button id="refresh" aria-label="${tr('刷新进度','Refresh progress')}" title="${tr('刷新进度','Refresh progress')}">${ic('reload',15)}</button></div></div>`;
};
function summary(){
 const t=data.transfer;
 const pct=pc(t.received,t.total);
 const core=data.runs.filter(r=>!r.smoke&&['base','aligned'].includes(r.mode));
 const done=new Set(core.filter(r=>r.state==='done').map(r=>r.arm)).size;
 const running=data.runs.filter(r=>r.state==='running').length;
 const line=(f)=>`<div class="line"><span style="width:${f}%"></span></div>`;
 const col=(id,icon,label,big,end,foot)=>`<div class="stat ${id}"><div class="stat-key">${ic(icon,18)}${label}</div><div class="stat-val">${big}<small>${end}</small></div><div class="stat-desc">${foot}</div></div>`;
 return `<section class="summary card">
 ${col('transfer','cloud',tr('数据传输','Data transfer'),(t.approximate?'≈ ':'')+(t.verified?100:Math.min(99.9,Math.floor(pct*10)/10)).toFixed(1)+'%',line(pct),`${gb(t.received)} / ${gb(t.total)} GB · ${t.verified?tr('已校验','Verified'):t.approximate?tr('估算','Est.'):t.received>=t.total?tr('待校验','Verifying'):tr('已接收','Received')}`)}
 ${col('model','chip',tr('预训练权重','Pretrained models'),'2 <i>/ 2</i>',ic('check',16),'MERT-v2 · MuScriptor-small')}
 ${col('tests','shield',tr('科研代码测试','Research tests'),'129 <i>/ 129</i>',ic('check',16),tr('本地与训练主机均通过','Passed on both machines'))}
 ${col('training','flask',tr('主实验完成','Study arms complete'),done+' <i>/ 8</i>','',running?`${running} ${tr('项运行中','running')}`:done===8?tr('八组主实验已完成','All study arms complete'):!t.verified?tr('等待数据验收','Awaiting data verification'):!data.split?tr('等待作品分组','Grouping works'):!data.qaSongs?tr('等待标签质检','Checking labels'):tr('查看实验追踪','See experiment tracker'))}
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
 return `<article class="run"><div><b>${escapeText(r.id)}</b> ${badge(r.state,runState(r.state))}<p>${label} · seed ${r.seed??'—'} · ${r.step??'—'} / ${r.steps} ${tr('步','steps')}</p></div>${miniChart(r.curve)}</article>`;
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
  const official=list.filter(r=>!r.smoke&&['base','aligned'].includes(r.mode));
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
function scores(){
 const items=data.runs.flatMap(r=>r.results.filter(s=>s.fold===fold).map(s=>({...s,arm:r.arm,id:r.id})));
 return `<section class="card panel reports"><div class="between sectiontitle"><h2>${tr('正式评测','Evaluation')}</h2><div class="seg">${Object.entries(foldLabels()).map(([f,t])=>`<button data-fold="${f}" aria-pressed="${fold===f}">${t}</button>`).join('')}</div></div>
 ${items.length?`<div class="scroll"><table><thead><tr>${['Run',tr('录音','N'),'Onset F1','Offset F1','Presence F1','Agnostic F1','RTF','MiB'].map(x=>`<th>${x}</th>`).join('')}</tr></thead><tbody>${items.map(x=>`<tr><th>${x.arm} · ${escapeText(x.id)} / ${x.preset}</th><td>${x.recordings}</td>${[x.macroF1,x.offsetF1,x.presenceF1,x.agnosticF1,x.rtf,x.peakMiB].map((v,i)=>`<td>${fmt(v,i===5?0:3)}</td>`).join('')}</tr>`).join('')}</tbody></table></div><p>${tr('F1 范围为 0–1。RTF 为运行时长除以音频时长，越低越快。','F1 is reported on a 0–1 scale. Lower real-time factor (RTF) means faster inference.')}</p>`:
 `<div class="empty">${ic(fold==='test'?'shield':'flask',24)}<div><b>${tr('尚无正式评分','No scores yet')}</b><p>${{val:tr('完成训练后，在合成验证集上选择设置。','Choose settings on synthetic validation after training.'),you:tr('内部选择结束后，评估 24 部作品的 40 条真实录音。','After internal selection, evaluate 40 real recordings of 24 works.'),test:tr('候选模型冻结后才打开内部测试集。','Internal test remains sealed until model selection is frozen.')}[fold]}</p></div></div>`}</section>`;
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
 <div class="figures">${figures.map(([file,title])=>`<button class="card" data-figure="${file}"><div class="between"><h3>${title}</h3>${ic('zoom',18)}</div><img src="./figures/${file}.svg" alt="${title}"></button>`).join('')}</div>`;
}
function render(){
 stopAudio();document.documentElement.lang=en?'en':'zh-Hans';
 page=Object.hasOwn(navNames(),location.hash.slice(1))?location.hash.slice(1):'overview';
 document.title=navNames()[page]+' · ChoirTrace';
 byId('nav').innerHTML=Object.entries(navNames()).map(([k,v])=>`<a href="#${k}" ${k===page?'aria-current="page"':''}>${v}</a>`).join('');
 byId('lang').textContent=en?'中文':'EN';
 byId('main').innerHTML=intro()+({overview:()=>summary()+piano()+timeline()+table(),experiments:()=>timeline()+table()+scores(),results:()=>scores()+piano()+analysis(),method:()=>methods()})[page]();
 byId('foot').innerHTML=`<div><b>ChoirTrace</b><span>·</span>${tr('每 30 分钟检查，有变化时更新','Checked every 30 min, published on change')}</div><div><a href="./progress.json" download>${ic('download',14)}${tr('进度数据','Snapshot')}</a><a href="${dir}experiments">${tr('实验档案','Evidence')}${ic('out',13)}</a></div>`;
 byId('refresh').onclick=()=>load(true);
 document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>{filter=b.dataset.filter;render();});
 document.querySelectorAll('[data-fold]').forEach(b=>b.onclick=()=>{fold=b.dataset.fold;render();});
 document.querySelectorAll('[data-figure]').forEach(b=>b.onclick=()=>{byId('diagram').src=b.querySelector('img').src;byId('diagram').alt=b.querySelector('img').alt;byId('figure').showModal();});
 initRoll();
}
let delay;
function notice(str){
 const el=byId('message');el.textContent=str;el.classList.add('open');clearTimeout(delay);delay=setTimeout(()=>el.classList.remove('open'),2900);
}
async function load(manual=false){
 try{
  const get=async p=>{const r=await fetch(p,{cache:'no-store'});if(!r.ok)throw Error();return r.json();};
  const [snapshot,probe]=await Promise.all([get('./progress.json'),roll||get('./roll.json')]);
  if(!data||data.updatedAt!==snapshot.updatedAt){const previous=data;data=snapshot;roll=probe;try{render();}catch(e){data=previous;throw e;}if(manual)notice(tr('进度已更新','Snapshot refreshed'));}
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


'use strict';

// The score audit is a dated aggregate. Training snapshots refresh independently.
const recoveryUI = (() => {
 const ready = r => r?.meters?.['4/2'] && r.repair && r.whole+r.partial===r.records &&
  r.keptWhole+r.newWhole===r.whole && r.wholeAudio+r.partialAudio<=r.records;
 const heading = r => `<div class="heading">
  <div><h1>${tr('制谱数据','Score data')}</h1>
   <p>${tr('合成训练集 · 同一作品的不同录音分别计数，划分数据时归为同一组。','Synthetic training set · A work can have several recordings.')}</p></div>
  <div class="stamp">${ic('shield',16)}${tr('数据复核','Reviewed')} ${ready(r)?r.reviewed:'—'}
   <button id="refresh" aria-label="${tr('刷新数据','Refresh data')}">${ic('reload',15)}</button></div></div>`;

 function link(r) {
  if(!ready(r))return '';
  return `<a class="rc-link" href="#recovery">
   <span class="rc-mark" aria-hidden="true">
    <svg viewBox="0 0 60 38" fill="none" stroke="currentColor" stroke-linecap="round">
     <path d="M2 10H58M2 15H58M2 20H58M2 25H58M2 30H58" opacity=".3"/>
     <path d="M18 27V10L39 5V22" stroke-width="2.5"/><path d="M18 12L39 7" stroke-width="3"/>
     <g fill="currentColor"><ellipse cx="14" cy="27" rx="4.8" ry="3.2" transform="rotate(-20 14 27)"/><ellipse cx="35" cy="22" rx="4.8" ry="3.2" transform="rotate(-20 35 22)"/></g>
     <path d="M51 10V30" stroke-width="2"/>
    </svg>
   </span>
   <span class="rc-link-text"><strong>${tr('制谱数据复核','Score data review')}</strong>
    <span>${tr(`${r.whole} 条录音有完整谱面标签，${r.repair.works} 首已另存 4/2 修正版`,`${r.whole} full scores verified · ${r.repair.works} works saved with corrected 4/2 meter`)}</span></span>
   <span class="rc-open">${tr('看流程图','See the audit')} ${ic('arrow',16)}</span>
  </a>`;
 }

 // Nodes carry the counts. Lines show the path, without encoding quantities by width.
 function flow(r) {
  const candidates=r.wholeAudio+r.shared;
  const ratio=(100*r.whole/r.records).toFixed(1)+'%';
  const node=(klass,num,title,caption)=>`<div class="rc-node ${klass}">
   <span>${title}</span><strong>${n(num)}</strong><small>${caption}</small></div>`;
  const fork=side=>`<svg aria-hidden="true" class="rc-fork ${side}" viewBox="0 0 100 200" preserveAspectRatio="none">
   <path d="M0 100 C57 100 38 47 100 47" stroke="#259887"/>
   <path d="M0 100 C57 100 38 153 100 153" stroke="#8471e9"/></svg>`;
  return `<section class="card panel rc-card rc-flow">
   <div class="rc-head"><div><div class="kicker">${tr('01　筛选流程','01　Selection')}</div>
    <h2>${tr(`${r.records} 条训练录音，哪些能用于制谱训练？`,`Which of the ${r.records} recordings can teach notation?`)}</h2></div>
    <div class="rc-rate"><b>${ratio}</b> ${tr('有整曲标签','have full labels')}</div></div>
   <p>${tr('先逐声部对照原谱与 MIDI 的音高、起点和时值，再检查配套音频。整曲和局部两条路径分别统计。','We checked pitch, onset and duration against each part’s MIDI, then checked the audio. Whole scores and partial labels follow separate paths.')}</p>
   <div class="rc-diagram" role="group" aria-label="${tr('整曲与局部标签的筛选过程','Whole and partial label selection')}">
    ${node('rc-source',r.records,tr('训练录音','Recordings'),tr(`来自 ${r.works} 个作品组`,`${r.works} work groups`))}
    ${fork('rc-fork-out')}
    ${node('rc-whole rc-first',r.whole,tr('整曲谱面','Whole scores'),tr(`${r.wholeWorks} 个作品组`,`${r.wholeWorks} work groups`))}
    <div class="rc-mid rc-mid-top" aria-hidden="true">${ic('arrow',20)}</div>
    ${node('rc-whole rc-second',r.wholeAudio,tr('整曲通过质检','Whole recordings'),tr('各声部音频合格','All parts passed audio checks'))}
    ${node('rc-part rc-first',r.partial,tr('局部标签','Partial labels'),tr('仅保留可信小节','Verified bars only'))}
    <div class="rc-mid rc-mid-bottom" aria-hidden="true">${ic('arrow',20)}</div>
    ${node('rc-part rc-second',r.shared,tr('局部通过质检','Partial recordings'),tr(`共 ${r.sharedSegments} 段可用`,`${r.sharedSegments} shared passages`))}
    ${fork('rc-fork-in')}
    ${node('rc-end',candidates,tr('音频对齐候选','To align with audio'),tr(`${r.candidateWorks} 个作品组`,`${r.candidateWorks} work groups`))}
   </div>
   <div class="rc-equation">
    <strong><span>${r.wholeAudio}</span> + <span>${r.shared}</span> = ${candidates}</strong>
    <p>${tr(`${r.whole} 条整曲中有 ${r.whole-r.wholeAudio} 条未通过全部声部的音频检查。另有 ${r.partialAudio} 条局部录音通过音频检查，其中 ${r.shared} 条能找到各声部都可靠的连续小节。小节第一拍在录音中的时刻还需核实。`,`${r.whole-r.wholeAudio} whole scores did not pass audio checks for every part. ${r.partialAudio} recordings with partial labels passed audio checks, and ${r.shared} also have verified passages across all parts. Downbeat timing still needs verification.`)}</p>
   </div>
   <details class="rc-explain"><summary>${tr(`为什么第一版只收了 ${r.oldAccepted} 条？`,`Why did the first screen accept only ${r.oldAccepted}?`)}${ic('down')}</summary>
    <p>${tr('第一版要求全曲拍号固定，女高、女低、男高、男低各唱一条旋律。这次保留分部编号，按演唱顺序展开反复，逐小节核对变拍和延音。只要有一处音符对不上，就只保留经过核对的片段。','The original screen required a fixed meter and four single-line SATB parts, among other checks. We kept divided parts separate, followed repeats and checked meter changes and ties bar by bar. A mismatched event limits the record to verified passages.')}</p>
    <div class="rc-matrix">
     <div><span>${tr('原先通过','Previously accepted')} <b>${r.oldAccepted}</b></span>${ic('arrow')}<b>${r.keptWhole} ${tr('整曲','full')}</b><b>${r.oldAccepted-r.keptWhole} ${tr('局部','partial')}</b></div>
     <div><span>${tr('原先排除','Previously excluded')} <b>${r.records-r.oldAccepted}</b></span>${ic('arrow')}<b>${r.newWhole} ${tr('整曲','full')}</b><b>${r.records-r.oldAccepted-r.newWhole} ${tr('局部','partial')}</b></div>
    </div>
   </details>
  </section>`;
 }

 // Eight original quarter notes on a common time axis. Both staves use this sequence.
 const pitches=[64,67,69,65,67,65,64,67];
 function staff(fixed) {
  const beat=fixed?2:1;
  const name=tr(fixed?'修正副本':'原 MIDI',fixed?'Corrected copy':'Original MIDI');
  const desc=tr(fixed?'4/2 · 一个小节，四拍':'4/4 · 两个小节，各四拍',fixed?'4/2 · One bar, four beats':'4/4 · Two bars, four beats each');
  const notes=pitches.map((pitch,i)=>{
   const x=104+i*54,y=62-[64,65,67,69].indexOf(pitch)*5;
   return `<g data-quarter="${i}">
    <ellipse cx="${x}" cy="${y}" rx="7" ry="4.8" transform="rotate(-22 ${x} ${y})"/>
    <path d="M${x+6} ${y}v-32" stroke="currentColor" stroke-width="2.2"/>
    <text x="${x}" y="88" text-anchor="middle">${i%beat?'·':(i/beat)%4+1}</text>
   </g>`;
  }).join('');
  return `<div class="rc-staff ${fixed?'rc-after':'rc-before'}">
   <div><b>${name}</b><span>${desc}</span></div>
   <svg viewBox="0 0 526 96" role="img" aria-label="${desc}">
    ${pitches.map((_,i)=>i%beat?'':`<rect x="${78+54*i}" y="10" width="${54*beat-2}" height="82" rx="6" fill="currentColor" opacity="${(i/beat)%2?'.035':'.105'}"/>`).join('')}
    <path d="M6 22H509M6 32H509M6 42H509M6 52H509M6 62H509" stroke="#8190ae" stroke-width="1.1"/>
    <path d="M6 22V62 M509 22V62" stroke="#cfdaee" stroke-width="2"/>
    <g fill="none" stroke="#e2e8fa" stroke-linecap="round" stroke-width="3">
     <path d="M34 57C21 48 36 36 43 47C52 63 21 71 18 50C16 35 46 25 33 6C21 14 35 44 37 68Q37 81 26 77"/>
     <circle cx="27" cy="75" r="3" fill="#e2e8fa"/>
    </g>
    <g text-anchor="middle" fill="currentColor" font-size="27" font-weight="bold" font-family="Georgia,serif">
     <text x="61" y="40">4</text><text x="61" y="62">${fixed?2:4}</text>
    </g>
    ${fixed?'':'<path d="M293 19V65" stroke="currentColor" stroke-width="3"/><path d="M288 10h10l-5 7Z" fill="currentColor"/>'}
    <g fill="currentColor" font-size="17" font-weight="600">${notes}</g>
   </svg>
  </div>`;
 }

 function repair(r) {
  const a=r.repair;
  return `<section class="card panel rc-card rc-repair">
   <div class="kicker">${tr('02　拍号修复','02　Meter repair')}</div>
   <h2>${tr(`${a.works} 首从 4/4 改回 4/2，听起来变了吗？`,`${a.works} works restored to 4/2. Does the sound change?`)}</h2>
   <p>${tr('同样的八个四分音符，按 4/4 会分成两小节。按原谱的 4/2 计，每拍是一个二分音符，正好写满一小节。','Eight quarter notes fill two bars of 4/4. In the original score’s 4/2 meter, each beat is a half note, so all eight fit in one bar.')}</p>
   <div class="rc-example">
    ${staff(false)}${staff(true)}
    <div class="rc-listen">
     <button id="rc-play" type="button" aria-pressed="false">${ic('play',14)}${tr('试听这 8 个音','Play 8 notes')}</button>
     <span>${tr('合成示例 · 两行共用同一段声音','Synthesized example · one sound for both lines')}</span>
    </div>
   </div>
   <p><b>${tr(`${a.stemFiles+a.mixFiles} 份 MIDI 副本只改了拍号。`,`Only the meter changed in ${a.stemFiles+a.mixFiles} MIDI copies.`)}</b> ${tr(`逐份核对 ${a.mixFiles} 份混音和 ${a.stemFiles} 份分轨后，确认 ${n(a.stemOnsets)} 个分轨音符的音高与起止时间都没变。速度设置和原始文件也都保留了。`,`We read back ${a.mixFiles} mixes and ${a.stemFiles} stems. Pitch and timing of all ${n(a.stemOnsets)} stem notes and the tempo events were unchanged. Originals were preserved.`)}</p>
   <details class="rc-explain"><summary>${tr('弱起的小节怎么处理？','What about pickup bars?')}${ic('down')}</summary>
    <p>${tr(`原谱共 ${a.bars} 个小节，${a.completeBars} 个是完整小节。有一首的首小节只有两个四分音符，末小节有六个。修复保留 MusicXML 的原始边界。仅靠 MIDI 拍号无法推断弱起。`,`Of ${a.bars} bars, ${a.completeBars} are full. One work starts with two quarter notes and ends with six. We kept the original MusicXML boundaries because the MIDI meter alone cannot locate the pickup.`)}</p>
   </details>
  </section>`;
 }

 function distribution(r) {
  const total=scope=>Object.values(r.meters).reduce((acc,pair)=>acc+pair[scope],0);
  return `<section class="card panel rc-card rc-meters">
   <div class="kicker">${tr('03　拍号分布','03　Meter distribution')}</div>
   <h2>${tr(`${total(0)} 条可用于拍号分类`,`${total(0)} candidates for meter training`)}</h2>
   <p>${tr(`${r.wholeAudio} 条通过音频质检的整曲中，${r.changingMeter} 条中途变拍，另有 ${r.otherMeter} 条使用其他拍号。余下的录音全曲固定为以下六类之一。`,`Among ${r.wholeAudio} full recordings, ${r.changingMeter} change meter and ${r.otherMeter} use other meters. The remainder use one of the six meters below throughout.`)}</p>
   <div class="seg rc-scope" role="group" aria-label="${tr('选择声部结构','Choose a voice layout')}">
    <button type="button" data-rc-scope="0" aria-pressed="true">${tr('全部','All')} · ${total(0)}</button>
    <button type="button" data-rc-scope="1" aria-pressed="false">${tr('标准四声部','SATB only')} · ${total(1)}</button>
   </div>
   <div class="rc-bars" role="list" aria-label="${tr('按拍号统计的录音数','Recordings by meter')}">
    ${Object.entries(r.meters).map(([m,values])=>`<div role="listitem" class="${m==='4/2'?'rc-focus':''}">
     <b>${m}</b><span aria-hidden="true"><i style="width:${pc(values[0],maxMeter(r))}%"></i></span><strong>${values[0]}</strong>
    </div>`).join('')}
   </div>
   <p id="rc-observation" aria-live="polite">${insight(r,0)}</p>
   <p class="rc-technical">${tr(`这批录音来自 ${r.fixedWorks} 个作品组。含音符的 ${n(r.featureWindows)} 个片段都已备齐 MERT 特征。v3 之前的拍号实验只用了 130 部作品。`,`All ${n(r.featureWindows)} note-bearing windows across ${r.fixedWorks} work groups passed MERT feature checks. These counts describe available data. The reported v3 probe still covers 130 works.`)}</p>
  </section>`;
 }
 function maxMeter(r){return Math.max(...Object.values(r.meters).flat());}
 function insight(r,index){
  const count=r.meters['4/2'][index];
  return index
   ?tr(`标准 SATB 要求女高、女低、男高、男低各唱一条旋律。其中 ${count} 条为 4/2。`,`Standard SATB has one melodic line for each of soprano, alto, tenor and bass. ${count} of these recordings are in 4/2.`)
   :tr(`${count} 条为 4/2，已包含修正的 ${r.repair.works} 首。同一作品的不同版本计入同一组。`,`The ${count} records in 4/2 include the ${r.repair.works} repairs. Versions of the same work must stay in the same fold.`);
 }


 function page(r) {
  if(!ready(r))return `<section class="card panel"><p>${tr('暂时读不到复核数据，请稍后刷新。','Review unavailable. Please refresh in a moment.')}</p></section>`;
  return `${flow(r)}<div class="rc-grid">${repair(r)}${distribution(r)}</div>
   <section class="rc-footer">
    <div>${ic('shield',20)}<p>${tr('训练数据复核与模型评测分开统计。修好 MIDI 拍号后，模型从录音判断拍号的能力仍需单独评测。','Training data checks and model evaluation are separate. Corrected MIDI files do not establish that a model can infer meter from sound.')}</p></div>
    <a class="more" href="#results" data-open-scores>${tr('查看制谱评测','See score evaluation')} ${ic('arrow',16)}</a>
   </section>`;
 }

 async function playExample(button) {
  if(master){stopAudio();return;}
  try {
   ac??=new AudioContext();await ac.resume();
   if(!button.isConnected||master)return;
   const startTime=ac.currentTime+.04, len=.46;
   master=ac.createGain();master.nodes=[];master.gain.value=.14;master.connect(ac.destination);
   for(const [i,p] of pitches.entries()){
    const begin=startTime+i*len,osc=ac.createOscillator(),gain=ac.createGain();
    osc.frequency.value=440*2**((p-69)/12);
    osc.connect(gain);gain.connect(master);
    gain.gain.setValueAtTime(0,begin);
    gain.gain.linearRampToValueAtTime(.75,begin+.022);
    gain.gain.exponentialRampToValueAtTime(.001,begin+len-.01);
    osc.start(begin);osc.stop(begin+len);master.nodes.push(osc);
   }
   button.setAttribute('aria-pressed','true');
   button.innerHTML=ic('pause',14)+tr('停止试听','Stop');
   let last=-1;
   function mark(){
    if(!master||!button.isConnected)return;
    const next=Math.floor((ac.currentTime-startTime)/len);
    if(next>=pitches.length){stopAudio();return;}
    if(next!==last){
     document.querySelectorAll('[data-quarter]').forEach(g=>g.classList.toggle('rc-sounding',Number(g.dataset.quarter)===next));
     last=next;
    }
    raf=requestAnimationFrame(mark);
   }
   mark();
  }catch{
   stopAudio();notice(tr('当前浏览器无法播放音频','Audio unavailable in this browser'));
  }
 }
 function reset(){
  const playButton=byId('rc-play');
  if(!playButton)return;
  playButton.setAttribute('aria-pressed','false');
  playButton.innerHTML=ic('play',14)+tr('试听这 8 个音','Play 8 notes');
  document.querySelectorAll('.rc-sounding').forEach(g=>g.classList.remove('rc-sounding'));
 }
 function bind(r) {
  if(!ready(r))return;
  const controls=document.querySelectorAll('[data-rc-scope]');
  controls.forEach(button=>button.onclick=()=>{
   const i=Number(button.dataset.rcScope);
   controls.forEach(el=>el.setAttribute('aria-pressed',String(el===button)));
   document.querySelectorAll('.rc-bars [role="listitem"]').forEach(row=>{
    const count=r.meters[row.querySelector('b').textContent][i];
    row.querySelector('i').style.width=pc(count,maxMeter(r))+'%';
    row.querySelector('strong').textContent=count;
   });
   byId('rc-observation').textContent=insight(r,i);
  });
  const playButton=byId('rc-play');
  playButton.onclick=()=>playExample(playButton);
 }
 return {heading,link,page,bind,reset};
})();

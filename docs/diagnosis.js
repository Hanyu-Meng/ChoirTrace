'use strict';

// A fixed audit of the first C2/D2 pair. Counts refer to raw note predictions
// before SATB merging. Paired deltas were estimated from unrounded scores.
function diagnosisPanel(tr) {
  const groups = [
    {set:tr('合成验证','Synthetic'), recordings:98, c2:'40.49%', d2:'57.93%',
     delta:'+17.44', ci:'[+12.60, +22.33]', notes:45089, five:8, full:2, digits:3},
    {set:'YouChorale', recordings:40, c2:'4.54%', d2:'4.54%',
     delta:'+0.004', ci:'[−1.284, +1.280]', notes:39286, five:8486, full:8133, digits:2}
  ];
  const long = 1648, atEnd = 1174;
  const number = x => x.toLocaleString('en-US');
  const percent = (k,n,digits=1) => (100*k/n).toFixed(digits)+'%';
  const real = groups[1];

  const comparison = groups.map(g => `
    <div class="dx-cohort">
      <div class="dx-set"><strong>${g.set}</strong> · ${g.recordings} ${tr('条','recordings')}</div>
      <div class="dx-effect"><b>${g.delta}</b> ${tr('个百分点','pp')}</div>
      <div class="dx-score">C2 ${g.c2} <span aria-hidden="true">→</span> D2 ${g.d2}</div>
      <div class="dx-ci">95% ${tr('区间','CI')} ${g.ci}</div>
    </div>`).join('');

  // Labels are separate from the SVG so translated text scales independently.
  const timeline = `
    <figure class="dx-demo">
      <figcaption>${tr('假设示意 · 若漏掉止音事件','Illustration · A missed note-off')}</figcaption>
      <div class="dx-roll">
        <span>${tr('正常止音','Note off')}</span>
        <span>${tr('漏掉止音','Missed off')}</span>
        <svg viewBox="0 0 300 72" preserveAspectRatio="none" aria-hidden="true" focusable="false">
          <rect width="300" height="72" rx="5" fill="#ffffff" opacity=".045"/>
          <rect x="100" width="100" height="72" fill="#ffffff" opacity=".055"/>
          <g stroke="#818ba9" stroke-dasharray="3 3">
            <path d="M100 0V72M200 0V72"/>
          </g>
          <path d="M0 36H300" stroke="#414b6b"/>
          <g fill="#5cddc2">
            <rect x="20" y="11" width="56" height="14" rx="4"/>
            <rect x="20" y="47" width="56" height="14" rx="4"/>
          </g>
          <rect x="76" y="47" width="222" height="14" fill="#ffc47a" opacity=".19"/>
          <g fill="none" stroke-width="2" vector-effect="non-scaling-stroke">
            <path d="M76 7V29" stroke="#a9f4e4"/>
            <path d="M70 48L82 60M82 48L70 60M298 43V65" stroke="#ffc47a"/>
            <path d="M86 54H296" stroke="#ffc47a" stroke-dasharray="4 3"/>
            <path d="M106 49L112 54L106 59M206 49L212 54L206 59" stroke="#ffdcaa"/>
          </g>
        </svg>
        <div class="dx-ticks" aria-hidden="true"><span>0 s</span><span>5 s</span><span>10 s</span><span>15 s</span></div>
      </div>
      <p>${tr('每个 5 秒窗继承上一窗仍在发声的音符。如果模型一直没发出止音指令，解码器可能把音符延到曲尾。','Each 5 s window inherits open notes. If the model never emits a release, the decoder can keep a note open until the recording ends.')}</p>
    </figure>`;

  return `<section id="diagnosis" class="card panel" aria-labelledby="dx-title">
    <div class="dx-head">
      <div>
        <div class="kicker">${tr('误差分析','Error analysis')} · D2 − C2</div>
        <h2 id="dx-title">${tr('D2 在合成验证上领先，真实录音上几乎打平','D2 gains on synthetic audio and nearly ties C2 on real choirs')}</h2>
      </div>
      <span class="chip">${tr('固定贪心解码 · 仅验证集','Fixed greedy decoding · Validation only')}</span>
    </div>
    <div class="dx-grid">
      <div>
        <h3>${tr('分声部起音 Macro F1 的变化','Change in voice-aware onset macro F1')}</h3>
        <div class="dx-pairs">${comparison}</div>
        <p>${tr('差值按未舍入的分数计算。两组都用分轨监督，D2 额外使用来自 30 秒混音的 MERT-v2 特征，同时改变了特征和上下文长度。','Differences use unrounded scores. Both models use stem supervision. D2 adds MERT-v2 features from a 30 s mixture, changing both representation and context length.')}</p>
        <h3 class="dx-count-title">${tr('D2 中恰好持续 5 秒的音符','D2 notes lasting exactly 5 seconds')}</h3>
        ${groups.map(g=>`<div class="dx-count"><span>${g.set}</span><span>${number(g.five)} / ${number(g.notes)}</span><strong>${percent(g.five,g.notes,g.digits)}</strong></div>`).join('')}
        <p class="dx-aside">${tr('分母为归并声部前的全部预测音符。','Counts use all predicted notes before voice merging.')}</p>
      </div>
      <div>
        ${timeline}
        <p class="dx-fact"><b>${tr('真实录音中的现象','Observed on YouChorale')}</b> ${tr(
          `在 ${number(real.five)} 个恰好 5 秒的音符中，${number(real.full)} 个（${percent(real.full,real.five)}）正好占满一个解码窗。另有 ${number(long)} 个音符超过 30 秒，其中 ${number(atEnd)} 个（${percent(atEnd,long)}）在曲尾结束。`,
          `Of ${number(real.five)} five-second notes, ${number(real.full)} (${percent(real.full,real.five)}) spanned one full window. Of ${number(long)} notes longer than 30 s, ${number(atEnd)} (${percent(atEnd,long)}) ended at the recording boundary.`)}</p>
      </div>
    </div>
    <div class="dx-probe">
      <h3>${tr('去掉截断录音和整 5 秒音符后，起音仍集中在窗边','Onsets still cluster near boundaries after filtering')}</h3>
      <p>${tr('只看 D2。剔除截断或缺少结束符的录音，再去掉所有恰好长 5 秒的预测。在每条录音中，比较等量的内部窗边和前一窗中点，各取前后 50 ms。','D2 only. Exclude recordings with truncation or missing end tokens, then remove every prediction lasting exactly 5 s. Count onsets within ±50 ms of each internal boundary and the preceding window midpoint, using equal numbers of regions.')}</p>
      ${[{set:tr('合成 · 98 条','Synthetic · 98'),edge:4093,mid:1737},{set:'YouChorale · 38',edge:7286,mid:458}].map(r=>`<div class="dx-phase">
        <b>${r.set}</b><span>${tr('窗边','Boundary')} ${number(r.edge)} · ${tr('中点','Midpoint')} ${number(r.mid)}</span>
        <strong>${(r.edge/r.mid).toFixed(2)}×</strong>
        <div aria-hidden="true"><i style="width:${100*r.edge/(r.edge+r.mid)}%"></i></div>
      </div>`).join('')}
      <p>${tr('38 条真实录音中，33 条的窗边起音多于中点。色条仅比较这两类位置的计数。这里没有用参考谱判定对错，歌曲节拍也可能影响分布。','Boundary counts exceeded midpoint counts on 33 of 38 real recordings. Bars compare these two counts only. This diagnostic does not check correctness against references, and musical meter may affect the distribution.')}</p>
    </div>
    <details>
      <summary>${tr('怎样检验跨窗延音假设？','How can we test the carry-over hypothesis?')}</summary>
      <p>${tr('先比较预测与参考音符在每个 5 秒窗内的起止位置，检查参考谱是否也在窗边出现相同的峰。若异常集中在窗边，可在合成训练片段上将切窗起点平移 2.5 秒，观察异常峰是否跟着移动。','Compare where predicted and reference notes start and end within each 5 s window. Look for the same peaks in the reference notes. On synthetic training clips, shift the window grid by 2.5 s and see whether any peaks move with it.')}</p>
      <p>${tr('合成验证中，8 个恰好 5 秒的音符只有 2 个占满整窗。目前还不能确定跨窗延音解释了多少分差。两组起音匹配容差均为 50 ms。95% 区间按作品配对重采样 2,000 次，合成集 97 部、真实集 24 部，仅反映单个训练种子下的作品差异。留出测试未参与。','On synthetic audio, only 2 of the 8 five-second notes spanned a full window. The effect of carry-over on the score gap remains unknown. Onset tolerance was 50 ms. The 95% intervals use 2,000 paired bootstrap draws over 97 synthetic and 24 real works, with one training seed. Held-out tests remain sealed.')}</p>
    </details>
  </section>`;
}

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
      <p>${tr('38 条真实录音中，33 条的窗边起音多于中点。色条仅比较这两类位置的计数。下方再核对同一批录音的参考谱。','Boundary counts exceeded midpoint counts on 33 of 38 real recordings. Bars compare these two counts only. The next check compares these recordings against their references.')}</p>
    </div>
      <h3 class="dx-count-title">${tr('参考谱在窗边也有这么多起音吗？','Do the reference notes cluster there too?')}</h3>
      <p>${tr('同一批 38 条录音里，参考起音在窗边有 449 个，在中点有 531 个。预测有 33 条录音的窗边起音更多，参考只有 17 条。','Across the same 38 recordings, the reference has 449 boundary onsets and 531 midpoint onsets. Boundaries outnumber midpoints on 33 recordings for predictions and 17 for references.')}</p>
      <div class="dx-count"><span>${tr('声部和音高都有候选','Same voice and pitch')}</span><span>76 / 7,286</span><strong>1.04%</strong></div>
      <div class="dx-count"><span>${tr('只在其他声部有候选','Other voice only')}</span><span>75 / 7,286</span><strong>1.03%</strong></div>
      <div class="dx-count"><span>${tr('所有声部都无候选','No candidate in any voice')}</span><span>7,135 / 7,286</span><strong>97.93%</strong></div>
      <p>${tr('在每个预测起音前后 50 ms 查找同音高参考。窗边有 97.93% 找不到，中点为 88.21%（404 / 458）。仅重新分配声部无法修复这些音符，还应排查起音偏移、音高、重复触发和参考遗漏。','For each prediction, look for the same pitch within ±50 ms in the reference. No candidate exists for 97.93% at boundaries and 88.21% at midpoints (404 / 458). Reassigning voices alone cannot fix these events. Check onset timing, pitch, repeated attacks and incomplete annotations.')}</p>
      <p class="dx-aside">${tr('保留原始预测，参考按 SATB 归并。多个预测可能找到同一候选，这项诊断不能当作一对一匹配精确率。','Predictions are raw events and references use the SATB projection. Several predictions may share a candidate, so these counts do not measure one-to-one precision.')}</p>
    <details>
      <summary>${tr('怎样检验跨窗延音假设？','How can we test the carry-over hypothesis?')}</summary>
      <p>${tr('下一步可在相同合成训练片段上将切窗起点平移 2.5 秒，保持音符与录音的绝对时间不变。若峰值随新窗边移动，再只替换跨窗延音状态，检查误报是否减少。','Shift the window grid by 2.5 s on synthetic training clips, keeping the audio and note timeline fixed. If the peak moves with the grid, change only the carried note state and check for fewer false positives.')}</p>
      <p>${tr('合成验证中，8 个恰好 5 秒的音符只有 2 个占满整窗。目前还不能确定跨窗延音解释了多少分差。两组起音匹配容差均为 50 ms。95% 区间按作品配对重采样 2,000 次，合成集 97 部、真实集 24 部，仅反映单个训练种子下的作品差异。留出测试未参与。','On synthetic audio, only 2 of the 8 five-second notes spanned a full window. The effect of carry-over on the score gap remains unknown. Onset tolerance was 50 ms. The 95% intervals use 2,000 paired bootstrap draws over 97 synthetic and 24 real works, with one training seed. Held-out tests remain sealed.')}</p>
    </details>
    <details class="dx-control" open>
      <summary>${tr('E2 · 对齐分轨能改善真实合唱吗？','E2 · Do aligned stems help on real recordings?')}</summary>
      <p><b>${tr('四个真实验证对照的 95% 区间都包含零。','All four 95% intervals on real choirs include zero.')}</b> ${tr('固定转录监督，单独替换辅助预测目标。下表用对齐分轨模型减去对应对照，正数表示对齐分轨更好。单位为起音 Macro F1 的百分点。','Hold transcription labels fixed and change the auxiliary target. The table reports aligned stems minus the control in onset macro F1 percentage points. Positive values favor aligned stems.')}</p>
      <div class="scroll" tabindex="0" role="region" aria-label="${tr('对齐分轨与对照的差值及 95% 区间','Aligned minus control and 95% intervals')}">
        <table>
          <thead><tr><th scope="col">${tr('模型与对照','Model and control')}</th><th scope="col">${tr('合成验证 · 98 条','Synthetic · 98')}</th><th scope="col">YouChorale · 40</th></tr></thead>
          <tbody>${[["TCN",0,"+0.136 [+0.061, +0.210]","−0.019 [−0.142, +0.085]"],["TCN",1,"−0.094 [−0.152, −0.040]","−0.020 [−0.119, +0.080]"],["Conformer",0,"−0.228 [−0.337, −0.119]","+0.066 [−0.052, +0.164]"],["Conformer",1,"−0.235 [−0.319, −0.142]","+0.027 [−0.091, +0.131]"]].map(([model,shift,synth,real])=>`<tr>
            <th scope="row">${model} · ${shift?tr('错时','Shifted'):tr('混音','Mixture')}</th><td>${synth}</td><td>${real}</td>
          </tr>`).join('')}</tbody>
        </table>
      </div>
      <p>${tr('TCN 对齐版从合成的 40.89% 降到真实的 6.40%，Conformer 从 41.26% 降到 6.14%。真实录音上换辅助目标的影响远小于两类数据的差距。','The aligned TCN scored 40.89% on synthetic audio and 6.40% on real recordings. The aligned Conformer scored 41.26% and 6.14%. These gaps are much larger than the observed changes from varying the auxiliary target.')}</p>
      <p>${tr('例如，Conformer 错时版在合成集用敏感阈值替代默认阈值，额外命中 1,808 个音符，却多报错 66,688 个。四组均按合成表现选中严格阈值，再固定到真实验证。','For example, switching the shifted Conformer from default to sensitive detected 1,808 more reference notes and added 66,688 false positives on synthetic audio. All four controls selected strict thresholds on synthetic validation and kept them fixed for real recordings.')}</p>
      <p class="dx-aside">${tr('探索性分析。每组 2,000 步，单个训练种子。混音对照将目标换为混音特征，错时对照将分轨目标移动半段。按作品配对重采样 2,000 次，合成 97 部，真实 24 部。区间未作多重比较校正。','Exploratory, one training seed and 2,000 updates per model. Mixture predicts mixture features. Shifted moves the stem target by half a clip. Intervals use 2,000 paired bootstrap draws over 97 synthetic and 24 real works, without multiplicity correction.')}</p>
    </details>
  </section>`;
}

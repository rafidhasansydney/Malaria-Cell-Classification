import {preprocessImage,drawTensor,infer} from './inference.js';

const $=id=>document.getElementById(id);
const percent=(x,digits=2)=>`${(x*100).toFixed(digits)}%`;
const scorePercent=x=>x>0.99995&&x<1?'>99.99%':x>0&&x<0.00005?'<0.01%':percent(x);
const num=x=>x.toLocaleString('en-US');
const className=label=>label===1?'Parasitized':'Uninfected';
const pages={analyze:'Analyze cell',experiments:'Research experiments',performance:'Performance',methodology:'Methodology'};
let research,selected=null,objectUrl=null,inputTensor=null,busy=false,selectionVersion=0;

function navigation(page,{updateHash=true}={}) {
  if(!Object.hasOwn(pages,page)) page='analyze';
  document.querySelectorAll('[data-section]').forEach(el=>{el.hidden=el.dataset.section!==page;el.classList.toggle('active',!el.hidden);});
  document.querySelectorAll('[data-page]').forEach(el=>{const active=el.dataset.page===page;el.classList.toggle('active',active);if(active)el.setAttribute('aria-current','page');else el.removeAttribute('aria-current');});
  $('breadcrumb').textContent=pages[page];
  $('sidebar').classList.remove('open');$('menu-toggle').setAttribute('aria-expanded','false');
  if(updateHash && location.hash!==`#${page}`) history.replaceState(null,'',`#${page}`);
  window.scrollTo({top:0,behavior:'instant'});
}
document.querySelectorAll('[data-page]').forEach(button=>button.addEventListener('click',()=>navigation(button.dataset.page)));
document.querySelectorAll('[data-jump]').forEach(button=>button.addEventListener('click',()=>navigation(button.dataset.jump)));
window.addEventListener('hashchange',()=>navigation(location.hash.slice(1),{updateHash:false}));
$('menu-toggle').addEventListener('click',()=>{$('menu-toggle').setAttribute('aria-expanded',String($('sidebar').classList.toggle('open')));});
document.addEventListener('click',event=>{if($('sidebar').classList.contains('open')&&!$('sidebar').contains(event.target)&&!$('menu-toggle').contains(event.target)){$('sidebar').classList.remove('open');$('menu-toggle').setAttribute('aria-expanded','false');}});
document.addEventListener('keydown',e=>{if(e.key==='Escape'){$('sidebar').classList.remove('open');$('menu-toggle').setAttribute('aria-expanded','false');}});
navigation(location.hash.slice(1),{updateHash:false});

function message(text='',error=false) { $('input-message').textContent=text;$('input-message').classList.toggle('error',error); }
function runtime(state) {
  const values={loading:['Loading model','First run may take a moment'],ready:['Model ready','ONNX Runtime · local browser'],failed:['Runtime unavailable','Retry after checking connection']};
  $('runtime-dot').className=`status-dot ${state}`;
  [$('runtime-status').textContent,$('runtime-detail').textContent]=values[state];
}
function setBusy(value) {
  busy=value;$('analyze-button').disabled=value||!inputTensor;
  $('analyze-button').classList.toggle('loading',value);$('analyze-label').textContent=value?'Analyzing…':'Run analysis';
  $('upload-button').disabled=value;$('drop-zone').setAttribute('aria-disabled',String(value));
  document.querySelectorAll('.sample-button').forEach(el=>el.disabled=value);
}
function clearResult() {
  $('prediction-box').className='prediction-box neutral';$('result-symbol').textContent='–';$('result-class').textContent=selected?'Awaiting analysis':'No analysis yet';
  $('result-subtitle').textContent=selected?'Run analysis to see the prediction.':'Choose an image, then run analysis.';$('confidence-value').textContent='—';$('positive-probability').textContent='—';$('negative-probability').textContent='—';$('inference-time').textContent='—';
  $('score-fill').style.width='0';$('score-progress').removeAttribute('aria-valuenow');
  $('gradcam-canvas').classList.remove('visible');$('cam-placeholder').hidden=false;
  $('truth-info').className='truth-info'; $('truth-info').hidden=!selected?.sample;
  $('truth-info').textContent=selected?.sample?`Reference: ${className(selected.sample.true_label)}`:'No reference label';
  $('explanation-text').textContent='Highlighted regions indicate model influence, not parasite boundaries.';
}
async function loadSelection(src,name,sample=null,newObjectUrl=null) {
  if(busy)return;
  const version=++selectionVersion;
  if(objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl=newObjectUrl;
  selected={src,name,sample}; inputTensor=null; setBusy(false);clearResult();message('Preparing image…');
  $('selected-caption').textContent=sample?`NIH reference · ${className(sample.true_label)}`:'Uploaded cell image';
  $('file-name').textContent=name;$('file-dimensions').textContent='';
  document.querySelectorAll('.sample-button').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.sample===sample?.id)));
  const img=$('selected-image');img.hidden=true;$('upload-placeholder').hidden=false;$('selected-caption').hidden=true;$('specimen-info').hidden=true;img.src=src;
  try {
    await img.decode(); if(version!==selectionVersion)return;img.hidden=false;$('upload-placeholder').hidden=true;$('selected-caption').hidden=false;$('specimen-info').hidden=false;
    $('file-dimensions').textContent=`${img.naturalWidth} × ${img.naturalHeight}`;
    inputTensor=preprocessImage(img);drawTensor($('input-canvas'),inputTensor);
    $('input-canvas').classList.add('visible');$('input-placeholder').hidden=true;
    $('upload-button').textContent='Change image';message('Image ready. Select Run analysis.');
  } catch(error) {
    if(version!==selectionVersion)return;inputTensor=null;
    $('input-canvas').classList.remove('visible');$('input-placeholder').hidden=false;
    message(error.message||'Could not decode this image.',true);
  }
  setBusy(false);
}
function selectSample(sample){return loadSelection(sample.original_image,sample.id==='demo_parasitized'?'Parasitized cell':'Uninfected cell',sample);}
function acceptUpload(file){
  if(!file||busy)return;
  if(!['image/png','image/jpeg','image/webp'].includes(file.type)){message('Choose a PNG, JPEG or WebP image.',true);return;}
  if(file.size>15*1024*1024){message('Please choose an image under 15 MB.',true);return;}
  const url=URL.createObjectURL(file);loadSelection(url,file.name,null,url);
}
$('upload-button').addEventListener('click',()=>$('file-input').click());
$('drop-zone').addEventListener('click',()=>{if(!busy)$('file-input').click();});
$('drop-zone').addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();if(!busy)$('file-input').click();}});
$('file-input').addEventListener('change',e=>{acceptUpload(e.target.files[0]);e.target.value='';});
for(const name of ['dragenter','dragover']) $('drop-zone').addEventListener(name,e=>{e.preventDefault();if(!busy)$('drop-zone').classList.add('dragging');});
for(const name of ['dragleave','drop']) $('drop-zone').addEventListener(name,e=>{e.preventDefault();$('drop-zone').classList.remove('dragging');});
$('drop-zone').addEventListener('drop',e=>acceptUpload(e.dataTransfer.files[0]));
window.addEventListener('pagehide',()=>{if(objectUrl)URL.revokeObjectURL(objectUrl);});

$('analyze-button').addEventListener('click',async()=>{
  if(busy||!inputTensor||!research)return;
  clearResult();setBusy(true);message('Initializing local inference…');
  try {
    const result=await infer(inputTensor,research.export,state=>{runtime(state);message(state==='loading'?'Loading the verified ONNX model. First run may take a moment.':'Running classifier on your device…');});
    $('prediction-box').className=`prediction-box ${result.label?'positive':'negative'}`;
    $('result-symbol').textContent=result.label?'!':'✓';$('result-class').textContent=className(result.label);
    $('result-subtitle').textContent='';
    $('confidence-value').textContent=scorePercent(result.confidence);$('score-fill').style.width=percent(result.confidence);
    $('score-progress').setAttribute('aria-valuenow',(100*result.confidence).toFixed(2));
    $('positive-probability').textContent=scorePercent(result.probability);$('negative-probability').textContent=scorePercent(1-result.probability);
    $('inference-time').textContent=`${result.duration.toFixed(1)} ms`;
    drawTensor($('gradcam-canvas'),inputTensor,result.heatmap);$('gradcam-canvas').classList.add('visible');$('cam-placeholder').hidden=true;
    $('explanation-text').textContent=result.heatmap.nonzero?`Warm regions contributed positively to the ${className(result.label).toLowerCase()} class logit. This is a coarse Grad-CAM map, not a parasite boundary.`:'No positive spatial attribution was found for the predicted class; the original input is shown instead.';
    if(selected.sample){
      const same=result.label===selected.sample.true_label;
      $('truth-info').classList.toggle('mismatch',!same);
      $('truth-info').textContent=`Reference: ${className(selected.sample.true_label)} · ${same?'Agreement':'Disagreement'}`;
      // Compare the live prediction with the archived Colab prediction; it is never used as a fallback result.
      const diff=Math.abs(result.probability-selected.sample.probability_parasitized);
      const expected=selected.sample.predicted_label===result.label;
      $('truth-info').dataset.probabilityDifference=String(diff);
      $('truth-info').dataset.archivedLabelAgreement=String(expected);
      if(!expected||diff>0.02)message('Prediction differs from the stored reference evaluation.',true);
      else message('Analysis complete.');
    } else { $('truth-info').textContent='';message('Analysis complete.'); }
  } catch(error) {
    runtime('failed');message(`Analysis unavailable: ${error.message||'runtime could not load'}. Retry after connecting to the internet or installing the local runtime.`,true);
    $('result-class').textContent='Analysis unavailable';$('result-subtitle').textContent='No prediction was generated';
  } finally {setBusy(false);}
});

function metric(symbol,value,label){const node=document.createElement('article');node.className='metric-card';const icon=document.createElement('span');icon.className='metric-symbol';icon.setAttribute('aria-hidden','true');icon.textContent=symbol;const detail=document.createElement('div');const strong=document.createElement('strong');strong.className='metric-value';strong.textContent=value;const caption=document.createElement('span');caption.className='metric-label';caption.textContent=label;detail.append(strong,caption);node.append(icon,detail);return node;}
function bar(name,value,selected=false){const row=document.createElement('div');row.className=`bar-row${selected?' selected':''}`;const text=document.createElement('span');text.className='bar-name';text.textContent=name;const track=document.createElement('div');track.className='bar-track';const fill=document.createElement('div');fill.style.width=percent(value);track.append(fill);const n=document.createElement('b');n.className='bar-number';n.textContent=percent(value);row.append(text,track,n);return row;}
function fillMetrics(data){
  const mobile=data.test.models.mobilenetv3_small.test_metrics;
  const values=[['◎',percent(mobile.accuracy),'Test accuracy'],['◈',percent(mobile.recall),'Test recall'],['∿',mobile.auc.toFixed(4),'ROC-AUC'],['▣',`${(data.export.formats.onnx.bytes/1e6).toFixed(2)} MB`,'ONNX model size']];
  for(const id of ['performance-metrics']) $(id).replaceChildren(...values.map(v=>metric(...v)));
  $('performance-metrics').style.gridTemplateColumns='repeat(auto-fit,minmax(145px,1fr))';
  for(const [key,m] of Object.entries(data.test.models)) $('dashboard-comparison').append(bar(m.model,m.test_metrics.accuracy,key===data.test.deployment_candidate_locked_on_validation));
  const body=$('performance-table').querySelector('tbody');
  for(const [key,m] of Object.entries(data.test.models)){
    const row=document.createElement('tr');if(key===data.test.deployment_candidate_locked_on_validation)row.className='chosen';
    const t=m.test_metrics,v=data.training[key].validation_threshold_metrics;
    const fields=[m.model+(key===data.test.deployment_candidate_locked_on_validation?' · Deployed':''),percent(v.accuracy),percent(t.accuracy),percent(t.precision),percent(t.recall),percent(t.specificity),percent(t.f1),t.auc.toFixed(4)];
    for(const field of fields){const td=document.createElement('td');td.textContent=field;row.append(td);}body.append(row);
  }
  const matrix=$('confusion-matrix');
  for(const name of ['Actual / predicted','Uninfected','Parasitized','Uninfected']){const node=document.createElement('span');node.textContent=name;matrix.append(node);}
  function matrixValue(key,correct,label){const node=document.createElement('div');node.className=`matrix-value ${correct?'correct':'error'}`;const b=document.createElement('b');b.textContent=num(mobile[key]);const s=document.createElement('small');s.textContent=label;node.append(b,s);matrix.append(node);}
  matrixValue('tn',true,'True negative');matrixValue('fp',false,'False positive');const label=document.createElement('span');label.textContent='Parasitized';matrix.append(label);matrixValue('fn',false,'False negative');matrixValue('tp',true,'True positive');
  const chartDetails=[['Basic CNN','basic_cnn_training.png','Training from scratch'],['MobileNetV3-Small','mobilenet_training.png','Frozen head + fine-tuning'],['EfficientNet-B0','efficientnet_training.png','Frozen head + fine-tuning']];
  for(const [name,file,desc] of chartDetails){const article=document.createElement('article');article.className='panel research-panel';const h=document.createElement('h2');h.textContent=name;const p=document.createElement('p');p.textContent=desc;article.append(h,p,chartButton(file,`${name} training history`));$('training-charts').append(article);}
  const ci=data.test.models.mobilenetv3_small.group_bootstrap_95_ci.accuracy,ex=data.export.formats.onnx;
  const grid=document.createElement('div');grid.className='export-details-grid';
  for(const [value,label] of [[`${(ex.bytes/1e6).toFixed(2)} MB`,'ONNX export'],[`${data.export.validation_parity_samples}`,'Validation parity cells'],[percent(ex.classification_agreement,0),'Classification agreement'],[`${percent(ci[0])}–${percent(ci[1])}`,'Grouped 95% accuracy interval']]){const item=document.createElement('div'),b=document.createElement('b'),s=document.createElement('span');b.textContent=value;s.textContent=label;item.append(b,s);grid.append(item);}
  const p=document.createElement('p');p.textContent='Export verified against the original checkpoint; confidence intervals use patient-group bootstrap resampling.';$('export-details').append(grid,p);
}

function chartButton(file,title){const button=document.createElement('button');button.className='chart-button';button.dataset.chart=file;button.dataset.title=title;const img=document.createElement('img');img.src=`assets/charts/${file}`;img.alt=title;img.loading='lazy';button.append(img);return button;}
document.addEventListener('click',e=>{const button=e.target.closest('[data-chart]');if(!button)return;$('chart-title').textContent=button.dataset.title;$('chart-full').src=`assets/charts/${button.dataset.chart}`;$('chart-full').alt=button.dataset.title;$('chart-dialog').showModal();});
$('chart-close').addEventListener('click',()=>$('chart-dialog').close());
$('chart-dialog').addEventListener('click',e=>{if(e.target===$('chart-dialog'))$('chart-dialog').close();});

function fillSupplements(data){
  const {sparse,attention,paired}=data.supplements,c=sparse.classification,r=sparse.reconstruction,z=sparse.latent_sparsity;
  const overview=[
    ['Sparse denoising', percent(c.sparse_denoised.accuracy), `Validation accuracy from ${percent(c.noisy.accuracy)} under synthetic noise`],
    ['Dimensionality reduction', `${paired.element_reduction_percent.toFixed(2)}%`, `${num(paired.input_elements)} input to ${num(paired.latent_elements)} latent elements`],
    ['Spatial attention', percent(attention.classification.attention.accuracy), `Matched control: ${percent(attention.classification.control.accuracy)}; no accuracy gain`],
    ['Latent sparsity', percent(z.sparse.near_zero_fraction), `Near-zero activations vs ${percent(z.ordinary.near_zero_fraction)} ordinary AE`],
  ];
  for(const [name,value,detail] of overview){const item=document.createElement('article'),h=document.createElement('h3'),b=document.createElement('strong'),p=document.createElement('p');h.textContent=name;b.textContent=value;p.textContent=detail;item.append(h,b,p);$('research-overview').append(item);}
  const fields=[
    [percent(c.sparse_denoised.accuracy),'Sparse AE accuracy'],
    [`${r.ordinary_denoised.psnr_db.toFixed(2)} to ${r.sparse_denoised.psnr_db.toFixed(2)} dB`,'PSNR (ordinary to sparse)'],
    [`${percent(z.ordinary.near_zero_fraction)} to ${percent(z.sparse.near_zero_fraction)}`,'Near-zero latent activity'],
    [`${paired.element_reduction_percent.toFixed(2)}%`,'Latent element reduction']
  ];
  for(const [value,label] of fields){const item=document.createElement('div'),b=document.createElement('b'),caption=document.createElement('span');b.textContent=value;caption.textContent=label;item.append(b,caption);$('sparse-metrics').append(item);}
  $('sparse-callout').textContent=`Noisy: ${percent(c.noisy.accuracy)}, ordinary AE: ${percent(c.ordinary_denoised.accuracy)}, sparse AE: ${percent(c.sparse_denoised.accuracy)}. Reconstruction MSE decreased by ${((1-r.sparse_denoised.mse/r.ordinary_denoised.mse)*100).toFixed(1)}%. Latent tensor: ${num(paired.latent_elements)} of ${num(paired.input_elements)} input elements; this is not a file compression ratio.`;
  for(const [key,label] of [['original','Original head'],['control','Matched control'],['attention','Spatial gate']])$('attention-bars').append(bar(label,attention.classification[key].accuracy,key==='attention'));
  $('attention-callout').textContent=`Control recall: ${percent(attention.classification.control.recall)}, attention recall: ${percent(attention.classification.attention.recall)}. Both obtained the same accuracy. This is not an improvement claim, and the deployment model was not changed.`;
  const get=(comparison,metric)=>paired.effects.find(e=>e.comparison===comparison&&e.metric===metric);
  const ae=get('Sparse AE vs ordinary AE','accuracy'),at=get('Spatial attention vs matched control','accuracy');
  $('paired-description').textContent=`Paired bootstrap: ${num(paired.bootstrap_repetitions)} resamples of ${paired.groups} patient groups. All comparisons use the fixed validation split, not the held-out test set.`;
  $('paired-callout').textContent=`Sparse vs ordinary accuracy: ${ae.delta.toFixed(3)} pp (95% interval ${ae.ci_low.toFixed(3)} to ${ae.ci_high.toFixed(3)}). Attention vs control: ${at.delta.toFixed(3)} pp (${at.ci_low.toFixed(3)} to ${at.ci_high.toFixed(3)}). Both intervals include zero.`;
}
function fillExperiments(data){
  const c=data.phase4.validation.classification,r=data.phase4.validation.reconstruction,ae=data.phase4.autoencoder,robust=data.robustness.synthetic_variants;
  $('experiment-summary').append(metric('◈',percent(c.segmented.accuracy),'Segmented validation accuracy'),metric('∿',`${r.reconstructed.psnr_db.toFixed(2)} dB`,'Reconstruction PSNR'),metric('▣',num(ae.parameters),'Autoencoder parameters'));
  $('segmentation-callout').textContent=`Clean validation accuracy: ${percent(c.clean.accuracy)} · segmented: ${percent(c.segmented.accuracy)}. Clean inputs were selected for deployment.`;
  $('autoencoder-callout').textContent=`Validation noise accuracy improved from ${percent(c.noisy.accuracy)} to ${percent(c.reconstructed.accuracy)} after denoising. Reconstruction MSE: ${r.reconstructed.mse.toFixed(6)}.`;
  const names={clean:'Clean input',blur_sigma_1_2:'Blur',darker_0_65:'Darker',brighter_1_35:'Brighter',gaussian_noise_0_10:'Gaussian noise',autoencoder_denoised:'Autoencoder denoised'};
  for(const [key,stats] of Object.entries(robust))$('robustness-bars').append(bar(names[key],stats.accuracy,key==='clean'||key==='autoencoder_denoised'));
  $('robustness-callout').textContent=`Denoising recovered ${((robust.autoencoder_denoised.accuracy-robust.gaussian_noise_0_10.accuracy)*100).toFixed(2)} percentage points under fixed synthetic noise, but still fell below clean test performance.`;
  for(const s of data.samples){const card=document.createElement('article');card.className='error-card';const display=document.createElement('div');for(const [src,alt] of [[s.original_image,'Original cell'],[s.gradcam_image,'Recorded Grad-CAM']]){const img=document.createElement('img');img.src=src;img.alt=alt;img.loading='lazy';display.append(img);}const h=document.createElement('h3');h.textContent=s.id.startsWith('demo')?`Correct ${className(s.true_label).toLowerCase()}`:s.id.replaceAll('_',' ').replace(/^./,c=>c.toUpperCase());const p=document.createElement('p');p.textContent=`True: ${className(s.true_label)} · Predicted: ${className(s.predicted_label)} · p = ${s.probability_parasitized.toFixed(3)}`;card.append(display,h,p);$('error-examples').append(card);}
}

function fillMethodology(data){
  for(const [name,split] of Object.entries(data.dataset.splits)){
    const block=document.createElement('div');block.style.width=percent(split.fraction);block.title=`${name}: ${num(split.images)} (${percent(split.fraction)})`;$('dataset-splits').append(block);
    const item=document.createElement('div');const b=document.createElement('b');b.textContent=num(split.images);const label=document.createElement('span');label.textContent=`${name.charAt(0).toUpperCase()+name.slice(1)} · ${percent(split.fraction,1)}`;item.append(b,label);$('split-legend').append(item);
  }
}
function fillSamples(data){
  const sampleIds=['demo_parasitized','demo_uninfected'];
  for(const id of sampleIds){const s=data.samples.find(item=>item.id===id);const b=document.createElement('button');b.className='sample-button';b.dataset.sample=id;b.setAttribute('aria-pressed','false');const img=document.createElement('img');img.src=s.original_image;img.alt='';const name=document.createElement('div');const strong=document.createElement('strong');strong.textContent=s.true_label?'Infected':'Uninfected';name.append(strong);b.append(img,name);b.addEventListener('click',()=>selectSample(s));$('sample-list').append(b);}
  clearResult();setBusy(false);
}

async function start(){
  try {
    const response=await fetch('assets/research.json');if(!response.ok)throw new Error('Could not load verified research data.');research=await response.json();
    fillMetrics(research);fillExperiments(research);fillSupplements(research);fillMethodology(research);fillSamples(research);
  } catch(error){message(error.message,true);$('runtime-status').textContent='Research data unavailable';$('runtime-detail').textContent='Use the local server, not file://';$('runtime-dot').className='status-dot failed';}
}
start();

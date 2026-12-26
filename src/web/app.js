'use strict';
const $ = id => document.getElementById(id);
const icons = {
  camera:'M3 7h4l2-3h6l2 3h4a1 1 0 0 1 1 1v11a1 1 0 0 1-1 1H3a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1ZM16 13a4 4 0 1 1-8 0 4 4 0 0 1 8 0Z',
  paste:'M9 4H6a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V6a2 2 0 0 0-2-2h-3M9 2h6v5H9ZM8 12h8M8 16h5',
  scan:'M8 3H5a2 2 0 0 0-2 2v3m13-5h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m8 0h3a2 2 0 0 0 2-2v-3M3 12h18',
  photo:'M6 3h12a3 3 0 0 1 3 3v12a3 3 0 0 1-3 3H6a3 3 0 0 1-3-3V6a3 3 0 0 1 3-3ZM3 17l5-5 4 4 5-5 4 4M9 8a1 1 0 1 0 0 .1Z',
  result:'M9 4H6a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V6a2 2 0 0 0-2-2h-3M9 2h6v5H9ZM8 13l3 3 5-5',
  book:'M3 4q4-1 9 1.5Q17 3 21 4v15q-4-1-9 1.5Q7 18 3 19ZM12 5.5v15',
  help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 4 3c-1 .4-1 1-1 2m0 3v.1',
  sprout:'M12 21v-6Q11 5 22 4q0 10-10 10M12 18Q2 18 2 9q8 0 10 9',
  layers:'M2 7l10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5',
  chip:'M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  upload:'M12 16V3M6 9l6-6 6 6M4 14v4q0 3 3 3h10q3 0 3-3v-4',
  refresh:'M3 11A9 9 0 1 1 5 18M3 4v7h6',
  close:'M6 6l12 12M18 6 6 18',
  bulb:'M9 18h6m-5 3h4M9 15C2 9 7 3 12 3s10 6 3 12',
  search:'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0ZM16 16l5 5',
  next:'M9 5l7 7-7 7'
};
const icon = name => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${icons[name]}"/></svg>`;
document.querySelectorAll('[data-icon]').forEach(el => el.innerHTML = icon(el.dataset.icon));
let items = [], photo, previewUrl, activeRequest, box, op = 0;
const initial = $('report').innerHTML;
const auto = '自动识别';
const statusText = (label,kind='') => {
  $('status').textContent = label;
  $('status').className = 'badge ' + kind;
};
function route() {
  const guide = location.hash === '#guide';
  $('home').hidden = guide;
  $('library').hidden = !guide;
  $('navGuide').toggleAttribute('aria-current',guide);
  $('navHome').toggleAttribute('aria-current',!guide);
  window.scrollTo(0,0);
}
window.addEventListener('hashchange',route);
route();

function showDialog(content) {
  $('content').innerHTML = content;
  $('dialog').showModal();
  $('dialog').scrollTop = 0;
}
$('close').onclick = () => $('dialog').close();
$('dialog').onclick = e => {
  const r=$('dialog').getBoundingClientRect();
  if(e.target===$('dialog') && (e.clientX<r.left || e.clientX>r.right || e.clientY<r.top || e.clientY>r.bottom)) $('dialog').close();
};
$('help').onclick = () => showDialog(`<h2 id="dialogTitle">使用指南</h2>
  <h3>1　选择照片</h3><p>点击上传、拖放照片或按 Ctrl + V 粘贴截图。点击“粘贴图片”时浏览器可能询问剪贴板权限。选择“拍摄照片”后允许摄像头，拍照并确认“使用照片”才会识别。也可点击示例快速体验。</p>
  <h3>2　核对作物</h3><p>默认自动识别。已知作物时，可在下拉框中指定。切换作物或模型会重新识别。日常拍照建议使用真实照片增强版。</p>
  <h3>3　对照候选</h3><p>点击任一候选查看图鉴。得分来自模型，不能当作诊断准确率。低置信度时建议重拍，未知图片也可能得到高分。</p>
  <h3>4　查看热力图</h3><p>向下滚动查看第一候选的关注区域。红色区域不等于实际病斑。调整不透明度后可以下载叠加图。</p>
  <p class="muted">图片在运行本程序的电脑上处理。图鉴配图来自 PlantVillage，横幅来自 PlantDoc。外部参考资料需联网查阅。</p>`);

function details(item){
  const source = item.source ? `<a href="${item.source}" target="_blank" rel="noopener noreferrer">查阅原始资料 · ${new URL(item.source).hostname} ↗</a>` : '';
  showDialog(`<span class="tag">${item.type}</span><h2 id="dialogTitle">${item.name}</h2>
    <img src="${item.photo}" alt="${item.name}图鉴样本">
    <small>图鉴样本 · PlantVillage</small>
    <h3>${item.source?'典型表现':'健康参考'}</h3><p>${item.symptoms}</p>
    <h3>辨别提示</h3><p>${item.compare}</p>${source}`);
}
function drawGrid(){
  const q = $('query').value.trim().toLowerCase();
  const list = items.filter(i => (!$('species').value || i.crop === $('species').value)
    && (!$('kind').value || i.type === $('kind').value)
    && [i.name,i.type,i.symptoms,i.compare].join(' ').toLowerCase().includes(q));
  $('count').textContent = `共 ${list.length} 个条目`;
  $('grid').replaceChildren();
  if(!list.length) $('grid').textContent='未找到匹配条目，请尝试其他关键词或重置筛选。';
  for(const i of list){
    const b=document.createElement('button');
    b.className='card';
    b.innerHTML=`<img src="${i.photo}" alt="" loading="lazy"><div><span class="tag">${i.type}</span><h3>${i.name}</h3><p>${i.symptoms}</p></div>`;
    b.onclick=()=>details(i);
    $('grid').append(b);
  }
}
$('query').oninput=drawGrid;
$('species').onchange=$('kind').onchange=drawGrid;
$('reset').onclick=()=>{ $('query').value=$('species').value=$('kind').value=''; drawGrid(); };

function clearMaps(){
  $('cam').hidden=true; box=null;
  for(const id of ['original','heat']){
    $(id).removeAttribute('src');
    $(id).nextElementSibling.querySelector('a').removeAttribute('href');
  }
  $('overlay').width=0;
  $('save').removeAttribute('href');
  $('camName').textContent='';
}
function drawOverlay(){
  $('percent').value=$('opacity').value+'%';
  if(!box) return;
  const c=$('overlay'), g=c.getContext('2d');
  g.globalAlpha=1;
  g.drawImage($('original'),0,0);
  g.globalAlpha=$('opacity').value/100;
  g.drawImage($('heat'), ...box, ...box);
}
$('opacity').oninput=drawOverlay;
$('save').onclick=()=>{if(box) $('save').href=$('overlay').toDataURL('image/png')};
$('save').href='#';
$('save').tabIndex=0;
async function showMaps(maps, name, id){
  if(!maps) return;
  for(const k of ['original','heat']){
    $(k).src=maps[k];
    $(k).nextElementSibling.querySelector('a').href=maps[k];
  }
  await Promise.all([$('original').decode(),$('heat').decode()]);
  if(id!==op) return;
  box=maps.box;
  $('overlay').width=$('original').naturalWidth;
  $('overlay').height=$('original').naturalHeight;
  $('camName').textContent=name;
  $('save').href='#';
  drawOverlay();
  $('cam').hidden=false;
}
function placeholder(title, description, busy=false) {
  $('report').innerHTML=initial;
  $('empty').querySelector('h3').textContent=title;
  $('empty').querySelector('p').textContent=description;
  $('empty').classList.toggle('busy',busy);
  $('hint').hidden=busy;
}
function results(data) {
  const entries=Object.entries(data.scores);
  if(!entries.length){
    statusText('暂无结果','warn');
    placeholder('暂不识别',data.message);
    return;
  }
  const low=data.message.includes('置信度低');
  statusText(low?'置信度低':'已完成',low?'warn':'good');
  $('report').replaceChildren();
  $('hint').hidden=true;
  if(low || !data.maps || $('crop').value!==auto || $('model').value.includes('番茄')){
    const note=document.createElement('p');
    note.className=low?'notice':'muted';
    note.textContent=data.message;
    $('report').append(note);
  }
  const ranking=document.createElement('div');
  ranking.className='ranking';
  ranking.innerHTML='<p>候选与模型得分 · 点击查看图鉴</p>';
  const primary=items.find(i=>i.name===entries[0][0]);
  for(const [name,score] of entries){
    const b=document.createElement('button');
    b.className='rank';
    b.title='查看'+name+'图鉴';
    b.innerHTML=`<strong>${name}</strong><span class="track"><b style="width:${score*100}%"></b></span><em>${(score*100).toFixed(1)}%</em>${icon('next')}`;
    b.onclick=()=>details(items.find(i=>i.name===name));
    ranking.append(b);
  }
  const info=document.createElement('div');
  info.className='detail';
  info.innerHTML=`<h3>${primary.name} · ${primary.type}</h3><p><b>${primary.source?'典型表现':'健康参考'}</b>${primary.symptoms}</p>
    <p><b>辨别提示</b>${primary.compare}</p><button>查看图鉴与示例图 →</button>`;
  info.querySelector('button').onclick=()=>details(primary);
  $('report').append(ranking,info);
}

function cancel(){
  op++;
  activeRequest?.abort();
  clearMaps();
  $('run').disabled=false;
  $('run').querySelector('span').textContent='开始识别';
}
async function diagnose(){
  if(!photo){ $('file').click(); return; }
  cancel();
  const id=op;
  activeRequest=new AbortController();
  $('run').disabled=true;
  $('run').querySelector('span').textContent='识别中…';
  statusText('分析中','good');
  placeholder('正在分析叶片','正在检查照片并计算候选得分，请稍候。',true);
  const body=new FormData();
  body.append('image',photo,'leaf');
  body.append('crop',$('crop').value);
  body.append('model',$('model').value);
  try{
    const response=await fetch('/api/diagnose',{method:'POST',body,signal:activeRequest.signal});
    const data=await response.json();
    if(id!==op) return;
    if(!response.ok) throw Error(typeof data.detail==='string'?data.detail:'请重新选择照片。');
    results(data);
    if(!$('home').hidden && matchMedia('(max-width: 760px)').matches){
      document.querySelector('.results').scrollIntoView({block:'nearest'});
    }
    await showMaps(data.maps,Object.keys(data.scores)[0],id);
  }catch(e){
    if(id!==op) return;
    clearMaps();
    statusText('请重试','warn');
    placeholder('本次未能识别',e instanceof TypeError || e instanceof SyntaxError?'请确认本地程序正在运行，然后重试。':e.message);
  }finally{
    if(id===op){
      $('run').disabled=false;
      $('run').querySelector('span').textContent='重新识别';
    }
  }
}
function clear(){
  cancel();
  $('inputNote').hidden=true;
  photo=null;
  if(previewUrl) URL.revokeObjectURL(previewUrl);
  $('preview').removeAttribute('src');
  $('preview').hidden=$('tools').hidden=true;
  $('choose').hidden=false;
  $('file').value='';
  $('report').innerHTML=initial;
  $('hint').hidden=false;
  statusText('等待上传');
  document.querySelectorAll('.sample').forEach(s=>s.classList.remove('active'));
}
function selectPhoto(file,sample){
  if(!file) return;
  clear();
  if(file.size>12*1024*1024 || !['image/png','image/jpeg','image/webp'].includes(file.type)){
    statusText('请选择照片','warn');
    placeholder('无法使用这张照片','请上传 12 MB 以内的 JPG、PNG 或 WebP 图片。');
    return;
  }
  sample?.classList.add('active');
  photo=file;
  previewUrl=URL.createObjectURL(file);
  $('preview').src=previewUrl;
  $('preview').hidden=$('tools').hidden=false;
  $('choose').hidden=true;
  diagnose();
}
$('clear').onclick=clear;
$('choose').onclick=$('replace').onclick=()=>$('file').click();
$('run').onclick=diagnose;
$('file').onchange=e=>selectPhoto(e.target.files[0]);
function pasteNote(text){
  $('inputNote').textContent=text;
  $('inputNote').hidden=false;
}
const noImage='剪贴板里没有可用图片。请先截图或复制图片，再按 Ctrl + V。';
$('paste').onclick=async()=>{
  if(!navigator.clipboard?.read) return pasteNote('浏览器不支持按钮粘贴，请在此页面按 Ctrl + V。');
  const id=op;
  try{
    const entries=await navigator.clipboard.read();
    for(const entry of entries){
      const type=entry.types.find(t=>['image/png','image/jpeg','image/webp'].includes(t));
      if(!type) continue;
      const blob=await entry.getType(type);
      if(id===op && !$('home').hidden && !document.querySelector('dialog[open]')) selectPhoto(blob);
      return;
    }
    if(id===op) pasteNote(noImage);
  }catch{
    if(id===op) pasteNote('浏览器未允许读取剪贴板，请在此页面按 Ctrl + V 粘贴图片。');
  }
};
document.addEventListener('paste',e=>{
  if($('home').hidden || document.querySelector('dialog[open]')) return;
  const file=Array.from(e.clipboardData?.files || []).find(f=>f.type.startsWith('image/'));
  if(!file) return pasteNote(noImage);
  e.preventDefault();
  selectPhoto(file);
});

const cameraDialog=$('cameraDialog'), live=$('live'), still=$('still');
let cameraSession=0;
function stopCamera(){
  cameraSession++;
  live.srcObject?.getTracks().forEach(track=>track.stop());
  live.srcObject=null;
  live.hidden=true;
}
function closeCamera(){
  stopCamera();
  still.width=still.height=0;
  cameraDialog.close();
}
function cameraFailed(message){
  stopCamera();
  $('shutter').hidden=true;
  $('retryCamera').hidden=false;
  $('retryCamera').textContent='重试';
  $('cameraTip').textContent=message;
}
async function startCamera(){
  stopCamera();
  const session=cameraSession;
  still.hidden=$('retryCamera').hidden=$('usePhoto').hidden=true;
  $('shutter').hidden=false;
  $('shutter').disabled=true;
  $('cameraTip').textContent='正在打开摄像头，请在浏览器中允许访问。';
  if(!navigator.mediaDevices?.getUserMedia){
    return cameraFailed('当前浏览器无法调用摄像头。请通过本机启动程序打开网页，或直接上传已拍好的照片。');
  }
  try{
    const stream=await navigator.mediaDevices.getUserMedia({
      video:{facingMode:{ideal:'environment'},width:{ideal:1920},height:{ideal:1080}},audio:false
    });
    if(session!==cameraSession || !cameraDialog.open){
      stream.getTracks().forEach(track=>track.stop());
      return;
    }
    live.srcObject=stream;
    live.hidden=false;
    stream.getVideoTracks()[0].onended=()=>{
      if(session===cameraSession) cameraFailed('摄像头已断开，请检查设备后重试。');
    };
    await live.play();
    if(session!==cameraSession) return;
    $('shutter').disabled=false;
    $('cameraTip').textContent='让叶片居中，对焦清楚后点击“拍照”。';
  }catch(e){
    if(session!==cameraSession) return;
    const messages={
      NotAllowedError:'未获得摄像头权限。请在浏览器地址栏的站点设置中允许摄像头，然后重试。',
      NotFoundError:'未找到摄像头。请连接摄像头后重试，或上传已拍好的照片。',
      NotReadableError:'无法启动摄像头，请关闭可能占用摄像头的其他程序后重试。'
    };
    cameraFailed(messages[e.name] || '摄像头暂时不可用，请重试或上传已拍好的照片。');
  }
}
$('camera').onclick=()=>{
  $('inputNote').hidden=true;
  cameraDialog.showModal();
  startCamera();
};
$('shutter').onclick=()=>{
  if(!live.videoWidth || !live.videoHeight) return;
  still.width=live.videoWidth;
  still.height=live.videoHeight;
  still.getContext('2d').drawImage(live,0,0);
  stopCamera();
  $('shutter').hidden=true;
  still.hidden=$('retryCamera').hidden=$('usePhoto').hidden=false;
  $('usePhoto').disabled=false;
  $('retryCamera').textContent='重拍';
  $('cameraTip').textContent='摄像头已关闭。确认照片清晰后点击“使用照片”进行识别。';
};
$('retryCamera').onclick=startCamera;
$('usePhoto').onclick=()=>{
  const session=cameraSession;
  $('usePhoto').disabled=true;
  still.toBlob(blob=>{
    if(session!==cameraSession || !cameraDialog.open) return;
    if(!blob){
      $('cameraTip').textContent='照片保存失败，请重拍。';
      $('usePhoto').disabled=false;
      return;
    }
    closeCamera();
    selectPhoto(blob);
  },'image/jpeg',0.95);
};
$('cancelCamera').onclick=closeCamera;
cameraDialog.oncancel=e=>{e.preventDefault();closeCamera()};
for(const event of ['pagehide','hashchange']){
  window.addEventListener(event,()=>{if(cameraDialog.open) closeCamera()});
}
$('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('over')};
$('drop').ondragleave=()=>$('drop').classList.remove('over');
$('drop').ondrop=e=>{e.preventDefault();$('drop').classList.remove('over');selectPhoto(e.dataTransfer.files[0])};
$('crop').onchange=$('model').onchange=()=>{ $('model').title=$('model').value; if(photo) diagnose(); };
function options(id, all, list){
  if(all) $(id).add(new Option(all,''));
  list.forEach(s=>$(id).add(new Option(s,s)));
}
async function init(){
  const res=await fetch('/api/library');
  const data=await res.json();
  items=data.items;
  options('model',null,data.models);
  for(const option of $('model').options){
    if(option.value.includes('真实照片增强版')) option.textContent='真实照片增强版 · ResNet50 + SE';
    if(option.value.includes('PlantDoc')) option.textContent='原版微调 · ResNet50 + SE';
  }
  $('model').title=$('model').value;
  $('modelCount').textContent=data.models.length;
  options('crop',null,[auto,...data.crops]);
  options('species','全部作物',data.crops);
  options('kind','全部类别',[...new Set(items.map(i=>i.type))]);
  drawGrid();
  for(const name of ['番茄早疫病','苹果雪松锈病','玉米普通锈病','葡萄黑腐病']){
    const i=items.find(item=>item.name===name);
    const b=document.createElement('button');
    b.className='sample';
    b.innerHTML=`<img src="${i.photo}" alt="">${i.crop}`;
    b.onclick=async()=>{
      clear();
      const id=op;
      try{
        const resp=await fetch(i.photo);
        const sample=await resp.blob();
        if(id!==op) return;
        // Do not send an apple, corn or grape example to the tomato-only model.
        $('crop').value=$('model').value.includes('番茄') && i.crop!=='番茄' ? i.crop : auto;
        selectPhoto(sample,b);
      }catch{ if(id===op) placeholder('示例读取失败','请稍后重试，或直接上传照片。'); }
    };
    $('sampleList').append(b);
  }
}
init().catch(()=>placeholder('图鉴加载失败','请检查本地服务并刷新网页。'));

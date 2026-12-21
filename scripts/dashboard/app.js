'use strict';
const $ = id => document.getElementById(id);
const el = (tag,cls,text) => {
  const node=document.createElement(tag);
  if(cls) node.className=cls;
  if(text!==undefined) node.textContent=text;
  return node;
};
const btn=(cls,text,action)=>{
  const b=el('button',cls,text);
  b.onclick=action;
  return b;
};
const text=(id,value)=>$(id).textContent=value;
const plain=t=>String(t||'').replace(/\[([^\]]+)\]\([^)]+\)/g,'$1').replace(/\*\*|`/g,'');
const label=t=>el('span','small',t);
const pad=n=>String(n).padStart(2,'0');
const duration=sec=>[Math.floor(sec/3600),Math.floor(sec/60)%60,sec%60].map(pad).join(':');
const date=(ts,day=false)=>new Date(ts*1000).toLocaleString('en-US',{timeZone:'America/Chicago',hourCycle:'h23',...(day?{month:'short',day:'numeric'}:{}),hour:'2-digit',minute:'2-digit',second:'2-digit'})+' CT';
const since=t=>{
  const n=Math.max(0,Math.round(now()-t));
  return n<60?'Just now':n<3600?Math.floor(n/60)+' min ago':date(t,true);
};
const roles={
  experiment:['Experimenter','Astra 6.3 · Ultra','M9 3h6 M10 3v7L4 19q-1 2 2 2h12q3 0 2-2l-6-9V3 M7 15h10'],
  google:['ML reviewer','Neon 4 · Extra High','M12 2Q12 12 22 12Q12 12 12 22Q12 12 2 12Q12 12 12 2Z'],
  claude:['Methods reviewer','Opus 5.5 · Extra High','M12 2v20 M2 12h20 M5 5l14 14 M5 19L19 5 M8 3l8 18 M3 8l18 8 M3 16l18-8 M8 21l8-18'],
  audit:['Evidence auditor','Astra 6.3 · Ultra','M18 10a8 8 0 1 1-16 0a8 8 0 0 1 16 0 M16 16l6 6 M6 10l3 3 5-6'],
  director:['Research director','Astra 6.3 · Ultra','M22 12a10 10 0 1 1-20 0a10 10 0 0 1 20 0 M16 8l-3 5-5 3 3-5z']
};
const titleOf=id=>state.roles[id].title??roles[id][0];
const modelOf=id=>state.roles[id].model??roles[id][1];
const byline=id=>titleOf(id)+' · '+modelOf(id);
const stages=['peer review','experiment','audit','director','validation','complete'];
const labels=['Peer review','Experiment','Audit','Direction','Commit'];
let state=null, tab='activity', selected='', received=0, lastMedia='', mediaIndex=0;
const now=()=>state?state.now+(Date.now()-received)/1000:Date.now()/1000;
const modal=$('detail');
function close(){modal.close();$('content').replaceChildren()}
modal.querySelector('.close').onclick=close;
modal.addEventListener('click',e=>{if(e.target===modal)close()});
modal.onclose=()=>{if(!modal.open)$('content').replaceChildren()};
function popup(title,wide=false){
  delete modal.dataset.role;
  modal.classList.toggle('wide',wide);
  text('subject',title);
  $('content').replaceChildren();
  if(!modal.open)modal.showModal();
  modal.scrollTop=0;modal.scrollLeft=0;
  return $('content');
}
function richText(root,t){
  const links=/\[([^\]]+)\]\(([^)]+)\)/g;
  let start=0;
  for(const match of t.matchAll(links)){
    root.append(plain(t.slice(start,match.index)));
    const link=match[2].replace(/^\.\//,'');
    const index=state.media.findIndex(m=>link===m.name||link.endsWith('/evidence/'+m.name));
    const shared=(state.briefing||[]).findIndex(m=>link==='briefing/'+m.name);
    if(shared>=0)root.append(btn('link',match[1]+' ↗',()=>openBriefing(shared)));
    else if(index<0)root.append(match[1]);
    else root.append(btn('link',match[1]+' ↗',()=>openMedia(index)));
    start=match.index+match[0].length;
  }
  root.append(plain(t.slice(start)));
}
function paragraph(root,t){
  for(const block of t.trim().split(/\n\n+/)){
    const lines=block.split('\n');
    if(lines.length>2&&lines.every(s=>s.startsWith('|'))&&/^\|[-: |]+\|$/.test(lines[1])){
      const scroller=el('div','tableScroll'),table=el('table');
      for(const [i,line] of lines.entries()){
        if(i===1)continue;
        const tr=el('tr');
        for(const cell of line.trim().slice(1,-1).split('|'))tr.append(el(i?'td':'th','',plain(cell.trim())));
        table.append(tr);
      }
      scroller.append(table);root.append(scroller);
    }else{
      const node=el(/^#+ /.test(block)&&lines.length===1?'h3':'p');
      richText(node,block.replace(/^#+ /,''));
      root.append(node);
    }
  }
}
function article(title,t){paragraph(popup(title),t||'No record yet.')}
function workCounts(a){
  const completed=a.completed_commands||0;
  return [
    completed&&completed+' command'+(completed===1?'':'s')+' completed',
    a.commands&&a.commands+' command'+(a.commands===1?'':'s')+' running',
    a.images&&a.images+' image request'+(a.images===1?'':'s')
  ].filter(Boolean).join(' · ');
}
function roleInfo(id){
  const agent=state.roles[id], root=popup(titleOf(id));
  modal.dataset.role=id;
  root.append(el('h3','',modelOf(id)+' · '+agent.status));
  if(agent.note)root.append(el('p','muted',agent.note==='bootstrap'?'Review completed in the setup session.':agent.note));
  if(workCounts(agent))root.append(el('p','muted',workCounts(agent)));
  if(agent.last)root.append(el('p','muted','Latest record · '+date(agent.last,true)));
  if(agent.output)paragraph(root,agent.output);
  if(agent.updates.length){
    root.append(el('h3','','Progress updates · newest first'));
    for(const msg of [...agent.updates].reverse()) paragraph(root,msg);
  }
  if(!agent.output&&!agent.updates.length)paragraph(root,agent.status==='queued'?'This role starts after the preceding stage.':'No public update recorded yet.');
  if(agent.usage)root.append(el('p','muted',agent.usage.toLocaleString()+' output tokens reported'));
}
function avatar(id){
  const root=el('span','avatar '+id);
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  const path=document.createElementNS(svg.namespaceURI,'path');
  svg.setAttribute('viewBox','0 0 24 24');svg.setAttribute('fill','none');
  svg.setAttribute('stroke','currentColor');svg.setAttribute('stroke-width','1.65');
  svg.setAttribute('stroke-linecap','round');path.setAttribute('d',roles[id][2]);
  svg.appendChild(path);root.appendChild(svg);return root;
}
function team(){
  const list=Object.keys(roles).filter(id=>state.roles[id]);
  const working=list.filter(k=>state.roles[k].status==='running');
  text('activecount',working.length+' active');
  $('team').replaceChildren(...list.map(id=>{
    const agent=state.roles[id], b=btn('row'+(working.includes(id)?' current':''),'',()=>roleInfo(id));
    const txt=el('div');txt.append(el('div','name',titleOf(id)),el('div','model',modelOf(id)));
    const name={completed:'Done',running:'Active',failed:'Failed',skipped:'Skipped',interrupted:'Stopped',queued:'Queued'};
    b.append(avatar(id),txt,el('span','tag '+agent.status,name[agent.status]||agent.status));
    return b;
  }));
}
function excerpt(msg,limit){
  const t=plain(msg).trim().replace(/^#+ /gm,'');
  return t.length>limit?t.slice(0,limit).replace(/\s+\S*$/,'')+'…':t;
}
function reviewTitle(note){
  return 'Research lead · '+note.name.replace(/\.md$/,'').replace(/^prelock$/,'Before protocol lock').replace(/^review-/,'Review ');
}
function feed(){
  const notes=state.lead_reviews||[],note=notes[notes.length-1],lead=$('lead');
  lead.hidden=!note;
  if(note){
    lead.replaceChildren(label('Research lead · '+date(note.time,true)+' ↗'),el('span','',excerpt(note.body,180)));
    lead.onclick=()=>article(reviewTitle(note),note.body);
  }
  const log=Object.entries(state.roles).filter(([,a])=>a.last||a.output||a.updates.length||a.status==='running');
  log.sort(([,a],[,b])=>b.last-a.last);
  const list=$('feed');
  const offset=list.scrollTop;
  list.replaceChildren(...log.map(([id,a])=>{
    const row=el('div','update');
    const who=el('div','identity');
    who.append(btn('',titleOf(id)+' ↗',()=>roleInfo(id)),label(a.last?date(a.last):a.status));
    row.append(who);
    const counts=workCounts(a);
    if(counts)row.append(el('div','work',counts));
    const msg=a.output||a.updates[a.updates.length-1];
    if(msg)row.append(el('p','',excerpt(msg,350)));
    else row.append(el('p','muted',a.status==='running'?'Active · Awaiting a public update':a.note||a.status));
    if(a.updates.length>1||a.output||msg?.length>350)row.append(btn('link','All updates ↗',()=>roleInfo(id)));
    return row;
  }));
  if(!log.length)list.append(el('div','quiet','Awaiting the first public update.'));
  list.scrollTop=offset;
}
function pair(key,value,cls=''){
  const line=el('div','pair');line.append(el('span','',key),el('span',cls,value));return line;
}
function gameplayGain(c){
  if(c.gain==null)return c.audit?'Unclassified':'Pending';
  return c.gain?'Verified':'None verified';
}
function summary(){
  const m=state.metrics;
  const items=[['screen','Practice / screening'],['omission','Omission'],['frozen','Frozen exams'],['retention','Retention']];
  const preparing=state.active&&['peer review','experiment'].includes(state.stage)&&m.body_hours==null
    && !items.some(([k])=>m[k]?.launched);
  $('phase').hidden=!preparing;
  if(preparing)text('phase',state.protocol==='missing'?'Preparing the study · No launches recorded':
    state.protocol==='matched'?'Protocol verified · No launches recorded':'No launches recorded');
  const rows=items.map(([k,title])=>{
    const r=m[k];
    const amount=r.completed!=null
      ? r.planned!=null?r.completed+' / '+r.planned:r.completed+' completed'
      : r.launched!=null?r.launched+' launched':r.planned!=null?r.planned+' planned':'Unreported';
    const detail=[r.verified!=null?r.verified+' replay checked':'',r.native_verified!=null?r.native_verified+' native checked':''].filter(Boolean);
    return pair(title,[amount,...detail].join(' · '),r.completed>0?'ok':'');
  });
  if(m.archive_only!=null){rows.splice(0,rows.length,pair('Archived attempts',m.archive_only),pair('New launches','0'));}
  rows.push(pair('Body-hours',m.body_hours==null?'Unreported':m.body_hours.toFixed(2)+' / 12.8'),
    pair('Local model calls',m.local_calls??'Unreported'));
  $('counts').replaceChildren(...rows);
  const auth={matched:['Hash verified','ok'],missing:['Not filed',''],changed:['Changed','warn'],unverified:['Unverified','']};
  const next=state.service.next_check;
  const checks=[
    pair('Protocol',...auth[state.protocol]),
    pair('Independent audit',state.audit==='ACCEPT'?'Record accepted':state.audit||'Pending',state.audit&&state.audit!=='ACCEPT'?'warn':''),
    pair('Frozen gameplay gain',gameplayGain(state),state.gain?'ok':''),
    pair('Funding decision',state.funding||(state.commit?'See record':'Pending')),
    pair('Research commit',state.commit?.slice(0,8)||'Pending'),
    pair('Next dispatch',!state.current?'See history':state.service.paused?'Paused':state.stage==='hold'?'On hold':state.active?'If funded':next?date(next):'Check timer')
  ];
  if(state.judge){
    const judge=el('button','rowScore');
    judge.onclick=()=>article('Model labels · training only','The training judge labeled '+state.judge.arrived+' of '+state.judge.n+' arrivals positive and marked '+state.judge.positive+' as successful. These are predictions, not verified gameplay.\n\n'+(state.roles.audit?.output||'Independent review pending.'));
    judge.append(pair('Judge · arrivals ↗',state.judge.arrived+' / '+state.judge.n+' · training','warn'));
    checks.splice(1,0,judge);
  }
  $('checks').replaceChildren(...checks);
  text('disk',state.free.toLocaleString()+' GB free');
  const gpus=state.gpus.map(g=>{
    const box=el('div','gpu'), title=el('div');
    title.append(el('span','',g.name),el('span','',g.load+'%'));
    const bar=el('meter');bar.max=100;bar.value=g.load;
    bar.setAttribute('aria-label',g.name+' device '+g.index+' utilization');
    box.title='GPU '+g.index+' · '+(g.used/1024).toFixed(1)+' / '+Math.round(g.total/1024)+' GB VRAM';
    box.append(title,bar);return box;
  });
  $('resources').replaceChildren(...gpus);
  if(!gpus.length)$('resources').append(el('span','muted','No current GPU reading.'));
}
function url(m){return '/media/'+state.id+'/'+m.id}
function file(m,i){
  const b=btn('file','',()=>openMedia(i));
  if(m.video)b.append(el('span','film','▶  Play video · '+(m.size/1048576).toFixed(1)+' MB'));
  else{
    const img=el('img');img.loading='lazy';img.alt=m.name;img.src=url(m);b.append(img);
  }
  const tag=el('div','tilelabel');
  tag.append(el('span','',m.name),el('span','open','View ↗'));
  b.append(tag);return b;
}
let mediaItems=[];
function openBriefing(index){
  mediaItems=state.briefing.map(m=>({...m,link:'/briefing/'+m.id}));
  openMedia(index,true);
}
function research(){
  const r=state.research;
  $('research').hidden=!r;
  if(!r)return;
  text('researchTime',r.next?'Next lead check · '+date(r.next,true):'No further checks scheduled');
  $('researchTeams').replaceChildren(...r.teams.map(t=>{
    const partner=t.consultation;
    const title=t.title+' · '+t.name+' · Neon'+(partner?' + '+partner.model:'');
    const detail=[t.play,t.finding||t.update,t.request&&'### Open question\n\n'+t.request,
      t.prediction&&'### Neon prediction',t.prediction,
      partner&&'### '+partner.model+' · '+partner.status,partner?.body].filter(Boolean).join('\n\n');
    const review=btn('workgroup','',()=>article(title,detail));
    const top=el('div','identity');
    top.append(el('strong','',t.title),el('span','tag '+(t.status==='running'?'running':t.status==='finished'?'completed':'failed'),t.status));
    review.append(top,label('Neon · '+t.name+' · '+t.commands+' commands · '+t.images+' image checks'));
    if(t.play)review.append(el('div','small',t.play));
    if(partner)review.append(el('div','small',partner.model+' · '+partner.status));
    review.append(el('p','',plain(t.finding||t.update||'Opening the experiment.')));
    return review;
  }));
  $('researchReviews').replaceChildren(...r.reviews.slice().reverse().map(t=>{
    const title=(t.number?'Check '+t.number+' of 6':'Kickoff')+' · '+(t.model||'Lead')+' · '+date(t.time,true);
    return btn('link',title+' ↗',()=>article(title,t.body));
  }));
}
function practice(){
  const p=state.practice;
  $('practice').hidden=!p;
  if(!p)return;
  $('practice').querySelector('h2').textContent=p.status==='Run ended'?'Earlier SM64 practice':'Autonomous practice · SM64';
  text('practiceStatus',p.status);
  $('practiceStatus').className='tag '+(p.status==='Stopped'?'failed':p.status==='Run ended'?'completed':'running');
  const counts=[['Recorded starts',p.starts],['Verified starts',p.verified],['Body-hours',(p.ticks/36000).toFixed(2)],
    ['Learning rounds',p.rounds],['Player reviews',p.calls],['Opportunities',p.nominations],['Possible gains',p.candidates]];
  $('practiceStats').replaceChildren(...counts.map(([name,value])=>{
    const pair=el('div');
    pair.append(label(name),el('strong','',value));return pair;
  }));
  text('practiceNote','Last record '+date(p.last,true)+' · This training run is separate from the supervised cycle below. Possible gains require verification in frozen play.');
}
function highlights(){
  const list=$('highlightsList'), items=state.briefing||[], key=items.map(m=>m.id).join();
  $('highlights').hidden=!items.length;
  if(list.dataset.key===key)return;
  list.dataset.key=key;
  text('highlightsLabel','Selected gameplay across studies · '+items.length+' files');
  list.replaceChildren(...items.map((m,i)=>{
    const row=btn('doc',m.name.replace(/\.[^.]+$/,''),()=>openBriefing(i));
    row.append(label((m.video?'Play':'View')+' · '+(m.size/1048576).toFixed(1)+' MB'));
    return row;
  }));
}
function openMedia(i,keep=false){
  if(!keep)mediaItems=state.media.map(m=>({...m,link:url(m)}));
  mediaIndex=(i+mediaItems.length)%mediaItems.length;
  const m=mediaItems[mediaIndex],root=popup(m.name,true);
  const viewer=el(m.video?'video':'img');
  if(m.video){viewer.controls=true;viewer.autoplay=true;viewer.playsInline=true}else{
    viewer.alt=m.name;viewer.onclick=()=>viewer.classList.toggle('zoom')
  }
  viewer.src=m.link;
  const arrows=el('div','actions');
  arrows.append(btn('link','← Previous',()=>openMedia(mediaIndex-1,true)),label((mediaIndex+1)+' / '+mediaItems.length+'  ·  '+date(m.time)),btn('link','Next →',()=>openMedia(mediaIndex+1,true)));
  root.append(arrows,viewer);
}
document.addEventListener('keydown',e=>{
  if(modal.open&&modal.classList.contains('wide')&&e.target.tagName!=='VIDEO'){
    if(e.key==='ArrowRight')openMedia(mediaIndex+1,true);
    if(e.key==='ArrowLeft')openMedia(mediaIndex-1,true);
  }
});
function records(){
  const docs=[
    ['Assignment',state.brief],...(state.lead_reviews||[]).map(note=>[reviewTitle(note),note.body]),
    ['Locked protocol',state.plan],
    ['Experiment report',state.report]
  ];
  const legacy={audit:'Independent audit',director:'Director’s decision',google:'Neon critique',claude:'Opus critique'};
  for(const id of ['experiment','audit','director','google','claude']){
    const a=state.roles[id];
    if(!a)continue;
    const title=a.title?byline(id):legacy[id];
    if(title)docs.push([title,a.output||(a.status==='skipped'?'Review skipped. '+a.note:'')]);
  }
  if(state.finding?.summary)docs.unshift(['Recorded result · '+state.finding.id,state.finding.summary]);
  if(state.supplemental)docs.push(['Late peer review',state.supplemental]);
  if(state.next_brief)docs.push(['Next assignment',state.next_brief]);
  if(state.judge)docs.splice(2,0,['Local judge · training only','Arrival judgments: '+state.judge.arrived+' of '+state.judge.n+'. Positive screen scores: '+state.judge.positive+' of '+state.judge.n+'. These are automatic labels. Compare with the full frames and independent audit before drawing a conclusion.']);
  $('docs').replaceChildren(...docs.map(([title,t])=>{
    const b=btn('doc',title,()=>article(title,t));b.disabled=!t;b.append(label(t?'Open ↗':'Pending'));return b;
  }));
  const key=state.id+state.media.map(m=>m.id).join();
  if(key===lastMedia)return;
  lastMedia=key;
  const m=state.media;
  $('preview').replaceChildren(m.length?file(m[0],0):el('div','quiet','No play images published yet.'));
  text('allfiles','All '+m.length+' ↗');
  text('filecount',m.length+' recent files');
  gallery();

}
function gallery(){
  if(tab!=='evidence'||!state?.id){$('gallery').replaceChildren();return}
  $('gallery').replaceChildren(...state.media.flatMap((m,i)=>m.video||!$('films').checked?[file(m,i)]:[]));
  if(!$('gallery').childElementCount)$('gallery').append(el('div','quiet','No matching evidence yet.'));
}
$('films').onchange=gallery;
function history(){
  $('cycles').replaceChildren(...state.history.map(c=>{
    const b=btn('historyrow','',()=>selectCycle(c.id));
    const context=el('div');
    context.append(el('div','',plain(c.assignment).match(/^[^?]+\?/)?.[0]||plain(c.assignment).split('\n')[0]));
    if(c.gain!=null)context.append(el('div','prior','Frozen gameplay gain · '+gameplayGain(c)+(c.funding?' · '+c.funding:'')));
    if(c.outcome)context.append(el('div','prior',c.outcome));
    b.append(label(date(c.start,true)),context,
      el('span','tag '+(c.stage==='complete'?'completed':c.stage==='hold'?'failed':'running'),c.stage),
      label(c.commit?.slice(0,8)||'Uncommitted'));
    return b;
  }));
}
function clock(){
  text('clock',date(now()));
  if(!state?.id||!$('offline').hidden)return;
  const end=state.stage==='hold'?Math.max(state.updated,state.last):state.updated;
  text('elapsed',duration(Math.max(0,Math.floor((state.active?now():end)-state.start))));
  text('freshness',since(state.last));
}
function render(){
  $('empty').hidden=!!state.id;
  $('main').hidden=!state.id;
  if(!state.id){text('empty','No research cycles on record.');return}
  const running=state.active;
  text('cycle','Cycle '+pad(state.history.length-state.history.findIndex(c=>c.id===state.id)));
  text('decision',state.decision||'Research');
  $('back').hidden=!selected;
  const question=plain(state.brief).split('\n')[0];
  text('title',question.includes('?')?question.slice(0,question.indexOf('?')+1):question.slice(0,205));
  text('elapsedText',running?'Elapsed':'Cycle time');
  text('schedule',running?'Started '+date(state.start):date(state.start,true));
  const phase=stages.indexOf(state.stage);
  $('steps').replaceChildren(...labels.map((title,i)=>{
    const peerActive=i===0&&['claude','google'].some(key=>state.roles[key]?.status==='running');
    const cls=state.stage==='hold'?'warn':peerActive?'now':i<phase?'done':i===phase&&running?'now':'';
    const node=el('div','step '+cls);node.append(el('span','num',cls==='done'?'✓':pad(i+1)),el('span','',title));return node;
  }));
  const flags=[...state.alerts];
  if(state.current&&state.service.reason)flags.push(state.service.reason);
  const program=$('program');
  research();
  practice();
  highlights();
  program.hidden=!state.program;
  if(state.program){
    const title=state.program.split('\n')[0].replace(/^#+ /,'');
    program.replaceChildren(el('strong','',title),label('Research lead · '+date(state.program_time,true)+' ↗'));
    program.onclick=()=>article('Research program',state.program);
  }
  const banner=$('outcome');
  banner.hidden=true;
  const latest=state.finding?.summary||state.roles.audit?.output||state.roles.experiment?.output;
  if(latest){
    const heading=state.finding?.summary?state.finding.id+' · Recorded result':state.roles.audit?.output?byline('audit'):byline('experiment')+' · awaiting audit';
    const summary=plain(latest).trim().replace(/^(ACCEPT|INCONCLUSIVE|HOLD)\s+((NO )?GAIN\s+)?/,'').split(/\n\n/)[0];
    banner.hidden=false;
    banner.replaceChildren(el('strong','',heading),el('span','',summary.length>250?summary.slice(0,250).replace(/\s+\S*$/,'')+'…':summary),btn('link','Read full text ↗',()=>article(heading,latest)));
  }
  $('signals').replaceChildren(...flags.map(t=>el('div','signal',t)));
  team();feed();summary();records();history();clock();
  if(state.current&&state.stage==='complete'&&state.next_brief){
    text('brief','Read next assignment ↗');
    $('brief').onclick=()=>article('Next assignment',state.next_brief);
  }else{
    text('brief','Read assignment ↗');
    $('brief').onclick=()=>article('Assignment · '+state.decision,state.brief);
  }
}
function changeTab(name){
  tab=name;
  for(const t of ['activity','evidence','history'])$(t).hidden=t!==tab;
  gallery();
  document.querySelectorAll('nav button').forEach(b=>{b.classList.toggle('on',b.dataset.tab===tab);b.setAttribute('aria-pressed',b.dataset.tab===tab)});
}
let latestRequest,hostRequest;
async function load(){
  latestRequest?.abort();
  const request=latestRequest=new AbortController();
  const timer=setTimeout(()=>request.abort(),15000);
  try {
    const response=await fetch('/api'+(selected?'/'+selected:''),{cache:'no-store',signal:request.signal});
    if(!response.ok)throw new Error('Status unavailable');
    const next=await response.json();if(request!==latestRequest)return;
    received=Date.now();
    if(state?.id&&state.id!==next.id){
      if(modal.open)close();
      $('feed').scrollTop=0;
    }
    const role=modal.dataset.role;
    if(modal.open&&role&&next.roles?.[role]&&JSON.stringify(state.roles[role])!==JSON.stringify(next.roles[role])){
      const offset=modal.scrollTop;
      state=next;roleInfo(role);modal.scrollTop=offset;
    }
    state=next;render();
    $('offline').hidden=true;const held=state.stage==='hold'||state.service.paused||state.service.active==='failed';
    text('live',state.current===false?'Archive':held?'Attention':state.active?'Live':state.stage==='complete'?'Between cycles':'Connected');
    $('live').className=held?'':'ok';
  }catch(e){
    if(request!==latestRequest)return;
    text('live','Offline');$('live').className='';$('offline').hidden=false;
    text('offline','Cannot refresh the research record. '+(received?'Last connection at '+date(state.now)+'.':'Retrying automatically.'));
    console.error(e);
  }finally{clearTimeout(timer);if(request===latestRequest)latestRequest=null}
}
function selectCycle(id){
  selected=id===state.history[0].id?'':id;
  changeTab('activity');load();window.scrollTo(0,0);
}
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>changeTab(b.dataset.tab));
$('refresh').onclick=refresh;
$('back').onclick=()=>selectCycle(state.history[0].id);
$('brief').onclick=()=>article('Assignment · '+state.decision,state.brief);
$('allfiles').onclick=()=>changeTab('evidence');
$('review').onclick=()=>changeTab('evidence');
$('costs').onclick=()=>article('Recorded trial sources',[
  'Body-hours include recorded partial attempts. Unreported counts are unknown. The runner checks delivery. Independent audit and gameplay gains are separate. The per-cycle ceiling is 12.8 body-hours.',
  ...Object.values(state.metrics).flatMap(v=>v?.sources||[]),...state.metrics.sources,
  'OpenAI weekly allowance used at the latest cycle check · '+(state.allowance.used??'unknown')+'%',
  ...(state.gemini?.weekly!=null ? ['Gemini allowance remaining at start · '+Math.round(100*state.gemini.weekly)+'% weekly, '+Math.round(100*state.gemini['5h'])+'% five-hour'] : []),
  ...Object.entries(state.roles).filter(([,role])=>role.usage).map(([id,role])=>titleOf(id)+' · '+modelOf(id)+' · '+role.usage.toLocaleString()+' reported output tokens')
].filter((t,i,a)=>a.indexOf(t)===i).join('\n\n'));
$('mission').onclick=()=>article('What would count as progress?',`# Learn through the body

From pixels, controls and a manual, can one learner design a test, recover from failure and reuse the result on unfamiliar objectives? Compare frozen performance at equal additional practice budgets, including failed returns. Track earlier skills retained.

# Evidence in games

Check real-time play at 10 Hz or faster with fresh starts, a frozen baseline and meaningful controls. Distinguish a stronger start, easier access and faster acquisition. A completed cycle or an accepted negative result does not establish a gain.

# Transfer to physical work

Test whether game experience reduces the cost of learning a new physical task, with the same robot priors, task and safety limits. Physical work is force integrated along displacement. Measure task-relevant work, success, energy, time, recovery and interventions separately. Transfer to a real humanoid remains unproven.`);
let chosenCore=null;
async function host(){
  if(document.hidden||tab!=='activity')return;
  hostRequest?.abort();
  const request=hostRequest=new AbortController();
  const timer=setTimeout(()=>request.abort(),5000);
  try{
    const response=await fetch('/host',{cache:'no-store',signal:request.signal});
    if(!response.ok)throw new Error('host offline');
    const data=await response.json(),root=$('host');
    if(request!==hostRequest)return;
    const percent=n=>n==null?'Sampling…':n===0?'0%':n<0.001?'<0.001%':n.toFixed(n<0.1?3:n<1?2:1)+'%';
    const gib=b=>(b/1073741824).toFixed(1);
    const memory=data.total-data.available;
    const coreCount=data.cores.length;
    if(root.querySelectorAll('.core').length!==coreCount||!$('cpuInfo')){
      const grid=el('div','cores'),cpu=el('div'),ram=el('div'),detail=el('div','small');
      cpu.id='cpuInfo';ram.id='ramInfo';detail.id='coreInfo';
      data.cores.forEach((core,i)=>{
        const b=btn('core','',()=>{chosenCore=chosenCore===i?null:i;update()});
        b.onmouseenter=()=>show(i);
        b.onmouseleave=()=>show(chosenCore);
        b.onfocus=()=>show(i);
        b.onblur=()=>show(chosenCore);
        grid.append(b);
      });
      root.replaceChildren(cpu,grid,detail,ram);
    }
    root.liveData=data;
    function show(i){
      const d=root.liveData,c=d.cores[i];
      const peak=Math.max(...d.cores.map(core=>core.load??0));
      text('coreInfo',c?'Core '+i+' · CPUs '+c.ids.join(', ')+' · '+percent(c.load):d.cores.length+' cores · '+d.threads+' threads · peak '+percent(peak));
    }
    function update(){
      root.querySelectorAll('.core').forEach((b,i)=>{
        const core=root.liveData.cores[i];
        b.className='core level'+[0,1,10,35,70].filter(t=>core.load>t).length;
        b.setAttribute('aria-label','Core '+i+' · '+percent(core.load));
        b.setAttribute('aria-pressed',chosenCore===i);
      });
      const over=root.querySelector('.core:hover');
      show(over?Array.from(root.querySelectorAll('.core')).indexOf(over):chosenCore);
    }
    const meter=el('meter');meter.value=memory/data.total;meter.setAttribute('aria-label','RAM used');
    const sample=el('span','small',new Date(data.sampled*1000).toLocaleTimeString('en-GB',{timeZone:'America/Chicago'})+' CT');
    const header=pair('CPU',percent(data.cpu));
    header.firstChild.append('  ',sample);
    $('cpuInfo').replaceChildren(header);
    if(data.cpu_seconds!=null){
      const load=data.research_cpus==null?'Sampling…':data.research_cpus.toFixed(3)+' CPUs';
      const line=pair('Research',load+' · '+data.cpu_seconds.toFixed(2)+' s');
      line.title='Logical CPUs used during the sample and cumulative CPU time for the current service invocation';
      $('cpuInfo').append(line);
    }
    $('ramInfo').replaceChildren(pair('RAM',gib(memory)+' / '+gib(data.total)+' GiB'),meter);
    update();
  }catch{
    if(request===hostRequest)$('host').replaceChildren(el('div','quiet','CPU and memory unavailable'));
  }finally{clearTimeout(timer);if(request===hostRequest)hostRequest=null}
}
function refresh(){
  if(document.hidden)return;
  load();host();
}
changeTab(tab);refresh();
setInterval(clock,1000);
setInterval(()=>{if(!document.hidden&&!latestRequest)load()},8000);
setInterval(()=>{if(!hostRequest)host()},2000);
document.addEventListener('visibilitychange',refresh);
window.addEventListener('online',refresh);
window.addEventListener('pageshow',e=>{if(e.persisted)refresh()});
window.addEventListener('focus',()=>{if(Date.now()-received>15000)refresh()});

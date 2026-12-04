'use strict';
(async () => {
 const data = window.h3Showcase;
 if (!Array.isArray(data?.cases)) return;
 const $ = id => document.getElementById(id);
 const strings = {
   all:'All films', shortlist:'Shortlist', hidden:'Hidden films', batch50:'Batch selection',
   pause:'Pause', play:'Play', previous:'Previous frame', next:'Next frame', expand:'Fullscreen', seek:'Seek by frame',
   slider:'Drag to compare the source and restored frame', unmute:'Enable audio', mute:'Mute audio',
   failed:'Playback unavailable. Open the source or restored film below.', waiting:'Loading video…'
 };

 let visibility;
 try{
   visibility=await window.filmVisibility.open();
 }catch{
   $('visibilityStatus').textContent='Could not load the film library. Refresh this page to try again.';
   return;
 }
 const hidden=visibility.hidden;
 function syncTeaserVisibility(){
   window.H3TeaserHidden=hidden;
   window.dispatchEvent(new CustomEvent('h3visibilitychange'));
 }
 syncTeaserVisibility();
 const sections=new Map(data.sections.map(({id,title})=>[id,title]));
 const subjects=new Map(Object.entries(data.subjects||{}));
 const playerTemplate=$('galleryPlayerTemplate').content.firstElementChild;
 const packagingFilms=new Set(['cerave-lotion','dominos-package','alcohol-pads','serum','coffee','tea-tin']);
 const categories=new Map([
   ['product-packaging','Packaging'], ['apparel-footwear','Apparel & Footwear'],
   ['objects-materials','Objects & Materials'], ['people-everyday-life','People & Everyday Life'],
   ['nature-landscapes','Nature & Landscapes'], ['aviation-space','Aviation & Space'],
   ['animation','Long Videos']
 ]);
 const subjectCategory={
   apparel:'apparel-footwear', objects:'objects-materials', people:'people-everyday-life',
   food:'people-everyday-life', outdoors:'nature-landscapes', flight:'aviation-space', animation:'animation'
 };
 const categoryOf=film=>packagingFilms.has(film.id)?'product-packaging':subjectCategory[film.subject];
 const showcaseCategories=new Map([
   ['text-restoration','Text Restoration'],
   ['2k-super-resolution','2K Super-Resolution'],
   ['long-video-super-resolution','Long-Video Super-Resolution']
 ]);
 const textRestorationFilms=new Set(['shoulder','cerave-lotion','dominos-package','alcohol-pads','chiffon-cake','brick-pattern-lr64']);
 const showcaseCategoryOf=film=>textRestorationFilms.has(film.id)?'text-restoration':
   film.subject==='animation'?'long-video-super-resolution':'2k-super-resolution';
 const orientation=film=>film.inputSize[0]>=film.inputSize[1]?'landscape':'portrait';
 const positions=new Map();
 let filter='all', activeCard=null;
 const storageKey='taomate-refvsr-shortlist';
 const saved=new Set();
 try {
   const ids=JSON.parse(localStorage.getItem(storageKey)||'[]');
   if(Array.isArray(ids))for(const id of ids)if(typeof id==='string')saved.add(id);
 } catch {}
 const tx = k => showcaseCategories.get(k) || categories.get(k) || sections.get(k) || subjects.get(k) || strings[k] || k;
 const localized = value => typeof value === 'string' ? value : value[1];
 const file = (name, c) => name.endsWith('.mp4')
   ? data.videoBase + '/' + c.mediaKey + '--' + name
   : data.mediaBase + '/' + c.mediaKey + '/' + name;
 const seconds = frame => frame / 24;
 const durationText = c => Number(seconds(c.frames).toFixed(1)) + ' s';
 function formatTime(time) {
   const ticks=Math.round(time*100);
   return Math.floor(ticks/6000)+':'+String(Math.floor(ticks/100)%60).padStart(2,'0')+'.'+String(ticks%100).padStart(2,'0');
 }
 function revealInput(input,change,onStart) {
   const update=()=>{
     const fraction=Number(input.value)/100;input.setAttribute('aria-valuenow',Number(input.value).toFixed(1));
     input.setAttribute('aria-valuetext','Input '+Math.round(fraction*100)+'%');
     change(fraction);
   };
   const fromPointer=e=>{
     const box=input.getBoundingClientRect();
     if(!box.width)return;
     input.value=Math.max(0,Math.min(100,(e.clientX-box.left)*100/box.width));
     update();
   };
   input.addEventListener('pointerdown',down=>{
     if(!down.isPrimary || down.button!==0)return;
     down.preventDefault();onStart?.();input.focus({preventScroll:true});
     const id=down.pointerId, parent=input.parentElement;
     const follow=e=>{if(e.pointerId===id)fromPointer(e);};
     const finish=e=>{
       if(e.pointerId!==undefined && e.pointerId!==id)return;
       if(e.type==='pointerup')fromPointer(e);
       parent.classList.remove('dragging');
       window.removeEventListener('pointermove',follow,true);
       window.removeEventListener('pointerup',finish,true);
       window.removeEventListener('pointercancel',finish,true);
       window.removeEventListener('blur',finish);
     };
     window.addEventListener('pointermove',follow,true);
     window.addEventListener('pointerup',finish,true);
     window.addEventListener('pointercancel',finish,true);
     window.addEventListener('blur',finish);
     parent.classList.add('dragging');input.setPointerCapture(id);fromPointer(down);
   });
   input.addEventListener('keydown',e=>{
     const step=e.shiftKey?10:1;
     const targets={ArrowLeft:Number(input.value)-step,ArrowRight:Number(input.value)+step,Home:0,End:100};
     if(!(e.key in targets))return;
     e.preventDefault();onStart?.();input.value=Math.max(0,Math.min(100,targets[e.key]));update();
   });
   input.addEventListener('input',()=>{onStart?.();update();});
 }

 const fullFrame = {x:0, y:0, scale:1};
 const shoulderDetail = {x:1/3, y:.25625, scale:.4};
 function paintComparison(screen,canvas,ctx,drawable,divider,line,input,crop=fullFrame) {
   const box = screen.getBoundingClientRect();
   if (!box.width || !box.height) return;
   const ratio = Math.min(window.devicePixelRatio || 1,2);
   const w = Math.round(box.width*ratio), h = Math.round(box.height*ratio);
   if(canvas.width !== w || canvas.height !== h){ canvas.width=w;canvas.height=h; }
   ctx.fillStyle='#111820';ctx.fillRect(0,0,w,h);
   if (!drawable) return;
   const sourceWidth = (drawable.videoWidth || drawable.naturalWidth)/2;
   const sourceHeight = drawable.videoHeight || drawable.naturalHeight;
   if (!sourceWidth || !sourceHeight) return;
   // Both halves use the same crop in their own frame coordinates.
   const sx = sourceWidth*crop.x, sy = sourceHeight*crop.y;
   const sw = sourceWidth*crop.scale, sh = sourceHeight*crop.scale;
   const fit = Math.min(w/sw,h/sh);
   const dw=sw*fit, dh=sh*fit, dx=(w-dw)/2, dy=(h-dh)/2;
   const left=Math.max(0,dx), visible=Math.min(dw,w), edge=left+divider*visible;
   ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality='high';
   ctx.drawImage(drawable,sx,sy,sw,sh,dx,dy,dw,dh);
   ctx.save();
   ctx.beginPath();
   ctx.rect(edge,0,w-edge,h);
   ctx.clip();
   ctx.drawImage(drawable,sourceWidth+sx,sy,sw,sh,dx,dy,dw,dh);
   ctx.restore();
   line.style.left=(edge/ratio)+'px';
   input.style.left=(left/ratio)+'px';input.style.width=(visible/ratio)+'px';
 }

 function createHeroComparison(card, film) {
   const screen = card.querySelector('.hero-screen');
   const video = card.querySelector('.hero-media');
   const canvas = card.querySelector('.hero-frame');
   const ctx = canvas.getContext('2d', {alpha:false});
   const line = card.querySelector('.divider');
   const slider = card.querySelector('.split');
   const motion = matchMedia('(prefers-reduced-motion: reduce)');
   const poster = new Image();
   const crop = film.id==='shoulder' ? shoulderDetail : fullFrame;
   let divider = .5;
   let inView = false;

   function render() {
     const drawable = video.readyState >= 2 ? video : poster.complete ? poster : null;
     paintComparison(screen, canvas, ctx, drawable, divider, line, slider, crop);
   }

   function sync() {
     if (card.hidden || !inView || document.hidden || motion.matches) {
       video.pause();
       return;
     }
     if (!video.getAttribute('src')) video.src = file('full.mp4',film);
     if (video.paused) video.play().catch(() => {});
   }

   function updateVisibility() {
     card.hidden = hidden.has(film.id);
     if (card.hidden) {
       if (video.hasAttribute('src')) {
         video.removeAttribute('src');
         video.load();
       }
       poster.removeAttribute('src');
     } else if (!poster.getAttribute('src')) {
       poster.src = file('full.jpg',film);
     }
     sync();
   }

   slider.value = divider * 100;
   revealInput(slider, fraction=>{ divider=fraction; render(); });
   poster.addEventListener('load',render);
   video.addEventListener('loadeddata',render);
   if (video.requestVideoFrameCallback) {
     const update = () => {
       render();
       video.requestVideoFrameCallback(update);
     };
     video.requestVideoFrameCallback(update);
   } else {
     video.addEventListener('timeupdate',render);
   }
   new ResizeObserver(render).observe(screen);
   new IntersectionObserver(([entry])=>{
     inView = entry.isIntersecting;
     sync();
   }).observe(card);
   motion.addEventListener('change',sync);
   document.addEventListener('visibilitychange',sync);
   window.addEventListener('h3visibilitychange',updateVisibility);
   updateVisibility();
 }

 function createPlayer(view,film,{split,resumeFrame}) {
   const controls={};
   for(const node of view.querySelectorAll('[data-control]')) controls[node.dataset.control]=node;
   const $=name=>controls[name];
   const media=$('stream'),canvas=$('frame'),screen=$('screen');
   const ctx=canvas.getContext('2d',{alpha:false});
   let frame=film.posterFrame, divider=split, poster=null, disposed=false;
   let loading=false,videoReady=false,requestedPlay=false,firstPlay=true;
   let pendingFrame=null,rvfc=0;
   function notice(key) { $('notice').hidden = !key; if (key) $('notice').textContent = tx(key); }
   function setPlaying() {
     const active = !media.paused && !media.ended;
     $('play').classList.toggle('playing', active);
     $('play').setAttribute('aria-label',tx(active?'pause':'play')); $('play').title=tx(active?'pause':'play');
   }
   function transport(f) {
     frame = Math.max(0, Math.min(film.frames-1, Math.round(f)));
     $('time').value = frame;
     $('clock').textContent = formatTime(seconds(media.ended ? film.frames : frame)) + ' / ' + formatTime(seconds(film.frames));
     $('time').setAttribute('aria-valuetext','Frame '+(frame+1));
   }
   function paint() {
     const drawable = videoReady && media.readyState >= 2 ? media : poster;
     paintComparison(screen,canvas,ctx,drawable,divider,$('divider'),$('split'));
   }
   function frameUpdates() {
     if (!media.requestVideoFrameCallback) return;
     if (rvfc) media.cancelVideoFrameCallback(rvfc);
     const update = (_,meta) => {
       if(disposed) return;
       if(videoReady){ transport(meta.mediaTime*24); paint(); }
       rvfc = media.requestVideoFrameCallback(update);
     };
     rvfc=media.requestVideoFrameCallback(update);
   }
   function soundLabel() {
     $('sound').hidden=!film.audio;const enabled=!media.muted;$('sound').setAttribute('aria-pressed',String(enabled));$('sound').title=tx(enabled?'mute':'unmute');$('sound').setAttribute('aria-label',$('sound').title);
   }
   function activateMedia() {
     if(loading || videoReady) return;
     loading=true;notice('waiting');media.preload='auto';media.src=file('full.mp4',film);media.load();frameUpdates();
   }
   async function start() {
     if(disposed) return;
     requestedPlay=true;
     if(firstPlay){
       firstPlay=false;pendingFrame=resumeFrame;transport(resumeFrame);
       if(videoReady) media.currentTime=seconds(resumeFrame);
     }
     if (!videoReady) { activateMedia();return; }
     if(frame>=film.frames-1) media.currentTime=0;
     try { await media.play();notice(null); }catch(e){ if(e.name!=='AbortError'){requestedPlay=false;setPlaying();} }
   }
   function seek(target) {
     target=Math.max(0,Math.min(film.frames-1,Math.round(target)));
     firstPlay=false;requestedPlay=false;media.pause();transport(target);
     if (!videoReady) { pendingFrame=target;activateMedia();return; }
     media.currentTime=(target+.08)/24;
   }
   media.addEventListener('loadedmetadata',()=>{
     if(disposed || !loading) return;
     const target=Math.max(0,Math.min(film.frames-1,pendingFrame??frame));pendingFrame=null;
     media.currentTime=(target+.08)/24;
   });
   media.addEventListener('seeked',()=>{
     if (!media.currentSrc || media.readyState<2) return;
     videoReady=true;loading=false;notice(null);transport(media.currentTime*24);paint();
     if(requestedPlay && media.paused) start();
   });
   media.addEventListener('loadeddata',()=>{if(!media.seeking && media.readyState>=2 && media.currentSrc){videoReady=true;loading=false;notice(null);paint();if(requestedPlay)start();}});
   media.addEventListener('timeupdate',()=>{if(videoReady && !media.requestVideoFrameCallback){transport(media.currentTime*24);paint();}});
   media.addEventListener('play',setPlaying);media.addEventListener('pause',setPlaying);
   media.addEventListener('ended',()=>{requestedPlay=false;transport(film.frames-1);setPlaying();});
   media.addEventListener('error',()=>{if(media.getAttribute('src')){loading=false;requestedPlay=false;notice('failed');setPlaying();}});

   function pause() { requestedPlay=false;media.pause();setPlaying(); }
   function toggle() { if(requestedPlay || !media.paused) pause(); else start(); }
   $('play').onclick=toggle;
   $('prev').onclick=()=>seek(frame-1);
   $('next').onclick=()=>seek(frame+1);
   $('time').addEventListener('input',e=>seek(Number(e.target.value)));
   $('sound').onclick=()=>{media.muted=!media.muted;soundLabel();};
   revealInput($('split'),value=>{divider=value;paint();},()=>{
     screen.classList.add('handled');
   });
   $('expand').onclick=async()=>{
     if(view.classList.contains('expanded')){view.classList.remove('expanded');return;}
     if(document.fullscreenElement){await document.exitFullscreen();return;}
     if(view.requestFullscreen){
       try{await view.requestFullscreen();return;}catch{}
     }
     view.classList.add('expanded');
   };
   $('split').value=divider*100;
   $('split').setAttribute('aria-valuenow',Math.round(divider*100));
   $('time').max=film.frames-1;
   $('inputLabel').textContent='Input';
   $('outputLabel').textContent='2K';
   soundLabel();transport(frame);
   const image=new Image();
   image.onload=()=>{if(!disposed){poster=image;paint();}};
   image.src=file('full.jpg',film);
   const resize=new ResizeObserver(paint);
   resize.observe(screen);
   return {
     pause,toggle,
     destroy(){
       disposed=true;
       const lastFrame=firstPlay?resumeFrame:(media.ended?0:pendingFrame??Math.round(media.currentTime*24));
       pause();resize.disconnect();image.onload=null;
       if(rvfc) media.cancelVideoFrameCallback(rvfc);
       media.removeAttribute('src');media.load();
       return {frame:lastFrame,split:divider};
     }
   };
 }
 function closeCard(){
   if(!activeCard)return;
   const {card,film,view,player}=activeCard;
   const state=player.destroy();
   positions.set(film.id,state);
   view.remove();
   const tile=card.querySelector('.poster');
   tile.querySelector('.thumb-slider').value=state.split*100;
   tile.querySelector('.thumb-slider').setAttribute('aria-valuenow',Math.round(state.split*100));
   tile.style.setProperty('--cut',state.split*100+'%');
   for(const child of tile.children)child.hidden=false;
   card.removeAttribute('aria-current');
   activeCard=null;
 }
 function openCard(card,film){
   if(activeCard?.card===card)return activeCard.player;
   closeCard();
   const tile=card.querySelector('.poster');
   const view=playerTemplate.cloneNode(true);
   const split=Number(tile.querySelector('.thumb-slider').value)/100;
   for(const child of tile.children)child.hidden=!child.classList.contains('card-save');
   tile.append(view);
   const player=createPlayer(view,film,{split,resumeFrame:positions.get(film.id)?.frame??0});
   activeCard={card,film,view,player};
   card.setAttribute('aria-current','true');
   history.replaceState(null,'',galleryHash(filter,film.id));
   return player;
 }
 function filmLinks(film){
   const actions=document.createElement('div');actions.className='card-details-actions';
   const links=[['Input',file('source.mp4',film)],['2K',file('restored.mp4',film)]];
   if(film.origin)links.push([film.originLabel,film.origin]);
   for(const [title,url] of links){
     const a=document.createElement('a');a.textContent=title;a.href=url;a.target='_blank';a.rel='noopener';actions.append(a);
   }
   return actions;
 }
 function saveState(button,c) {
   const active=saved.has(c.id);
   button.textContent=active?'Saved':'+ Save';
   button.setAttribute('aria-pressed',String(active));
   button.setAttribute('aria-label',(active?'Remove from shortlist: ':'Save to shortlist: ')+localized(c.title));
 }
 function saveFilm(c) {
   if(saved.has(c.id))saved.delete(c.id);else saved.add(c.id);
   try {localStorage.setItem(storageKey,JSON.stringify([...saved]));} catch {}
   $('savedCount').textContent=data.cases.filter(c=>saved.has(c.id)&&!hidden.has(c.id)).length;
   if(filter==='shortlist'){cards();return;}
   const button=$('cards').querySelector('.card-save[data-case="'+c.id+'"]');
   if(button)saveState(button,c);
 }
 function inFilter(c,g) {
   if(g==='hidden')return visibility.canEdit&&hidden.has(c.id);
   if(hidden.has(c.id))return false;
   if(g==='all')return true;
   if(g==='shortlist')return saved.has(c.id);
   if(g==='batch50')return c.batch50;
   return showcaseCategoryOf(c)===g || categoryOf(c)===g || c.section===g || c.subject===g;
 }
 const validFilter=g=>g==='all'||g==='shortlist'||g==='batch50'||(g==='hidden'&&visibility.canEdit)||showcaseCategories.has(g)||categories.has(g)||sections.has(g)||subjects.has(g);
 function readFacets(params) {
   $('frameFilter').value=['wide','tall'].includes(params.get('frame'))?params.get('frame'):'';
   $('sizeFilter').value=['480','768'].includes(params.get('input'))?params.get('input'):'';
 }
 function galleryHash(g,id) {
   const params=new URLSearchParams();
   if(id)params.set('case',id);
   if(g!=='all')params.set('group',g);
   if($('frameFilter').value)params.set('frame',$('frameFilter').value);
   if($('sizeFilter').value)params.set('input',$('sizeFilter').value);
   return params.size?'#'+params.toString():'#collection';
 }
 function chooseFilter(g) {
   if(g==='hidden')readFacets(new URLSearchParams());
   filter=g;cards();
   history.replaceState(null,'',galleryHash(filter));
 }
 function matchesFacets(c) {
   const format=$('frameFilter').value,size=Number($('sizeFilter').value);
   const [w,h]=c.inputSize;
   return (!size||Math.min(w,h)===size) && (!format||(format==='wide'?w>h:h>w));
 }
 const matchesFilters=c=>inFilter(c,filter)&&matchesFacets(c);
 async function changeVisibility(film,button){
   const hide=!hidden.has(film.id);
   button.disabled=true;
   try{
     await visibility.change(film.id,hide);
     syncTeaserVisibility();
     if(activeCard?.film.id===film.id)history.replaceState(null,'',galleryHash(filter));
     cards();
     $('visibilityStatus').textContent=localized(film.title)+(hide?' was removed from the gallery.':' is back in the gallery.');
   }catch{
     button.disabled=false;
     $('visibilityStatus').textContent='Could not save this change. Please try again.';
   }
 }
 function layoutGallery(grid) {
   const tiles=[...grid.children];
   const width=grid.clientWidth;
   if(!width||!tiles.length)return;
   const gap=Number.parseFloat(getComputedStyle(grid).columnGap);
   const targetHeight=width<800?250:280;
   const ratios=tiles.map(tile=>Number(tile.dataset.aspect));
   const costs=Array(tiles.length+1).fill(Infinity);
   const breaks=Array(tiles.length);
   costs[tiles.length]=0;

   // Choose rows with similar image heights, keeping narrow videos readable.
   for(let start=tiles.length-1;start>=0;start--){
     let ratioSum=0, smallestRatio=Infinity;
     for(let end=start;end<tiles.length;end++){
       ratioSum+=ratios[end];
       smallestRatio=Math.min(smallestRatio,ratios[end]);
       const count=end-start+1;
       const height=(width-gap*(count-1))/ratioSum;
       if(height<=0||(count>1&&height*smallestRatio<120))break;
       const cost=count*Math.log(height/targetHeight)**2+costs[end+1];
       if(cost<costs[start]){
         costs[start]=cost;
         breaks[start]=end+1;
       }
     }
   }
   for(let start=0;start<tiles.length;){
     const end=breaks[start];
     const ratioSum=ratios.slice(start,end).reduce((sum,ratio)=>sum+ratio,0);
     const fittedHeight=(width-gap*(end-start-1)-1)/ratioSum;
     const height=width>540?Math.min(420,fittedHeight):fittedHeight;
     for(let index=start;index<end;index++){
       tiles[index].style.setProperty('--card-width',(height*ratios[index])+'px');
     }
     start=end;
   }
 }
 function cards() {
   closeCard();
   const list=$('cards');list.replaceChildren();
   const eligibleCategories=new Set(data.cases.filter(c=>!hidden.has(c.id)&&matchesFacets(c)).map(categoryOf));
   if(categories.has(filter)&&!eligibleCategories.has(filter))filter='all';
   const visible=data.cases.filter(matchesFilters).sort((a,b)=>
     Number(categoryOf(b)==='people-everyday-life')-Number(categoryOf(a)==='people-everyday-life'));
   $('galleryHeading').textContent=filter==='shortlist'?'Your shortlist':filter==='hidden'?'Hidden films':'Demos';
   $('caseCount').textContent=visible.length+(visible.length===1?' film':' films');
   $('savedCount').textContent=data.cases.filter(c=>saved.has(c.id)&&!hidden.has(c.id)).length;
   $('emptyPicks').hidden=visible.length>0;
   $('emptyPicks').textContent=filter==='shortlist'?'Save a film from the library to add it to your shortlist.':'No films match this view.';
   $('copyPicks').hidden=filter!=='shortlist'||visible.length===0;
   $('copyPicks').textContent='Copy shortlist';$('manualPicks').hidden=true;
   const gridForFilm = new Map();
   for(const [key,label] of showcaseCategories){
     const films=visible.filter(film=>showcaseCategoryOf(film)===key);
     if(!films.length)continue;
     const group=document.createElement('section');
     group.className='gallery-group';group.dataset.section=key;
     const heading=document.createElement('h3');
     heading.className='gallery-group-heading';heading.id='gallery-'+key;heading.textContent=label;
     group.setAttribute('aria-labelledby',heading.id);
     group.append(heading);list.append(group);
     const grid=document.createElement('div');grid.className='gallery-grid';
     group.append(grid);
     for(const film of films)gridForFilm.set(film.id,grid);
   }
   for(const c of visible){
     const format=orientation(c);
     const card=document.createElement('article');card.className='card';card.dataset.group=c.group;card.dataset.section=c.section;card.dataset.case=c.id;card.dataset.orientation=format;
     const ratio=c.inputSize[0]/c.inputSize[1];
     card.dataset.aspect=ratio;
     const tile=document.createElement('div');tile.className='poster';tile.style.setProperty('--cut','50%');
     tile.style.setProperty('--video-aspect',ratio);
     const a=document.createElement('span'),b=document.createElement('span');a.className='thumb-before';b.className='thumb-after';
     const url='url("'+file('thumb-full.jpg',c)+'")';a.style.backgroundImage=url;b.style.backgroundImage=url;
     const rail=document.createElement('span');rail.className='thumb-rail';rail.setAttribute('aria-hidden','true');
     const range=document.createElement('div');range.className='thumb-slider';range.tabIndex=0;range.setAttribute('role','slider');range.setAttribute('aria-valuemin','0');range.setAttribute('aria-valuemax','100');range.setAttribute('aria-valuenow','50');range.value=(positions.get(c.id)?.split??.5)*100;tile.style.setProperty('--cut',range.value+'%');range.setAttribute('aria-valuenow',range.value);
     range.setAttribute('aria-label',localized(c.title)+' · '+tx('slider'));
     revealInput(range,v=>tile.style.setProperty('--cut',(v*100)+'%'));
     const labels=document.createElement('span');labels.className='thumb-labels';
     const left=document.createElement('span'),right=document.createElement('span');left.textContent='Input';right.textContent='2K';labels.append(left,right);
     const open=event=>{
       const player=openCard(card,c);
       player.toggle();
       if(event.detail===0)card.querySelector('[data-control="play"]').focus({preventScroll:true});
     };
     const play=document.createElement('button');play.type='button';play.className='card-play';play.textContent='▶ '+durationText(c);play.setAttribute('aria-label',tx('play')+' · '+localized(c.title)+' · '+durationText(c));play.onclick=open;
     const save=document.createElement('button');save.type='button';save.className='card-save';save.dataset.case=c.id;saveState(save,c);
     save.onclick=()=>{saveFilm(c);const next=list.querySelector('.card-save[data-case="'+c.id+'"]');(next||$('shortlistNav')).focus({preventScroll:true});};
     const bounds=document.createElement('div');bounds.className='thumb-bounds';
     bounds.style.width='100%';bounds.style.height='100%';
     bounds.append(a,b,rail,range);tile.append(bounds,labels,play,save);
     const caption=document.createElement('button');caption.className='card-caption';caption.type='button';caption.onclick=open;
     caption.title=localized(c.title);
     const name=document.createElement('span');name.className='cardname';name.textContent=localized(c.title);
     caption.append(name);
     const tools=document.createElement('div');tools.className='card-tools';
     tools.append(filmLinks(c));
     if(visibility.canEdit){
       const change=document.createElement('button');change.type='button';change.className='visibility-action';
       change.textContent=hidden.has(c.id)?'Restore to gallery':'Remove from gallery';
       change.setAttribute('aria-label',change.textContent+' · '+localized(c.title));
       change.onclick=()=>changeVisibility(c,change);
       tools.append(change);
     }
     card.append(tile,caption);
     card.append(tools);gridForFilm.get(c.id).append(card);
   }
   for(const grid of list.querySelectorAll('.gallery-grid'))layoutGallery(grid);
   const filters=$('filters');filters.replaceChildren();
   const narrowed=filter!=='all'||$('frameFilter').value||$('sizeFilter').value;
   const groups=narrowed||visibility.canEdit?['all']:[];
   if(visibility.canEdit&&data.cases.some(c=>hidden.has(c.id)))groups.push('hidden');
   filters.closest('.gallery-tools').hidden=groups.length===0;
   for(const g of groups){
     const b=document.createElement('button');b.type='button';b.textContent=tx(g);b.setAttribute('aria-pressed',String(filter===g));
     b.onclick=()=>{readFacets(new URLSearchParams());chooseFilter(g);};filters.append(b);
   }
 }
 let galleryWidth=0;
 new ResizeObserver(([entry])=>{
   if(entry.contentRect.width===galleryWidth)return;
   galleryWidth=entry.contentRect.width;
   for(const grid of $('cards').querySelectorAll('.gallery-grid'))layoutGallery(grid);
 }).observe($('cards'));
 $('frameFilter').onchange=$('sizeFilter').onchange=()=>chooseFilter(filter);
 $('shortlistNav').onclick=e=>{e.preventDefault();readFacets(new URLSearchParams());chooseFilter('shortlist');$('collection').scrollIntoView();};
 $('copyPicks').onclick=async()=>{
   const selected=data.cases.filter(c=>saved.has(c.id)&&!hidden.has(c.id));
   const page=new URL(location.pathname,location.origin);
   const lines=selected.map(c=>{page.hash='case='+encodeURIComponent(c.id);return localized(c.title)+' — '+page.href;}).join('\n');
   try {await navigator.clipboard.writeText(lines);$('copyPicks').textContent='Copied';}
   catch {
     const box=$('manualPicks');box.hidden=false;box.value=lines;box.focus();box.select();
     if(document.execCommand('copy')){box.hidden=true;$('copyPicks').textContent='Copied';$('copyPicks').focus();}
     else $('copyPicks').textContent='Select and copy the links below';
   }
 };

 function route(){
   const params=new URLSearchParams(location.hash.slice(1));
   const group=params.get('group');
   readFacets(group&&!validFilter(group)?new URLSearchParams():params);
   filter=location.hash==='#shortlist'?'shortlist':validFilter(params.get('group'))?params.get('group'):'all';
   const film=data.cases.find(c=>c.id===params.get('case') && (!hidden.has(c.id)||filter==='hidden'));
   if(params.has('case')&&!film){
     history.replaceState(null,'',galleryHash(filter));
   }
   if(film && !matchesFilters(film)){filter=hidden.has(film.id)?'hidden':'all';readFacets(new URLSearchParams());}
   cards();
   if(film){
     const card=$('cards').querySelector('.card[data-case="'+film.id+'"]');
     openCard(card,film);
     card.scrollIntoView({block:'center',behavior:'instant'});
   }else if(location.hash==='#shortlist'||params.has('group')||params.has('frame')||params.has('input')){
     $('collection').scrollIntoView({behavior:'instant'});
   }
 }
 window.addEventListener('hashchange',route);
 document.addEventListener('keydown',e=>{
   if(e.key==='Escape')document.querySelector('.expanded')?.classList.remove('expanded');
 });
 document.addEventListener('visibilitychange',()=>{
   if(document.hidden)activeCard?.player.pause();
 });
 for (const card of document.querySelectorAll('[data-hero-case]')) {
   const film = data.cases.find(item=>item.id===card.dataset.heroCase);
   if (film) createHeroComparison(card,film);
 }
 route();
})();

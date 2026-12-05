(function(){
"use strict";
var D = window.PWM_DATA, C = D.classes, presentation = !!(D.meta && D.meta.presentation);
var $ = function(id){return document.getElementById(id);};
function esc(s){return String(s==null?'':s).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c];});}
function cap(s){s=String(s||'');return s.charAt(0).toUpperCase()+s.slice(1);}

/* ---------- clusters (top-level spheres), taken from the ontology's own modules ---------- */
var MODCOL = {ModuleParties:'#2dd4bf',ModuleCompliance:'#f87171',ModuleSuitability:'#fbbf24',ModuleMandates:'#10b981',ModuleAccounts:'#38bdf8',
  ModuleProducts:'#818cf8',ModuleInteractions:'#fb923c',ModuleBusiness:'#bef264',ModuleCore:'#fda4af',
  ModuleGovernance:'#c084fc',ModuleEvidence:'#e879f9',ModuleLifecycle:'#a78bfa',ModuleAgents:'#f472b6',ModuleTrust:'#f0abfc'};
var CLUSTERS = [
 {id:'parties',label:'Client & parties',mods:['ModuleParties'],blurb:'Who the bank serves and who acts for them: clients, relationship managers and coverage, trusts, foundations, beneficial owners and other connected parties.'},
 {id:'accounts',label:'Accounts & portfolios',mods:['ModuleAccounts'],blurb:'Where the assets sit: accounts and account holders, portfolios, holdings, positions and valuations.'},
 {id:'compliance',label:'KYC & financial crime',mods:['ModuleCompliance'],blurb:'Know-your-client and financial crime checks: due diligence, enhanced due diligence, risk rating, source of wealth and funds, screening and tax residency.'},
 {id:'suitability',label:'Suitability & investor profile',mods:['ModuleSuitability'],blurb:'What we know about the investor: classification, risk profile, knowledge and experience, financial situation, objectives and the suitability record.'},
 {id:'mandates',label:'Mandates & fees',mods:['ModuleMandates'],blurb:'The agreement that governs how a portfolio is run: advisory, discretionary, execution-only or custody-only, plus restrictions, model portfolios, benchmarks and fees.'},
 {id:'products',label:'Products & house view',mods:['ModuleProducts'],blurb:'What can be offered: products and their risk rating, target market, approved product list, offering documents, research and the house view.'},
 {id:'interactions',label:'Interactions & advice',mods:['ModuleInteractions'],blurb:'How the bank engages: client interactions, recommendations, final decisions, communications, complaints, vulnerability and consent.'},
 {id:'agent',label:'Agent governance',proposed:presentation,mods:['ModuleGovernance','ModuleAgents','ModuleEvidence','ModuleLifecycle','ModuleTrust'],
  blurb:(presentation?'A proposed agent governance ontology: how':'How')+' AI use cases, AI agents, their authority, the evidence they leave and the assurance around them are recorded, so AI used in the wealth business can be governed, explained and audited.',
  subs:[{m:'ModuleGovernance',label:'AI use cases & accountability'},{m:'ModuleAgents',label:'Agents, authority & fleets'},{m:'ModuleEvidence',label:'Evidence & information governance'},
        {m:'ModuleLifecycle',label:'Policy, review & lifecycle'},{m:'ModuleTrust',label:'Trust, resilience & assurance'}]},
 {id:'core',label:'Assessment pattern',mods:['ModuleCore'],blurb:'The shared core pattern: a dated, attributable evaluation that due diligence, suitability and risk records all build on.'},
 {id:'business',label:'Orders, costs & performance',mods:['ModuleBusiness'],blurb:'Running the business: orders, executions and allocations, best execution, costs and inducements, product approval, corporate actions, income, tax reporting, lending and performance.'}
];
CLUSTERS.forEach(function(c){c.color=MODCOL[c.mods[0]]; if(c.id==='agent') c.color='#e879f9';});
var SRC = ['FIBO','OMG Commons','W3C PROV-O','DPV','Defined locally'];
var SRCCOL = {'FIBO':'#fbbf24','OMG Commons':'#a78bfa','W3C PROV-O':'#38bdf8','DPV':'#f472b6','Defined locally':'#e2e8f0'};
var SRCNOTE = {'FIBO':'Financial Industry Business Ontology (EDM Council)','OMG Commons':'OMG Commons Ontology Library','W3C PROV-O':'W3C provenance ontology','DPV':'W3C Data Privacy Vocabulary','Defined locally':'Defined in this ontology, grounded in the cited regulation or practice'};
var modCluster = {}, modSub = {};
CLUSTERS.forEach(function(c){c.mods.forEach(function(m){modCluster[m]=c;}); (c.subs||[]).forEach(function(s){modSub[s.m]=s;});});
function isProposed(id){var c=C[id];return c && modCluster[c.module] && modCluster[c.module].proposed;}

/* ---------- indexes ---------- */
var subs = {}; Object.keys(C).forEach(function(k){(C[k].parents||[]).forEach(function(p){(subs[p]=subs[p]||[]).push(k);});});
var REL = {}; // id -> [{to, name, dir, origin}]
D.links.forEach(function(l){
  var o = l.example?'example':(l.shape?'shape':'ontology');
  (REL[l.s]=REL[l.s]||[]).push({to:l.t,name:l.name,dir:'out',origin:o,def:l.def});
  (REL[l.t]=REL[l.t]||[]).push({to:l.s,name:l.name,dir:'in',origin:o,def:l.def});
});
function modRoots(m){return Object.keys(C).filter(function(k){var c=C[k];return c.module===m && !(c.parents||[]).some(function(p){return C[p] && C[p].module===m;});})
  .sort(function(a,b){return (subs[b]||[]).length-(subs[a]||[]).length || (REL[b]||[]).length-(REL[a]||[]).length;});}
function modCount(m){return Object.keys(C).filter(function(k){return C[k].module===m;}).length;}
function clusterCount(c){return c.mods.reduce(function(a,m){return a+modCount(m);},0);}

/* ---------- graph model: keys ---------- */
function kind(key){return key==='hub'?'hub':key.slice(0,2)==='c:'?'cluster':key.slice(0,2)==='m:'?'sub':'class';}
function cid(key){return key.slice(2);}
function clusterOf(id){return CLUSTERS.filter(function(c){return c.id===id;})[0];}
function labelOf(key){var k=kind(key);if(k==='hub')return 'PWM';if(k==='cluster')return clusterOf(cid(key)).label;if(k==='sub')return modSub[cid(key)].label;return cap(C[cid(key)].label);}
function colourOf(key){var k=kind(key);if(k==='hub')return '#5eead4';if(k==='cluster')return clusterOf(cid(key)).color;if(k==='sub')return MODCOL[cid(key)];
  var c=C[cid(key)];return colourMode==='source'?SRCCOL[c.source]:MODCOL[c.module];}
/* children: tree children and connected (related) nodes */
function expandOf(key){
  var k=kind(key), ch=[], ln=[];
  if(k==='hub') ch=CLUSTERS.map(function(c){return 'c:'+c.id;});
  else if(k==='cluster'){var c=clusterOf(cid(key)); if(c.subs) ch=c.subs.map(function(s){return 'm:'+s.m;}); else c.mods.forEach(function(m){ch=ch.concat(modRoots(m).map(function(x){return 'k:'+x;}));});}
  else if(k==='sub') ch=modRoots(cid(key)).map(function(x){return 'k:'+x;});
  else {var id=cid(key); ch=(subs[id]||[]).map(function(x){return 'k:'+x;});
    var seen={}; ch.forEach(function(x){seen[x]=1;});
    (C[id].parents||[]).forEach(function(p){if(!seen['k:'+p]){seen['k:'+p]=1;ln.push({key:'k:'+p,name:'subclass of',dir:'out'});}});
    (REL[id]||[]).forEach(function(r){var kk='k:'+r.to; if(kk===key)return;
      if(!seen[kk]){seen[kk]=1;ln.push({key:kk,name:r.name,dir:r.dir});}
      else ln.push({key:kk,name:r.name,dir:r.dir,extra:true});});}
  return {children:ch,links:ln};
}

/* ---------- three.js scene ---------- */
var stage=$('stage'), W=innerWidth, H=innerHeight, renderer;
try{ renderer=new THREE.WebGLRenderer({antialias:true,alpha:false,powerPreference:'high-performance'}); }catch(e){ $('fallback').style.display='flex'; return; }
renderer.setPixelRatio(Math.min(devicePixelRatio,2)); renderer.setSize(W,H); renderer.setClearColor(0x040a18,1);
stage.appendChild(renderer.domElement);
var scene=new THREE.Scene(); scene.fog=new THREE.FogExp2(0x040a18,0.00042);
var camera=new THREE.PerspectiveCamera(50,W/H,1,20000); camera.position.set(0,140,880);
var controls=new THREE.OrbitControls(camera,renderer.domElement); controls.enableDamping=true; controls.dampingFactor=0.08; controls.rotateSpeed=0.6; controls.minDistance=60; controls.maxDistance=4000;
scene.add(new THREE.AmbientLight(0x6688aa,0.55));
var key1=new THREE.PointLight(0xffffff,1.1,0); key1.position.set(400,600,800); scene.add(key1);
var key2=new THREE.PointLight(0x2dd4bf,0.6,0); key2.position.set(-700,-300,-400); scene.add(key2);
var composer=null, bloom=null;
try{ if(THREE.EffectComposer && THREE.UnrealBloomPass){ composer=new THREE.EffectComposer(renderer); composer.addPass(new THREE.RenderPass(scene,camera));
  bloom=new THREE.UnrealBloomPass(new THREE.Vector2(W,H),0.6,0.5,0.3); composer.addPass(bloom);} }catch(e){composer=null;}

/* starfield */
(function(){var n=2600,g=new THREE.BufferGeometry(),p=new Float32Array(n*3),col=new Float32Array(n*3);
 for(var i=0;i<n;i++){var r=2500+Math.random()*4500,t=Math.random()*Math.PI*2,u=Math.acos(2*Math.random()-1);
  p[i*3]=r*Math.sin(u)*Math.cos(t);p[i*3+1]=r*Math.sin(u)*Math.sin(t);p[i*3+2]=r*Math.cos(u);
  var c=new THREE.Color().setHSL(0.48+Math.random()*0.2,0.5,0.55+Math.random()*0.35);col[i*3]=c.r;col[i*3+1]=c.g;col[i*3+2]=c.b;}
 g.setAttribute('position',new THREE.BufferAttribute(p,3));g.setAttribute('color',new THREE.BufferAttribute(col,3));
 scene.add(new THREE.Points(g,new THREE.PointsMaterial({size:5,vertexColors:true,transparent:true,opacity:.75,sizeAttenuation:true,fog:false})));})();

/* glow sprite texture */
var glowTex=(function(){var c=document.createElement('canvas');c.width=c.height=128;var x=c.getContext('2d');var g=x.createRadialGradient(64,64,0,64,64,64);
 g.addColorStop(0,'rgba(255,255,255,1)');g.addColorStop(.25,'rgba(255,255,255,.55)');g.addColorStop(.6,'rgba(255,255,255,.12)');g.addColorStop(1,'rgba(255,255,255,0)');
 x.fillStyle=g;x.fillRect(0,0,128,128);var t=new THREE.CanvasTexture(c);return t;})();
var sphGeo=new THREE.SphereGeometry(1,40,28), ringGeo=new THREE.TorusGeometry(1.5,0.045,8,72), hubWire=new THREE.IcosahedronGeometry(1.5,1);

/* ---------- node instances ---------- */
var inst={}; // key -> {key,group,mesh,halo,ring,label,pos(target),cur,from,t,scale,targetScale,opacity,targetOpacity,parentKey,dir,role}
var pickables=[];
var labelsEl=$('labels');
function baseSize(key,role){var k=kind(key);if(k==='hub')return 36;if(k==='cluster'){var c=clusterOf(cid(key));return Math.min(30,14+Math.sqrt(clusterCount(c))*1.5);}
  if(k==='sub')return Math.min(22,11+Math.sqrt(modCount(cid(key)))*1.4); return role==='link'?7:9.5;}
function makeInst(key,parentKey,startPos){
  var col=new THREE.Color(colourOf(key)), k=kind(key), grp=new THREE.Group();
  var mat=new THREE.MeshStandardMaterial({color:col,emissive:col,emissiveIntensity:k==='hub'?0.35:0.36,roughness:.35,metalness:.15,transparent:true,opacity:1});
  var mesh=new THREE.Mesh(sphGeo,mat); grp.add(mesh); mesh.userData.key=key;
  var halo=new THREE.Sprite(new THREE.SpriteMaterial({map:glowTex,color:col,transparent:true,opacity:.4,blending:THREE.AdditiveBlending,depthWrite:false}));
  halo.scale.set(3.6,3.6,1); grp.add(halo);
  var ring=null;
  if(k==='class'){ring=new THREE.Mesh(ringGeo,new THREE.MeshBasicMaterial({color:new THREE.Color(SRCCOL[C[cid(key)].source]),transparent:true,opacity:.9}));ring.rotation.x=Math.PI/2.4;grp.add(ring);}
  if(k==='hub'){var w=new THREE.Mesh(hubWire,new THREE.MeshBasicMaterial({color:0x7dd3fc,wireframe:true,transparent:true,opacity:.35}));grp.add(w);grp.userData.wire=w;}
  if(k==='cluster' && clusterOf(cid(key)).proposed){var w2=new THREE.Mesh(new THREE.IcosahedronGeometry(1.6,1),new THREE.MeshBasicMaterial({color:col,wireframe:true,transparent:true,opacity:.35}));grp.add(w2);grp.userData.wire=w2;}
  scene.add(grp); pickables.push(mesh);
  var lb=document.createElement('div'); lb.className='lbl k-'+k; lb.innerHTML=esc(labelOf(key))+(k==='cluster'&&clusterOf(cid(key)).proposed?'<span class="tag">proposed</span>':'')+(k==='class'&&isProposed(cid(key))&&false?'':'');
  labelsEl.appendChild(lb);
  var sp=startPos?startPos.clone():new THREE.Vector3();
  var o={key:key,group:grp,mesh:mesh,halo:halo,ring:ring,label:lb,pos:sp.clone(),from:sp.clone(),cur:sp.clone(),t:1,scale:0.01,targetScale:1,opacity:0,targetOpacity:1,parentKey:parentKey,dir:new THREE.Vector3(0,0,1),role:'child',size:baseSize(key,'child'),dying:false};
  grp.position.copy(sp); grp.scale.setScalar(0.01); inst[key]=o; return o;
}
function killInst(o){scene.remove(o.group);o.label.remove();pickables=pickables.filter(function(m){return m!==o.mesh;});o.mesh.material.dispose();o.halo.material.dispose();if(o.ring)o.ring.material.dispose();delete inst[o.key];}
function moveTo(o,p){o.from=o.cur.clone();o.pos=p.clone();o.t=0;}

/* edges */
var edges=[]; // {a,b,line,kind,name,lbl}
var edgeGroup=new THREE.Group(); scene.add(edgeGroup);
function clearEdges(){edges.forEach(function(e){edgeGroup.remove(e.line);e.line.geometry.dispose();e.line.material.dispose();if(e.lbl)e.lbl.remove();if(e.pulse){edgeGroup.remove(e.pulse);e.pulse.material.dispose();}});edges=[];}
function addEdge(a,b,kindE,name,focusEdge){
  var g=new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(),new THREE.Vector3()]);
  var col=kindE==='rel'?0x5eead4:0x7dd3fc;
  var m=new THREE.LineBasicMaterial({color:col,transparent:true,opacity:0,depthWrite:false});
  var line=new THREE.Line(g,m); edgeGroup.add(line);
  var e={a:a,b:b,line:line,kind:kindE,name:name,focus:focusEdge,op:0,targetOp:focusEdge?(kindE==='rel'?.55:.45):.14};
  if(focusEdge && name){var l=document.createElement('div');l.className='rel';l.textContent=name;labelsEl.appendChild(l);e.lbl=l;}
  if(focusEdge){var s=new THREE.Sprite(new THREE.SpriteMaterial({map:glowTex,color:kindE==='rel'?0x99f6e4:0xbae6fd,transparent:true,opacity:.9,blending:THREE.AdditiveBlending,depthWrite:false}));s.scale.set(7,7,1);edgeGroup.add(s);e.pulse=s;e.ph=Math.random();}
  edges.push(e);
}

/* ---------- layout helpers ---------- */
var GOLD=Math.PI*(3-Math.sqrt(5));
function fibSphere(n){var out=[];for(var i=0;i<n;i++){var y=1-(i+.5)/n*2,r=Math.sqrt(1-y*y),t=i*GOLD+0.9;out.push(new THREE.Vector3(Math.cos(t)*r*1.15,y*0.8,Math.sin(t)*r*0.5).normalize());}return out;}
function capPoints(dir,n,half){
  var out=[], up=Math.abs(dir.y)>.9?new THREE.Vector3(1,0,0):new THREE.Vector3(0,1,0);
  var u=new THREE.Vector3().crossVectors(dir,up).normalize(), v=new THREE.Vector3().crossVectors(dir,u).normalize();
  if(n===1){return [dir.clone()];}
  var cmin=Math.cos(half);
  for(var i=0;i<n;i++){var ct=1-(1-cmin)*(i+.5)/n, st=Math.sqrt(1-ct*ct), ph=i*GOLD;
    out.push(dir.clone().multiplyScalar(ct).add(u.clone().multiplyScalar(st*Math.cos(ph))).add(v.clone().multiplyScalar(st*Math.sin(ph))).normalize());}
  return out;
}
function fanPoints(out,n){
  var side=new THREE.Vector3().crossVectors(out,new THREE.Vector3(0,1,0));if(side.lengthSq()<1e-3)side.set(1,0,0);side.normalize();
  var upv=new THREE.Vector3().crossVectors(side,out).normalize(), half=Math.min(Math.PI*0.7,0.5+n*0.11), res=[];
  for(var j=0;j<n;j++){var a=n===1?0:-half+j*(2*half/(n-1)), jit=(j%3-1)*0.22;
    var d=out.clone().multiplyScalar(Math.cos(a)).add(upv.clone().multiplyScalar(Math.sin(a))).add(side.clone().multiplyScalar(jit)).normalize();
    d.userData=(n>16&&j%2)?1.3:1; res.push(d);}
  return res;}
var HUB_R=330;
function radiusFor(parentKey,n){var k=kind(parentKey);var base=k==='hub'?HUB_R:k==='cluster'?250:k==='sub'?230:200;return base*Math.max(1,Math.sqrt(n/12));}

/* ---------- view state ---------- */
var path=['hub'], selected='hub', colourMode='module';
var placed={}; // key -> {pos,dir,parent} remembered positions for path nodes
function rebuild(fly){
  var want={}; // key -> {parent, role, pos, dir, dim}
  var hubPos=new THREE.Vector3();
  want['hub']={parent:null,role:'path',pos:hubPos,dir:new THREE.Vector3(0,0,1),dim:false};
  var dirs=CLUSTERS.map(function(c,i){var a=Math.PI/2-i*2*Math.PI/CLUSTERS.length;return new THREE.Vector3(Math.cos(a)*1.25,Math.sin(a)*0.92,(i%2?-0.42:0.42)).normalize();});
  CLUSTERS.forEach(function(c,i){var k='c:'+c.id;want[k]={parent:'hub',role:'child',pos:dirs[i].clone().multiplyScalar(HUB_R),dir:dirs[i].clone(),dim:path.length>1&&path[1]!==k};});
  var last=path[path.length-1];
  for(var i=1;i<path.length;i++){
    var pk=path[i], pw=want[pk];
    if(!pw){ // reached through a relation; should already be placed by previous step
      continue; }
    pw.onPath=true; pw.dim=false; if(pw.role!=='link') pw.role='path';
    var ex=expandOf(pk), isLast=i===path.length-1, isPrev=i===path.length-2;
    if(!isLast && !isPrev){ // collapsed ancestor: only keep next path node
      var nk=path[i+1]; if(!want[nk]){var d1=pw.dir.clone();want[nk]={parent:pk,role:'path',pos:pw.pos.clone().add(d1.clone().multiplyScalar(radiusFor(pk,1))),dir:d1,dim:false};}
      if(placed[nk]&&want[nk].parent===pk){want[nk].pos=placed[nk].pos.clone();want[nk].dir=placed[nk].dir.clone();}
      continue; }
    var list=ex.children.map(function(k){return {key:k,role:'child',name:null};});
    var placeLinks=ex.links.filter(function(l){return !l.extra;});
    if(isLast) list=list.concat(placeLinks.map(function(l){return {key:l.key,role:'link',name:l.name,dir:l.dir};}));
    else list=list.concat(placeLinks.filter(function(l){return l.key===path[i+1];}).map(function(l){return {key:l.key,role:'link',name:l.name,dir:l.dir};}));
    list=list.filter(function(it){return !want[it.key] || it.key===path[i+1];});
    var n=list.length; if(!n) continue;
    var r=radiusFor(pk,n), half=Math.min(Math.PI*0.62,0.8+n*0.06);
    if(kind(pk)==='hub') continue;
    var outward=pw.pos.lengthSq()>1?pw.pos.clone().normalize().lerp(pw.dir.clone().normalize(),0.35).normalize():pw.dir.clone().normalize();
    var pts=fanPoints(outward,n);
    // order: children first near the axis, links outer
    list.forEach(function(it,j){
      if(want[it.key] && it.key!==path[i+1]) return;
      var d=pts[j], rr=(it.role==='link'?r*1.12:r)*(d.userData||1);
      var p=pw.pos.clone().add(d.clone().multiplyScalar(rr));
      if(placed[it.key] && placed[it.key].parent===pk){p=placed[it.key].pos.clone();d=placed[it.key].dir.clone();}
      want[it.key]={parent:pk,role:it.role,pos:p,dir:d,dim:!isLast,name:it.name,rdir:it.dir};
    });
  }
  if(kind(last)==='class'){(REL[cid(last)]||[]).forEach(function(r){var w=want['k:'+r.to];if(w&&w.dim){w.dim=false;w.related=true;}});
    (C[cid(last)].parents||[]).forEach(function(p){var w=want['k:'+p];if(w&&w.dim){w.dim=false;w.related=true;}});}
  // remember path placements
  path.forEach(function(k){if(want[k])placed[k]={pos:want[k].pos.clone(),dir:want[k].dir.clone(),parent:want[k].parent};});
  // reconcile instances
  Object.keys(inst).forEach(function(k){var o=inst[k];if(!want[k]){if(!o.dying){o.dying=true;var pp=inst[o.parentKey]&&!inst[o.parentKey].dying?inst[o.parentKey].pos:o.pos;moveTo(o,pp);o.targetScale=0.01;o.targetOpacity=0;}}});
  Object.keys(want).forEach(function(k){var w=want[k],o=inst[k];
    if(o&&o.dying){killInst(o);o=null;}
    if(!o){var sp=w.parent&&inst[w.parent]?inst[w.parent].cur:new THREE.Vector3();o=makeInst(k,w.parent,sp);}
    o.parentKey=w.parent;o.role=w.role;o.related=!!w.related;o.dir=w.dir.clone();o.name=w.name;
    if(!o.pos.equals(w.pos))moveTo(o,w.pos);
    var focus=k===last, onPath=path.indexOf(k)>=0;
    o.size=baseSize(k,w.role==='link'?'link':'child')*(focus?(kind(k)==='class'?1.35:1.1):1);
    if(w.related)o.size*=0.9; o.targetScale=o.size; o.targetOpacity=w.related?0.85:w.dim?(kind(k)==='cluster'&&path.length>2?0.1:0.18):(w.role==='link'?0.85:1);
    if(k==='hub'&&path.length>1){o.targetOpacity=0.3;o.targetScale=o.size*0.6;}
    o.label.className='lbl k-'+kind(k)+(focus?' focus':'')+(w.role==='link'?' link':'');
    o.labelOp=w.dim?(kind(k)==='cluster'?0.45:0):(1);
    if(kind(k)==='class' && path.length>2 && !onPath && w.dim) o.labelOp=0.35;
    o.mesh.material.emissiveIntensity=focus?0.55:(kind(k)==='hub'?0.35:0.36);
    if(k==='hub')o.labelOp=path.length>1?0.35:1;
  });
  // edges
  clearEdges();
  Object.keys(want).forEach(function(k){var w=want[k];if(!w.parent)return;
    var fe=w.parent===last || (k===last);
    addEdge(w.parent,k,w.role==='link'?'rel':'tree',w.role==='link'?w.name:null,fe && w.role==='link' || (fe&&kind(last)!=='hub'));});
  // extra relation edges among visible class nodes involving the focus node
  if(kind(last)==='class'){var id=cid(last);(REL[id]||[]).forEach(function(r){var k2='k:'+r.to;if(!want[k2])return;
    var a=want[k2],b=want[last];
    if(a.parent===last&&a.role==='link'&&a.name===r.name)return;
    if(b.parent===k2&&b.role==='link'&&b.name===r.name)return;
    addEdge(last,k2,'rel',r.name,true);});}
  renderCrumbs(); showPanel(selected); updateHint();
  if(fly!==false) flyToFocus();
}

/* ---------- camera fly ---------- */
var fly=null, panelW=0, hintDismissed=false;
function visibleRect(el){var s=getComputedStyle(el),r=el.getBoundingClientRect();return s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity)>0.05&&r.width&&r.height&&r.right>0&&r.left<W&&r.bottom>0&&r.top<H?r:null;}
function hubFit(nd){
  var top=12,bottom=H-12,header=visibleRect(document.querySelector('header'));
  if(header)top=Math.max(top,header.bottom+12);
  [$('hint'),$('legend')].forEach(function(el){var r=visibleRect(el);if(r)bottom=Math.min(bottom,r.top-12);});
  var left=12,right=W-panelW-12;if(bottom<=top+20)bottom=top+20;
  var m=camera.projectionMatrix.elements;
  var l=((left/W*2-1)+m[8])/m[0],rr=((right/W*2-1)+m[8])/m[0],b=((1-bottom/H*2)+m[9])/m[5],t=((1-top/H*2)+m[9])/m[5];
  var axisX=new THREE.Vector3().crossVectors(new THREE.Vector3(0,1,0),nd).normalize(),axisY=new THREE.Vector3().crossVectors(nd,axisX).normalize();
  var nodes=Object.keys(inst).map(function(k){return inst[k];}).filter(function(o){return !o.dying&&o.targetOpacity>0.05;});
  function bounds(d){var xl=-Infinity,xh=Infinity,yl=-Infinity,yh=Infinity;
    nodes.forEach(function(o){var x=o.pos.dot(axisX),y=o.pos.dot(axisY),depth=d-o.pos.dot(nd),r=o.size*1.05;
      xl=Math.max(xl,x+r-rr*(depth+(rr<0?r:-r)));xh=Math.min(xh,x-r-l*(depth+(l<0?-r:r)));
      yl=Math.max(yl,y+r-t*(depth+(t<0?r:-r)));yh=Math.min(yh,y-r-b*(depth+(b<0?-r:r)));});
    return {xl:xl,xh:xh,yl:yl,yh:yh};}
  var lo=400,hi=10000;for(var i=0;i<50;i++){var mid=(lo+hi)/2,q=bounds(mid);if(q.xl<=q.xh&&q.yl<=q.yh)hi=mid;else lo=mid;}
  var q=bounds(hi),target=axisX.multiplyScalar((q.xl+q.xh)/2).add(axisY.multiplyScalar((q.yl+q.yh)/2));return {distance:hi,target:target};
}
function flyToFocus(){
  var last=path[path.length-1], o=inst[last]; if(!o)return;
  var pts=[], k;
  for(k in inst){var w=inst[k];if(w.dying)continue;if(k===last||w.parentKey===last||w.related)pts.push(w.pos);}
  if(last==='hub'){pts=[];for(k in inst)if(!inst[k].dying)pts.push(inst[k].pos);}
  var c=new THREE.Vector3();pts.forEach(function(p){c.add(p);});c.divideScalar(pts.length||1);
  if(last!=='hub') c.lerp(o.pos,0.35);
  var r=0;pts.forEach(function(p){r=Math.max(r,p.distanceTo(c));});r=Math.max(r,150);
  var fov=camera.fov*Math.PI/180, aspect=(W-panelW)/H, hf=Math.min(fov/2,Math.atan(Math.tan(fov/2)*aspect)), fit=r/Math.sin(hf)*(last==='hub'?0.95:1.32);
  var curDir=camera.position.clone().sub(controls.target).normalize();
  var out=o.pos.lengthSq()>1?o.pos.clone().normalize():new THREE.Vector3(0,0,1);var side=new THREE.Vector3().crossVectors(out,new THREE.Vector3(0,1,0));if(side.lengthSq()<1e-3)side.set(1,0,0);side.normalize();
  if(side.dot(curDir)<0)side.negate();
  var nd=last==='hub'?new THREE.Vector3(0,0.16,1).normalize():out.clone().multiplyScalar(0.5).add(side.multiplyScalar(0.85)).add(new THREE.Vector3(0,0.22,0)).normalize();
  if(last==='hub'){var framed=hubFit(nd);fit=framed.distance;c.copy(framed.target);}
  fly={t:0,dur:1300,fromP:camera.position.clone(),fromT:controls.target.clone(),toP:c.clone().add(nd.multiplyScalar(fit)),toT:c.clone()};
}
function ease(t){return t<.5?4*t*t*t:1-Math.pow(-2*t+2,3)/2;}

/* ---------- panel ---------- */
var panel=$('panel'), pbody=$('pbody');
function narrow(){return innerWidth<=600;}
function desktopPanelWidth(){return (!narrow()&&panel.classList.contains('open'))?(panel.getBoundingClientRect().width||Math.min(440,W*0.4)):0;}
function setPanelOpen(open){panel.classList.toggle('open',open);panelW=desktopPanelWidth();applyViewOffset();}
function applyViewOffset(){if(panelW>0)camera.setViewOffset(W+panelW,H,panelW,0,W,H);else camera.clearViewOffset();camera.aspect=W/H;camera.updateProjectionMatrix();}
function srcBadges(cites){return (cites||[]).map(function(c){var loc=c.ref==='PWM-PRACTICE';return '<span class="sbadge'+(loc?' loc':'')+'" title="'+esc(c.title+(c.loc?': '+c.loc:''))+'">'+esc(refShort(c.ref))+'</span>';}).join('');}
var REFSHORT={'KOG-ROADMAP':'Kognita roadmap','KOG-CONTROLS':'Kognita regulations library','KOG-VOCAB':'Kognita vocabularies','KOG-PB-PACK':'Kognita private-banking pack','PWM-PRACTICE':'Defined locally','W3C-PROV-O':'W3C PROV-O','OMG-COMMONS':'OMG Commons','DCMI-TERMS':'Dublin Core','AM-FILING-CABINET':'Filing Cabinet talk','AM-GOVERNING-AGENTIC-AI':'Governing agentic AI (article)',
 'MAS-AIRG':'MAS AI risk guidelines','MAS-626':'MAS Notice 626','MAS-FAA-N16':'MAS FAA-N16','MAS-SFA04-N12':'MAS SFA 04-N12','MAS-FAIR-DEALING':'MAS Fair Dealing','EU-MIFID2':'MiFID II','EU-MIFID2-DR':'MiFID II Delegated Reg.',
 'EU-PRIIPS':'PRIIPs','EU-AI-ACT':'EU AI Act','EU-SUSTAINABILITY':'EU sustainability prefs','OECD-CRS':'OECD CRS','FATF':'FATF','IMDA-MGF-AGENTIC':'IMDA agentic AI framework','UK-FCA-COBS':'FCA COBS','UK-FCA-FG21-1':'FCA FG21/1',
 'US-REG-BI':'SEC Reg BI','US-REG-D':'SEC Reg D','HK-SFC-COC':'SFC Code of Conduct','HK-PI-RULES':'HK PI Rules','CH-FINSA':'Swiss FinSA','SG-SFA':'SG SFA','SG-BANKING-ACT':'SG Banking Act','EVOLVE':'EVOLVE',
 'ISO-4217':'ISO 4217','ISO-3166':'ISO 3166','ISO-6166':'ISO 6166 (ISIN)','ISO-10962':'ISO 10962 (CFI)','ISO-17442':'ISO 17442 (LEI)','ISO-22222':'ISO 22222','ISO-IEC-42001':'ISO/IEC 42001','ISO-IEC-22989':'ISO/IEC 22989','ISO-15489':'ISO 15489','FIBO':'FIBO'};
function refShort(r){return REFSHORT[r]||r;}
function goHref(key,inner){return '<a href="#'+esc(key)+'" data-go="'+esc(key)+'">'+inner+'</a>';}
function nodeLink(id,extra){var c=C[id];if(!c)return esc(id);return goHref('k:'+id,'<span class="dot" style="color:'+MODCOL[c.module]+';background:'+MODCOL[c.module]+'"></span>'+esc(cap(c.label))+(extra||''));}
function sourceMix(ids){var cnt={};ids.forEach(function(i){cnt[C[i].source]=(cnt[C[i].source]||0)+1;});
  return '<div class="bar">'+SRC.map(function(s){return cnt[s]?'<span title="'+s+': '+cnt[s]+'" style="flex:'+cnt[s]+';background:'+SRCCOL[s]+'"></span>':'';}).join('')+'</div><div class="muted">'+
  SRC.filter(function(s){return cnt[s];}).map(function(s){return '<span style="color:'+SRCCOL[s]+'">&#9679;</span> '+s+' '+cnt[s];}).join(' &nbsp; ')+'</div>';}
function showPanel(key){
  selected=key; var k=kind(key), h='';
  if(k==='hub'){
    var ids=Object.keys(C);
    h+='<div class="chips"><span class="chip">Draft '+esc(D.meta.version.replace(' (draft)',''))+'</span><span class="chip">Open ontology, CC BY-SA 4.0</span></div>';
    h+='<h2>Private Wealth Management Ontology</h2>';
    h+='<p class="def">A shared vocabulary for private banking and wealth management: clients and the parties around them, due diligence, suitability, mandates, accounts and holdings, products and research, client interactions and operations, '+(presentation?'with a proposed agent governance extension for AI.':'and the governance of AI (use cases, agents, delegated authority, evidence and assurance).')+'</p>';
    h+='<div class="statgrid"><div class="stat"><b>'+ids.length+'</b><span>classes</span></div><div class="stat"><b>'+D.meta.objprops+'</b><span>relationships defined</span></div><div class="stat"><b>'+CLUSTERS.length+'</b><span>areas</span></div></div>';
    h+='<h3>What it is built on</h3>'+sourceMix(ids);
    h+='<p class="muted" style="margin-top:10px">Every class is aligned to an established ontology where one exists (FIBO, OMG Commons, W3C PROV-O, DPV) and grounded in cited regulation, standards or practice. Codes use ISO 4217, ISO 3166, ISO 6166, ISO 10962 and ISO 17442.</p>';
    h+='<p><button class="btn" data-modal="1">See every source and the attributes it backs</button></p>';
    h+='<h3>Areas</h3><div class="rels">'+CLUSTERS.map(function(c){return goHref('c:'+c.id,'<span class="dot" style="color:'+c.color+';background:'+c.color+'"></span>'+esc(c.label)+(c.proposed?' (proposed)':'')+'<span class="ex">'+clusterCount(c)+' classes</span>');}).join('')+'</div>';
  } else if(k==='cluster'||k==='sub'){
    var c=k==='cluster'?clusterOf(cid(key)):null, mods=c?c.mods:[cid(key)];
    var ids2=Object.keys(C).filter(function(i){return mods.indexOf(C[i].module)>=0;});
    var col=colourOf(key);
    h+='<div class="chips"><span class="chip"><span class="dot" style="color:'+col+';background:'+col+'"></span>'+(k==='cluster'?'Area':'Module')+'</span>'+((c&&c.proposed)||(presentation&&k==='sub')?'<span class="chip prop">Agent governance (proposed)</span>':'')+'</div>';
    h+='<h2>'+esc(labelOf(key))+(c&&c.proposed?' (proposed)':'')+'</h2>';
    h+='<div class="alt">Ontology module'+(mods.length>1?'s':'')+': '+mods.map(function(m){return esc(D.modules[m].label);}).join('; ')+'</div>';
    h+='<p class="def">'+esc(c?c.blurb:'Part of the '+(presentation?'proposed ':'')+'agent governance ontology: '+D.modules[cid(key)].label.toLowerCase()+'.')+'</p>';
    h+='<h3>Sources behind these '+ids2.length+' classes</h3>'+sourceMix(ids2);
    if(c&&c.subs){h+='<h3>Modules</h3><div class="rels">'+c.subs.map(function(s){return goHref('m:'+s.m,'<span class="dot" style="color:'+MODCOL[s.m]+';background:'+MODCOL[s.m]+'"></span>'+esc(s.label)+'<span class="ex">'+modCount(s.m)+' classes</span>');}).join('')+'</div>';}
    h+='<h3>Classes</h3><div class="rels">'+ids2.sort(function(a,b){return C[a].label.localeCompare(C[b].label);}).map(function(i){return nodeLink(i,'<span class="ex">'+esc(C[i].source)+'</span>');}).join('')+'</div>';
  } else {
    var id=cid(key), n=C[id], col2=MODCOL[n.module], cl=modCluster[n.module];
    h+='<div class="chips"><span class="chip"><span class="dot" style="color:'+col2+';background:'+col2+'"></span>'+esc(cl.label)+'</span>'+(cl.proposed?'<span class="chip prop">Agent governance (proposed)</span>':'')+'<span class="chip mono" style="color:#9fb6d3">pwm:'+esc(id)+'</span></div>';
    h+='<h2>'+esc(cap(n.label))+'</h2>';
    if(n.alt&&n.alt.length)h+='<div class="alt">Also known as '+n.alt.map(esc).join(', ')+'</div>';
    if(n.def)h+='<p class="def">'+esc(n.def)+'</p>';
    if(n.note)h+='<p class="note">'+esc(n.note)+'</p>';
    h+='<h3>Source</h3><div class="src"><div class="fam"><span class="ring" style="color:'+SRCCOL[n.source]+'"></span>'+esc(n.source)+'<span class="muted" style="font-weight:400">'+esc(SRCNOTE[n.source])+'</span></div>';
    if(n.align.length)h+='<ul>'+n.align.map(function(a){return '<li>'+esc(cap(a.how))+' <code>'+esc(a.term)+'</code> <span class="muted">('+esc(a.family)+')</span></li>';}).join('')+'</ul>';
    else h+='<ul><li>No external class matches it closely, so it is defined here'+((n.parents||[]).length?' as a specialisation of '+n.parents.map(function(p){return '<code>pwm:'+esc(p)+'</code>';}).join(', '):'')+'.</li></ul>';
    if(n.cites.length)h+='<div style="margin-top:8px" class="muted">Grounded in:</div><ul>'+n.cites.map(function(c){return '<li><b>'+esc(refShort(c.ref))+'</b>'+(c.loc?': '+esc(c.loc):'')+'<br><span class="muted">'+esc(c.ref==='PWM-PRACTICE'?'Practitioner definition in this ontology':c.title)+'</span></li>';}).join('')+'</ul>';
    h+='</div>';
    var sc=subs[id]||[];
    if((n.parents||[]).length||sc.length){h+='<h3>Hierarchy</h3><div class="rels">'+(n.parents||[]).map(function(p){return nodeLink(p,'<span class="ex">parent</span>');}).join('')+sc.map(function(s){return nodeLink(s,'<span class="ex">subclass</span>');}).join('')+'</div>';}
    h+='<h3>Key attributes'+(n.attrs.length?' ('+n.attrs.length+')':'')+'</h3>';
    if(n.attrs.length){h+='<table class="attrs">'+n.attrs.slice().sort(function(a,b){return (b.cites.length>0)-(a.cites.length>0);}).map(function(a){return '<tr><td class="n">'+esc(cap(a.name))+(a.range?'<span class="r">'+esc(a.range)+'</span>':'')+'</td><td>'+(a.def?esc(a.def):'')+'<div>'+srcBadges(a.cites)+'</div></td></tr>';}).join('')+'</table>';}
    else {var sa=[];(subs[id]||[]).forEach(function(sid){C[sid].attrs.forEach(function(x){sa.push({a:x,c:sid});});});
      if(sa.length){h+='<div class="muted" style="margin-bottom:6px">None declared on this class itself. Its subclasses carry these:</div><table class="attrs">'+sa.slice(0,30).map(function(x){return '<tr><td class="n">'+esc(cap(x.a.name))+(x.a.range?'<span class="r">'+esc(x.a.range)+'</span>':'')+'</td><td><span class="muted">on '+esc(cap(C[x.c].label))+'</span>'+(x.a.def?'<br>'+esc(x.a.def):'')+'<div>'+srcBadges(x.a.cites)+'</div></td></tr>';}).join('')+'</table>';}
      else h+='<div class="muted">No attributes are declared on this class; it relies on its relationships and on what its parent classes define.</div>';}
    var rl=REL[id]||[];
    h+='<h3>Relationships'+(rl.length?' ('+rl.length+')':'')+'</h3>';
    if(rl.length){h+='<div class="rels">'+rl.map(function(r){var t=C[r.to];if(!t)return '';
      return goHref('k:'+r.to,'<span class="dot" style="color:'+MODCOL[t.module]+';background:'+MODCOL[t.module]+'"></span>'+(r.dir==='out'?'<span class="verb">'+esc(r.name)+' &rarr;</span> '+esc(cap(t.label)):esc(cap(t.label))+' <span class="verb">'+esc(r.name)+' &rarr; this</span>')+'<span class="ex">'+(r.origin==='ontology'?'':r.origin==='shape'?'validation rule':'worked example')+'</span>');}).join('')+'</div>';}
    else h+='<div class="muted">No direct relationships to other PWM classes.</div>';
  }
  pbody.innerHTML=h; setPanelOpen(true);
}
pbody.addEventListener('click',function(e){var a=e.target.closest('[data-go]');if(a){e.preventDefault();goTo(a.getAttribute('data-go'));return;}if(e.target.closest('[data-modal]'))openSources();});
$('bClose').onclick=function(){setPanelOpen(false);};

/* ---------- navigation ---------- */
function pathTo(key){
  var k=kind(key);if(k==='hub')return ['hub'];if(k==='cluster')return ['hub',key];
  if(k==='sub'){return ['hub','c:'+modCluster[cid(key)].id,key];}
  var id=cid(key), m=C[id].module, cl=modCluster[m], p=['hub','c:'+cl.id]; if(cl.subs)p.push('m:'+m);
  var chain=[id], cur=id, guard=0;
  while(guard++<20){var par=(C[cur].parents||[]).filter(function(x){return C[x]&&C[x].module===m;})[0];if(!par)break;chain.unshift(par);cur=par;}
  return p.concat(chain.map(function(x){return 'k:'+x;}));
}
function goTo(key){
  var last=path[path.length-1], i=path.indexOf(key);
  if(i>=0){path=path.slice(0,i+1);}
  else if(inst[key]&&!inst[key].dying&&inst[key].parentKey===last){path=path.concat([key]);}
  else if(inst[key]&&!inst[key].dying&&path.length>=2&&inst[key].parentKey===path[path.length-2]){path=path.slice(0,-1).concat([key]);}
  else if(kind(key)==='class'&&kind(last)==='class'&&(REL[cid(last)]||[]).some(function(r){return 'k:'+r.to===key;})){path=path.concat([key]);}
  else path=pathTo(key);
  selected=key; rebuild();
}
function back(){if(path.length>1){path=path.slice(0,-1);selected=path[path.length-1];rebuild();}}
function reset(){path=['hub'];selected='hub';placed={};rebuild();}
$('bBack').onclick=back;$('bReset').onclick=reset;
var spin=false;$('bSpin').onclick=function(){spin=!spin;controls.autoRotate=spin;controls.autoRotateSpeed=0.6;this.classList.toggle('on',spin);};
function renderCrumbs(){$('crumbs').innerHTML=path.map(function(k,i){return (i?'<span class="sep">&rsaquo;</span>':'')+'<button data-i="'+i+'" class="'+(i===path.length-1?'cur':'')+'">'+esc(labelOf(k))+'</button>';}).join('');}
$('crumbs').addEventListener('click',function(e){var b=e.target.closest('button');if(!b)return;var i=+b.getAttribute('data-i');path=path.slice(0,i+1);selected=path[i];rebuild();});
function updateHint(){if(path.length>1)hintDismissed=true;$('hint').style.opacity=hintDismissed?0:1;}
$('subtitle').textContent='Private wealth management ontology \u00b7 Draft '+D.meta.version.replace(' (draft)','')+' \u00b7 '+Object.keys(C).length+' classes \u00b7 '+D.links.length+' class-to-class links';

/* ---------- search ---------- */
var sIn=$('search'), sRes=$('results'), sAct=0, sList=[];
var SIDX=Object.keys(C).map(function(id){var c=C[id];return {key:'k:'+id,label:cap(c.label),hay:(c.label+' '+id+' '+(c.alt||[]).join(' ')).toLowerCase(),col:MODCOL[c.module],sub:modCluster[c.module].label};})
  .concat(CLUSTERS.map(function(c){return {key:'c:'+c.id,label:c.label+(c.proposed?' (proposed)':''),hay:(c.label+' '+c.mods.map(function(m){return D.modules[m].label;}).join(' ')).toLowerCase(),col:c.color,sub:'Area'};}));
var sHide=null;
function clearSearch(){sList=[];sAct=0;sRes.style.display='none';}
function doSearch(){var q=sIn.value.trim().toLowerCase();if(!q){clearSearch();return;}
  sList=SIDX.filter(function(x){return x.hay.indexOf(q)>=0;}).sort(function(a,b){return (a.label.toLowerCase().indexOf(q)===0?0:1)-(b.label.toLowerCase().indexOf(q)===0?0:1)||a.label.length-b.label.length;}).slice(0,14);
  sAct=0;sRes.innerHTML=sList.length?sList.map(function(x,i){return '<div data-k="'+x.key+'" class="'+(i===0?'act':'')+'"><span class="dot" style="color:'+x.col+';background:'+x.col+'"></span>'+esc(x.label)+'<small>'+esc(x.sub)+'</small></div>';}).join(''):'<div class="muted">No match</div>';
  sRes.style.display='block';}
sIn.addEventListener('input',doSearch);
sIn.addEventListener('keydown',function(e){if(e.key==='ArrowDown'||e.key==='ArrowUp'){sAct=Math.max(0,Math.min(sList.length-1,sAct+(e.key==='ArrowDown'?1:-1)));[].forEach.call(sRes.children,function(c,i){c.classList.toggle('act',i===sAct);});e.preventDefault();}
  else if(e.key==='Enter'){if(sRes.style.display!=='none'&&sList[sAct]&&sIn.value.trim())pick(sList[sAct].key);} else if(e.key==='Escape'){sIn.value='';clearSearch();sIn.blur();e.stopPropagation();}});
sRes.addEventListener('mousedown',function(e){var d=e.target.closest('[data-k]');if(d){e.preventDefault();pick(d.getAttribute('data-k'));}});
function pick(k){sIn.value='';clearSearch();sIn.blur();path=pathTo(k);selected=k;rebuild();}
sIn.addEventListener('blur',function(){clearTimeout(sHide);sHide=setTimeout(function(){sRes.style.display='none';},150);});
sIn.addEventListener('focus',function(){clearTimeout(sHide);sHide=null;});

/* ---------- sources overlay ---------- */
function refGroup(r){if(/^(ISO|W3C|DCMI|FIBO|OMG)/.test(r))return 0;if(/^(KOG-|PWM|EVOLVE|AM-)/.test(r))return 2;return 1;}
function openSources(){
  var idx=D.meta.sourceIndex, refs=D.meta.refs, h='<h2 id="sourcesTitle">What the ontology is built on</h2><div class="muted">Each class is aligned to an established ontology where one fits, and each class and attribute cites the regulation, standard or practice it comes from. Click a class to jump to it.</div>';
  h+='<h3>Aligned ontologies (class level)</h3><div class="grid">';
  ['FIBO','OMG Commons','W3C PROV-O','DPV'].forEach(function(f){var ids=Object.keys(C).filter(function(i){return C[i].align.some(function(a){return a.family===f;});});
    h+='<div class="card"><h5><span class="ring" style="display:inline-block;vertical-align:-1px;margin-right:6px;color:'+SRCCOL[f]+'"></span>'+esc(f)+' <span class="muted">('+ids.length+' classes)</span></h5><div class="t">'+esc(SRCNOTE[f])+'</div><div class="lst">'+
    ids.sort(function(a,b){return C[a].label.localeCompare(C[b].label);}).map(function(i){var a=C[i].align.filter(function(x){return x.family===f;})[0];return goHref('k:'+i,esc(cap(C[i].label)))+(f==='FIBO'||f==='DPV'?' <span class="mono" style="font-size:11px;color:#a8b8cc">'+esc(a.term)+'</span>':'');}).join(f==='FIBO'||f==='DPV'?'<br>':', ')+'</div></div>';});
  h+='</div>';
  var groups=['Standards and code lists','Regulation and supervisory guidance','Practice and published work'];
  [0,1,2].forEach(function(gi){
    var rs=Object.keys(idx).filter(function(r){return refGroup(r)===gi && refs[r];}).sort(function(a,b){return Object.keys(idx[b]).length-Object.keys(idx[a]).length;});
    if(!rs.length)return;
    h+='<h3>'+groups[gi]+'</h3><div class="grid">';
    rs.forEach(function(r){var e=idx[r], attrs=Object.keys(e).filter(function(a){return a!=='__class__';}), cls=e['__class__']||[];
      h+='<div class="card"><h5>'+esc(refShort(r))+'</h5><div class="t">'+esc(r==='PWM-PRACTICE'?'Practitioner definition in this ontology (defined locally)':refs[r])+'</div><div class="lst">';
      if(cls.length)h+='<b>Classes ('+cls.length+'):</b> '+clipList(cls,40,function(i){return goHref('k:'+i,esc(cap(C[i].label)));},', ')+'<br>';
      if(attrs.length)h+='<b>Attributes ('+attrs.length+'):</b> '+clipList(attrs,40,function(a){return esc(a)+' <span class="muted">on '+clipList(e[a],3,function(i){return goHref('k:'+i,esc(cap(C[i].label)));},', ')+'</span>';},'; ');
      h+='</div></div>';});
    h+='</div>';});
  $('mbody').innerHTML=h; setModalOpen(true); $('mClose').focus();
}
function clipList(items,limit,render,sep){
  if(!items.length)return '';
  if(items.length<=limit) return items.map(render).join(sep);
  return items.slice(0,limit).map(render).join(sep)+' <button type="button" class="more" data-expand="1">and '+(items.length-limit)+' more</button><span class="rest" hidden>'+sep+items.slice(limit).map(render).join(sep)+'</span>';
}
var modalOpener=null;
function setModalOpen(open){
  var m=$('modal');
  if(open){if(!m.classList.contains('open')) modalOpener=document.activeElement; m.classList.add('open'); m.setAttribute('aria-hidden','false');}
  else {m.classList.remove('open'); m.setAttribute('aria-hidden','true'); if(modalOpener&&modalOpener.focus){try{modalOpener.focus();}catch(err){}} modalOpener=null;}
}
function closeSources(){setModalOpen(false);}
$('bSources').onclick=openSources;$('mClose').onclick=function(){closeSources();};
$('modal').addEventListener('click',function(e){
  if(e.target.closest('[data-expand]')){var btn=e.target.closest('[data-expand]'),rest=btn.nextElementSibling;if(rest)rest.hidden=false;btn.remove();e.preventDefault();return;}
  var a=e.target.closest('[data-go]');if(a){e.preventDefault();setModalOpen(false);pick(a.getAttribute('data-go'));}else if(e.target===this)closeSources();
});
$('modal').addEventListener('keydown',function(e){
  if(!this.classList.contains('open'))return;
  if(e.key==='Escape'){closeSources();e.preventDefault();return;}
  if(e.key!=='Tab')return;
  var nodes=[].slice.call(this.querySelectorAll('a[href],button:not([disabled]),input,select,textarea,[tabindex]:not([tabindex="-1"])')).filter(function(el){return el.offsetParent!==null||el===document.activeElement;});
  if(!nodes.length)return;
  var first=nodes[0],last=nodes[nodes.length-1];
  if(e.shiftKey&&document.activeElement===first){last.focus();e.preventDefault();}
  else if(!e.shiftKey&&document.activeElement===last){first.focus();e.preventDefault();}
});

/* ---------- legend ---------- */
function renderLegend(){
  var h='<span class="seg"><button data-cm="module" class="'+(colourMode==='module'?'on':'')+'">Colour by area</button><button data-cm="source" class="'+(colourMode==='source'?'on':'')+'">Colour by source</button></span>'+
   '<span class="lab">Areas</span>'+
   CLUSTERS.map(function(c){return '<span class="it" data-go="c:'+c.id+'"><span class="dot" style="color:'+c.color+';background:'+c.color+'"></span>'+esc(c.label)+(c.proposed?' (proposed)':'')+'</span>';}).join('')+
   '<span class="lab gap">Ring = source</span>'+SRC.map(function(s){return '<span class="it" title="'+esc(SRCNOTE[s])+'"><span class="ring" style="color:'+SRCCOL[s]+'"></span>'+s+'</span>';}).join('');
  $('legendBody').innerHTML=h; placeHint();}
/* legend width: wide by default, draggable, remembered */
var LEG_KEY='pwmLegendWidth', legW=null;
try{var sv=parseFloat(localStorage.getItem(LEG_KEY));if(sv>0)legW=sv;}catch(err){}
function legMax(){return Math.max(320,innerWidth-Math.min(440,innerWidth*0.4)-24-28);}
function applyLegW(){if(narrow()){$('legend').style.width='';placeHint();return;}var w=legW==null?legMax():Math.max(320,Math.min(legMax(),legW));$('legend').style.width=w+'px';placeHint();}
function placeHint(){var l=$('legend'),h=$('hint');if(!l||!h)return;var r=l.getBoundingClientRect(),hw=h.offsetWidth,cx=innerWidth/2;
  var overlapX=r.right>cx-hw/2-10; h.style.bottom=(overlapX?(innerHeight-r.top)+10:24)+'px';}
(function(){var grip=$('legendGrip'),leg=$('legend'),startX=0,startW=0,drag=false;
  ['pointerdown','pointermove','pointerup','wheel','mousedown','dblclick'].forEach(function(ev){leg.addEventListener(ev,function(e){e.stopPropagation();},false);});
  grip.addEventListener('pointerdown',function(e){drag=true;startX=e.clientX;startW=leg.getBoundingClientRect().width;leg.classList.add('resizing');try{grip.setPointerCapture(e.pointerId);}catch(err){}e.preventDefault();e.stopPropagation();});
  grip.addEventListener('pointermove',function(e){if(!drag)return;legW=Math.max(320,Math.min(legMax(),startW+(e.clientX-startX)));applyLegW();e.stopPropagation();});
  function end(e){if(!drag)return;drag=false;leg.classList.remove('resizing');try{localStorage.setItem(LEG_KEY,String(Math.round(legW)));}catch(err){}}
  grip.addEventListener('pointerup',end);grip.addEventListener('pointercancel',end);
  grip.addEventListener('dblclick',function(){legW=null;try{localStorage.removeItem(LEG_KEY);}catch(err){}applyLegW();});
})();
$('legend').addEventListener('click',function(e){var b=e.target.closest('[data-cm]');if(b){colourMode=b.getAttribute('data-cm');renderLegend();recolour();return;}var g=e.target.closest('[data-go]');if(g){e.preventDefault();pick(g.getAttribute('data-go'));}});
function recolour(){Object.keys(inst).forEach(function(k){var c=new THREE.Color(colourOf(k));inst[k].mesh.material.color=c;inst[k].mesh.material.emissive=c.clone();inst[k].halo.material.color=c.clone();});}
$('legendToggle').onclick=function(){var open=$('legend').classList.toggle('mobile-open');this.setAttribute('aria-expanded',String(open));};
renderLegend();applyLegW();

/* ---------- picking ---------- */
var ray=new THREE.Raycaster(), mouse=new THREE.Vector2(), hover=null, tip=$('tip'), downAt=null;
function pickAt(x,y){mouse.x=x/W*2-1;mouse.y=-(y/H)*2+1;ray.setFromCamera(mouse,camera);
  var hits=ray.intersectObjects(pickables.filter(function(m){var o=inst[m.userData.key];return o&&!o.dying&&o.opacity>0.12;}),false);return hits.length?hits[0].object.userData.key:null;}
renderer.domElement.addEventListener('pointermove',function(e){var k=pickAt(e.clientX,e.clientY);hover=k;renderer.domElement.style.cursor=k?'pointer':'grab';
  if(k){var t='<b>'+esc(labelOf(k))+'</b>';if(kind(k)==='class'){var c=C[cid(k)];t+='<br><span style="color:'+SRCCOL[c.source]+'">'+esc(c.source)+'</span> &middot; '+esc(modCluster[c.module].label)+(c.def?'<br>'+esc(c.def.length>170?c.def.slice(0,168)+'...':c.def):'');}
    else if(kind(k)==='cluster'){var cc=clusterOf(cid(k));t+=(cc.proposed?' (proposed)':'')+'<br>'+clusterCount(cc)+' classes. Click to explode.';}
    else if(kind(k)==='sub')t+='<br>'+modCount(cid(k))+' classes';
    tip.innerHTML=t;tip.style.display='block';tip.style.left=Math.min(e.clientX+16,W-350)+'px';tip.style.top=(e.clientY+16)+'px';}
  else tip.style.display='none';});
renderer.domElement.addEventListener('pointerdown',function(e){hintDismissed=true;updateHint();downAt=[e.clientX,e.clientY];});
renderer.domElement.addEventListener('pointerup',function(e){if(!downAt)return;var d=Math.hypot(e.clientX-downAt[0],e.clientY-downAt[1]);downAt=null;if(d>5)return;
  var k=pickAt(e.clientX,e.clientY);if(k){if(k==='hub'){reset();return;}goTo(k);}});
renderer.domElement.addEventListener('pointercancel',function(){downAt=null;});
window.addEventListener('keydown',function(e){if(e.target===sIn)return;
  if(presenting){presentKey(e);return;}
  if(e.key==='p'||e.key==='P'){enterPresent();return;}
  if(e.key==='Escape'){if($('modal').classList.contains('open')){closeSources();return;}back();}
  else if(e.key==='r'||e.key==='R')reset(); else if(e.key==='/'){e.preventDefault();sIn.focus();}
  else if(e.key==='s'||e.key==='S'){if($('modal').classList.contains('open'))closeSources();else openSources();}
  else if(e.key==='a'||e.key==='A')$('bSpin').click(); else if(e.key==='Backspace')back();});
window.addEventListener('resize',function(){applyLegW();W=innerWidth;H=innerHeight;renderer.setSize(W,H);if(composer)composer.setSize(W,H);panelW=desktopPanelWidth();applyViewOffset();if(path.length===1)flyToFocus();});


/* ---------- present mode ---------- */
var presenting=false, autoFS=false, driftW=0, driftHoldUntil=0, driftT=Math.random()*100, cursorTimer=null, phintTimer=null;
function lastKey(){return path[path.length-1];}
function siblingsOf(){
  if(path.length<2) return CLUSTERS.map(function(c){return 'c:'+c.id;});
  var parent=path[path.length-2], ex=expandOf(parent), anc=path.slice(0,-1), seen={}, out=[];
  ex.children.concat(ex.links.map(function(l){return l.key;})).forEach(function(k){if(seen[k]||anc.indexOf(k)>=0)return;seen[k]=1;out.push(k);});
  return out;
}
function navPath(np){path=np;selected=np[np.length-1];rebuild();}
function presentMove(dir){
  if(path.length<2){var cl=CLUSTERS.map(function(c){return 'c:'+c.id;});navPath(['hub',dir>0?cl[0]:cl[cl.length-1]]);return;}
  var sib=siblingsOf(), i=sib.indexOf(lastKey());
  if(sib.length<2){nudge();return;}
  var j=((i<0?0:i+dir)%sib.length+sib.length)%sib.length;
  navPath(path.slice(0,-1).concat([sib[j]]));
}
function presentDown(){
  var ex=expandOf(lastKey()), anc=path, cand=ex.children.concat(ex.links.map(function(l){return l.key;})).filter(function(k){return anc.indexOf(k)<0;});
  if(!cand.length){nudge();return;}
  navPath(path.concat([cand[0]]));
}
function presentUp(){if(path.length>1)navPath(path.slice(0,-1));else nudge();}
function nudge(){var o=inst[lastKey()];if(o)o.nudge=1;}
function showPHint(){var h=$('phint');h.classList.add('show');clearTimeout(phintTimer);phintTimer=setTimeout(function(){h.classList.remove('show');},5000);}
function wakeCursor(){document.body.classList.remove('nocursor');clearTimeout(cursorTimer);if(presenting)cursorTimer=setTimeout(function(){document.body.classList.add('nocursor');},2500);}
window.addEventListener('mousemove',wakeCursor);
var autoFSPending=false;
function exitFS(){try{var x=document.exitFullscreen&&document.exitFullscreen();if(x&&x.catch)x.catch(function(){});}catch(err){}}
function toggleFS(){try{if(!document.fullscreenElement){var r=document.documentElement.requestFullscreen&&document.documentElement.requestFullscreen();if(r&&r.catch)r.catch(function(){});return !!r;}else exitFS();}catch(err){}return false;}
function requestAutoFS(){
  autoFSPending=true;
  try{
    var r=document.documentElement.requestFullscreen&&document.documentElement.requestFullscreen();
    if(r&&r.then){r.then(function(){autoFSPending=false; if(document.fullscreenElement){if(presenting)autoFS=true;else{exitFS();autoFS=false;}}}).catch(function(){autoFSPending=false;autoFS=false;});}
    else if(!r) autoFSPending=false;
  }catch(err){autoFSPending=false;}
}
function enterPresent(){
  if(presenting)return; presenting=true; document.body.classList.add('present');
  if(spin)$('bSpin').click();
  if($('modal').classList.contains('open'))closeSources(); sIn.blur(); $('results').style.display='none'; $('tip').style.display='none';
  autoFS=false; if(!document.fullscreenElement) requestAutoFS();
  showPanel(selected||lastKey()); flyToFocus(); showPHint(); wakeCursor(); driftW=0; driftHoldUntil=clock.elapsedTime+1.6;
}
function exitPresent(){
  if(!presenting)return; presenting=false; document.body.classList.remove('present','nocursor'); clearTimeout(cursorTimer);
  $('phint').classList.remove('show');
  if((autoFS||autoFSPending)&&document.fullscreenElement)exitFS(); autoFS=false;
}
document.addEventListener('fullscreenchange',function(){
  if(document.fullscreenElement){if(!presenting&&autoFSPending){exitFS();autoFSPending=false;autoFS=false;} else if(presenting&&autoFSPending){autoFSPending=false;autoFS=true;}}
  else if(presenting&&autoFS){autoFS=false;exitPresent();}
});
$('bPresent').onclick=function(){enterPresent();};
$('mobileExitPresent').onclick=exitPresent;
function presentKey(e){
  var k=e.key;
  if(k==='p'||k==='P'||k==='Escape'){exitPresent();e.preventDefault();return true;}
  if(e.repeat&&/Arrow/.test(k)){e.preventDefault();return true;}
  if(k==='ArrowRight'){presentMove(1);} else if(k==='ArrowLeft'){presentMove(-1);}
  else if(k==='ArrowDown'){presentDown();} else if(k==='ArrowUp'){presentUp();}
  else if(k==='f'||k==='F'){toggleFS();}
  else return true;
  e.preventDefault(); wakeCursor(); return true;
}
/* slow, smoothly varying drift around the focused area */
var driftAxis=new THREE.Vector3(), driftOff=new THREE.Vector3();
function drift(dt,now){
  if(!presenting){driftW=0;return;}
  if(fly||dragging){driftW=0;driftHoldUntil=now+0.9;return;}
  if(now<driftHoldUntil)return;
  driftW=Math.min(1,driftW+dt/1.8);
  driftT+=dt;
  var t=driftT;
  driftAxis.set(0.28*Math.sin(t*0.071)+0.12*Math.sin(t*0.19+1.3),1,0.28*Math.cos(t*0.053+0.7)+0.12*Math.sin(t*0.13)).normalize();
  var speed=(0.07+0.035*Math.sin(t*0.09+2.1))*(Math.sin(t*0.031)>-0.85?1:-1);
  driftOff.copy(camera.position).sub(controls.target).applyAxisAngle(driftAxis,speed*dt*driftW);
  var len=driftOff.length(), elev=driftOff.y/len;
  if(Math.abs(elev)>0.6) driftOff.y*=0.999;
  camera.position.copy(controls.target).add(driftOff);
}
var dragging=false;
renderer.domElement.addEventListener('pointerdown',function(){dragging=true;});
window.addEventListener('pointerup',function(){dragging=false;});
window.addEventListener('pointercancel',function(){dragging=false;downAt=null;});
/* ---------- animation loop ---------- */
var clock=new THREE.Clock(), tmp=new THREE.Vector3();
function lerp(a,b,t){return a+(b-a)*t;}
// Resolve projected labels against visible chrome and higher-priority labels each frame.
function layoutLabels(items){
  var pad=6, chrome=[], header=document.querySelector('header');
  [header,$('panel'),$('legend'),$('legendToggle')].forEach(function(el){
    if(!el)return;var style=getComputedStyle(el),r=el.getBoundingClientRect();
    if(style.display==='none'||style.visibility==='hidden'||Number(style.opacity)===0||!r.width||!r.height||r.right<=0||r.left>=W||r.bottom<=0||r.top>=H)return;
    chrome.push({left:r.left-pad,right:r.right+pad,top:r.top-pad,bottom:r.bottom+pad,header:el===header});
  });
  function hit(a,b){return a.left<b.right&&a.right>b.left&&a.top<b.bottom&&a.bottom>b.top;}
  var accepted=[];
  items.sort(function(a,b){return a.priority-b.priority;});
  items.forEach(function(item){
    var el=item.el, w=el.offsetWidth, h=el.offsetHeight;
    if(!w||!h||item.opacity<=0.01){el.style.opacity='0';return;}
    var x=Math.max(0,Math.min(W-w,item.x-w/2));
    var y=item.y-(item.center?h/2:h);
    var initial={left:x,right:x+w,top:y,bottom:y+h};
    if(chrome.some(function(r){return r.header&&hit(initial,r);}))y=item.y+item.below;
    y=Math.max(0,Math.min(H-h,y));
    var offsets=[0,-h-4,h+4,-2*(h+4),2*(h+4)];
    var found=false;
    for(var i=0;i<offsets.length;i++){
      var yy=Math.max(0,Math.min(H-h,y+offsets[i]));
      var box={left:x,right:x+w,top:yy,bottom:yy+h};
      if(!chrome.some(function(r){return hit(box,r);})&&!accepted.some(function(r){return hit(box,r);})){
        el.style.transform='translate('+Math.round(x)+'px,'+Math.round(yy)+'px)';
        el.style.opacity=item.opacity.toFixed(2);accepted.push(box);found=true;break;
      }
    }
    if(!found)el.style.opacity='0';
  });
}
function frame(){
  requestAnimationFrame(frame);
  var dt=Math.min(clock.getDelta(),0.05), now=clock.elapsedTime;
  if(fly){fly.t+=dt*1000/fly.dur;var t=ease(Math.min(1,fly.t));camera.position.lerpVectors(fly.fromP,fly.toP,t);controls.target.lerpVectors(fly.fromT,fly.toT,t);if(fly.t>=1)fly=null;}
  drift(dt,now);
  controls.update();
  var k, dead=[], labelItems=[];
  for(k in inst){var o=inst[k];
    if(o.t<1){o.t=Math.min(1,o.t+dt/0.95);var e=1-Math.pow(1-o.t,3);o.cur.lerpVectors(o.from,o.pos,e);} else o.cur.copy(o.pos);
    o.scale=lerp(o.scale,o.targetScale,Math.min(1,dt*7));o.opacity=lerp(o.opacity,o.targetOpacity,Math.min(1,dt*6));
    if(o.nudge){o.nudge=Math.max(0,o.nudge-dt*1.6);}
    var hv=(hover===k&&!presenting?1.18:1)*(1+0.18*Math.sin((o.nudge||0)*Math.PI*3)*(o.nudge||0)), br=kind(k)==='hub'?1+Math.sin(now*1.6)*0.04:1;
    o.group.position.copy(o.cur);o.group.scale.setScalar(Math.max(0.01,o.scale*hv*br));
    o.mesh.material.opacity=o.opacity;o.halo.material.opacity=o.opacity*(k===path[path.length-1]?0.95:0.5);if(o.ring)o.ring.material.opacity=o.opacity*0.95;
    if(o.ring)o.ring.rotation.z+=dt*0.4; if(o.group.userData.wire){o.group.userData.wire.rotation.y+=dt*0.25;o.group.userData.wire.rotation.x+=dt*0.1;}
    if(o.dying&&o.t>=1&&o.opacity<0.03)dead.push(o);
    // label
    tmp.copy(o.cur);tmp.y+=o.scale*1.25;tmp.project(camera);
    var lo=o.dying?0:(o.labelOp==null?1:o.labelOp)*Math.min(1,o.opacity*1.6);
    if(narrow()){var last=path[path.length-1];if(last==='hub'&&kind(k)!=='hub'&&kind(k)!=='cluster')lo=0;else if(last!=='hub'&&k!==last&&o.parentKey!==last&&!o.related)lo=0;}
    if(tmp.z>1||tmp.z<-1)lo=0;
    var sx=(tmp.x*.5+.5)*W, sy=(-tmp.y*.5+.5)*H;
    o.label.style.zIndex=String(Math.round((1-tmp.z)*10000));
    var priority=k===path[path.length-1]?0:({hub:1,cluster:2,sub:3,'class':4})[kind(k)];
    tmp.copy(o.cur);tmp.y-=o.scale*1.25;tmp.project(camera);
    var belowY=(-tmp.y*.5+.5)*H;
    labelItems.push({el:o.label,x:sx,y:sy,below:Math.max(4,belowY-sy+4),opacity:lo,priority:priority});
  }
  dead.forEach(killInst);
  edges.forEach(function(ed){var a=inst[ed.a],b=inst[ed.b];if(!a||!b){ed.line.visible=false;if(ed.lbl)ed.lbl.style.opacity=0;if(ed.pulse)ed.pulse.visible=false;return;}
    var pos=ed.line.geometry.attributes.position;pos.setXYZ(0,a.cur.x,a.cur.y,a.cur.z);pos.setXYZ(1,b.cur.x,b.cur.y,b.cur.z);pos.needsUpdate=true;ed.line.geometry.computeBoundingSphere();
    ed.op=lerp(ed.op,ed.targetOp*Math.min(a.opacity,b.opacity),Math.min(1,dt*5));ed.line.material.opacity=ed.op;
    if(ed.pulse){ed.ph=(ed.ph+dt*0.35)%1;ed.pulse.position.lerpVectors(a.cur,b.cur,ed.ph);ed.pulse.material.opacity=ed.op*1.4;}
    if(ed.lbl){tmp.lerpVectors(a.cur,b.cur,0.58).project(camera);var lx=(tmp.x*.5+.5)*W,ly=(-tmp.y*.5+.5)*H;
      labelItems.push({el:ed.lbl,x:lx,y:ly,center:true,below:4,priority:5,opacity:tmp.z>1||tmp.z<-1||(narrow()&&path[path.length-1]==='hub')?0:Math.min(1,ed.op*1.7)});}});
  layoutLabels(labelItems);
  if(composer)composer.render();else renderer.render(scene,camera);
}
/* start */
setPanelOpen(false);
rebuild(false);
showPanel('hub'); setPanelOpen(false);
flyToFocus();
frame();
window.PWM_EXPLORER={presenting:function(){return presenting;},goTo:goTo,pick:pick,back:back,reset:reset,path:function(){return path.slice();},inst:inst,camera:camera,
  sphereScreen:function(key){var o=inst[key];if(!o||o.dying||o.opacity<=0.05)return null;camera.updateMatrixWorld();var v=o.group.getWorldPosition(new THREE.Vector3()).applyMatrix4(camera.matrixWorldInverse),r=o.group.getWorldScale(new THREE.Vector3()).x,m=camera.projectionMatrix.elements,depth=-v.z;var x=(m[0]*v.x/depth-m[8]+1)*W/2,y=(1-(m[5]*v.y/depth-m[9]))*H/2;var rx=m[0]*r/(depth-r)*W/2,ry=m[5]*r/(depth-r)*H/2;return {left:x-rx,right:x+rx,top:y-ry,bottom:y+ry,x:x,y:y,r:Math.max(rx,ry)};},
  screenOf:function(key){var o=inst[key];if(!o)return null;var v=o.cur.clone().project(camera);return {x:(v.x*.5+.5)*W,y:(-v.y*.5+.5)*H};}};
})();

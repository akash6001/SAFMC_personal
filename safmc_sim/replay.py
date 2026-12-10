"""Self-contained HTML replay of one run (no external libraries)."""
from __future__ import annotations

import base64
import json

import numpy as np

from .dynamics import PHASE_NAMES


def _walls(ws):
    return [[round(w.x0, 2), round(w.y0, 2), round(w.x1, 2), round(w.y1, 2), round(w.t, 2), w.kind] for w in ws]


def build_payload(sim, results, title="SAFMC 2027 swarm run"):
    a = sim.arena
    kn = sim.truth_kn
    cov = np.packbits(kn.searched.astype(np.uint8).ravel())
    ev = []
    for (t, kind, i, data) in sim.events:
        if kind in ("detect", "landed", "report", "run_start"):
            ev.append([t, kind, i, data if not isinstance(data, np.ndarray) else data.tolist()])
    for (t, i, reason, pos, ph) in sim.swarm.crash_log:
        ev.append([t, "crash", i, reason])
    ev.sort(key=lambda e: e[0])
    return {
        "title": title,
        "W": a.W, "H": a.H, "y_band": a.y_band, "y_unknown": a.y_unknown, "x_known": a.x_known,
        "door": [round(a.door[0], 2), round(a.door[1], 2)],
        "walls": _walls(a.walls), "prior": _walls(a.prior_walls),
        "pillars": np.round(a.pillars, 2).tolist(),
        "zones": [[z[0], z[1], z[2], z[3], z[4]] for z in a.zones],
        "targets": [[t.id, t.type, round(t.x, 2), round(t.y, 2)] for t in a.targets],
        "roles": sim.roles, "group": sim.group.tolist(),
        "frames": sim.frames,
        "events": ev,
        "cov": {"nx": kn.nx, "ny": kn.ny, "res": kn.res, "ox": kn.ox, "oy": kn.oy,
                "bits": base64.b64encode(cov.tobytes()).decode()},
        "results": {k: v for k, v in results.items() if not isinstance(v, (dict, list))},
        "crashes": results.get("crash_reasons", {}),
        "config": {"strategy": sim.cfg.strategy.name, "loc": sim.cfg.loc.method, "comms": sim.cfg.comms.protocol,
                   "n": sim.N, "speed": sim.cfg.nav.speed, "alloc": sim.cfg.tasks.allocation},
        "phases": PHASE_NAMES,
    }


def write_html(sim, results, path, title="SAFMC 2027 swarm run"):
    payload = build_payload(sim, results, title)
    html = TEMPLATE.replace("__DATA__", json.dumps(payload, separators=(",", ":"))).replace("__TITLE__", title)
    with open(path, "w") as f:
        f.write(html)
    return path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<meta name="claude:search" content="Interactive replay of one simulated drone-swarm search-and-rescue mission on an 18 x 18 m indoor arena. Play or scrub the timeline to watch drones take off, search, find victim markers and land; toggle trails, goals, estimated-versus-true positions and searched floor. A score panel and event log sit beside the top-down map.">
<style>
:root{--bg:#f6f5f1;--panel:#fff;--ink:#22262b;--mute:#6b7178;--line:#dcd9d2;--acc:#1f6feb}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:14px 20px 6px}h1{font-size:18px;margin:0 0 2px}header p{margin:0;color:var(--mute);font-size:13px}
.wrap{display:grid;grid-template-columns:minmax(0,1fr) 330px;gap:14px;padding:10px 20px 20px}
@media(max-width:900px){.wrap{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px}
canvas{width:100%;height:auto;display:block;border-radius:6px;background:#fff}
.ctl{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:10px}
button,select{font:inherit;border:1px solid var(--line);background:#fff;border-radius:6px;padding:4px 10px;cursor:pointer}
button.on{background:var(--ink);color:#fff;border-color:var(--ink)}
input[type=range]{flex:1;min-width:160px}
.t{font-variant-numeric:tabular-nums;min-width:120px;color:var(--mute)}
.kv{display:grid;grid-template-columns:1fr auto;gap:2px 10px;font-size:13px}.kv b{font-variant-numeric:tabular-nums}
.score{font-size:30px;font-weight:700}.small{font-size:12px;color:var(--mute)}
#log{height:260px;overflow:auto;font-size:12px;font-family:ui-monospace,Menlo,monospace;border-top:1px solid var(--line);margin-top:8px;padding-top:6px}
#log div{padding:1px 0}.legend{display:flex;flex-wrap:wrap;gap:10px;font-size:12px;color:var(--mute);margin-top:8px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px;vertical-align:-1px}
h3{margin:12px 0 6px;font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:var(--mute)}
</style></head><body>
<header><h1 id="ttl"></h1><p id="sub"></p></header>
<div class="wrap">
 <div class="card">
  <canvas id="cv" width="900" height="900"></canvas>
  <div class="ctl">
   <button id="play">Play</button>
   <select id="spd"><option value="1">1x</option><option value="4">4x</option><option value="10" selected>10x</option><option value="30">30x</option></select>
   <input type="range" id="sl" min="0" value="0"><span class="t" id="tt"></span>
  </div>
  <div class="ctl">
   <button id="bEst" class="on">Estimate vs truth</button><button id="bTrail" class="on">Trails</button>
   <button id="bGoal">Goals</button><button id="bCov">Coverage (final)</button><button id="bPrior">Prior map</button>
  </div>
  <div class="legend">
   <span><span class="dot" style="background:#e07a1f"></span>explorer</span><span><span class="dot" style="background:#2f6fbf"></span>searcher</span>
   <span><span class="dot" style="background:#8a4fbf"></span>reporter</span><span>hollow = drone's own estimate</span>
   <span>&#9650; blue regular, red bonus &nbsp;&#9679; fire &nbsp;&#9632; comms</span>
  </div>
 </div>
 <div class="card">
  <div class="small">Mission score (booklet 3.4)</div><div class="score" id="score"></div>
  <div class="kv" id="kv"></div>
  <h3>Now</h3><div class="kv" id="now"></div>
  <h3>Events</h3><div id="log"></div>
 </div>
</div>
<script>
const D=__DATA__;
const cv=document.getElementById('cv'),cx=cv.getContext('2d');
const S=900/(D.W+0.6),O=0.3;function X(x){return (x+O)*S}function Y(y){return (D.H+O-y)*S}
document.getElementById('ttl').textContent=D.title;
const C=D.config;document.getElementById('sub').textContent=`${C.n} drones · strategy ${C.strategy} · localisation ${C.loc} · radio ${C.comms} · allocation ${C.alloc} · search speed ${C.speed} m/s`;
const R=D.results;document.getElementById('score').textContent=`${R.score} / ${R.max_possible}`;
const rows=[['Regular rescued',`${R.regular_rescued} / ${R.regular_total}`],['Bonus rescued',`${R.bonus_rescued} / ${R.bonus_total}`],
['Fires extinguished',`${R.fires_extinguished} / ${R.fires_total}`],['Comms link (x1.5)',R.comms_link?'yes':'no'],['Reporting points',R.report_points],
['Reported / true count',`${R.reported_count} / ${R.true_rescued}`],['Run time',`${R.run_time_s} s`],['Floor searched',`${Math.round(R.coverage*100)}% (unknown ${Math.round(R.coverage_unknown*100)}%)`],
['Crashed drones',R.crashed],['Mean localisation error',`${R.loc_err_mean_m} m`],['Beacon delivery',`${Math.round(R.comms_pdr_beacon*100)}%`]];
document.getElementById('kv').innerHTML=rows.map(r=>`<span>${r[0]}</span><b>${r[1]}</b>`).join('');
const F=D.frames,sl=document.getElementById('sl');sl.max=F.length-1;
let k=0,playing=false,opt={est:true,trail:true,goal:false,cov:false,prior:false};
const roleCol={explorer:'#e07a1f',searcher:'#2f6fbf',reporter:'#8a4fbf'};
const modeName=['wait','search','to task','approach','landing','landed','report','crashed','takeoff','hold','battery land','end land'];
const covBits=Uint8Array.from(atob(D.cov.bits),c=>c.charCodeAt(0));
function covAt(i,j){const n=i*D.cov.nx+j;return (covBits[n>>3]>>(7-(n&7)))&1}
function rect(x0,y0,x1,y1,f){cx.fillStyle=f;cx.fillRect(X(x0),Y(y1),(x1-x0)*S,(y1-y0)*S)}
function drawBase(){
 cx.clearRect(0,0,900,900);
 rect(0,0,D.W,D.y_band,'#dcefd0');rect(0,D.y_band,D.x_known,D.y_unknown,'#e3e3e0');rect(D.x_known,D.y_band,D.W,D.y_unknown,'#cfe0f3');rect(0,D.y_unknown,D.W,D.H,'#fff3cc');
 for(const z of D.zones){rect(z[1],z[2],z[3],z[4],'#e8f1fb');cx.strokeStyle='#5b86bd';cx.strokeRect(X(z[1]),Y(z[4]),(z[3]-z[1])*S,(z[4]-z[2])*S);
  cx.fillStyle='#3d5f8a';cx.font='bold 13px system-ui';cx.textAlign='center';cx.fillText(z[0],X((z[1]+z[3])/2),Y((z[2]+z[4])/2)+4)}
 if(opt.cov){cx.fillStyle='rgba(46,160,67,0.28)';for(let i=0;i<D.cov.ny;i++)for(let j=0;j<D.cov.nx;j++)if(covAt(i,j)){const x=D.cov.ox+j*D.cov.res,y=D.cov.oy+i*D.cov.res;cx.fillRect(X(x),Y(y+D.cov.res),D.cov.res*S+0.5,D.cov.res*S+0.5)}}
 if(opt.prior){cx.setLineDash([5,4]);cx.strokeStyle='#d0563b';cx.lineWidth=1.2;for(const w of D.prior){if(w[5]==='net')continue;cx.beginPath();cx.moveTo(X(w[0]),Y(w[1]));cx.lineTo(X(w[2]),Y(w[3]));cx.stroke()}cx.setLineDash([])}
 cx.strokeStyle='#9aa0a6';cx.lineWidth=1;cx.strokeRect(X(0),Y(D.H),D.W*S,D.H*S);
 for(const w of D.walls){cx.strokeStyle=w[5]==='perimeter'?'#e8742c':'#1d1d1f';cx.lineWidth=Math.max(3,w[4]*S);cx.beginPath();cx.moveTo(X(w[0]),Y(w[1]));cx.lineTo(X(w[2]),Y(w[3]));cx.stroke()}
 for(const p of D.pillars){cx.fillStyle='rgba(120,120,120,.35)';cx.beginPath();cx.arc(X(p[0]),Y(p[1]),p[3]*S,0,7);cx.fill();cx.fillStyle='#333';cx.beginPath();cx.arc(X(p[0]),Y(p[1]),p[2]*S,0,7);cx.fill()}
}
function drawTargets(t){
 const found=new Set(),rescued=new Set();
 for(const e of D.events){if(e[0]>t)break;if(e[1]==='detect')found.add(e[3]);if(e[1]==='landed'&&e[3])for(const q of e[3])rescued.add(q)}
 for(const g of D.targets){const [id,tp,x,y]=g;const xx=X(x),yy=Y(y);cx.lineWidth=1.5;
  if(tp==='fire'){cx.strokeStyle='rgba(230,120,40,.5)';cx.setLineDash([3,3]);cx.beginPath();cx.arc(xx,yy,2.5*S,0,7);cx.stroke();cx.setLineDash([])}
  cx.fillStyle={regular:'#2a9df4',bonus:'#e63946',fire:'#f4a261',comms:'#2a9d8f'}[tp];cx.strokeStyle='#111';cx.beginPath();
  if(tp==='regular'||tp==='bonus'){cx.moveTo(xx,yy-9);cx.lineTo(xx+8,yy+6);cx.lineTo(xx-8,yy+6);cx.closePath()}else if(tp==='fire'){cx.arc(xx,yy,7,0,7)}else{cx.rect(xx-6,yy-6,12,12)}
  cx.globalAlpha=found.has(id)?1:0.35;cx.fill();cx.stroke();cx.globalAlpha=1;
  if(rescued.has(id)){cx.strokeStyle='#2ea043';cx.lineWidth=2.5;cx.beginPath();cx.arc(xx,yy,12,0,7);cx.stroke()}
 }
 return {found:found.size,rescued:rescued.size}
}
function draw(){
 drawBase();const f=F[k];const t=f.t;const st=drawTargets(t);
 if(opt.trail){const k0=Math.max(0,k-80);for(let i=0;i<f.p.length;i++){cx.strokeStyle=(roleCol[D.roles[i]]||'#555')+'66';cx.lineWidth=1.5;cx.beginPath();for(let q=k0;q<=k;q++){const p=F[q].p[i];if(F[q].ph[i]===0)continue;q===k0?cx.moveTo(X(p[0]),Y(p[1])):cx.lineTo(X(p[0]),Y(p[1]))}cx.stroke()}}
 let air=0,landed=0,crashed=0;
 for(let i=0;i<f.p.length;i++){const p=f.p[i],e=f.e[i],ph=f.ph[i],col=roleCol[D.roles[i]]||'#555';
  if(ph===1||ph===2||ph===3)air++;if(ph===4)landed++;if(ph===5)crashed++;
  if(opt.goal&&f.g[i]&&ph===2){cx.strokeStyle='rgba(0,0,0,.18)';cx.setLineDash([2,3]);cx.beginPath();cx.moveTo(X(e[0]),Y(e[1]));cx.lineTo(X(f.g[i][0]),Y(f.g[i][1]));cx.stroke();cx.setLineDash([])}
  if(opt.est&&ph!==0){cx.strokeStyle=col;cx.lineWidth=1;cx.beginPath();cx.moveTo(X(p[0]),Y(p[1]));cx.lineTo(X(e[0]),Y(e[1]));cx.stroke();cx.beginPath();cx.arc(X(e[0]),Y(e[1]),0.13*S,0,7);cx.stroke()}
  cx.fillStyle=ph===5?'#000':col;cx.globalAlpha=ph===0?0.4:(ph===4?0.55:1);cx.beginPath();cx.arc(X(p[0]),Y(p[1]),0.13*S,0,7);cx.fill();cx.globalAlpha=1;
  if(ph===5){cx.strokeStyle='#e00';cx.lineWidth=2;const r=6;cx.beginPath();cx.moveTo(X(p[0])-r,Y(p[1])-r);cx.lineTo(X(p[0])+r,Y(p[1])+r);cx.moveTo(X(p[0])+r,Y(p[1])-r);cx.lineTo(X(p[0])-r,Y(p[1])+r);cx.stroke()}
  else if(ph!==4&&ph!==0){const y=f.y[i];cx.strokeStyle='#fff';cx.lineWidth=2;cx.beginPath();cx.moveTo(X(p[0]),Y(p[1]));cx.lineTo(X(p[0]+0.2*Math.cos(y)),Y(p[1]+0.2*Math.sin(y)));cx.stroke()}
 }
 document.getElementById('tt').textContent=`t = ${t.toFixed(1)} s`;sl.value=k;
 document.getElementById('now').innerHTML=[['Airborne',air],['Landed',landed],['Crashed',crashed],['Targets found',st.found],['Targets covered (claimed)',st.rescued]].map(r=>`<span>${r[0]}</span><b>${r[1]}</b>`).join('');
 const lg=D.events.filter(e=>e[0]<=t).slice(-60).map(e=>{const nm=e[1]==='detect'?`drone ${e[2]} found ${D.targets[e[3]][1]} #${e[3]}`:e[1]==='landed'?`drone ${e[2]} landed${e[3]&&e[3].length?' covering '+e[3].map(q=>D.targets[q][1]+' #'+q).join(', '):''}`:e[1]==='crash'?`<span style="color:#c00">drone ${e[2]} crashed: ${e[3]}</span>`:e[1]==='report'?`drone ${e[2]} reports ${e[3][0]} rescued`:'run started';return `<div>${e[0].toFixed(1)}s ${nm}</div>`});
 const L=document.getElementById('log');L.innerHTML=lg.join('');L.scrollTop=L.scrollHeight;
}
let last=null;function loop(ts){if(playing){if(last!==null){const dt=(ts-last)/1000*parseFloat(document.getElementById('spd').value);const fr=F.length>1?(F[1].t-F[0].t):0.25;acc+=dt/fr;const n=Math.floor(acc);if(n>0){acc-=n;k=Math.min(F.length-1,k+n);draw();if(k>=F.length-1){playing=false;btn.textContent='Play'}}}last=ts}else last=null;requestAnimationFrame(loop)}
let acc=0;const btn=document.getElementById('play');btn.onclick=()=>{playing=!playing;btn.textContent=playing?'Pause':'Play';if(k>=F.length-1)k=0};
sl.oninput=()=>{k=parseInt(sl.value);draw()};
for(const [id,key] of [['bEst','est'],['bTrail','trail'],['bGoal','goal'],['bCov','cov'],['bPrior','prior']]){const b=document.getElementById(id);b.onclick=()=>{opt[key]=!opt[key];b.classList.toggle('on',opt[key]);draw()}}
draw();requestAnimationFrame(loop);
</script></body></html>
"""

"""Render a network-free experiment explorer from measured results."""

import json
from pathlib import Path

root = Path("results")


def load(name):
    return json.loads((root / (name + ".json")).read_text())


data = {k: load(k) for k in ("robust", "paired", "bgl", "drift")}
html = """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Relay · Routing experiments</title>
<style>
body{background:#0c1922;color:#eff7fb;font:16px/1.55 system-ui;margin:auto;max-width:930px;padding:4vw}
header,small{color:#75e1c6;font:600 13px monospace;letter-spacing:.09em}
h1{font-size:clamp(32px,5vw,56px);line-height:1.1;margin:25px 0}
p{color:#b9ced7;max-width:70ch}
section{border-top:1px solid #36515d;padding:16px 0;margin-top:24px}
select{color:white;background:#1a3543;padding:10px;border:1px solid #547885;border-radius:6px;font:inherit;max-width:100%}
.row{margin:19px 0}.track{background:#223a47;height:12px;margin:6px 0;border-radius:4px}
.track div{height:100%;background:#72dbc1;border-radius:4px}
.row:first-child .track div{background:#91b6ff}.row:last-child .track div{background:#e8b778}
strong{color:#fff}label{display:inline-block;margin:0 14px 12px 0}
</style>
<header>RELAY &nbsp; / &nbsp; OFFLINE RESEARCH</header>
<h1>When does routing help?</h1>
<p>Compare two trained policies against the best fixed subset chosen after evaluation. Each setting averages three seeds of 20,000 simulated cases. The budget is three cost units.</p>
<section><label>Failure pattern<br><select id=domain><option value=iid>Familiar</option><option value=known_shift>Known shift</option><option value=reverse>Unseen direction</option></select></label>
<label>Review below<br><select id=t><option>0.5</option><option>0.7</option><option selected>0.8</option><option>0.9</option><option>0.95</option></select></label>
<div id=bars></div><p>Bars show accuracy before review. Coverage is the fraction retained after confidence and missing-data checks. Risk is the error fraction among retained cases.</p>
<p id=drift></p></section>
<section><small>LANGGRAPH · RULES MODE</small><h2 id=paired></h2><p id=timing></p></section>
<section><small>REAL LOGS · LOGHUB BGL</small><h2 id=bgl></h2><p id=errors></p><p>Blue Gene/L alert labels measure alert detection only. See the report for attribution and split details.</p></section>
<script>
const d=DATA_PLACEHOLDER, $=id=>document.getElementById(id),pct=x=>x==null?'undefined':(100*x+1e-10).toFixed(2)+'%',avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
function draw(){
 const k=$('domain').value,t=$('t').value,rows=Object.entries(d.robust).filter(([key])=>key.startsWith(k+'-')).map(([,v])=>v.policies);
 const acc=m=>avg(rows.map(r=>r[m].accuracy)),best=Object.keys(rows[0]).filter(m=>m.startsWith('fixed')).sort((a,b)=>acc(b)-acc(a))[0];
 $('bars').replaceChildren();
 for(const [m,label] of [['nominal','Original training'],['mixed','Mixed training'],[best,'Best fixed subset · '+best.slice(6)]]){
 const a=acc(m),v=rows.map(r=>r[m].selective[t]),n=avg(v.map(x=>x.coverage)),risk=n?avg(v.map(x=>x.errors))/(20000*n):null;
 const e=document.createElement('div');e.className='row';e.innerHTML='<strong>'+label+' · '+pct(a)+'</strong><div class=track><div style="width:'+100*a+'%"></div></div>Cost '+avg(rows.map(r=>r[m].cost)).toFixed(2)+' · coverage '+pct(n)+' · risk '+pct(risk);$('bars').append(e)
 }
 $('drift').textContent='Separate drift experiment · '+d.drift.domains[k].batches_flagged+' of 100 batches flagged for full review. This guard is excluded from the bars.'
}
$('domain').onchange=$('t').onchange=draw;draw();
const p=d.paired,b=d.bgl.all;
$('paired').textContent=p.probes[0]+' → '+p.probes[1]+' specialist calls';
$('timing').textContent=p.mismatches+' mismatches across '+p.pairs+' paired inputs. Median latency changed from '+p.ms[0][50].toFixed(2)+' to '+p.ms[1][50].toFixed(2)+' ms. Empty memory, no network calls.';
$('bgl').textContent=b.cascade.text_calls+' text calls across '+b.cascade.n+' records';
$('errors').textContent='The cascade and full text classifier each missed '+b.cascade.tn_fp_fn_tp[2]+' of '+b.cascade.alerts+' alerts. The FATAL rule caught all alerts with '+b.fatal_rule.tn_fp_fn_tp[1]+' false positives.';
</script></html>"""
(root / "explorer.html").write_text(
    html.replace("DATA_PLACEHOLDER", json.dumps(data).replace("<", "\\u003c"))
)

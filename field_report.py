"""Standalone dashboard. Inputs are checked-in aggregate benchmark outputs."""

import json
from pathlib import Path

root = Path("results")
real = json.loads((root / "rca.json").read_text())["summary"]
checks = json.loads((root / "controls.json").read_text())["summary"]
checks["scan"] = json.loads((root / "blind.json").read_text())["summary"]["all"]
review = json.loads((root / "review.json").read_text())["summary"]["all"]
sim = json.loads((root / "averaging.json").read_text())
for row in sim.values():
    for m in row.values():
        del m["stream_accuracy"]
html = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Relay / Incident research</title>
<style>
*{box-sizing:border-box}body{font:16px/1.55 system-ui;margin:0;color:#15283a;background:#f3f4ef}
main{max-width:1080px;margin:auto;padding:30px 4vw 55px}header,small{font:bold 12px monospace;letter-spacing:.12em;color:#136857}header{display:flex;justify-content:space-between;border-bottom:1px solid #a8b3b1;padding:12px 0}
h1{font-size:clamp(36px,5.5vw,66px);letter-spacing:-.05em;line-height:1.04;margin:36px 0 16px}h2{font-size:26px;letter-spacing:-.04em;line-height:1.2;margin:12px 0}
p{max-width:74ch;color:#425661}section{margin:24px 0;background:white;border:1px solid #dce3de;padding:clamp(15px,3vw,36px);border-radius:16px}
.controls{display:flex;flex-wrap:wrap;gap:12px;margin:20px 0}select{font:inherit;font-weight:600;background:#ecf3f0;padding:9px;border:1px solid #b4c8be;max-width:100%;color:#163b33;border-radius:8px}
.track{height:14px;background:#e8edeb;border-radius:6px;margin:6px 0 18px}.fill{background:#688197;height:100%;border-radius:6px}.primary{background:#008061}
.line{display:flex;justify-content:space-between;gap:8px;font-size:15px}.note{font-size:14px;color:#526774}strong{font-variant-numeric:tabular-nums}aside{padding:14px;background:#eff7f4;border-left:4px solid #07836c}
</style><main><header><span>RELAY / 03</span><span>OFFLINE REPLAY</span></header>
<h1>Investigating changing systems</h1>
<p>Two separate tests explore how Relay ranks services in recorded faults and adapts to changing dependencies in simulation.</p>
<section><small>01 · RCAEVAL / INJECTED FAULTS</small><h2>Which service failed?</h2>
<p>Train on two applications and rank the services in the third. Only the injection time and metric values are supplied at inference. Each chart includes only out-of-application predictions.</p>
<div class=controls><select aria-label="Application or suite" id=app><option value=all>All applications</option><option value=ob>Online Boutique</option><option value=ss>Sock Shop</option><option value=tt>Train Ticket</option><option>RE1</option><option>RE2</option><option>RE3</option></select>
<select id=metric aria-label="Ranking measure"><option value=top1>Top 1</option><option value=top3>Top 3</option><option value=mrr>Mean reciprocal rank</option></select></div>
<div id=real></div><aside id=rn></aside><p class=note>Every observed service prefix is a candidate. Ties share credit. A missing target scores zero. Models use five minutes before and three minutes from the known injection. These are testbed incidents, not production outages.</p></section>
<section><small>02 · RCAEVAL / STRESS TESTS</small><h2>What if the time is wrong?</h2>
<p>All 735 cases. The retrospective scan sees the entire incident but no supplied injection time. The pre-event control checks whether the ranking persists before a fault occurs.</p>
<div id=checks></div><p class=note>The withheld-fault run excludes both the application and the exact fault code from training. The controls above report top-1 accuracy.</p>
<h2>How much would a person review?</h2><div class=controls><select id=rule aria-label="Escalation rule"><option value=all>No escalation</option><option value=agreement>Two methods agree</option><option value=triple>Three methods agree</option><option value=margin_0.1>Margin ≥ 0.10</option><option value=margin_0.25>Margin ≥ 0.25</option><option value=margin_0.5>Margin ≥ 0.50</option></select></div>
<aside id=reviews></aside><p class=note>Retrospective only. The margin is a difference in ranking scores. Agreement can still be wrong, and a human review does not guarantee correction.</p></section>
<section><small>03 · SYNTHETIC / 640,000 EVENTS</small><h2>What happens when dependencies change?</h2>
<div class=controls><select id=kind aria-label="Simulation"><option value=abrupt>Abrupt change</option><option value=recurring>Recurring dependency</option><option value=fast>Rapid change</option><option value=contaminated>Noisy evidence</option><option value=stable>Stable</option></select>
<select id=measure aria-label="Simulation measure"><option value=accuracy>Accuracy</option><option value=early>First 50 after change</option><option value=cost>Mean probe cost</option></select></div>
<div id=sim></div><aside id=sn></aside><p class=note>The true-map reference receives the dependency map. Its diagnosis can still be wrong. Each condition has 64 streams with 2,000 events each. Probe costs exclude computation.</p></section>
<footer class=note>Data credit · Pham et al., RCAEval, WWW Companion 2025. See docs/FIELD.md for reproduction and limitations.</footer>
</main><script>
const [R,S,C,Q]=PAYLOAD,$=id=>document.getElementById(id),pct=x=>(100*x).toFixed(2)+'%';
function chart(id,rows,labels,key,highlight){
 let root=$(id);root.replaceChildren();
 for(let [name,label] of Object.entries(labels).sort(([a],[b])=>id==='checks'?['original','scan','-60','60','unseen_fault','pre_only'].indexOf(a)-['original','scan','-60','60','unseen_fault','pre_only'].indexOf(b):0)){
 const n=rows[name][key],l=document.createElement('div');l.className='line';
 l.innerHTML='<span>'+label+'</span><strong>'+(n==null?'N/A':key==='cost'||key==='mrr'?n.toFixed(3):pct(n))+'</strong>';
 let track=document.createElement('div');track.className='track';
 let fill=document.createElement('div');fill.className='fill'+(highlight===name?' primary':'');fill.style.width=100*(n||0)/(key==='cost'?3:1)+'%';track.append(fill);root.append(l,track)
 }}
function draw(){
 chart('checks',C,{original:'Given time',scan:'Estimated time','-60':'One minute early','60':'One minute late',unseen_fault:'Fault code held out',pre_only:'Pre-event control'},'top1','scan');
 const q=Q[$('rule').value];$('reviews').textContent=q.reviews+' cases sent for review · '+q.retained_errors+' mistakes left among '+q.kept+' retained cases';
 let a=R[$('app').value],b=S[$('kind').value];
 chart('real',a,{mean_z:'Mean shift',robust:'Robust deviation',trees:'Extra Trees'},$('metric').value,'trees');
 $('rn').textContent=a.cases+' cases · '+a.unavailable+' missing targets · '+pct(a.trees.top1)+' ranked first by Extra Trees';
 chart('sim',b,{pooled:'Pooled training',cumulative:'Cumulative history',switch:'Switching filter',joint:'Model averaging',oracle:'True-map reference'},$('measure').value,'joint');
 const ci=b.cumulative.joint_gain95;
 $('sn').textContent='Overall accuracy difference for averaging vs cumulative history · '+((b.joint.accuracy-b.cumulative.accuracy)*100).toFixed(2)+' percentage points (95% interval '+ci.map(x=>(100*x).toFixed(2)).join(' to ')+')'
}document.querySelectorAll('select').forEach(x=>x.onchange=draw);draw()
</script></html>"""
(root / "field.html").write_text(
    html.replace("PAYLOAD", json.dumps([real, sim, checks, review], allow_nan=False))
)

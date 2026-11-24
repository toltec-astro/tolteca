"""Offline drill-down plots for the pre-Citlali tune report."""

# ruff: noqa: INP001, E501 -- standalone handoff with literal HTML/CSS/JavaScript
import json
from html import escape
from urllib.parse import urlencode

import numpy as np
from plotly.offline import get_plotlyjs


def group_link(nw, block, group):
    """Link one block-local group in a report opened directly from disk."""
    return "group.html?" + urlencode({"nw": nw, "block": block, "group": group})


def _values(v):
    return [float(x) if np.isfinite(x) else None for x in v]


def curve(trace, row):
    """Keep measured and predicted I/Q across the complete acquired sweep."""
    f = np.asarray(trace["frequency_hz"])
    z = np.asarray(trace["measured"], complex)
    model = np.asarray(trace["predicted"], complex)
    selected = np.asarray(trace["fit_selected"], bool)
    good = np.asarray(trace["measured_valid"], bool)
    return {
        "channel": row["channel"],
        "rf_mhz": _values(f / 1e6),
        "i": _values(z.real),
        "q": _values(z.imag),
        "masked": np.flatnonzero(~good).tolist(),
        "model_i": _values(model.real),
        "model_q": _values(model.imag),
        "selected": np.flatnonzero(selected).tolist(),
        "span": np.asarray(trace["in_fit_span"], bool).tolist(),
        "probe_hz": row["probe_hz"],
        "probe_role": row["probe_role"],
        "sweep_probe_hz": row["sweep_probe_hz"],
        "features": row["features"],
        "tone": row["tone"],
        "reason": row["reason"],
        "physical_uid": row["physical_uid"],
        "admission": row["admission"],
        "fit_status": row["fit_status"],
    }


def write_block(directory, nw, block, curves):
    """Publish the offline plotting data for one network and sweep block."""
    # Script loads work on file://, where fetching local JSON is often blocked.
    blob = json.dumps(curves, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    (directory / f"nw{nw}-block{block}.js").write_text(
        "window.tuneCurves=" + blob + ";\n"
    )


_STYLE = """
body{font:15px/1.5 system-ui,sans-serif;color:#1c2d3d;margin:2rem auto;padding:0 1.3rem;max-width:1300px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;margin-bottom:1.5rem}
th,td{padding:.3rem .65rem;border-bottom:1px solid #d6dfe3;text-align:left;vertical-align:top}
th{background:#eef3f5} a{color:#075c8b} small{color:#435364}
summary{cursor:pointer;font-weight:600} input{font:inherit;padding:.25rem}
"""


def _table(headers, rows, attributes=None):
    if attributes is None:
        attributes = ["" for _ in rows]
    return (
        "<table><thead><tr>"
        + "".join(f"<th>{x}</th>" for x in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr" + attrs + ">" + "".join(f"<td>{x}</td>" for x in row) + "</tr>"
            for row, attrs in zip(rows, attributes, strict=True)
        )
        + "</tbody></table>"
    )


def write_pages(directory, report):
    """Write the ranked HTML ledger and self-contained group plot viewer."""
    (directory / "plotly.min.js").write_text(get_plotlyjs())
    (directory / "group.html").write_text(_GROUP_PAGE.replace("/*style*/", _STYLE))
    networks = []
    for net in report["networks"]:
        counts = net["admission"]
        reasons = ", ".join(
            f"{escape(k)} ({v})" for k, v in counts["by_status"].items()
        )
        networks.append(
            [
                net["nw"],
                net["selected_block"],
                ", ".join(str(b["block"]) for b in net["blocks"]),
                counts["eligible"],
                counts["excluded"],
                reasons,
            ]
        )
    groups, attributes = [], []
    for g in report["groups"]:
        reasons = ", ".join(escape(s.replace("_", " ")) for s in g["reviews"]) or "None"
        name = escape(g["group_id"]) or "No group"
        url = escape(g["plot"], quote=True)
        score = f"{g['ranking_score']:.2f}" if g["ranking_score"] is not None else "—"
        admitted = (
            f"{g['eligible_channels']}/{len(g['channels'])}"
            if g["selected"]
            else "Other sweep"
        )
        groups.append(
            [
                g["rank"],
                g["nw"],
                g["block"],
                f'<a href="{url}">{name}</a>',
                ", ".join(map(str, g["channels"])),
                admitted,
                g["evidence"],
                score,
                reasons,
            ]
        )
        attributes.append(
            f' data-tier="{g["evidence_tier"]}" data-admitted="{int(bool(g["eligible_channels"]))}"'
            f' data-unassessable="{int(g["unassessable"])}" data-edge="{int("sustained_edge" in g["reviews"])}"'
        )
    target = escape(report["target"]["uid"])
    arrays = []
    for array, counts in report["arrays"].items():
        reasons = ", ".join(
            f"{escape(k)} ({v})" for k, v in counts["by_status"].items()
        )
        arrays.append(
            [
                escape(array),
                counts["detectors"],
                counts["eligible"],
                counts["excluded"],
                reasons,
            ]
        )
    html = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">',
        "<title>Tune QA</title><style>",
        _STYLE,
        "</style><main>",
        f"<h1>Tune QA for {target}</h1>",
        "<h2>Detector admission</h2>",
        _table(
            ["Array ID", "Detectors", "Admitted", "Excluded", "Admission reasons"],
            arrays,
        ),
        _table(
            [
                "Network",
                "Bound sweep",
                "Available sweeps",
                "Admitted",
                "Excluded",
                "Admission reasons",
            ],
            networks,
        ),
        "<h2>Ranked sweep groups</h2><p>Open a group to compare measured and fitted I and Q. "
        "Groups rank first by agreement between probes and sweeps at the same absolute RF, then by score in noise units "
        "within that evidence tier. The strongest tier requires an in-span feature confirmed on another probe and another sweep. "
        "These advisories preserve detector admission. An unassessable sweep or tone has incomplete evidence.</p><p>",
        '<label>Filter groups <input id="search" type="search" placeholder="Network, group, channel or finding"></label>',
        ' <select id="scope" aria-label="Evidence filter"><option value="">All evidence</option>'
        '<option value="probes">In-span on multiple probes</option><option value="both">In-span on multiple probes and sweeps</option>'
        '<option value="edge">Sustained edge</option><option value="missing">Unassessable sweep or tone</option></select>'
        ' <label><input id="admitted" type="checkbox"> With admitted detectors</label> · '
        '<a href="report.json">Full report and detector ledger</a></p><div id="groups">',
        _table(
            [
                "Rank",
                "Network",
                "Block",
                "Group",
                "Channels",
                "Admitted",
                "Evidence tier",
                "Score",
                "Findings",
            ],
            groups,
            attributes,
        ),
        "</div></main><script>const search=document.getElementById('search'),scope=document.getElementById('scope'),"
        "admitted=document.getElementById('admitted');function filter(){const q=search.value.toLowerCase();"
        "for(const row of document.querySelectorAll('#groups tbody tr')){const d=row.dataset;"
        "row.hidden=!row.textContent.toLowerCase().includes(q)||(admitted.checked&&d.admitted!=='1')||"
        "(scope.value==='probes'&&Number(d.tier)>2)||(scope.value==='both'&&d.tier!=='1')||"
        "(scope.value==='edge'&&d.edge!=='1')||(scope.value==='missing'&&d.unassessable!=='1');}}"
        "search.oninput=scope.onchange=admitted.onchange=filter;</script></html>",
    ]
    (directory / "index.html").write_text("".join(html))


_GROUP_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Measured and fitted sweep</title><style>/*style*/</style><main><a href="index.html">All sweep groups</a>
<h1 id="title"></h1><p id="status"></p><div id="plots"></div></main><script src="plotly.min.js"></script>
<script>
const p=new URLSearchParams(location.search), block=p.get('block'), nw=p.get('nw'), group=p.get('group');
const title=document.getElementById('title'), statusNode=document.getElementById('status'), plots=document.getElementById('plots');
const el=(parent,tag,text)=>{const v=document.createElement(tag);v.textContent=text;parent.appendChild(v);return v;};
const fixed=(v,n)=>Number.isFinite(v)?v.toFixed(n):'unavailable';
function show(){
 const panel=window.tuneCurves[group];
 if(!panel||!Array.isArray(panel.traces)){statusNode.textContent='Group unavailable in this sweep.';return;}
 title.textContent='NW'+nw+' · sweep block '+block+' · '+(panel.group_id?'group '+panel.group_id:'unmodeled channel');
 statusNode.textContent='Both panels show the full recorded sweep. Dark points mark fit-selected samples. Gray crosses mark finite points rejected upstream. Blue shading marks the fitted RF span. Amber shading marks candidate residuals.';
 if(panel.component_bindings.length){
   const details=el(plots,'details','');el(details,'summary','Component admission');
   const list=el(details,'ul','');for(const b of panel.component_bindings){el(list,'li',b.resonator_id+' · '+b.status+
      (b.channel==null?'':' · channel '+b.channel)+(b.uid==null?'':' · detector UID '+b.uid));}
 }
 for(const c of panel.traces){
   el(plots,'h2','Channel '+c.channel);
   if(c.admission!==null)el(plots,'p','APT UID for this acquired channel '+c.physical_uid+' · admission '+c.admission);
   const t=c.tone, rf=c.probe_hz;
   el(plots,'p',c.probe_role+' '+fixed(Number.isFinite(rf)?rf/1e6:null,6)+' MHz · '+t.status+
      (c.reason?' · '+c.reason:'')+(t.status==='measured'?' · measured/model slope magnitude '+fixed(t.slope_ratio,3)+
      ' · slope rotation '+fixed(t.slope_angle_deg,1)+'°':''));
   const wrap=el(plots,'div',''), data=[], shapes=[];
   function vline(x,color,dash){if(!Number.isFinite(x))return;shapes.push({type:'line',xref:'x',x0:x/1e6,x1:x/1e6,yref:'paper',y0:0,y1:1,line:{color:color,dash:dash,width:1.5}});}
   function band(a,b,color){if(a==null||b==null)return;shapes.push({type:'rect',xref:'x',x0:Math.min(a,b),x1:Math.max(a,b),yref:'paper',y0:0,y1:1,layer:'below',line:{width:0},fillcolor:color});}
   const f=c.rf_mhz;let start=-1;
   for(let k=0;k<=c.span.length;k++){if(c.span[k]&&start<0)start=k;if(!c.span[k]&&start>=0){band(f[start],f[k-1],'rgba(49,120,172,.10)');start=-1;}}
   for(const a of c.features){band(a.low_hz/1e6,a.high_hz/1e6,'rgba(238,148,17,.23)');
     if(a.kind==='sustained_edge')vline(a.frequency_hz,'#b55308','dashdot');}
   vline(c.sweep_probe_hz,'#71658a','dot');vline(rf,'#168168','dash');
   for(const [part,yaxis] of [['i','y'],['q','y2']]){
     const base={x:f,yaxis:yaxis,showlegend:part==='i',type:'scatter',connectgaps:false};
     const masked=new Set(c.masked.filter(i=>c[part][i]!==null));
     data.push({...base,y:c[part].map((v,i)=>masked.has(i)?null:v),name:'Measured',mode:'markers',marker:{size:4,color:'#3984ac'}});
     if(masked.size) data.push({...base,x:[...masked].map(i=>f[i]),y:[...masked].map(i=>c[part][i]),name:'Masked upstream',mode:'markers',marker:{size:5,symbol:'x',color:'#858a90'}});
     data.push({...base,y:c['model_'+part],name:'Fitted model',mode:'lines',line:{color:'#b7541a'}});
     data.push({...base,x:c.selected.map(i=>f[i]),y:c.selected.map(i=>c[part][i]),name:'Fit-selected samples',mode:'markers',marker:{color:'#193747',size:4}});
   }
   Plotly.newPlot(wrap,data,{height:550,margin:{l:85,r:35,t:25,b:55},legend:{orientation:'h',y:1.12},
      xaxis:{title:{text:'Absolute RF (MHz)'},anchor:'y2'},yaxis:{domain:[.55,1],title:{text:'Sweep I'}},
      yaxis2:{domain:[0,.45],title:{text:'Sweep Q'}},shapes:shapes},{responsive:true,displaylogo:false});
   el(plots,'small','Green dashed line marks the assessed tone. Purple dotted line marks the tune center when distinct.');
   if(t.status==='measured'){
     const details=el(plots,'details','');el(details,'summary','Response at the assessed RF');
     const tbl=el(details,'table',''), head=el(tbl,'tr','');
     for(const value of ['Response','I','Q','dI/df per Hz','dQ/df per Hz'])el(head,'th',value);
     for(const label of ['measured','predicted']){
       const row=el(tbl,'tr','');el(row,'td',label);
       for(const key of ['i','q','slope_i_per_hz','slope_q_per_hz']){
         const v=t[label+'_'+key];el(row,'td',Number.isFinite(v)?v.toPrecision(5):'unavailable');}
     }
     el(details,'p','Fixed-RF sweep comparison · '+t.repeat_status.replaceAll('_',' '));
     for(const a of t.repeat){el(details,'p','Against block '+a.block+' channel '+a.channel+' at '+fixed(a.probe_hz/1e6,6)+
       ' MHz ('+a.association.replaceAll('_',' ')+') · measured slope ratio '+fixed(a.measured_slope_amplitude_ratio,3)+
       ', rotation '+fixed(a.measured_slope_angle_deg,1)+'° · model slope ratio '+fixed(a.predicted_slope_amplitude_ratio,3)+
       ', rotation '+fixed(a.predicted_slope_angle_deg,1)+'°. Ratios divide this sweep by the comparison sweep.');}
   }
   if(c.features.length){
     const list=el(plots,'ul','');
     for(const a of c.features){el(list,'li',fixed(a.frequency_hz/1e6,6)+' MHz · '+(a.kind||'localized_contrast').replaceAll('_',' ')+
       ' · '+a.domain.replaceAll('_',' ')+
       ' · score '+fixed(a.score,2)+' · in-span matching probes '+(a.neighbor_in_fit_span_channels.join(', ')||'none')+
       ' · in-span repeat matches '+(a.repeat_in_fit_span_channels.map(v=>'block '+v.block+' channel '+v.channel).join(', ')||'none'));}
   }
 }
}
if(!/^\\d+$/.test(nw)||!/^\\d+$/.test(block)||group===null){statusNode.textContent='Missing sweep identity.';}
else{const s=document.createElement('script');s.src='nw'+nw+'-block'+block+'.js';s.onload=show;
s.onerror=()=>{statusNode.textContent='Could not load the sweep curves.';};document.body.appendChild(s);}
</script></html>"""

"""Build the interactive SPECTRA EDA dashboard (one HTML file, Plotly charts, client-side filters).

Usage:
    python -m spectra.dashboard            # dashboard/index.html, loads Plotly from its CDN (small, for GitHub Pages)
    python -m spectra.dashboard --offline  # also writes dashboard/SPECTRA_EDA_Dashboard_offline.html with Plotly embedded
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from spectra.config import DASHBOARD_DIR as OUT, DATA_DIR as D, ROOT, SCALE


def build(offline: bool = False) -> str:
    os.makedirs(OUT, exist_ok=True)
    AGES = ["18-24", "25-34", "35-44", "45-54", "55+"]
    STATES = ["Tamil Nadu", "Karnataka", "Telangana", "Andhra Pradesh", "Kerala"]

    c = pd.read_csv(os.path.join(D, "customers.csv"))
    o = pd.read_csv(os.path.join(D, "orders.csv"), parse_dates=["order_date"])
    it = pd.read_csv(os.path.join(D, "order_items.csv"))
    st = pd.read_csv(os.path.join(D, "stores.csv"))
    inv = pd.read_csv(os.path.join(D, "inventory_monthly.csv"))

    s = o[o.order_status == "Completed"].merge(c[["customer_id", "age_group", "city_tier"]], on="customer_id")
    s["month"] = s.order_date.dt.strftime("%Y-%m")
    s["period"] = np.select([s.order_date >= "2025-12-01", s.order_date >= "2024-12-01"], ["L12", "P12"], "Earlier")
    MONTHS = sorted(s.month.unique())

    # ---- main cube: month x state x age x channel
    cube = s.groupby(["month", "state", "age_group", "channel", "festival_window"]).agg(
        rev=("net_value_inr", "sum"), orders=("order_id", "count"), items=("n_items", "sum"),
        disc=("discount_inr", "sum"), gross=("gross_value_inr", "sum")).reset_index()
    # ---- sub-channel cube
    subc = s.groupby(["month", "state", "age_group", "sub_channel"]).net_value_inr.sum().reset_index()
    # ---- category cube
    li = it.merge(s[["order_id", "month", "state", "age_group", "channel"]], on="order_id")
    catc = li.groupby(["month", "state", "age_group", "channel", "category"]).line_net_inr.sum().reset_index()
    CATS = list(li.groupby("category").line_net_inr.sum().sort_values(ascending=False).index)
    # ---- tier cube
    tierc = s.groupby(["month", "state", "age_group", "channel", "city_tier"]).net_value_inr.sum().reset_index()
    # ---- store cube
    storec = s[s.channel == "Store"].groupby(["month", "store_id", "age_group"]).net_value_inr.sum().reset_index()
    # ---- distinct buyers per (period, state, age, channel) incl. "All"
    buyers = {}
    for per in ["L12", "P12", "ALL"]:
        sp = s if per == "ALL" else s[s.period == per]
        for stt in ["All"] + STATES:
            s2 = sp if stt == "All" else sp[sp.state == stt]
            for a in ["All"] + AGES:
                s3 = s2 if a == "All" else s2[s2.age_group == a]
                for ch in ["All", "Store", "Online"]:
                    s4 = s3 if ch == "All" else s3[s3.channel == ch]
                    buyers[f"{per}|{stt}|{a}|{ch}"] = int(s4.customer_id.nunique())
    # ---- customers by state x age (registered) and status
    active = set(s[s.period == "L12"].customer_id)
    c["status"] = np.where(c.customer_id.isin(active), "Active", np.where(c.customer_id.isin(set(o.customer_id)) | (c.orders_before_oct2023 > 0), "Lapsed", "Never purchased"))
    custc = c.groupby(["state", "age_group", "status"]).size().reset_index(name="n")
    langc = c.groupby(["state", "age_group", "preferred_language"]).size().reset_index(name="n")
    # ---- inventory: month x state x category
    inv = inv.merge(st[["store_id", "state"]], on="store_id")
    invc = inv.assign(so=(inv.stockout_days > 0).astype(int)).groupby(["month", "state", "category"]).agg(
        so=("so", "sum"), n=("so", "size"), short=("short_units", "sum"), demand=("demand_units", "sum"),
        excess=("excess_units", "sum"), planned=("planned_stock_units", "sum")).reset_index()

    def cols(df, keys):
        out = {}
        for k in df.columns:
            v = df[k]
            if k in keys:
                cats = keys[k]
                out[k] = [cats.index(x) for x in v]
            elif pd.api.types.is_bool_dtype(v):
                out[k] = v.astype(int).tolist()
            elif pd.api.types.is_float_dtype(v):
                out[k] = [round(float(x)) for x in v]
            elif pd.api.types.is_integer_dtype(v):
                out[k] = [int(x) for x in v]
            else:
                out[k] = [str(x) for x in v]
        return out
    K = {"month": MONTHS, "state": STATES, "age_group": AGES, "category": CATS}
    data = {
        "months": MONTHS, "states": STATES, "ages": AGES, "cats": CATS, "scale": SCALE,
        "cube": cols(cube, K), "sub": cols(subc, K), "cat": cols(catc, K), "tier": cols(tierc, K),
        "store": cols(storec, K), "buyers": buyers, "cust": cols(custc, K), "lang": cols(langc, K), "inv": cols(invc, K),
        "stores": st[["store_id", "store_name", "city", "state", "store_format", "size_sqft", "opened_date"]].to_dict("records"),
        "festivals": [["Diwali", "2023-11"], ["Pongal / Sankranti", "2024-01"], ["Ugadi", "2024-04"], ["Onam", "2024-09"], ["Diwali", "2024-11"],
                      ["Pongal / Sankranti", "2025-01"], ["Ugadi", "2025-03"], ["Onam", "2025-09"], ["Diwali", "2025-10"],
                      ["Pongal / Sankranti", "2026-01"], ["Ugadi", "2026-03"], ["Onam", "2026-08"], ["Diwali", "2026-11"]],
    }
    payload = json.dumps(data, separators=(",", ":"))

    HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SPECTRA · Vasthram EDA Dashboard</title>
<script>__PLOTLYJS__</script>
<style>
:root{--navy:#14306b;--blue:#1f5fbf;--light:#9dbbe8;--grey:#b9bec6;--bg:#f4f6f9;--card:#fff;--ink:#1f2937;--muted:#5b6472;--line:#dde3ec;--red:#d1584b;--green:#3e9b63}
*{box-sizing:border-box}body{margin:0;font-family:Inter,Segoe UI,system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--ink)}
header{background:var(--navy);color:#fff;padding:18px 28px 14px}
header h1{margin:0;font-size:22px;letter-spacing:.2px}header p{margin:4px 0 0;color:#c9d6f2;font-size:13px}
.filters{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid var(--line);padding:10px 28px;display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center}
.filters label{font-size:12px;color:var(--muted);display:flex;flex-direction:column;gap:3px}
.filters select{font:inherit;font-size:13.5px;padding:6px 8px;border:1px solid var(--line);border-radius:7px;background:#fff;min-width:150px}
.filters .note{margin-left:auto;font-size:12px;color:var(--muted);max-width:360px}
main{padding:18px 28px 40px;display:grid;gap:16px}
.kpis{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:12px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px;border-top:4px solid var(--blue)}
.kpi .v{font-size:22px;font-weight:700;color:var(--navy)}.kpi .l{font-size:12px;color:var(--muted);margin-top:2px}.kpi .d{font-size:12px;margin-top:4px}
.grid2{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:16px}.grid3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}.grid2e{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 14px;min-width:0}
.card h2{font-size:14.5px;margin:2px 0 2px;color:var(--navy)}.card .sub{font-size:12px;color:var(--muted);margin-bottom:4px}
.chart{width:100%;height:320px}.tall{height:400px}
.insights{background:#eaf1fc;border:1px solid #c9d9f3}.insights ol{margin:6px 0 0;padding-left:20px;font-size:13.5px;line-height:1.5}.insights b{color:var(--navy)}
footer{font-size:12px;color:var(--muted);padding:0 28px 24px}
@media(max-width:1100px){.kpis{grid-template-columns:repeat(4,minmax(0,1fr))}.grid2,.grid3,.grid2e{grid-template-columns:minmax(0,1fr)}}
@media(max-width:600px){.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}main,.filters,header{padding-left:14px;padding-right:14px}.filters .note{margin-left:0}}
</style></head><body>
<header><h1>SPECTRA · Exploratory Data Analysis — Vasthram</h1>
<p>Customers, sales, locations, age groups and buying behaviour · 30 stores + online · 5 South Indian states · Oct 2023 – Nov 2026</p></header>
<div class="filters">
 <label>Period<select id="f-period"><option value="L12">Last 12 months (Dec 25 – Nov 26)</option><option value="P12">Previous 12 months (Dec 24 – Nov 25)</option><option value="ALL">All (Oct 23 – Nov 26)</option></select></label>
 <label>State<select id="f-state"></select></label>
 <label>Age group<select id="f-age"></select></label>
 <label>Channel<select id="f-ch"><option>All</option><option>Store</option><option>Online</option></select></label>
 <div class="note">Synthetic 40,000-customer sample. Rupee totals and counts are scaled ×10 to the full ~4 lakh customer base; averages and shares are unscaled.</div>
</div>
<main>
 <section class="kpis" id="kpis"></section>
 <section class="card insights"><h2>Key insights</h2><ol>
  <li><b>₹152 crore, +14% a year;</b> online's share of revenue rose from 43% to 48% in two years.</li>
  <li><b>35–44 is the most valuable age group</b> (33% of revenue); <b>18–24</b> are 17% of customers but 9% of revenue.</li>
  <li><b>Spend rises with age:</b> AOV ₹1,900 (18–24) to ₹5,600 (55+); young buy online via app, 55+ in store and on WhatsApp.</li>
  <li><b>Each state peaks at its own festival:</b> Onam in Kerala, Dasara in Karnataka/Telangana, Pongal/Sankranti in Tamil Nadu/Andhra, Diwali everywhere else.</li>
  <li><b>Top 20% of buyers bring 57% of revenue;</b> customers who use both store and online are worth ~2.8×; only 44% of registered customers bought in the last 12 months.</li>
  <li><b>Stock planned on last year's calendar</b> runs out when festivals move month (Oct 2025, Nov 2026) and leaves excess the month after.</li>
 </ol></section>
 <section class="grid2">
  <div class="card"><h2>Monthly net revenue: store vs online</h2><div class="sub">₹ crore, full base · selected period shaded · dotted lines = Diwali</div><div id="c-trend" class="chart"></div></div>
  <div class="card"><h2>Revenue by state</h2><div class="sub">₹ crore and online share of orders</div><div id="c-state" class="chart"></div></div>
 </section>
 <section class="grid3">
  <div class="card"><h2>Age groups: customers vs revenue</h2><div class="sub">% of registered customers and % of revenue</div><div id="c-age" class="chart"></div></div>
  <div class="card"><h2>Order value and frequency by age</h2><div class="sub">Average order value (bars) and orders per buyer (line)</div><div id="c-aov" class="chart"></div></div>
  <div class="card"><h2>Where customers buy</h2><div class="sub">Share of revenue by sales channel</div><div id="c-sub" class="chart"></div></div>
 </section>
 <section class="grid2e">
  <div class="card"><h2>Category mix by age group</h2><div class="sub">% of each age group's spend</div><div id="c-cat" class="chart tall"></div></div>
  <div class="card"><h2>Seasonality by state</h2><div class="sub">Monthly revenue index (1 = state's average month), last 26 months</div><div id="c-heat" class="chart tall"></div></div>
 </section>
 <section class="grid3">
  <div class="card"><h2>City tier</h2><div class="sub">Bars: share of revenue · diamonds: online share of each tier's revenue</div><div id="c-tier" class="chart"></div></div>
  <div class="card"><h2>Customer status</h2><div class="sub">Registered customers: active in last 12 months, lapsed, never purchased</div><div id="c-status" class="chart"></div></div>
  <div class="card"><h2>Preferred language</h2><div class="sub">Share of registered customers</div><div id="c-lang" class="chart"></div></div>
 </section>
 <section class="grid2">
  <div class="card"><h2>Store league table</h2><div class="sub">Store revenue in selected period (₹ crore, full base) · dark = Flagship, mid = Standard, light = Express</div><div id="c-stores" style="width:100%"></div></div>
  <div class="card"><h2>Stock-outs follow festival shifts</h2><div class="sub">% of store × category combinations with a stock-out, by month</div><div id="c-inv" class="chart tall"></div></div>
 </section>
</main>
<footer>Project SPECTRA · SMP IIM Indore Batch 06, Group 1 · Built in Python (pandas + Plotly) from the Vasthram synthetic dataset.</footer>
<script>
const D = __DATA__;
const S = D.scale, M = D.months;
const C = {navy:'#14306b', blue:'#1f5fbf', light:'#9dbbe8', grey:'#b9bec6', red:'#d1584b', green:'#3e9b63', teal:'#3fb68b'};
const AGEC = ['#bcd0f0','#87a8e0','#1f5fbf','#163f8a','#0b2150'];
const $ = id => document.getElementById(id);
const fmtCr = v => '₹' + (v / 1e7).toFixed(1) + ' cr';
const pct = (v, d=0) => (v * 100).toFixed(d) + '%';
const L = (extra={}) => Object.assign({margin:{l:46,r:12,t:10,b:40}, font:{family:'Inter, Segoe UI, system-ui', size:11.5, color:'#1f2937'}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)',
  xaxis:{gridcolor:'#eef1f6', zeroline:false}, yaxis:{gridcolor:'#eef1f6', zeroline:false}, legend:{orientation:'h', y:-0.18}, hovermode:'closest'}, extra);
const CFG = {displayModeBar:false, responsive:true};
['All'].concat(D.states).forEach(s => $('f-state').add(new Option(s, s)));
['All'].concat(D.ages).forEach(s => $('f-age').add(new Option(s, s)));
function rows(t){ const k = Object.keys(t), n = t[k[0]].length, out = new Array(n); for (let i=0;i<n;i++){ const r={}; for (const kk of k) r[kk]=t[kk][i]; out[i]=r;} return out; }
const R = {cube:rows(D.cube), sub:rows(D.sub), cat:rows(D.cat), tier:rows(D.tier), store:rows(D.store), cust:rows(D.cust), lang:rows(D.lang), inv:rows(D.inv)};
const STORES = Object.fromEntries(D.stores.map(s => [s.store_id, s]));
function periodMonths(p){ const i0 = M.indexOf('2025-12'), i1 = M.indexOf('2024-12'); if (p==='L12') return new Set(M.slice(i0)); if (p==='P12') return new Set(M.slice(i1, i0)); return new Set(M); }
function F(){ return {p:$('f-period').value, s:$('f-state').value, a:$('f-age').value, ch:$('f-ch').value}; }
function keep(r, f, o={}){
  if (!o.noPeriod && !f.pm.has(M[r.month])) return false;
  if (!o.noState && f.s!=='All' && D.states[r.state]!==f.s) return false;
  if (!o.noAge && f.a!=='All' && D.ages[r.age_group]!==f.a) return false;
  if (!o.noCh && r.channel!==undefined && f.ch!=='All' && r.channel!==f.ch) return false;
  return true;
}
function sum(arr, key){ let t=0; for (const r of arr) t+=r[key]; return t; }
function render(){
  const f = F(); f.pm = periodMonths(f.p);
  const cur = R.cube.filter(r => keep(r, f));
  // ---------- KPIs
  const rev = sum(cur,'rev'), ord = sum(cur,'orders'), items = sum(cur,'items'), onl = sum(cur.filter(r=>r.channel==='Online'),'rev');
  const disc = sum(cur,'disc'), gross = sum(cur,'gross'), fest = sum(cur.filter(r=>r.festival_window),'rev');
  const buyers = D.buyers[`${f.p}|${f.s}|${f.a}|${f.ch}`] || 0;
  let growth = '';
  if (f.p==='L12'){ const g = {...f, pm: periodMonths('P12')}; const prev = sum(R.cube.filter(r => keep(r, g)),'rev'); growth = prev ? ((rev/prev-1)>=0?'+':'') + pct(rev/prev-1,1) + ' vs previous 12 months' : ''; }
  const K = [[fmtCr(rev*S),'Net revenue', growth],[(ord*S).toLocaleString('en-IN'),'Orders',''],['₹'+Math.round(rev/ord||0).toLocaleString('en-IN'),'Average order value',''],
             [(buyers*S).toLocaleString('en-IN'),'Active buyers',''],[(ord/buyers||0).toFixed(2),'Orders per buyer',''],[pct(onl/rev||0),'Online share of revenue',''],[pct(fest/rev||0),'Revenue in festival windows', 'Discount '+pct(disc/gross||0,1)+' of gross']];
  $('kpis').innerHTML = K.map(([v,l,d]) => `<div class="kpi"><div class="v">${v}</div><div class="l">${l}</div>${d?`<div class="d" style="color:${d.startsWith('-')?C.red:C.green}">${d}</div>`:''}</div>`).join('');
  // ---------- trend (all months, other filters)
  const tr = R.cube.filter(r => keep(r, f, {noPeriod:true}));
  const byM = {Store:new Array(M.length).fill(0), Online:new Array(M.length).fill(0)};
  for (const r of tr) byM[r.channel][r.month] += r.rev*S/1e7;
  const sel = [...f.pm]; const shapes = [{type:'rect', xref:'x', yref:'paper', x0:sel[0], x1:sel[sel.length-1], y0:0, y1:1, fillcolor:'rgba(31,95,191,0.07)', line:{width:0}}];
  D.festivals.filter(x=>x[0]==='Diwali').forEach(x => shapes.push({type:'line', xref:'x', yref:'paper', x0:x[1], x1:x[1], y0:0, y1:1, line:{color:C.red, width:1, dash:'dot'}}));
  Plotly.react('c-trend', [
    {x:M, y:byM.Store, name:'Store', type:'scatter', mode:'lines', stackgroup:'one', line:{color:C.navy, width:0.5}, fillcolor:C.navy, hovertemplate:'%{x}: ₹%{y:.1f} cr<extra>Store</extra>'},
    {x:M, y:byM.Online, name:'Online', type:'scatter', mode:'lines', stackgroup:'one', line:{color:C.light, width:0.5}, fillcolor:C.light, hovertemplate:'%{x}: ₹%{y:.1f} cr<extra>Online</extra>'}],
    L({shapes, yaxis:{title:'₹ crore', gridcolor:'#eef1f6'}, xaxis:{type:'category', tickangle:-60, nticks:20}}), CFG);
  // ---------- state
  const stRows = R.cube.filter(r => keep(r, f, {noState:true})); const sv = D.states.map((_,i) => stRows.filter(r=>r.state===i)), stR = sv.map(a => sum(a,'rev')*S/1e7), stO = sv.map(a => sum(a.filter(r=>r.channel==='Online'),'orders')/(sum(a,'orders')||1));
  Plotly.react('c-state', [
    {x:D.states, y:stR, type:'bar', name:'Revenue', marker:{color:D.states.map(s => f.s==='All'||f.s===s ? C.blue : C.grey)}, text:stR.map(v=>'₹'+(v<10?v.toFixed(1):v.toFixed(0))+' cr'), textposition:'outside', hovertemplate:'%{x}: ₹%{y:.1f} cr<extra></extra>'},
    {x:D.states, y:stO.map(v=>v*100), type:'scatter', mode:'markers', name:'Online share of orders', yaxis:'y2', marker:{color:C.red, size:10, symbol:'diamond'}, hovertemplate:'%{x}: %{y:.0f}% online<extra></extra>'}],
    L({yaxis:{title:'₹ crore', gridcolor:'#eef1f6'}, yaxis2:{overlaying:'y', side:'right', range:[0,100], tickmode:'linear', dtick:25, ticksuffix:'%', showgrid:false}, margin:{l:46,r:40,t:20,b:40}}), CFG);
  // ---------- age: customers vs revenue
  const cuS = R.cust.filter(r => (f.s==='All' || D.states[r.state]===f.s));
  const custA = D.ages.map((_,i) => sum(cuS.filter(r=>r.age_group===i),'n')), cT = custA.reduce((a,b)=>a+b,0);
  const ageRows = R.cube.filter(r => keep(r, f, {noAge:true}));
  const revA = D.ages.map((_,i) => sum(ageRows.filter(r=>r.age_group===i),'rev')), rT = revA.reduce((a,b)=>a+b,0);
  Plotly.react('c-age', [
    {x:D.ages, y:custA.map(v=>v/cT*100), type:'bar', name:'% of customers', marker:{color:C.grey}, hovertemplate:'%{x}: %{y:.0f}% of customers<extra></extra>'},
    {x:D.ages, y:revA.map(v=>v/rT*100), type:'bar', name:'% of revenue', marker:{color:D.ages.map(a => f.a==='All'||f.a===a ? C.blue : C.light)}, text:revA.map(v=>pct(v/rT)), textposition:'outside', hovertemplate:'%{x}: %{y:.0f}% of revenue<extra></extra>'}],
    L({barmode:'group', yaxis:{ticksuffix:'%', gridcolor:'#eef1f6'}}), CFG);
  // ---------- AOV & frequency by age
  const aov = D.ages.map((_,i) => { const a = ageRows.filter(r=>r.age_group===i); return sum(a,'rev')/(sum(a,'orders')||1); });
  const opb = D.ages.map((a,i) => sum(ageRows.filter(r=>r.age_group===i),'orders') / (D.buyers[`${f.p}|${f.s}|${a}|${f.ch}`]||1));
  Plotly.react('c-aov', [
    {x:D.ages, y:aov, type:'bar', name:'Average order value', marker:{color:AGEC}, text:aov.map(v=>'₹'+Math.round(v).toLocaleString('en-IN')), textposition:'outside', hovertemplate:'%{x}: AOV ₹%{y:,.0f}<extra></extra>'},
    {x:D.ages, y:opb, type:'scatter', mode:'lines+markers', name:'Orders per buyer', yaxis:'y2', line:{color:C.red}, marker:{size:8}, hovertemplate:'%{x}: %{y:.2f} orders per buyer<extra></extra>'}],
    L({yaxis:{tickprefix:'₹', gridcolor:'#eef1f6'}, yaxis2:{overlaying:'y', side:'right', showgrid:false, range:[0,3.2], tickmode:'linear', dtick:0.5, tickformat:'.1f'}, margin:{l:56,r:36,t:20,b:40}}), CFG);
  // ---------- sub-channel donut
  const subR = R.sub.filter(r => keep(r, f));
  const subs = ['Store','App','Website','WhatsApp'].filter(x => f.ch==='All' || (f.ch==='Store' ? x==='Store' : x!=='Store'));
  const subV = subs.map(x => sum(subR.filter(r=>r.sub_channel===x),'net_value_inr'));
  Plotly.react('c-sub', [{labels:subs, values:subV, type:'pie', hole:0.55, sort:false, marker:{colors:[C.navy,C.blue,C.light,C.teal].slice(0, subs.length)}, textinfo:'label+percent', hovertemplate:'%{label}: %{percent}<extra></extra>'}],
    L({showlegend:false, margin:{l:10,r:10,t:10,b:10}}), CFG);
  // ---------- category mix by age (100% stacked)
  const catR = R.cat.filter(r => keep(r, f, {noAge:true}));
  const tot = D.ages.map((_,i) => sum(catR.filter(r=>r.age_group===i),'line_net_inr'));
  const pal = ['#14306b','#1f5fbf','#4a7fd6','#7da4e3','#b3c9ee','#3fb68b','#8fd1b4','#e8895e','#f2b79b','#d9779c','#b9bec6','#6b7280'];
  Plotly.react('c-cat', D.cats.map((cname, ci) => ({y:D.ages, x:D.ages.map((_,ai) => sum(catR.filter(r=>r.category===ci && r.age_group===ai),'line_net_inr')/(tot[ai]||1)*100), name:cname, type:'bar', orientation:'h',
      marker:{color:pal[ci%pal.length]}, hovertemplate:'%{y}: '+cname+' %{x:.0f}%<extra></extra>'})),
    L({barmode:'stack', xaxis:{ticksuffix:'%', range:[0,100], gridcolor:'#eef1f6'}, yaxis:{autorange:'reversed'}, legend:{orientation:'h', y:-0.12, font:{size:10}}, margin:{l:52,r:10,t:10,b:10}}), CFG);
  // ---------- seasonality heatmap (age & channel filters)
  const hm = R.cube.filter(r => keep(r, f, {noPeriod:true, noState:true}));
  const last = M.slice(-26);
  const z = D.states.map((_,si) => { const v = M.map((_,mi) => 0); for (const r of hm) if (r.state===si) v[r.month]+=r.rev; const avg = v.reduce((a,b)=>a+b,0)/v.length; return last.map(m => +(v[M.indexOf(m)]/(avg||1)).toFixed(2)); });
  Plotly.react('c-heat', [{z, x:last, y:D.states, type:'heatmap', colorscale:[[0,'#f2f6fc'],[0.5,'#7da4e3'],[1,'#14306b']], zmin:0.6, zmax:2.3, hovertemplate:'%{y}, %{x}: index %{z}<extra></extra>', colorbar:{thickness:10}}],
    L({xaxis:{type:'category', tickangle:-60}, margin:{l:100,r:10,t:10,b:56}}), CFG);
  // ---------- tier
  const tR = R.tier.filter(r => keep(r, f));
  const tiers = [1,2,3], tv = tiers.map(t => sum(tR.filter(r=>r.city_tier===t),'net_value_inr')), tt = tv.reduce((a,b)=>a+b,0);
  const to = tiers.map(t => sum(tR.filter(r=>r.city_tier===t && r.channel==='Online'),'net_value_inr')/(sum(tR.filter(r=>r.city_tier===t),'net_value_inr')||1));
  const tx = tiers.map((t,i) => `Tier ${t}<br><span style="color:${C.red}">${pct(to[i])} online</span>`);
  Plotly.react('c-tier', [
    {x:tx, y:tv.map(v=>v/tt*100), type:'bar', name:'Revenue share', marker:{color:[C.navy,C.blue,C.light]}, text:tv.map(v=>pct(v/tt)), textposition:'outside', hovertemplate:'%{x}: %{y:.0f}% of revenue<extra></extra>', showlegend:false},
    {x:tx, y:to.map(v=>v*100), type:'scatter', mode:'markers', name:'Online share of revenue', marker:{color:C.red, size:12, symbol:'diamond'}, hovertemplate:'%{y:.0f}% online<extra></extra>'}],
    L({yaxis:{ticksuffix:'%', range:[0,100], gridcolor:'#eef1f6'}, margin:{l:46,r:12,t:10,b:56}}), CFG);
  // ---------- customer status
  const cs = R.cust.filter(r => (f.s==='All' || D.states[r.state]===f.s) && (f.a==='All' || D.ages[r.age_group]===f.a));
  const stt = ['Active','Lapsed','Never purchased'], sv2 = stt.map(x => sum(cs.filter(r=>r.status===x),'n'));
  Plotly.react('c-status', [{labels:stt, values:sv2, type:'pie', hole:0.55, sort:false, marker:{colors:[C.blue,C.grey,C.red]}, textinfo:'label+percent', hovertemplate:'%{label}: %{value:,} in sample (%{percent})<extra></extra>'}],
    L({showlegend:false, margin:{l:10,r:10,t:10,b:10}}), CFG);
  // ---------- language
  const lr = R.lang.filter(r => (f.s==='All' || D.states[r.state]===f.s) && (f.a==='All' || D.ages[r.age_group]===f.a));
  const langs = ['English','Tamil','Telugu','Kannada','Malayalam'], lv = langs.map(x => sum(lr.filter(r=>r.preferred_language===x),'n')), lt = lv.reduce((a,b)=>a+b,0);
  Plotly.react('c-lang', [{y:langs, x:lv.map(v=>v/lt*100), type:'bar', orientation:'h', marker:{color:langs.map(l=>l==='English'?C.grey:C.blue)}, text:lv.map(v=>pct(v/lt)), textposition:'outside', hovertemplate:'%{y}: %{x:.0f}%<extra></extra>'}],
    L({xaxis:{ticksuffix:'%', gridcolor:'#eef1f6'}, yaxis:{autorange:'reversed'}, margin:{l:78,r:30,t:10,b:30}}), CFG);
  // ---------- stores
  const srows = R.store.filter(r => f.pm.has(M[r.month]) && (f.a==='All' || D.ages[r.age_group]===f.a));
  const agg = {}; for (const r of srows) agg[r.store_id] = (agg[r.store_id]||0) + r.net_value_inr;
  let list = Object.entries(agg).map(([id,v]) => ({...STORES[id], v:v*S/1e7})).filter(s => f.s==='All' || s.state===f.s).sort((a,b)=>a.v-b.v);
  const fc = {Flagship:C.navy, Standard:C.blue, Express:C.light};
  Plotly.react('c-stores', [{y:list.map(s=>s.store_name.replace('Vasthram ','')+' · '+s.city), x:list.map(s=>s.v), type:'bar', orientation:'h', marker:{color:list.map(s=>fc[s.store_format])},
      customdata:list.map(s=>[s.store_format, s.size_sqft, Math.round(s.v*1e7/s.size_sqft), s.opened_date]),
      hovertemplate:'%{y}<br>₹%{x:.2f} cr · %{customdata[0]} · %{customdata[1]:,} sq ft<br>₹%{customdata[2]:,} per sq ft · opened %{customdata[3]}<extra></extra>'}],
    L({xaxis:{title:'₹ crore', gridcolor:'#eef1f6'}, margin:{l:210,r:14,t:10,b:40}, yaxis:{tickfont:{size:10}, tickmode:'linear', dtick:1, automargin:true}, height:Math.max(320, list.length*19+70)}), CFG);
  // ---------- inventory
  const ir = R.inv.filter(r => f.s==='All' || D.states[r.state]===f.s);
  const im = M.slice(M.indexOf('2024-10'));
  const so = im.map(m => { const a = ir.filter(r=>M[r.month]===m); return sum(a,'so')/(sum(a,'n')||1)*100; });
  const ex = im.map(m => { const a = ir.filter(r=>M[r.month]===m); return sum(a,'excess')/(sum(a,'planned')||1)*100; });
  Plotly.react('c-inv', [
    {x:im, y:so, type:'scatter', mode:'lines+markers', name:'Stock-out rate', line:{color:C.red, width:2.5}, hovertemplate:'%{x}: %{y:.0f}% short<extra></extra>'},
    {x:im, y:ex, type:'bar', name:'Unsold stock (% of planned)', marker:{color:C.grey}, opacity:0.7, hovertemplate:'%{x}: %{y:.0f}% unsold<extra></extra>'}],
    L({xaxis:{type:'category', tickangle:-60}, yaxis:{ticksuffix:'%', gridcolor:'#eef1f6'},
       annotations:[{x:'2025-10', y:so[im.indexOf('2025-10')], text:'Diwali in Oct', showarrow:true, arrowhead:2, ax:-40, ay:-30, font:{size:10}}, {x:'2026-11', y:so[im.indexOf('2026-11')], text:'Diwali in Nov', showarrow:true, arrowhead:2, ax:-50, ay:-10, font:{size:10}}]}), CFG);
}
['f-period','f-state','f-age','f-ch'].forEach(id => $(id).addEventListener('change', render));
render();
</script></body></html>"""
    web = HTML.replace("__DATA__", payload).replace("<script>__PLOTLYJS__</script>", '<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>')
    path = os.path.join(OUT, "index.html")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(web)
    print(f"Dashboard written: {os.path.relpath(path, ROOT)} ({len(web)/1e6:.1f} MB, Plotly from CDN)")
    if offline:
        from plotly.offline import get_plotlyjs
        off = HTML.replace("__DATA__", payload).replace("__PLOTLYJS__", get_plotlyjs())
        p2 = os.path.join(OUT, "SPECTRA_EDA_Dashboard_offline.html")
        with open(p2, "w", encoding="utf-8") as fh:
            fh.write(off)
        print(f"Offline dashboard written: {os.path.relpath(p2, ROOT)} ({len(off)/1e6:.1f} MB)")
    return path


def cli() -> None:
    p = argparse.ArgumentParser(description="Build the SPECTRA EDA dashboard")
    p.add_argument("--offline", action="store_true", help="also write a version with Plotly embedded (works without internet)")
    build(p.parse_args().offline)


if __name__ == "__main__":
    cli()

"use strict";
const $=id=>document.getElementById(id);
const d=JSON.parse($("record").textContent);
const dry=d.proof.dry;
const roster=Object.values(d.specs).sort((a,b)=>Number(a.team)-Number(b.team)||b.all.gain-a.all.gain);
const all=d.class_averages.all;
const actors=d.class_averages.actor||all;
const isTeamOnly=!d.class_averages.actor;
const teams=roster.filter(x=>x.team);
const scores=actors.outcomes;
const round=(x,dp=2)=>typeof x==="number"?x.toLocaleString("zh-CN",{minimumFractionDigits:dp,maximumFractionDigits:dp}):"—";
const num=x=>round(x,0);
const raw=(x,dp=2)=>typeof x!=="number"?"—":Math.abs(x)<.5*10**(-dp)?round(0,dp):(x<0?"−":"+")+round(Math.abs(x),dp);
const pct=(x,dp=2,signed=true)=>x==null?"—":(signed?raw(100*x,dp):round(100*x,dp))+"%";
const pp=(x,dp=2)=>x==null?"—":raw(100*x,dp)+" 个百分点";
const tone=x=>x>1e-10?"pos":x< -1e-10?"neg":"";
const gain=(x,dp=2,unit="%")=>x==null?"—":`<span class="num ${tone(x)}">${raw(x*100,dp)}${unit}</span>`;
const ci=x=>x?x.map(y=>pct(y)).join(" 至 "):"—";
const esc=x=>String(x).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const stat=(label,big,more="",extra="")=>`<div class="stat">${label}<strong class="num ${extra}">${big}</strong>${more?`<span class="aux">${more}</span>`:""}</div>`;
const statstrip=(...rows)=>`<div class="metricstrip">${rows.join("")}</div>`;
const tagged=text=>`<span class="tag">${text}</span>`;
const labellist=(rows,tag="")=>`<dl class="${tag}">${rows.map(([k,v])=>`<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`;
const average=xs=>xs.length?xs.reduce((a,b)=>a+b,0)/xs.length:null;
const pct0=x=>pct(x,1,false);
const testCounts=d.proof.verification.test;
const planned=testCounts.planned;
const active=all.outcomes.formal;
const passes=all.outcomes.passed;
const measured=testCounts.cells;
const coverage=d.closed?"已覆盖全部预注册场景":"仅部分场景完成";
const statStatus=dry?"演练数据 · 仅检查流程":!active?"仅供探索 · 无场景具备正式资格":`${passes} 场景通过 / ${active} 场景有资格`;
const stamp=new Date(d.reported*1e3).toISOString().slice(0,16).replace("T"," ")+" UTC";
const elapsed=round(d.elapsed/60,1);
const hdr=dry?"本地训练集演练":d.closed?"独立盲测":"盲测未完整覆盖";
const reasonText=c=>c.passed?"符合本轮单场景验收门槛":c.reasons.map(v=>d.reasons[v]).join("、");
const metricLabel=r=>r.team?"固定五人队 DPS":"个人 DPS";
const front=roster.filter(x=>!x.team);
const defaultID=d.specs.rogue_assassination?"rogue_assassination":roster[0].key;
let chosen=defaultID, caseID=d.specs[chosen].worst, step=0;
function bar(x,maximum){
 if(x==null)return '<span aria-hidden="true"></span>';
 const width=Math.min(50,50*Math.abs(x)/maximum);
 return `<span class="track" aria-hidden="true"><b class="${x<0?"down":""}" style="left:${x<0?50-width:50}%;width:${width}%"></b></span>`;
}
function bars(rows){
 const max=Math.max(.00001,...rows.map(([_,v])=>Math.abs(v||0)));
 return `<div class="mini-bars">${rows.map(([label,v])=>`<div class="barrow"><span>${label}</span>${bar(v,max)}${gain(v)}</div>`).join("")}</div>`;
}
function groupsFor(q) {
 const choices=[["未见天赋","talent"],["未见装备","gear"],["两者未见","joint"],["低装等外推","low"]];
 const exists=choices.some(([label,k])=>q.groups[k]);
 return (exists? choices : [["正常起手","normal"],["中途接管","takeover"],["动态增援","waves"]]).map(([label,k])=>[label,q.groups[k]?.gain??null]);
}
function headline(){
 $("edition").textContent=hdr+"   /   "+stamp;
 $("version").textContent="SimC  "+d.source+"   ·   "+d.game;
 $("scope").textContent=statStatus;
 if(!active||!passes) $("scope").classList.add("amber");
 const updated=actors.previous!=null;
 const msg=dry?"演练只验证工具，不纳入模型验收。":`${actors.count} 个${isTeamOnly?"团队专精":"个人 DPS 专精"}中，${actors.positives} 个均值高于原版，${updated?actors.beat_parent+" 个高于上轮，"+actors.retained+" 个沿用上轮权重":actors.beat_v1+" 个高于一代"}。${actors.passed_specs?"":"尚无专精在全部场景达到正式标准。"}`;
 const f=actors.groups.joint_in;
 $("summary").innerHTML=`<div class="grid lead">
 <div class="panel hero"><div><div class="subline">${isTeamOnly?"固定五人队":"个人 DPS 专精平均"} · 提交模型相对原版</div>
 <strong class="num ${tone(actors.mean)}">${pct(actors.mean)}</strong>
 <p class="small">95% 描述区间 &nbsp; ${ci(scores.ci95)}</p></div>
 <p class="phrase">${msg}</p>
 <div class="hero-split"><div><p class="small">${updated?"上轮":"一代"}相对原版</p><strong class="num">${pct(actors.previous??actors.v1)}</strong></div>
 <div><p class="small">低于原版的场景</p><strong class="num">${num(scores.negative)} / ${num(scores.cells)}</strong></div></div></div>
 <div class="panel"><div class="row title-row"><h3>留出配置表现</h3><span class="small muted">提交模型相对原版</span></div>
 ${bars(groupsFor(actors))}
 <p class="explain">${f?`排除低装等后，平均收益为 ${gain(f.gain)}。`:""}每个场景等权。低装等用于测试外推，训练面板最低平均装等为 ${d.minimum}。</p>
 <p class="explain">${teams.length?`增辉的固定五人队收益为 ${gain(teams[0].all.gain)}，单独计分。`:""}区间仅反映已选场景内的种子误差。</p></div>
 </div>
 ${statstrip(stat("已计分模拟总场数",num(d.proof.episodes),"另有 "+num(d.stats.warmups)+" 场预热"),
 stat("其中用于训练",num(all.training.games),"含筛选、控制和复核"),
 stat("主盲测配对数",num(testCounts.paired),"三批独立种子"),
 stat("场景覆盖",num(measured)+" / "+num(planned),coverage))}
 ${dry?"":`<div class="verdict small"><strong>验收结论　</strong>${conclusion()}</div>`}`;
}
function conclusion(){
 const minN=Math.min(...roster.map(r=>r.required)),maxN=Math.max(...roster.map(r=>r.required));
 const sizes=roster.flatMap(r=>r.cases.map(c=>c.per_batch));
 const first=`实际每批 ${num(Math.min(...sizes))} 至 ${num(Math.max(...sizes))} 对。`;
 const next=`每批要求至少 200 对，按开发集波动计算后各专精实际要求 ${minN===maxN?num(minN):num(minN)+" 至 "+num(maxN)} 对。`;
 return first+next+(!active?"本轮不能据此认定提交模型稳定超过原版。":`共 ${passes} 个场景通过，结论仅适用于对应的配置与场景。`);
}
const match=(c,k)=>({
 all:true,in_domain:c.kind!=="low",ordinary:!c.scene.takeover,takeover:!!c.scene.takeover,
 waves:c.scene.waves.length>0,one:c.scene.n===1&&!c.scene.waves.length
})[k]??(k===c.kind);
function rank(){
 const segment=$("subgroup").value, sort=$("sort").value;
 const rows=roster.map(r=>{
 const a=segment==="all"?r.all:r.groups[segment];
 const cells=r.cases.filter(c=>match(c,segment));
 const v1=average(cells.map(c=>c.gains.v1));
 const previous=average(cells.map(c=>c.gains.previous).filter(Number.isFinite));
 return {r,a,v1,previous,value:sort==="games"?r.training.games:a?.[sort]};
 }).filter(v=>v.a);
 const max=Math.max(.00001,...rows.map(v=>Math.abs(v.a.gain)));
 rows.sort((x,y)=>Number(x.r.team)-Number(y.r.team)||(x.value-y.value)*(sort==="drop_rate"?1:-1)||y.a.gain-x.a.gain);
 $("rank-note").textContent="选择任一专精查看最差场景和冻结模型。P10 表示收益的第 10 百分位。退化率按低于原版的场景比例计算。";
 $("ranking").innerHTML=rows.length?`<table><thead><tr><th>专精</th><th>提交模型收益</th><th class="barcell">相对原版</th><th>上轮收益</th><th>初代收益</th><th>P10</th><th>最差收益</th><th>退化率</th><th>通过 / 场景</th><th>训练场数</th></tr></thead><tbody>
 ${rows.map(({r,a,v1,previous},index)=>`${r.team?'<tr class="divider"><th colspan="10">固定五人队总 DPS · 单列</th></tr>':""}
 <tr data-spec="${r.key}" class="${r.key===chosen?"current":""}"><td><button class="tablelink"><span class="rankno num">${r.team?"—":index+1}</span><span class="dash" style="background:${r.color}"></span>${esc(r.name)}${r.experimental?"<em>实验</em>":""}</button></td>
 <td><strong>${gain(a.gain)}</strong></td><td class="barcell">${bar(a.gain,max)}</td>
 <td class="num">${pct(previous)}</td><td class="num">${pct(v1)}</td><td>${gain(a.p10)}</td><td>${gain(a.worst)}</td>
 <td class="num">${pct(a.drop_rate,1,false)}</td><td class="num">${a.formal?a.passed:"—"} / ${a.cells}</td><td class="num">${num(r.training.games)}</td></tr>`).join("")}
 </tbody></table>`:'<p style="padding:20px">该组未采样。</p>';
 $("compare-note").textContent="通过数为横线时，该组没有场景具备正式验收资格。训练场数为该专精全部训练计分场数。一代是基础 MLP，上轮是上一轮封存的模型。";
}
function selectSpec(key,fromTable=false) {
 chosen=key;
 const r=d.specs[chosen];
 const section=fromTable?$("subgroup").value:"all";
 const cells=r.cases.filter(c=>match(c,section)).sort((a,b)=>a.gain-b.gain);
 caseID=cells.length?cells[0].cid:r.worst;
 $("picker").value=key;
 for(const el of document.querySelectorAll("[data-spec]"))el.classList.toggle("current",el.dataset.spec===chosen);
 detail();
 if(fromTable){location.hash="inspect";$("inspect").scrollIntoView({block:"start"});}
}
function detail(){
 const r=d.specs[chosen],a=r.all, conf=r.configs;
 const context=conf.scenes.training, last=r.previous!=null?"上轮":"一代";
 const change=r.paired_previous?.mean??r.change;
 $("selection").innerHTML=`<div class="panel">
 <div class="detail-row"><div><h3 class="specname"><span class="dash moniker" style="background:${r.color}"></span>${esc(r.name)}</h3>
 <div class="subline">${metricLabel(r)}　·　${esc(conf.heroes.join("  /  "))}</div></div>
 <div class="pill ${r.guard?"amber":""}">${r.guard?"开发集建议保留一代":"开发集通过回归检查"} · ${d.sources[r.selection]}</div></div>
 ${statstrip(stat("提交模型相对原版",pct(a.gain),last+" "+pct(r.previous??r.v1),tone(a.gain)),
 stat("提交模型减"+last,raw(change*100,3),"单位为百分点",tone(change)),
 stat("最差收益",pct(a.worst),"P10 为 "+pct(a.p10),tone(a.worst)),
 stat("退化场景",a.negative+" / "+a.cells,"平均推理 "+round(r.latency_us,1)+" µs"))}
 <div class="grid chart-area"><div><h4>未见配置的收益</h4>
 ${bars(groupsFor(r))}
 <div class="explain">中途接管按整场计 ${gain(r.groups.takeover?.gain)}，仅比较切点后的累积伤害为 ${gain(r.suffix)}。</div></div>
 <div><h4>训练覆盖</h4>
 ${labellist([["训练模拟",num(r.training.games)+" 场"],["天赋 / 装备签名",conf.talents+" / "+conf.equipment],
 ["平均装等区间",round(conf.level_min,1)+" – "+round(conf.level_max,1)],
 ["基础目标数",context.targets.join(" · ")],["PPO 对局 / 配置",num(r.training.ppo)+" / "+r.training.active_contexts],
 ["权重占用",round(r.model.weights/1024,1)+" KiB"]])}</div></div>
 <p class="explain">${dry?"演练":"主盲测"} ${num(a.pairs)} 对，95% 描述区间为 ${ci(a.ci95)}。提交模型和${last}在 ${num(r.paired_previous?.changed??r.paired_prior.changed)} 对中得到不同 DPS。${r.extra?`新种子复测另有 ${num(r.extra.pairs)} 对，收益 ${gain(r.extra.gain)}。`:""}</p>
 ${r.proposal!=null?`<p class="explain">一代相对原版 ${gain(r.v1)}，本轮新候选 ${gain(r.proposal)}。${r.retained?"开发集选模后沿用了上轮权重。":"本轮更新了提交权重。"}直接定向技能 ${num(r.heads.v2.direct_skills.length)} 个。</p>`:""}</div>
 <div class="row subheading"><span>全部场景 · 低收益优先</span><span class="muted small">选择一行查看每批收益与资格</span></div>`;
 $("case-list").innerHTML=`<table><thead><tr><th>场景</th><th>未见条件</th><th>战斗</th><th>装等</th><th>原版 DPS</th><th>${last} DPS</th><th>提交模型 DPS</th><th>提交模型收益</th><th>配对数</th></tr></thead>
 <tbody>${r.cases.slice().sort((a,b)=>a.gain-b.gain).map(c=>`<tr data-case="${c.cid}"><td><button class="tablelink">${c.cid.replace("test_","#").replace("train_","T")}</button></td><td>${d.groups[c.kind]||"演练"}</td><td>${esc(c.description)}</td>
 <td class="num">${round(c.ilvl,1)}</td>${["native",r.previous!=null?"previous":"v1","v2"].map(tag=>`<td class="num">${num(c.dps[tag])}</td>`).join("")}<td>${gain(c.gain)}</td><td class="num">${num(c.pairs)}</td></tr>`).join("")}</tbody></table>`;
 inspectCase();
 step=r.gen.length-1;
 showTraining();
}
function inspectCase(){
 const r=d.specs[chosen],c=r.cases.find(row=>row.cid===caseID),s=c.scene;
 for(const el of document.querySelectorAll("[data-case]"))el.classList.toggle("current",el.dataset.case===caseID);
 const boost=s.lust<0?"嗜血覆盖关闭":s.lust===0?"起手嗜血":s.lust+" 秒嗜血";
 const pot=s.potion===null?"原配药水":s.potion?"允许药水":"禁用药水";
 const waves=s.waves.map(([t,d,n])=>`${t} 秒加入 ${n} 个目标，持续 ${d} 秒`).join("。");
 $("case-info").innerHTML=`<div class="panel"><div class="row"><h3>${esc(c.cid)} &nbsp;·&nbsp; ${esc(c.hero_name)}</h3>${tagged(c.formal?(c.passed?"已通过":"未通过"):"证据不足")}</div>
 <p class="muted small note">${esc(c.description)}　·　${boost}　·　${pot}　·　延迟 ${s.lag} ms</p>
 ${waves?`<p class="small muted">${waves}。</p>`:""}
 <div class="three">${c.batch_gains.map((v,i)=>`<div><span class="small muted">第 ${i+1} 批 · ${c.per_batch} 对</span><b>${gain(v,3)}</b></div>`).join("")}</div>
 <div class="paired small"><span>提交模型相对原版 ${gain(c.gain,3)}</span><span>校正下界 ${gain(c.lower_over_base,3)}</span>
 <span>功效 ${pct0(c.power)}</span><span>要求每批 ${num(c.required_n)} 对</span></div>
 <p class="small"><strong>${reasonText(c)}</strong></p>
 ${c.actual_switch?`<p class="explain">平均实际切点 ${round(c.actual_switch.mean)} 秒。仅切点后收益为 ${gain(c.metrics.suffix_gain)}。</p>`:""}</div>`;
}


function showTraining(){
 const r=d.specs[chosen];
 $("trace").innerHTML=`<div class="grid">
 <div class="panel">
 <div class="row title-row"><h3>每代保留的策略</h3>${tagged("仅训练集")}</div>
 <div class="legend row"><span><b></b>提交模型保留权重</span><span><b class="ref"></b>一代</span><span>固定场景 · 相对原版</span></div>
 <div class="chart-area" id="curve"></div>
 <div class="generation"><label for="step">查看代数</label><input type="range" id="step" min="0" max="${r.gen.length-1}" value="${step}" step="1" ${r.gen.length<2?"disabled":""}><strong id="gen-label" class="num"></strong></div>
 <div id="gen-info" class="small chart-foot" aria-live="polite"></div></div>
 <div class="panel">
 <h3>输入消融</h3><p class="explain">完整策略收益减去逐项屏蔽后的收益。正值表示这部分输入在抽测中有帮助。</p>
 ${labellist(Object.entries({no_history:"近期历史",no_config:"静态角色配置",no_mechanics:"动态机制",no_targets:"直接选择目标"}).map(([k,v])=>[v,gain(r.ablations[k]?.delta,3," 个百分点")]))}
 <p class="explain">每项 ${r.ablations.no_history?.n??0} 个预选场景。仅屏蔽新增输入，一代里已有的信息仍保留。</p>
 <div class="paired small"><span>旧状态维度 ${r.signals.width}</span><span>基础状态 256 维</span><span>专精与目标 128 维</span><span>静态配置 ${d.static_width} 维</span></div>
 <p class="explain">${r.configs.prior?`训练前观察到 ${r.signals.x_inv_zero_varied} 个有变化的旧输入曾被归一化置零，其中 ${r.signals.x_distinct_gain} 个未被其余信号重复覆盖。`:"该专精的一代权重源于早期的固定起手示范。"}</p>
 </div></div>`;
 $("step").oninput=e=>{step=Number(e.target.value);draw();};
 draw();
}
function draw(){
 if(!$("curve"))return;
 const r=d.specs[chosen],g=r.gen,t=g[step];
 const w=Math.max(208,Math.round($("curve").getBoundingClientRect().width)), h=184,L=68,R=w-15,T=14,B=h-28;
 const vals=g.flatMap(t=>[t.retained,t.v1]);
 let hi=Math.max(...vals),lo=Math.min(...vals);
 const spread=Math.max(.0002,(hi-lo)*.18); hi+=spread;lo-=spread;
 const mid=(hi+lo)/2;
 const X=i=>L+(R-L)*(i/Math.max(1,g.length-1)),Y=y=>B-(B-T)*(y-lo)/(hi-lo);
 const ys=[hi,mid,lo];
 const color="#0a7664";
 const path=k=>g.map((a,i)=>X(i)+","+Y(a[k])).join(" ");
 const lines=ys.map(v=>`<line x1="${L}" x2="${R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#dfe9e5"/><text x="${L-7}" y="${Y(v)+4}" text-anchor="end">${pct(v,(hi-lo)<.002?3:2)}</text>`).join("");
 $("curve").innerHTML=`<svg width="${w}" height="${h}" role="img" aria-label="一代与保留策略在训练回归面板上的每代收益">${lines}
 <line x1="${X(step)}" y1="${T}" x2="${X(step)}" y2="${B}" stroke="#8eafa8" stroke-dasharray="3 4"/>
 <polyline points="${path("retained")}" stroke="${color}" fill="none" stroke-width="2.6"/>
 <polyline points="${path("v1")}" stroke="#b37a35" fill="none" stroke-dasharray="5 5" stroke-width="1.9"/>
 ${g.map((a,i)=>`<circle cx="${X(i)}" cy="${Y(a.retained)}" r="${i===step?5:3}" fill="${color}"/>`).join("")}
 <text x="${L}" y="${h-7}">初选</text>
 <text x="${R}" y="${h-7}" text-anchor="end">第 ${r.generations} 代</text></svg>`;
 $("gen-label").textContent=step+" / "+r.generations;
 $("gen-info").innerHTML=`第 ${step} 代保留权重 ${gain(t.retained,3)}，一代 ${gain(t.v1,3)}。${step?`本代${t.accepted?"采纳新策略":"保留原权重"}，PPO 采集 ${t.ppo} 场，初筛第一名相对原权重 ${pp(t.effect,3)}。${t.confirmed==null?"未进入独立复核。":"复核差值 "+pp(t.confirmed,3)+"。"}`:"初选从三个模仿学习候选中选择。"}<p class="explain">开发集为全部条件选出一个权重。盲测使用 ${esc(r.winner)}，与本图的训练期优胜者可能不同。</p>`;
}
function stageBlock(){
 let map=[["示范与泛化",["boot","generalize","select"],"#117263"],
 ["进化与 PPO",["evolve"],"#349789"],["开发验证",["freeze_dev","dev"],"#536e9e"],
 ["主盲测",["freeze_test","test"],"#9a7342"],["补充复测",["extra"],"#c79850"],["汇总导出",["publish"],"#b3c5c0"]];
 const groups=map.map(([name,keys,col])=>[name,keys.reduce((n,k)=>n+(d.time[k]?.seconds||0),0),col]).filter(z=>z[1]>0);
 return `<div class="allocation" role="img" aria-label="各阶段用时占比">${groups.map(([v,sec,col])=>`<div style="flex:${sec};background:${col}"></div>`).join("")}</div>
 ${labellist(groups.map(([v,sec,col])=>[`<i class="stage-dot" style="background:${col}"></i>${v}`,`${round(sec/60,2)} 分钟 · ${pct0(sec/d.elapsed)}`]))}`;
}
function resource(){
 const hw=d.hardware[d.hardware.length-1],gpu=d.resource.all.gpu_pct,vram=d.resource.all.vram_mib,cpu=d.cpu;
 const overall=d.class_averages.all;
 const changes=overall.paired.v1;
 $("measure").innerHTML=`<div class="grid">
 <div class="panel"><div class="row"><h3>计算预算</h3>${tagged(elapsed+" 分钟")}</div>
 ${stageBlock()}
 <p class="explain">运行时间从正式控制器启动开始。资源申请、环境准备、冒烟测试与下载不计入。</p>
 </div>
 <div class="panel"><div class="row"><h3>实际资源</h3>${tagged(esc(hw.accelerator))}</div>
 ${labellist([["CPU 工作进程",hw.workers],["SimC 累计 CPU 时间",round(cpu.sim_cpu/3600,2)+" 核时"],
 ["SimC 平均并发",round(cpu.sim_cores)+" 核，"+pct0(cpu.sim_share)],
 ["进程树抽样",cpu.tree_share==null?"—":pct0(cpu.tree_share)+" · "+round(cpu.measured_seconds/60,1)+" 分钟"],
 ["GPU 均值 / 峰值",gpu?round(gpu.mean,1)+"% / "+round(gpu.max,1)+"%":"未采样"],
 ["显存采样峰值",vram?num(vram.max)+" MiB":"未采样"],
 ["训练函数总用时",round(d.fit_seconds,1)+" 秒"],
 ["模拟吞吐量",round(d.stats.episodes/d.elapsed,1)+" 场 / 秒"]])}
 <p class="explain">CPU 按子进程记账，另核对进程树。GPU 为定时抽样，可能漏掉短内核。训练函数用时包含样本准备，可与 CPU 仿真重叠。</p>
 </div>
 </div>
 ${statstrip(stat("PPO 完整对局",num(overall.training.ppo),num(overall.training.steps)+" 个策略步骤"),
 stat("DAgger 标签",num(overall.training.dagger),num(d.stats.queries)+" 次查询"),
 stat("候选采纳 / 总代数",num(overall.training.promotion)+" / "+num(d.generations),"训练集筛选"),
 stat("本地已校验快照",num(d.host.snapshot_count),"任务重试 "+num(d.proof.retries)+" 次"))}
 <div class="panel methods">
 <h3>如何判断是否通过</h3>
 <p class="small muted"><strong>场景配对。</strong>在相同装备、天赋、目标、时长、延迟、嗜血和药水设置下，各策略使用成对随机种子。中途接管先由原版运行，再核对接管时刻、已造成伤害、入口调用次数和用药状态。</p>
 <p class="small muted"><strong>固定门槛。</strong>每场景三批种子，每批至少 200 对且设计功效达到 90%。平均提升不低于 0.5%，三批均为正，单侧配对 t 检验经 Bonferroni 校正后下界大于零。校正家族为 ${num(d.gate)} 项。${!dry?conclusion():"本页是训练配置演练。"}</p>
 <p class="small muted"><strong>泛化边界。</strong>收益取同场景平均 DPS 之比减一，再对场景等权。统计区间只覆盖选中场景内的随机种子误差。未见表示相对于当前训练、开发面板的新签名。属性预算和部分装等使用合成干预，不能据此保证游戏内可获得性。</p>
 <p class="small muted"><strong>观测边界。</strong>模型使用当前属性、资源、技能读数、合法掩码与最近 12 次非强制决策。剩余时间根据已过时间和分桶血量估计。部分职业机制、宠物指令和原生固定动作仍由模拟器处理。接管状态由真实战斗前缀产生，未穷尽任意资源和冷却组合。</p>
 </div>`;
 $("footer").innerHTML=`Relay　/　${hdr}　·　${stamp}　·　${d.proof.valid?"原始证据复核完成":"待核验"}　·　${d.host.status==="released"?"训练实例已释放":"本地演练"}<br>实验协议　<code>${d.protocol}</code><br>权重和种子封存　<code>${d.lock}</code>`;
}
function boot(){
 $("picker").innerHTML=roster.map(r=>`<option value="${r.key}">${esc(r.name)}${r.team?" · 团队":""}</option>`).join("");
 $("subgroup").onchange=rank;
 $("sort").onchange=rank;
 $("picker").onchange=e=>selectSpec(e.target.value);
 $("ranking").onclick=e=>{const row=e.target.closest("[data-spec]"); if(row)selectSpec(row.dataset.spec,true);};
 $("case-list").onclick=e=>{const row=e.target.closest("[data-case]");if(row){caseID=row.dataset.case;inspectCase();$("case-info").scrollIntoView({block:"nearest"});}};
 $("focus-conditions").onchange=spotlight;
 $("focus-grid").onclick=e=>{const tag=e.target.closest("[data-inspect]");if(tag)selectSpec(tag.dataset.inspect,true);};
 headline();spotlight();rank();selectSpec(chosen);resource();
 window.addEventListener("resize",draw);
 function watch(){
 const id=Array.from(document.querySelectorAll("main>section")).filter(e=>e.getBoundingClientRect().top<160).pop()?.id||"overview";
 for(const a of document.querySelectorAll("nav a")){
  if(a.hash==="#"+id)a.setAttribute("aria-current","location");else a.removeAttribute("aria-current");
 }
 }
 watch();window.addEventListener("scroll",watch,{passive:true});
 reportPrint();
 document.body.dataset.ready="yes";
}

const priorities=["rogue_assassination","death_knight_frost","shaman_enhancement"].filter(k=>d.specs[k]);
const combatFields={
 rogue_assassination:[["双毒同时存在","paired_poison_target_share","目标槽"],["绞喉覆盖","garrote_target_share","目标槽"],["割裂覆盖","rupture_target_share","目标槽"],["增效满层溢出","amplifying_overflow_share","增效命中"]],
 death_knight_frost:[["杀戮机器满层覆盖","km_overflow_share","触发"],["白霜满层覆盖","rime_overflow_share","触发"],["符文恢复通道空闲","rune_idle_share","决策帧"],["直接恢复符文溢出","rune_grant_overflow_share","直接回复"]],
 shaman_enhancement:[["漩涡武器溢出","mw_overflow_share","总获得机会"],["漩涡武器满层","mw_at_cap_share","决策帧"],["风暴打击重置","strike_resets","每场次数"],["炽热之手生效","hot_hand_share","决策帧"]]
};
function eventRows(k,context="all"){
 const r=d.specs[k],group=r.mechanisms?.[context];
 if(!group)return [];
 return combatFields[k].map(([label,field,basis])=>{
  const show=a=>field==="strike_resets"?round(group[a]?.per_fight[field]):pct(group[a]?.rates[field],2,false);
  return {fields:[label,basis,show("previous"),show("proposal"),show("v2")]};
 });
}
function spotlight(){
 const box=$("spotlight");
 if(!d.third||!priorities.length){box.hidden=true;return;}
 const chosenGroup=$("focus-conditions").value;
 const keys={all:"全场景",single:"固定单目标",multi:"固定多目标",waves:"增援",takeover:"中途接管"};
 const total=priorities.reduce((sum,k)=>sum+d.specs[k].cpu_share,0);
 $("focus-note").textContent=`三专精合计占训练模拟 CPU 的 ${pct0(total)}。上轮、新候选和提交模型均以原版 SimC 为共同基准。新候选仅用于诊断。`;
 $("focus-grid").innerHTML=priorities.map(k=>{
  const r=d.specs[k],values=eventRows(k,chosenGroup);
  const group=r.mechanisms?.[chosenGroup];
  const cells=r.cases.filter(c=>chosenGroup==="single"?c.scene.n===1&&!c.scene.waves.length:chosenGroup==="multi"?c.scene.n>1&&!c.scene.waves.length:match(c,chosenGroup));
  const mean=arm=>average(cells.map(c=>c.gains[arm]).filter(Number.isFinite));
  const mini=values.length?`<table><thead><tr><th>事件</th><th>上轮</th><th>新候选</th><th>提交</th></tr></thead><tbody>${values.map(({fields:[name,basis,...vals]})=>`<tr><td>${name}<small>${basis==="每场次数"?"每场平均":"占比按"+basis}</small></td>${vals.map(value=>`<td>${value}</td>`).join("")}</tr>`).join("")}</tbody></table>`:'<p class="small muted">此组无数据。</p>';
  return `<article class="panel specimen"><div class="row title-row"><h3><span class="dash" style="background:${r.color}"></span>${esc(r.name)}</h3>${tagged(r.retained?"沿用上轮":"更新权重")}</div>
   <div class="explain small">训练 CPU ${pct(r.cpu_share,2,false)}　·　${num(r.training.games)} 场　·　${num(r.generations)} 代</div>
   <div class="trio">${[["上轮","previous"],["新候选","proposal"],["提交","v2"]].map(([label,arm])=>`<div><span>${label}</span><strong>${gain(mean(arm))}</strong></div>`).join("")}</div>
   ${mini}
   <div class="footlink row"><span class="small muted">${keys[chosenGroup]} · ${num(group?.v2.fights)} 对</span><button class="tablelink" data-inspect="${k}">复盘场景 →</button></div></article>`;
 }).join("");
}
function additionalPages(sheet,table){
 if(!d.third)return "";
 const control=sheet(5,"上轮模型与本轮新候选",`<p class="muted">每列收益均相对同场原版。两列差值均以原版为分母，单位为百分点。CPU 占比按训练模拟子进程的实际时间计算。</p>
 ${table(["专精","CPU 占比","上轮","新候选","提交","候选减上轮","提交减上轮","权重"],roster.map(r=>({team:r.team,fields:[esc(r.name),pct(r.cpu_share,2,false),gain(r.previous),gain(r.proposal),gain(r.all.gain),gain(r.paired_proposal?.mean,3,""),gain(r.paired_previous?.mean,3,""),r.retained?"沿用":"更新"]})))}
 <div class="notes"><p>上轮和本轮共用全新的盲测角色与配对种子。每个专精在开发集上冻结唯一提交。若候选没有通过开发集的均值和低分位回归检查，沿用上轮权重。</p>
 <p>新候选为开发评分最高且参数区别于上轮的权重，只作描述，不参加第二次选模。完全相同的权重共享同一组仿真结果。</p></div>`);
 const events=sheet(6,"重点专精的机制复核",`<p class="muted">实际触发按主测战斗汇总，状态按可决策时刻或目标槽位统计。分母见表。数值变化本身不能说明伤害变化的原因。</p>
 ${priorities.map(k=>{
   const r=d.specs[k],a=r.mechanisms?.all;
   if(!a)return "";
   const use=k==="rogue_assassination"?`双毒均有触发 ${num(a.v2.both_triggered_fights)} 场`:`已启用 ${r.heads.v2.direct_skills.length} 个直接选目标技能`;
   return `<h2>${esc(r.name)}　·　${r.retained?"沿用上轮":"更新权重"}</h2>
    <p class="muted">${num(r.configs.train_configs)} 个训练配置　/　每组 ${num(a.v2.fights)} 场　/　${use}</p>
    ${table(["事件","分母","上轮","新候选","正式提交"],eventRows(k),true)}`;
 }).join("")}
 <div class="notes"><p>中途接管采用原生起手，事件包含接管之前的共同前缀。目标槽位覆盖与按秒计算的覆盖不同。横线表示无对应观测。普通的切换主目标与技能直接施放到另一目标分别记录。</p></div>`);
 return control+events;
}

function reportPrint(){
 const h=d.hardware[d.hardware.length-1],c=d.cpu;
 const sheet=(i,title,body)=>`<article class="sheet" data-sheet="${i}">
 <div class="paperhead row"><strong>Relay &nbsp; / &nbsp; APL 03</strong><span>${hdr}　·　${stamp}</span></div>
 <div class="row"><h1>${title}</h1>${i===1?`<span class="pill ${!active?"amber":""}">${statStatus}</span>`:""}</div>
 <div class="bodybox">${body}</div>
 <div class="sheetfoot row"><span>游戏数据 ${d.game}　 /　 SimC ${d.source}　 /　 协议 ${d.protocol.slice(0,14)}</span><b>0${i}　 /　 0${d.third?6:4}</b></div></article>`;
 const table=(head,rows,roomy=false)=>`<table class="${roomy?"roomy":""}"><thead><tr>${head.map(v=>`<th>${v}</th>`).join("")}</tr></thead>
 <tbody>${rows.map(({fields,team})=>`<tr class="${team?"unit":""}">${fields.map(v=>`<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
 const cohort=actors;
 const stage=d.class_averages.all;
 const meanLabel=`${cohort.count} 个个人 DPS 专精等权均值`;
 const groupRows=Object.entries({joint_in:"域内合计",talent:"未见天赋",gear:"未见装备",joint:"两者均未见",low:"低装等外推",normal:"正常起手",takeover:"中途接管",waves:"动态增援"}).flatMap(([name,lbl])=>{
   const a=cohort.groups[name];return a?[{fields:[lbl,a.cells,num(a.pairs),gain(a.gain),gain(a.p10),gain(a.worst),pct0(a.drop_rate)]}]:[];
 });
 const comp=cohort.paired.v1;
 const teamNote=teams.length?`增辉以固定五人队总 DPS 计分，提交模型相对原版 ${gain(teams[0].all.gain)}，单独报告。`:"";
 const admission=dry?"本材料仅用于流程演练。":conclusion();
 const foot=`<p>正号表示优于原版。退化率为低于原版的场景比例，P10 为场景增益第 10 百分位。均值采用每个场景的 DPS 均值之比减一，再做等权平均。增辉使用五人队总 DPS。</p>`;
 const a=sheet(1,"自适应 APL 评估",`<p class="muted">${coverage}。样本包含未见配置、接管状态和动态增援。${teamNote}</p>
 <div class="grid"><div class="panel hero"><div class="small">${meanLabel}</div><strong class="num ${tone(cohort.mean)}">${pct(cohort.mean)}</strong>
 <p class="small">提交模型相对原版<br>95% 描述区间 ${ci(scores.ci95)}</p>
 <p class="phrase">${cohort.positives} 个专精均值高于原版，${cohort.beat_v1} 个高于一代。</p></div>
 <div class="panel"><h3>未见配置下的提交模型收益</h3>${bars(groupsFor(cohort))}
 <p class="muted">一代相对原版 ${gain(cohort.v1)}。<br>提交模型减一代 ${pp(comp.mean,3)}。</p></div></div>
 ${statstrip(stat("已计分模拟",num(d.proof.episodes)),stat("训练场数",num(stage.training.games)),stat("盲测配对",num(testCounts.paired)),stat("覆盖场景",measured+" / "+planned))}
 <div class="verdict"><strong>验收结论　</strong>${admission}</div>
 <h2>各类场景的表现 · 个人 DPS</h2>${table(["条件","场景数","配对数","均值","P10","最差","退化率"],groupRows,true)}
 <div class="notes"><p>域内不含低装等外推。接管和增援与其他组别有交叉，不可相加。中途接管一列按整场计，只看接管后累计伤害时均值为 ${gain(cohort.suffix)}。</p>
 <p>每场景检查三个独立批次均为正、平均提升至少 0.5%、校正下界大于零。单次高收益或专精均值为正均不足以证明稳定超过原版。95% 描述区间只覆盖固定面板内的种子误差。</p></div>`);
 const b=sheet(2,"逐专精收益与训练场次",`<p class="muted">个人 DPS 按提交模型均值从高到低排序。训练场数含对照、候选筛选和回归复测，不含预热、开发验证及盲测。</p>
 ${table(["专精","训练场数","PPO 场数","一代","提交模型","P10","最差","退化率"],roster.map(r=>({team:r.team,fields:[esc(r.name),num(r.training.games),num(r.training.ppo),pct(r.v1),gain(r.all.gain),pct(r.all.p10),pct(r.all.worst),pct0(r.all.drop_rate)]})))}
 <div class="notes">${foot}<p>平衡、湮灭、增辉是实验专精。一代对照与上轮封存模型分别计分。PPO 场数是训练场数的子集。封存后没有根据盲测成绩重新选择策略。</p></div>`);
 const gval=(r,k)=>gain(r.groups[k]?.gain);
 const j=sheet(3,"泛化表现与最差场景",`<p class="muted">使用与上一页相同的专精顺序。五组收益均相对原版，最差场景编号可在工作簿的主盲测表按专精和配置 ID 查询。</p>
 ${table(["专精","未见天赋","未见装备","两者未见","低装等","接管全程","最差 ID"],roster.map(r=>({team:r.team,fields:[esc(r.name),...["talent","gear","joint","low","takeover"].map(k=>gval(r,k)),esc(r.worst)]})))}
 <div class="notes"><p>天赋与装备以模拟器实际激活的节点等级、装备、套装及效果签名划分。训练平均装等门槛为 ${d.minimum}。低装等组合单独外推，部分装备和副属性使用合成干预。</p><p>接管前沿用原版决策，控制配对种子、已造成伤害、接管时刻、入口调用次数和用药记录。接管状态来自实际模拟，尚未覆盖任意资源、充能与冷却组合。</p></div>`);
 const abRows=Object.entries({no_history:"近期历史",no_config:"静态配置",no_mechanics:"动态机制",no_targets:"直接选择目标"}).flatMap(([k,label])=>{
 const v=cohort.paired[k];
 return v?[{fields:[label,num(v.cells),num(v.pairs),gain(v.mean,3,""),raw(v.ci95[0]*100,3),raw(v.ci95[1]*100,3),num(v.changed)]}]:[];
 });
 const rep=cohort.replication;
 const z=sheet(4,"训练记录与验证边界",`<p class="muted">正式计时 ${elapsed} 分钟。${h.accelerator}，${h.workers} 个 CPU 工作进程。${d.host.status==="released"?"云端实例已释放。":""}计分总数不计 ${num(d.stats.warmups)} 场预热。</p>
 <div class="grid"><div class="panel"><h3>计算时间</h3>${stageBlock()}</div><div class="panel"><h3>资源和训练信号</h3>
 ${labellist([["SimC 累计 CPU",round(c.sim_cpu/3600)+" 核时"],["SimC 并发",round(c.sim_cores)+" 核"],
 ["GPU 抽样均值",d.resource.all.gpu_pct?round(d.resource.all.gpu_pct.mean,2)+"%":"未采样"],
 ["拟合函数用时",round(d.fit_seconds,1)+" 秒"],["DAgger 标签",num(stage.training.dagger)],
 ["进化采纳",num(stage.training.promotion)+" / "+num(d.generations)+" 代"],["全专精提交模型推理均值",round(stage.latency.v2.us)+" µs"]])}</div></div>
 <h2>输入消融 · 个人 DPS</h2>
 ${table(["屏蔽项","场景","配对","差值","95% 下限","95% 上限","分数变化对数"],abRows,true)}
 <p class="muted">差值为完整策略比屏蔽策略多出的收益，单位为百分点。只屏蔽提交模型新增输入，一代的原有信号保留。区间为配对描述统计。每次推理用时包含先验、条件头与合法采样，未计状态构造。</p>
 <h2>验收与复现</h2><div class="notes">
 <p><strong>隔离。</strong>每个专精训练一套条件 MLP。开发集确定提交权重，独立盲测禁止更新参数。共有 ${num(d.proof.checkpoints)} 次提交记录，${num(d.proof.seed_blocks)} 个互不重叠的评估种子区间。开发集建议 ${cohort.initial_guard} 个个人 DPS 专精保留旧版。</p>
 <p><strong>门槛。</strong>单侧配对 t 检验、Bonferroni 校正 ${d.gate} 项、家族错误率 5%。每批至少 200 对，设计功效 90%。${rep?`补充复测另有 ${num(rep.confirm.pairs)} 对个人 DPS 配对，均值 ${gain(rep.confirm.gain)}，不并入主检验。`:"没有额外复测数据并入主检验。"}</p>
 <p><strong>局限。</strong>GPU 定时抽样可能漏掉短内核。拟合函数用时与 CPU 模拟可重叠。采样的战斗状态和机制有限，结果只描述本次离线面板。估计剩余时间只使用已过时间和分桶血量。</p>
 <p>提交摘要　<code>${d.lock}</code></p></div>`);
 $("paper").innerHTML=a+b+j+z+additionalPages(sheet,table);
}
boot();

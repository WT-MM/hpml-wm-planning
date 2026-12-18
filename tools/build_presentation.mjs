// Legacy builder: Ethan's December 16, 10-slide integration draft.
// The final 14-slide deck is docs/HPML_Final_Presentation_Team28.pptx (PR #10).
// This script does not rebuild that final deck or its embedded speaker notes.
// Run with NODE_PATH set to the bundled artifact-tool node_modules directory.
// PRESENTATIONS_SKILL and RUNTIME_PYTHON locate the validation helpers.
import fs from 'node:fs/promises';
import path from 'node:path';
import {execFileSync} from 'node:child_process';
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
const root=process.cwd(), build=path.join(root,'.build','legacy-presentation');
const finalPath=process.env.DECK_OUTPUT ? path.resolve(process.env.DECK_OUTPUT) : path.join(build,'HPML_Presentation_Integration_Draft_10slides.pptx');
if(finalPath===path.join(root,'docs','HPML_Final_Presentation_Team28.pptx')) {
  throw new Error('This legacy builder only recreates the earlier 10-slide draft. Choose a separate DECK_OUTPUT; the final 14-slide deck must be preserved.');
}
console.warn('Legacy presentation builder: recreating the earlier 10-slide integration draft. Use docs/HPML_Final_Presentation_Team28.pptx for the final presentation.');
process.env.RUNTIME_NODE_MODULES ??= process.env.NODE_PATH;
const require=createRequire(import.meta.url);
const {Presentation,PresentationFile}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')));
const skill=process.env.PRESENTATIONS_SKILL;
if(!skill || !process.env.RUNTIME_PYTHON) throw new Error('Set PRESENTATIONS_SKILL and RUNTIME_PYTHON.');
const {finalizePresentation,makeSpeakerNotesParagraphs,applyPresentationChartFont}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')));
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await import(pathToFileURL(path.join(skill,'container_tools/native_layout_slots.mjs')));
await fs.mkdir(path.join(build,'slides'),{recursive:true});
const metrics=JSON.parse(await fs.readFile('docs/generated/metrics.json','utf8'));
const p=Presentation.create({slideSize:{width:1280,height:720}});
p.theme.defaultFont='Arial';
const navy='#173047', teal='#167D9A', muted='#566778';
const master=p.masters.add('Academic');
addSlideNumber(master,{position:{left:1170,top:676,width:50,height:20},style:{fontFamily:'Arial',fontSize:'10pt',color:muted}});
const layout=p.layouts.add('Content');layout.setParentLayoutId(master.id);
const titleSlot=defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:{left:56,top:40,width:1168,height:82},style:{fontFamily:'Arial',fontSize:'29pt',bold:true,color:navy,insets:0}});
const subSlot=defineLayoutSlot(layout,{name:'Subtitle',type:'subtitle',index:1,position:{left:56,top:130,width:1168,height:60},style:{fontFamily:'Arial',fontSize:'16pt',color:muted,insets:0}});
const footSlot=defineLayoutSlot(layout,{name:'Source',type:'body',index:2,position:{left:56,top:672,width:1090,height:28},style:{fontFamily:'Arial',fontSize:'9pt',color:muted,insets:0}});
const notes=[];
function txt(s,text,x,y,w,h,size=22,color=navy,bold=false){const a=s.shapes.add({geometry:'textbox',name:text.slice(0,50),position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});a.text=text;a.text.style={fontFamily:'Arial',fontSize:`${size}pt`,color,bold,insets:0};return a;}
function rect(s,x,y,w,h,fill){return s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{style:'solid',fill:'none',width:0}});}
function slide(title,sub,cues,sources){const s=p.slides.add({layoutId:layout.id});fillLayoutSlot(s,titleSlot,title);fillLayoutSlot(s,subSlot,sub.replace(/\.$/,''));fillLayoutSlot(s,footSlot,'Team 28  •  HPML final project  |  '+sources[0]);s.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources});notes.push({title,cues,sources});return s;}
function rows(s,items){items.forEach(([heading,body],i)=>{const y=210+i*101;txt(s,heading,60,y,310,64,21,teal,true);txt(s,body,395,y,817,82,20);});}
function table(s,values,widths,top=214,height=370){const t=s.tables.add({rows:values.length,columns:values[0].length,left:56,top,width:1168,height,columnWidths:widths,values});t.borders.assign({style:'solid',fill:'#D9E3E9',width:1});for(let r=0;r<values.length;r++){t.rows[r].height=height/values.length;for(let c=0;c<values[0].length;c++){const cell=t.getCell(r,c);cell.fill=r===0?navy:r===values.length-1?'#E7F2F5':r%2?'#F4F7F9':'#FFFFFF';cell.text.style={fontFamily:'Arial',fontSize:'17pt',color:r===0?'#FFFFFF':navy,bold:r===0||r===values.length-1};}}return t;}
function chart(s,title,categories,values,x,width,max,format='0.0',color=teal){const c=s.charts.add('bar',{position:{left:x,top:228,width,height:350},title,titleTextStyle:{typeface:'Arial',fontSize:'21pt',fill:navy},categories,series:[{name:title,values,fill:color,valuesFormatCode:format}],hasLegend:false,barOptions:{direction:'column',grouping:'clustered',gapWidth:95},chartFill:'#FFFFFF',chartLine:{style:'solid',fill:'none',width:0},xAxis:{textStyle:{typeface:'Arial',fontSize:'17pt',fill:navy}},yAxis:{min:0,max,numberFormatCode:format,textStyle:{typeface:'Arial',fontSize:'15pt',fill:muted},majorGridlines:{style:'solid',fill:'#DFE6EA',width:1}},dataLabels:{showValue:true,position:'outEnd',numberFormatCode:format,numberFormatSourceLinked:false,textStyle:{typeface:'Arial',fontSize:'18pt',fill:navy}}});applyPresentationChartFont(c,{fontFamily:'Arial'});return c;}
let s=slide('Accelerating world-model planning','Reference-conditioned draft-and-verify rollouts',[
'Introduce the project as reducing the cost of planning with DINO-WM on PushT. The main final result is a speed-quality tradeoff, not a claim of unchanged success.',
'The work combines systems optimizations with a learned draft model. This deck is a local final-presentation draft assembled from the team repository; presenter assignments are not assumed.'
],['WT-MM/hpml-wm-planning; docs/final_results.md']);
rect(s,56,213,7,315,teal);txt(s,'4.80×',91,222,650,120,68,teal,true);txt(s,'lower mean episode planning time',96,349,1060,55,28);txt(s,'48.8% → 44.3% measured task success',96,423,1060,65,25);
txt(s,'Rebecca Yu · Wesley Maa · Harris Chen · Ethan Yang',96,565,1100,40,19);txt(s,'HPML · Team 28 · December 2026',96,609,1050,30,15,muted);
s=slide('Can we make planning cheaper while retaining success?','The original target: at least 1.5× acceleration with task quality retained.',[
'Cross-entropy method, or CEM, repeatedly samples action sequences, rolls them out through the world model, scores their predicted goals and updates the action distribution.',
'At 30 iterations and 300 candidates, the baseline evaluates 9,000 candidate sequences per planning call. Repeating expensive prediction dominates the workload.',
'The strategy has two layers: reduce the cost of each exact rollout, then reduce how many candidates need exact rollouts.'
],['bench/planbench.py; bench/specplan_eval.py']);
['Sample actions','Predict rollouts','Score + select','Update CEM'].forEach((t,i)=>{const x=56+i*298;rect(s,x,255,268,106,i===1?'#E7F2F5':'#F1F4F6');txt(s,t,x+16,287,240,50,20,navy,true);if(i<3)txt(s,'→',x+273,290,25,40,22,teal);});
rows(s,[]);txt(s,'30 iterations × 300 candidates',60,422,1140,55,30,teal,true);txt(s,'Optimize the rollout computation, then draft cheaply and verify selectively.',60,510,1140,90,24);
s=slide('Prediction dominates the baseline planning cost','Profiling identifies the world-model predictor as the main optimization target.',[
'These phase shares come from an instrumented pass in the earlier 16-task open-loop study on an RTX 5090.',
'Prediction takes 95.5% of the official planner time. Caching observations alone therefore has a limited ceiling.',
'This profile motivates fused attention, mixed precision and frame reuse before introducing learned drafts.'
],['results/mid2_all/summary.md (instrumented official pass)']);
chart(s,'Share of planning time (%)',['Prediction','Observation encoding','Other'],[95.5,4.3,.2],56,850,100,'0.0');txt(s,'95.5%',948,281,270,85,45,teal,true);txt(s,'spent predicting\nfuture features',948,384,270,130,24);
s=slide('Systems optimizations established a stronger baseline','Earlier study: 16 paired tasks, one planning call per task; median time.',[
'The earlier systems comparison reduced median plan latency from 71.36 seconds to 9.32 seconds, a 7.66-fold reduction.',
'These selected rows illustrate the progression. The full table also includes caching, TF32, compile-only and reuse-only variants.',
'All selected rows achieved 16 out of 16 success in that small workload. This does not imply equal quality on the harder final evaluation.',
'The final evaluation adds unmasked frame attention and uses a different task workload. Do not multiply the speedups or present a paired 43-fold final claim.'
],['results/mid2_all/summary.md']);
table(s,[['Variant','Median plan (s)','Speedup','Success'],['Released planner','71.36','1.00×','16/16'],['Cache + fused attention','39.99','1.78×','16/16'],['+ FP16','14.28','5.00×','16/16'],['+ frame reuse + compile','9.32','7.66×','16/16']],[535,245,190,198],215,350);txt(s,'Separate workload from the final 600-task comparison.',60,601,1120,40,19,muted);
s=slide('Hybrid drafts cheaply, then verifies with the full model','Reference-conditioned residual prediction plus online correction.',[
'First, compute one full-model reference rollout. The learned model predicts a low-rank residual around that rollout; the residual is zero at the reference action by construction.',
'Score 1,000 draft candidates cheaply, then verify selected candidates with the full world model. The exact reference candidate remains available.',
'Hybrid verifies 90 non-reference candidates in the first ten CEM iterations and 45 in the remaining twenty. It adds ridge correction from recently verified residuals.',
'CEM updates still use verified costs. Approximate ranking can miss good candidates, so exact verification does not guarantee identical planning outcomes.'
],['bench/specplan_eval.py; bench/specplan_models.py; bench/specplan_math.py']);
rows(s,[['1  Anchor','Compute one full reference rollout for the current action plan.'],['2  Draft','Use reference-conditioned G to score 1,000 candidate plans.'],['3  Verify','Evaluate 90 → 45 selected candidates with the full world model.'],['4  Adapt','Update CEM and fit online correction from verified residuals.']]);
s=slide('Final evaluation compares all methods on one protocol','RTX 5090 · optimized compiled full-model baseline · shared task generation',[
'The final saved evaluation uses three seeds, 99 through 101, with 200 sampled task instances per seed and method.',
'Each task has at most two MPC calls, horizon five and five actions taken per call. Early stopping after success affects how many calls contribute to episode time.',
'Reported episode planning time sums GPU-synchronized planner calls. It excludes simulation, loading, goal encoding and warm-up compilation.',
'Tasks sample validation and held-out training episodes with replacement and random offsets. Six hundred instances are not six hundred unique independent episodes.',
'The saved file lacks explicit task IDs and checkpoint hashes. The audit checks seed/order/count alignment and summary consistency, not absent training provenance. eval_mode is false; full plans are consumed despite the warm_start flag.'
],['results/mpc_final_3x200/specplan_eval.json; docs/reproduction.md']);
rows(s,[['600 task instances','3 seeds × 200 samples per method; validation + held-out pool.'],['Short MPC execution','At most 2 planning calls; horizon 5; all 5 actions executed.'],['Planning-only timing','GPU synchronized; simulation and warm-up compilation excluded.'],['Paired comparison','Same generated task order; speedup is a ratio of mean times.']]);
s=slide('Hybrid reduces time and memory, with lower success','Final saved evaluation · 600 task instances per method · mean episode planning time',[
'Hybrid uses 2.673 seconds of mean episode planning time versus 12.830 seconds for optimized full CEM: 4.80-fold speedup.',
'Success falls from 293 of 600 tasks to 266 of 600, or 48.8 to 44.3 percent: a 4.5 percentage-point drop.',
'Peak allocated GPU memory drops from 8.83 to 2.70 GiB. This is PyTorch allocated memory, not total device usage.',
'The 95 percent paired-bootstrap speedup interval is 4.73 to 4.87, conditional on this task set and timing protocol. It does not establish quality equivalence.'
],['docs/generated/metrics.json; results/mpc_final_3x200/specplan_eval.json']);
const labels={'full':'Full · 300','few150':'Full · 150','online:k1000:m60':'Online ridge · 60','norefg:m60':'No-reference G · 60','refg:m60':'Reference G · 60','hybrid:k1000:m90-45':'Hybrid · 90–45'};
const values=[['Method','Time (s)','Speedup','Success','GPU GiB'],...Object.entries(metrics.summary).map(([k,v])=>[labels[k],v.episode_mean_s.toFixed(3),v.speedup_vs_base.toFixed(2)+'×',(v.success_rate*100).toFixed(1)+'%',(v.peak_mem_alloc_mb/1024).toFixed(2)])];
table(s,values,[438,180,180,190,180],210,382);txt(s,'Hybrid: 4.80× faster [95% CI 4.73–4.87]  •  success −4.5 percentage points',60,612,1160,40,18,teal,true);
s=slide('The practical choice is a speed–quality tradeoff','Reducing the full-model candidate budget is a useful comparison.',[
'Compared with full CEM at 150 candidates, Hybrid is 2.46 times faster by the ratio of means, with 2.3 percentage points lower success.',
'The charts use identical method ordering. Success uses the full zero-to-one-hundred-percent scale to avoid exaggerating differences.',
'Reference G separately improves observed success over NoRef G by 6.5 percentage points. Their rank, width and depth are comparable, but their parameter counts and timings are not identical.',
'The practical choice depends on the acceptable success loss. These results do not select a universal winner.'
],['docs/generated/metrics.json; docs/final_results.md']);
const selected=['full','few150','hybrid:k1000:m90-45'];chart(s,'Mean planning time (s)',['Full 300','Full 150','Hybrid'],selected.map(k=>metrics.summary[k].episode_mean_s),56,565,15,'0.00');chart(s,'Task success',['Full 300','Full 150','Hybrid'],selected.map(k=>metrics.summary[k].success_rate),659,565,1,'0.0%');txt(s,'Hybrid vs Full 150: 2.46× faster, with 2.3 percentage points lower success.',60,612,1160,40,19,teal,true);
s=slide('Quality retention still needs stronger evidence','The measured speedup is clear; generalization and reproducibility remain limited.',[
'The original latency target is met on this workload, but equal task success is not established.',
'The evaluation is short-horizon PushT on one GPU type with three seeds. Repeated source episodes limit effective independence; the bootstrap is not cluster-aware.',
'The checkout contains logs and results but not the trained draft checkpoints, hashes or shard manifests. The integration was checked on CPU and does not reproduce the original CUDA experiment.',
'Next validation should freeze unique task identifiers, archive checkpoints and training provenance, and predeclare the acceptable quality margin before a fresh GPU evaluation.'
],['docs/final_results.md; docs/reproduction.md']);
rows(s,[['Observed success loss','Hybrid is 4.5 percentage points below optimized full CEM.'],['Narrow evaluation','One task family; short MPC; three seeds; repeated source episodes.'],['Missing reproduction assets','Draft checkpoints, hashes and training manifests are not in the repo.'],['Next experiment','Freeze task IDs and a quality tolerance; rerun with archived assets.']]);
s=slide('Faster planning is feasible; retained success is unresolved','Systems efficiency and selective verification provide complementary savings.',[
'Close with the measured comparison against the already optimized full-model baseline: 4.80 times lower mean episode planning time and 2.70 GiB peak allocated memory.',
'Always state the quality qualification in the same breath: success is 44.3 percent versus 48.8 percent.',
'The local handoff includes audited metrics, the implementation integration, reproduction instructions and an offline results demo. The demo reads saved results; it does not simulate a fresh robot rollout.',
'If asked what remains, prioritize a fresh frozen evaluation with task IDs, archived checkpoints and a predeclared quality tolerance.'
],['docs/final_results.md; docs/demo.md']);
[['4.80×','lower planning time'],['2.70 GiB','peak allocated memory'],['−4.5 pp','task success vs full']].forEach(([a,b],i)=>{const x=56+i*398;rect(s,x,250,370,230,'#EFF5F7');txt(s,a,x+22,281,330,90,43,i===2?navy:teal,true);txt(s,b,x+22,403,330,65,21);});txt(s,'Next: measure the speedup under a predeclared quality tolerance.',60,552,1160,65,25,navy,true);
const candidate=path.join(build,'final-candidate.pptx');await(await PresentationFile.exportPptx(p)).save(candidate);
await fs.writeFile(path.join(build,'speaker_notes.md'),'# Earlier integration presentation notes (10 slides)\n\nThese notes accompany the December 16 integration draft. Use the [final 14-slide PowerPoint](../../docs/HPML_Final_Presentation_Team28.pptx) and its embedded notes for the presentation.\n\n'+notes.map((n,i)=>`## ${i+1}. ${n.title}\n\n${n.cues.map(c=>'- '+c).join('\n')}\n\nSources: ${n.sources.join('; ')}\n`).join('\n'));
for(let i=0;i<p.slides.items.length;i++){const blob=await p.export({slide:p.slides.items[i],format:'png',scale:1});await fs.writeFile(path.join(build,'slides',`${i+1}.png`),new Uint8Array(await blob.arrayBuffer()));}
console.log('Rendered',p.slides.items.length,'slides');
const repaired=path.join(build,'final-portable.pptx');
execFileSync(process.env.RUNTIME_PYTHON,['tools/fix_chart_workbook_fonts.py',candidate,repaired]);
await finalizePresentation({workspaceDir:root,candidatePath:repaired,finalPath,pythonExecutable:process.env.RUNTIME_PYTHON,integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--require-native-table-slide','4','--require-native-table-slide','7'],fontPolicy:{basis:'design',families:['Arial']},verifyArtifactToolImport:true,explicitTotalSlideCount:10,requiredNativeTableOwnerSlides:[4,7],requiredNativeChartOwnerSlides:[3,8],materializeLiteralChartWorkbooks:true,receiptPath:path.join(build,'deck.validation.json')});
console.log('Earlier 10-slide integration draft validated. Final presentation unchanged.');

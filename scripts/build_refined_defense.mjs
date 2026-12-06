/** Build the connected December defense with the supplied Artifact Tool runtime.
 * Set RUNTIME_NODE_MODULES, RUNTIME_PYTHON and PRESENTATION_SKILL_DIR.
 * Historical evidence stays unchanged. Renders and validator receipts stay local.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
const ROOT=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const MODULES=process.env.RUNTIME_NODE_MODULES;
const SKILL=process.env.PRESENTATION_SKILL_DIR;
if(!MODULES||!SKILL||!process.env.RUNTIME_PYTHON)throw new Error('Set the documented presentation runtime paths');
const {Presentation,PresentationFile}=await import(pathToFileURL(path.join(MODULES,'@oai/artifact-tool/dist/artifact_tool.mjs')));
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(path.join(SKILL,'container_tools/artifact_tool_utils.mjs')));
const revision=process.argv[2]||'1';
const build=path.join(ROOT,'.presentation-build/refined','revision-'+revision);
const validated=path.join(ROOT,'.presentation-build/refined/validated');
await fs.mkdir(build,{recursive:true});await fs.mkdir(validated,{recursive:true});
const read=async p=>JSON.parse(await fs.readFile(path.join(ROOT,p),'utf8'));
const script=await read('reports/defense_2026-12-06/slide_script.json');
if(script.slides.length!==19||script.timing.main_total_seconds!==600)throw new Error('Expected 13 timed slides and six backups');
const rep=await read('data/experiments/round3_2026-11-30/replication_verified/verification.json');
const cross=await read('data/experiments/round3_2026-11-30/context_crossover_verified/verification.json');
const FONT='Arial',C={navy:'#142E50',teal:'#008A9B',blue:'#3268A0',gray:'#50657B',pale:'#EDF3F7',white:'#FFFFFF',red:'#A64636',line:'#C7D5DF'};
const p=Presentation.create({slideSize:{width:1280,height:720}});
const tables=[],charts=[];
function txt(s,str,x,y,w,h,size=26,color=C.navy,bold=false,align='left'){
 const a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0},text:{text:str,style:{typeface:FONT,fontSize:size,color,bold,alignment:align,verticalAlignment:'middle',autoFit:'none',insets:0}}});
 return a;
}
function table(s,cols,rows,x=72,y=198,w=1136,h=285,widths=null,size=25){
 const values=[cols,...rows].map(row=>row.map(v=>typeof v==='number'?(Number.isInteger(v)?String(v):v.toFixed(4)):String(v)));
 const t=s.tables.add({rows:values.length,columns:cols.length,left:x,top:y,width:w,height:h,values,...(widths?{columnWidths:widths}:{})});
 t.borders.assign({fill:C.white,width:2,style:'solid'});
 for(let r=0;r<values.length;r++){
  t.rows[r].height=h/values.length;
  for(let c=0;c<cols.length;c++){
   const a=t.getCell(r,c);a.fill=r===0?C.navy:(r%2?C.pale:C.white);
   a.text.style={typeface:FONT,fontSize:size,color:r===0?C.white:C.navy,bold:r===0,verticalAlignment:'middle'};
  }
 }
 tables.push(p.slides.items.length);return t;
}
function note(s,str,y=584){return txt(s,str,72,y,1136,66,26,C.teal,true);}
function prose(s,lines,x=72,y=195,w=1136,size=27,gap=89){lines.forEach((v,i)=>txt(s,v,x,y+i*gap,w,gap-12,size));}
function box(s,str,x,y,w,h=92){
 const a=s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill:C.pale,line:{fill:C.line,width:1}});
 a.text=str;a.text.style={typeface:FONT,fontSize:24,color:C.navy,bold:false,alignment:'center',verticalAlignment:'middle',insets:12,autoFit:'none'};return a;
}
function arrow(s,a,b,kind='straight'){
 return s.shapes.connect(a,b,{kind,fromSide:'right',toSide:'left',line:{fill:C.teal,width:2.5,style:'solid'},tail:{type:'arrow',width:'med',length:'med'}});
}
function flow(s,labels,y=220,x=72,w=1136,h=110){const gap=42,bw=(w-gap*(labels.length-1))/labels.length;const nodes=labels.map((a,i)=>box(s,a,x+i*(bw+gap),y,bw,h));nodes.slice(1).forEach((b,i)=>arrow(s,nodes[i],b));return nodes;}
function chart(s,type,categories,series,frame,opts={}){
 // Excel stores at most 15 significant digits. Six decimals exceed the visible
 // chart precision while keeping the full source evidence unchanged.
 series=series.map(a=>({...a,values:a.values.map(v=>v===null?null:Number(v.toFixed(6))),...(a.xValues?{xValues:a.xValues.map(v=>Number(v.toFixed(6)))}:{})}));
 const a=s.charts.add(type,{position:frame,categories,series,hasLegend:series.length>1,
  legend:{position:'bottom',overlay:false,textStyle:{typeface:FONT,fontSize:22,fill:C.gray}},
  xAxis:{textStyle:{typeface:FONT,fontSize:22,fill:C.gray},line:{fill:C.line,width:1},majorGridlines:null,...opts.xAxis},
  yAxis:{textStyle:{typeface:FONT,fontSize:22,fill:C.gray},line:{fill:'none',width:0},majorGridlines:{fill:C.line,width:.8},...opts.yAxis},
  chartFill:C.white,plotAreaFill:C.white,chartLine:{fill:'none',width:0},
  lineOptions:{smooth:false},
  ...opts,
 });
 a.dataLabels.textStyle={typeface:FONT,fontSize:22,fill:C.navy};
 a.xAxis.textStyle={typeface:FONT,fontSize:22,fill:C.gray};
 a.yAxis.textStyle={typeface:FONT,fontSize:22,fill:C.gray};
 applyPresentationChartFont(a,{fontFamily:FONT});
 charts.push(p.slides.items.length);return a;
}
const seedMetrics=(dataset)=>[42,0,1].map(seed=>rep.entries.find(r=>r.dataset===dataset&&r.seed===seed).selection_bf16.macro_f1);
const curve=async()=>{
 const text=await fs.readFile(path.join(ROOT,'data/experiments/round2_2026-11-24/defense_evidence/learning_curve_records.csv'),'utf8');
 return text.trim().split(/\r?\n/).slice(1).map(l=>{const [phase,step,epoch,loss,f1]=l.split(',');return{phase,step:+step,epoch:+epoch,loss:+loss,f1:f1?+f1:null};});
};
for(const record of script.slides){
 const s=p.slides.add();s.background.fill=C.white;
 const n=record.slide,v=record.visual;
 s.speakerNotes.text=`${record.appendix?'BACKUP':'TIMED MAIN'}\n${record.start_seconds}–${record.end_seconds} seconds\nCUE: ${record.presenter_cue}\n\nSAY:\n${record.speaker_notes}\n\nSOURCES:\n${record.source_paths.join('\n')}`;
 if(n!==1)txt(s,record.title,72,36,1136,116,44,C.navy,true);
 txt(s,record.footer,72,664,1075,38,17,C.gray);
 txt(s,String(n),1190,671,35,25,17,C.gray,false,'right');
 if(n===1){
  txt(s,'ScamBench-KK',72,94,1120,100,72,C.navy,true);
  txt(s,'Conversation risk in\nEnglish and Kazakh',72,218,1090,186,62,C.navy,true);
  txt(s,v.subtitle,72,464,1090,76,30,C.teal);
  txt(s,'Project defense, 6 December 2026',72,571,1100,40,24,C.gray);
 }else if(n===2){
  const a=box(s,'Conversation\ncontents',72,285,230,110);
  const b=box(s,'Risk classifier',405,190,240,92),c=box(s,'Source-action\nclassifier',405,405,240,92);
  const d=box(s,'LEGITIMATE\nSUSPICIOUS\nSCAM',760,167,405,145),e=box(s,'13 source actions\n5 supported in KK reference',760,386,405,130);
  arrow(s,a,b,'elbow');arrow(s,a,c,'elbow');arrow(s,b,d);arrow(s,c,e);
  note(s,'Binary ATTACK reporting merges SUSPICIOUS and SCAM predictions');
 }else if(n===3){
  table(s,['Partition','English','Kazakh'],[['BASE training','11,173','3,579 silver'],['Development','1,208','399 silver'],['Historical reference','300','300 reference']],72,180,1136,245,[460,285,391]);
  flow(s,['English contents','Machine translation','Kazakh silver text'],462,72,1136,85);
  note(s,'Related restylings and translations stay in the same family split',568);
 }else if(n===4){
  const a=box(s,'Join message\ncontents',72,306,190,100);
  const b=box(s,'Word TF-IDF',330,202,222,93),c=box(s,'Linear SVM',622,202,220,93);
  const d=box(s,'Subwords\nhead + tail, max 256',330,416,222,104),e=box(s,'12-layer XLM-R\nhidden width 768',622,416,220,104);
  const f=box(s,'Classification\nhead',903,416,260,104),g=box(s,'Three risk\nlabels',903,202,260,93);
  arrow(s,a,b,'elbow');arrow(s,b,c);arrow(s,c,g);arrow(s,a,d,'elbow');arrow(s,d,e);arrow(s,e,f);
  s.shapes.connect(f,g,{kind:'straight',fromSide:'top',toSide:'bottom',line:{fill:C.teal,width:2.5},tail:{type:'arrow',width:'med',length:'med'}});
  note(s,'Alternative backends. XLM-R fine-tunes about 278 million parameters',570);
 }else if(n===5){
  flow(s,['Text features\nMLP guidance','Noisy label\nresidual + timestep','Denoiser\npredicts noise','Reverse steps\nclass votes'],184,72,1136,112);
  txt(s,'Matched Word128 features, historical Kazakh reference',72,333,1136,42,26,C.gray);
  table(s,v.table.columns,v.table.rows,72,389,1136,174,[500,300,336],25);
  note(s,'Diffusion did not establish an advantage over matched MLP heads',579);
 }else if(n===6){
  table(s,v.columns,v.rows,72,190,1136,267,[470,222,222,222]);
  txt(s,'A and B use the same architecture. B adds 651 English/Kazakh pairs.',72,490,1136,52,27,C.navy);
  note(s,'B versus expanded TF-IDF: KK F1 difference +0.0123, interval includes zero');
 }else if(n===7){
  s.images.add({blob:new Uint8Array(await fs.readFile(path.join(ROOT,v.screenshot_path))),contentType:'image/png',alt:'Local TF-IDF research interface',fit:'contain',position:{left:375,top:177,width:833,height:432}});
  prose(s,['Check the backend','Enter a conversation','Inspect scores\nand model input'],72,204,285,26,114);
  note(s,'Illustrative TF-IDF screenshot. Live input is a diagnostic, not a benchmark',598);
 }else if(n===8){
  table(s,['Training pool','Rows'],v.pool_rows.map(([label,count])=>[label,count.toLocaleString('en-US')]),72,191,479,286,[315,164],24);
  const curveData=await read(v.curve_source),logs=curveData.points||curveData;
  const seen=new Map();for(const r of logs)if(r.eval_macro_f1!==undefined&&!seen.has(r.step))seen.set(r.step,r.eval_macro_f1);
  chart(s,'line',[...seen.keys()].map(String),[{name:'Development F1',values:[...seen.values()],line:{fill:C.teal,width:3},marker:{symbol:'circle',size:7}}],{left:596,top:192,width:610,height:285},{hasLegend:false,yAxis:{min:.70,max:.95,majorUnit:.05,numberFormatCode:'0.00',textStyle:{typeface:FONT,fontSize:22}},xAxis:{title:{text:'Optimizer update',textStyle:{typeface:FONT,fontSize:22}}}});
  txt(s,'Batch 1, accumulation 32, Adafactor, LR 2e-5',72,514,1136,48,28,C.navy);
  note(s,'1,000 updates, 100 warmup updates, selection every 250. Development only');
 }else if(n===9){
  chart(s,'bar',['Seed 42','Seed 0','Seed 1'],[{name:'BASE',values:seedMetrics('base'),fill:C.teal},{name:'BASE + EN',values:seedMetrics('en_plus'),fill:C.blue}],{left:72,top:181,width:1136,height:282},{barOptions:{direction:'column',grouping:'clustered',gapWidth:100},yAxis:{min:.90,max:.93,majorUnit:.01,numberFormatCode:'0.00',textStyle:{typeface:FONT,fontSize:22}},dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.0000',textStyle:{typeface:FONT,fontSize:22,fill:C.navy}}});
  table(s,['Three-seed pooled F1','Mean','Sample SD'],[['BASE','0.9196','0.0031'],['BASE + English','0.9165','0.0015']],72,485,1136,123,[600,268,268],24);
 }else if(n===10){
  table(s,v.columns,v.rows,72,192,1136,276,[440,240,260,196],25);
  txt(s,'Truncated development inputs: 974 at 256 tokens, 483 at 512',72,500,1136,52,28,C.navy);
  note(s,'Same BASE, seed 42, 1,000 updates. Role tags also change retained text');
 }else if(n===11){
  txt(s,'Pooled BF16 development macro-F1',72,171,1136,43,28,C.gray);
  const vals=['base256','long512'].map((model,i)=>[`${[256,512][i]} trained`,...([256,512].map(cap=>cross.cells[`${model}_eval${cap}_bf16`].metrics.macro_f1.toFixed(4)))]);
  const t=table(s,['Saved training cap','Evaluate at 256','Evaluate at 512'],vals,72,242,1136,246,[450,343,343],33);
  for(const [r,c] of [[1,1],[2,2]]){t.getCell(r,c).fill=C.teal;t.getCell(r,c).text.style={typeface:FONT,fontSize:33,color:C.white,bold:true};}
  note(s,'Two saved checkpoints. Zero updates. Four exact native-reference checks');
 }else if(n===12){
  const z=v.confusion_row;
  table(s,['Reference','Predicted LEGIT','Predicted SUSP','Predicted SCAM'],[['SCAM, n = 100',...z.counts]],72,190,1136,150,[330,270,270,266],24);
  txt(s,'43%',72,380,230,112,76,C.teal,true);
  txt(s,'Exact SCAM recall on the historical Kazakh reference',326,390,840,85,32,C.navy);
  txt(s,'Benign security content can trigger false alarms. Gradual escalation can be missed.',72,524,1136,75,27,C.navy);
 }else if(n===13){
  txt(s,'Contents-only 256 remains\nour context reference',72,184,1136,148,53,C.navy,true);
  prose(s,['Working local demo and reproducible evidence','Controlled comparisons include negative findings','Further training and fresh review are deferred'],72,373,1136,29,78);
 }else if(n===14){
  const rows=await curve(),train=rows.filter(r=>r.phase==='train_logged').filter((r,i)=>i%10===0),dev=rows.filter(r=>r.phase==='epoch_validation');
  txt(s,'Model B loss',72,169,530,44,27,C.navy,true);
  chart(s,'scatter',[],[{name:'Training averages',values:train.map(r=>r.loss),xValues:train.map(r=>r.step),line:{fill:C.blue,width:2},marker:{symbol:'none'}},{name:'Full-development loss',values:dev.map(r=>r.loss),xValues:dev.map(r=>r.step),line:{fill:C.red,width:3},marker:{symbol:'circle',size:6}}],{left:72,top:220,width:535,height:306},{scatterOptions:{style:'lineWithMarkers'},xAxis:{min:0,max:3600,majorUnit:1000,numberFormatCode:'0',textStyle:{typeface:FONT,fontSize:20}},yAxis:{min:0,max:1.2,majorUnit:.3,numberFormatCode:'0.0',textStyle:{typeface:FONT,fontSize:20}}});
  txt(s,'Model B checkpoint selection',659,169,550,44,27,C.navy,true);
  chart(s,'line',dev.map(r=>String(Math.round(r.epoch))),[{name:'Development macro-F1',values:dev.map(r=>r.f1),line:{fill:C.teal,width:3},marker:{symbol:'circle',size:7}}],{left:658,top:220,width:550,height:306},{hasLegend:false,yAxis:{min:.84,max:.94,majorUnit:.02,numberFormatCode:'0.00',textStyle:{typeface:FONT,fontSize:20}},xAxis:{title:{text:'Training epoch',textStyle:{typeface:FONT,fontSize:20}}}});
  note(s,'B restores checkpoint 2508 near epoch 5. Round 3 selects every 250 updates',550);
 }else if(n===15){
  table(s,['Reference / predicted','LEGIT','SUSP','SCAM'],v.labels.map((a,i)=>[a,...v.confusion[i]]),72,180,500,230,[245,85,85,85],22);
  table(s,['Class','Precision','Recall','F1','n'],v.rows,610,180,598,300,[170,130,110,105,83],23);
  note(s,'Historical KK: accuracy 0.7333, macro-F1 0.7175, 100 examples per class',552);
 }else if(n===16){
  prose(s,v.equations,72,178,520,30,67);
  table(s,v.columns,v.rows,640,181,568,250,[280,144,144],24);
  txt(s,'Frozen guidance MLP conditions a residual denoiser',72,463,1136,50,29,C.navy);
  txt(s,'Noise-prediction MSE, cosine schedule, 100 reverse steps, 8 samples',72,535,1136,65,27,C.navy);
 }else if(n===17){
  table(s,v.ranking_columns,v.ranking_rows,72,192,552,207,[250,145,157],24);
  table(s,v.calibration_columns,v.calibration_rows,662,192,546,207,[230,135,181],24);
  txt(s,'Primary binary decision: merge the predicted three-class labels',72,437,1136,64,29,C.navy);
  note(s,'Temperature scaling leaves argmax unchanged. Proposed threshold stays inactive',540);
 }else if(n===18){
  table(s,v.columns,v.rows,72,178,1136,382,[360,485,291],24);
  note(s,'Native BF16 query is false. Default support includes emulation',574);
 }else if(n===19){
  table(s,v.columns,v.rows,72,181,1136,344,[530,303,303],25);
  txt(s,'Families remain paired across languages. Source labels need independent review.',72,552,1136,64,27,C.navy);
 }
}
const renderDir=path.join(build,'renders');await fs.mkdir(renderDir,{recursive:true});
for(const [i,s] of p.slides.items.entries()){
 const png=await p.export({slide:s,format:'png',scale:1});await fs.writeFile(path.join(renderDir,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await png.arrayBuffer()));
}
const candidate=path.join(build,'candidate.pptx');await(await PresentationFile.exportPptx(p)).save(candidate);
const final=path.join(validated,`defense-v${revision}.pptx`);
await finalizePresentation({workspaceDir:ROOT,candidatePath:candidate,finalPath:final,
 pythonExecutable:process.env.RUNTIME_PYTHON,
 integrityValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--cover-role','cover','--validate-heading-fit','--validate-heading-punctuation',...[...new Set(tables)].flatMap(n=>['--require-native-table-slide',String(n)])],
 explicitTotalSlideCount:19,requiredNativeTableOwnerSlides:[...new Set(tables)],requiredNativeChartOwnerSlides:[...new Set(charts)],
 materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'design',families:[FONT]},verifyArtifactToolImport:true,
 receiptPath:path.join(build,'validation.json')});
const target=path.join(ROOT,'docs/defense/ScamBench_KK_Defense_2026-12-06.pptx');await fs.mkdir(path.dirname(target),{recursive:true});await fs.copyFile(final,target);
await fs.writeFile(path.join(build,'authoring.json'),JSON.stringify({slideCount:p.slides.items.length,tableSlides:[...new Set(tables)],chartSlides:[...new Set(charts)],sourceScript:'reports/defense_2026-12-06/slide_script.json',font:FONT,runtimeVersion:'2.8.194',renderDir},null,2));
console.log(JSON.stringify({target,final,renderDir,tables,charts},null,2));

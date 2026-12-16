// hr-trainer.js — size-configurable Tiny arithmetic trainer for HR-081 / HR-082.
// Generalizes scratch/halt-r/tiny-thinkact-followup-run.js math (RoPE rev2, block8, RMSnorm, SwiGLU, ctx32, vocab13)
// to cfg {E,layers,H,F}. NEVER loads any final split: stream + primary items are caller-supplied (train/dev only).
// Config via globalThis.HR_CFG = {sizeTag,E,layers,H,F,expectedParams,arm:'direct'|'lsd',sampler:'unstratified'|'stratified',
//   carryBalanced:bool,carryFrac,anchorFrac,init:'parent'|'fresh',initSeed,seed,steps,stream:[{a,b}],primary:[{a,b}]|null,
//   outDir,outName,refsPath(for parent parity),skipEval}
// Returns receipt object. Artifact: <outDir>/<outName>.bin (concatenated f32 weights, spec order) + .json manifest.
const cfg = globalThis.HR_CFG;
const assert=(x,m)=>{if(!x)throw Error(m)};
const {E,layers,H,F}=cfg; const V=13,L=32,D=E/H;
assert(Number.isInteger(D)&&D%2===0&&E%H===0,'E/H head dim');
const expected=E*V /*tok*/ + E /*ln_f*/ + E*V /*head*/ + layers*(E + 3*E*E + E*E + E + 3*F*E);
assert(expected===cfg.expectedParams,`param formula ${expected} != expectedParams ${cfg.expectedParams}`);
// spec as [name,out,in] (null in => vector length out)
const SPEC=[['tok.weight',V,E],['ln_f.w',E,null],['head.weight',V,E]];
for(let l=0;l<layers;l++){const g=n=>'blk.'+l+'.'+n;SPEC.push([g('ln1.w'),E,null],[g('attn.qkv_w'),3*E,E],[g('attn.out_w'),E,E],[g('ln2.w'),E,null],[g('mlp.gate_w'),F,E],[g('mlp.up_w'),F,E],[g('mlp.down_w'),E,F]);}
const specParams=SPEC.reduce((s,[,o,i])=>s+o*(i??1),0);
assert(specParams===expected,'spec param sum mismatch');
const hashBytes=async x=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',x)),v=>v.toString(16).padStart(2,'0')).join('');
const rngFactory=seed=>{let s=seed>>>0;return()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296;};};
function gauss(r){let u=0,v=0;while(!u)u=r();while(!v)v=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);}
const stream=cfg.stream; assert(Array.isArray(stream)&&stream.length>0,'stream empty');
for(const x of stream)assert(Number.isInteger(x.a)&&Number.isInteger(x.b)&&x.a>=0&&x.b>=0&&x.a+x.b<=999,'stream operand range');
const vocab=['\n','+','0','1','2','3','4','5','6','7','8','9','='];
assert(vocab.length===V,'vocab13');
// NOTE: vocab order must match parent GGUF halt.vocab for parent parity; verified at load below.
const charIds=s=>[...s].map(c=>{const z=vocab.indexOf(c);assert(z>=0,'char absent: '+c);return z;});
// ---- weights: flat Float32Array per name, layout [out,in] row-major (vectors length E) ----
const weights={};
let parentParity=null;
if(cfg.init==='parent'){
  assert(E===64&&layers===2&&H===2&&F===170,'parent init only valid for 100K config');
  const parentBytes=await fs.readFile(cfg.parentPath||'scratch/halt-r/sleep-tinygpt-smoke.gguf');
  assert(await hashBytes(parentBytes)==='8edc86a2aaff9b39f3922e84ba370edf0beafc98e4f7dd718c6842f83bf30b9c','parent hash');
  const d=new DataView(parentBytes.buffer,parentBytes.byteOffset,parentBytes.byteLength);let p=8;
  const u=()=>{const x=d.getUint32(p,true);p+=4;return x},q=()=>{const x=Number(d.getBigUint64(p,true));p+=8;return x};
  const dec=new TextDecoder(),str=()=>{const n=q();const z=dec.decode(parentBytes.subarray(p,p+n));p+=n;return z};
  function readVal(t){switch(t){case 4:return u();case 8:return str();case 9:{const k=u(),n=q();assert(n<2000,'metadata array bounds');return Array.from({length:n},()=>readVal(k));}default:throw Error('GGUF metadata type '+t)}}
  const nT=q(),nM=q(),meta={},spec=[];for(let i=0;i<nM;i++){const key=str(),type=u();if(key==='halt.block')p+=0;meta[key]=readVal(type);}
  for(let i=0;i<nT;i++){const k=str(),nd=u(),shape=Array.from({length:nd},q),type=u(),off=q();assert(type===0,'non-f32 GGUF');spec.push([k,shape,off]);}
  const dataStart=Math.ceil(p/meta['general.alignment'])*meta['general.alignment'];
  assert(JSON.stringify(meta['halt.vocab'])===JSON.stringify(vocab),'parent vocab order differs from assumed vocab: '+JSON.stringify(meta['halt.vocab']));
  assert(meta['halt.arch_rev']===2&&meta['halt.block']===8,'unexpected parent arch');
  for(const [k,shape,off]of spec){const n=shape.reduce((a,b)=>a*b,1),at=dataStart+off;weights[k]=Float32Array.from({length:n},(_,i)=>d.getFloat32(at+4*i,true));}
  // map GGUF names (same names as SPEC expected)
  for(const [name] of SPEC)assert(weights[name],'parent missing tensor '+name);
  cfg._parentSha=await hashBytes(parentBytes);
}else{
  assert(cfg.init==='fresh','init must be parent|fresh');
  const r=rngFactory(cfg.initSeed??12345);
  for(const [name,o,i] of SPEC){
    const n=o*(i??1), arr=new Float32Array(n);
    if(name.includes('ln')||name.endsWith('.w')&&i===null){arr.fill(1);}
    else if(name==='tok.weight'||name==='head.weight'){for(let k=0;k<n;k++)arr[k]=gauss(r)*0.02;}
    else{const sd=Math.sqrt(2/((i??1)+o));for(let k=0;k<n;k++)arr[k]=gauss(r)*sd;}
    weights[name]=arr;
  }
}
// ---- CPU forward (generalized followup cpuFeature) ----
const trig=Array.from({length:L},(_,t)=>Array.from({length:D/2},(_,j)=>{const f=t*10000**(-2*j/D);return[Math.cos(f),Math.sin(f)];}));
const mv=(w,x,rows,cols)=>{const y=new Float32Array(rows);for(let r2=0;r2<rows;r2++){let z=0;for(let c=0;c<cols;c++)z+=w[r2*cols+c]*x[c];y[r2]=z;}return y;};
const norm=(x,w)=>{let ss=0;for(const v of x)ss+=v*v;const z=1/Math.sqrt(ss/E+1e-6);return x.map((v,i)=>v*z*w[i]);};
function cpuFeature(ids,W){if(!ids.length||ids.length>L)throw Error('context length '+ids.length);let x=ids.map(i=>W['tok.weight'].slice(i*E,(i+1)*E));for(let l=0;l<layers;l++){const get=n=>'blk.'+l+'.'+n,qkv=x.map(v=>mv(W[get('attn.qkv_w')],norm(v,W[get('ln1.w')]),3*E,E));for(let t=0;t<x.length;t++)for(let h=0;h<H*2;h++)for(let j=0;j<D/2;j++){const i=h*D+2*j,[c,s]=trig[t][j],a=qkv[t][i],z=qkv[t][i+1];qkv[t][i]=a*c-z*s;qkv[t][i+1]=a*s+z*c;}for(let t=0;t<x.length;t++){const a=new Float32Array(E);for(let h=0;h<H;h++){const sc=[];for(let s2=0;s2<=t;s2++){let z=0;for(let j=h*D;j<(h+1)*D;j++)z+=qkv[t][j]*qkv[s2][E+j];sc.push(z/Math.sqrt(D));}const mx=Math.max(...sc),ex=sc.map(v=>Math.exp(v-mx)),den=ex.reduce((z,v)=>z+v,0);for(let j=h*D;j<(h+1)*D;j++){let z=0;for(let s2=0;s2<=t;s2++)z+=ex[s2]/den*qkv[s2][2*E+j];a[j]=z;}}const o=mv(W[get('attn.out_w')],a,E,E),h=x[t].map((v,i)=>v+o[i]),y=norm(h,W[get('ln2.w')]),g=mv(W[get('mlp.gate_w')],y,F,E),up=mv(W[get('mlp.up_w')],y,F,E),f=g.map((v,i)=>v/(1+Math.exp(-v))*up[i]),z=mv(W[get('mlp.down_w')],f,E,F);x[t]=h.map((v,i)=>v+z[i]);}}return norm(x.at(-1),W['ln_f.w']);}
const cpuLogits=(ids,W)=>mv(W['head.weight'],cpuFeature(ids,W),V,E);
const argmax=a=>a.reduce((best,x,i)=>x>a[best]?i:best,0);
if(cfg.init==='parent'&&cfg.refsPath){
  const ref=JSON.parse(await fs.readTextFile(cfg.refsPath)).refs;parentParity=0;
  for(const rr of ref){const z=cpuLogits(rr.ids,weights);for(let i=0;i<V;i++)parentParity=Math.max(parentParity,Math.abs(z[i]-rr.logits[i]));}
  assert(parentParity<2e-4,'parent parity '+parentParity);
}
// ---- TF net ----
const tf=await import('https://esm.sh/@tensorflow/tfjs@4.22.0?bundle');await tf.setBackend('cpu');await tf.ready();
const cosT=tf.tensor(trig.flatMap(row=>row.map(v=>v[0])),[1,1,L,D/2]),sinT=tf.tensor(trig.flatMap(row=>row.map(v=>v[1])),[1,1,L,D/2]),maskT=tf.tensor(Array.from({length:L*L},(_,i)=>i%L>Math.floor(i/L)?-1e9:0),[1,1,L,L]);
const vars={};
for(const [name,o,i] of SPEC){
  // TF var shape [in,out]; flat weights are [out,in] row-major => transpose via tensor [out,in] then transpose (vectors: [E,1]-style kept as [E])
  const t = i===null ? tf.variable(tf.tensor(Array.from(weights[name]),[o]),true,name)
           : name==='tok.weight' ? tf.variable(tf.tensor(Array.from(weights[name]),[o,i]),true,name)
           : tf.variable(tf.tensor(Array.from(weights[name]),[o,i]).transpose(),true,name);
  vars[name]=t;
}
function mm(x,name,out){const y=tf.matMul(x.reshape([-1,x.shape.at(-1)]),vars[name],false,false);return y.reshape([...x.shape.slice(0,-1),out]);}
const normT=(x,name)=>x.mul(x.square().mean(-1,true).add(1e-6).rsqrt()).mul(vars[name]);
function forwardT(t){
  const n=t.shape[0];let x=tf.gather(vars['tok.weight'],t);
  const heads=a=>a.reshape([n,L,H,D]).transpose([0,2,1,3]);
  const rot=a=>{const [e,o]=tf.split(a.reshape([n,H,L,D/2,2]),2,-1).map(y=>y.squeeze([-1]));return tf.stack([e.mul(cosT).sub(o.mul(sinT)),e.mul(sinT).add(o.mul(cosT))],-1).reshape([n,H,L,D]);};
  for(let l=0;l<layers;l++){
    const key=z=>'blk.'+l+'.'+z;
    const qkv=mm(normT(x,key('ln1.w')),key('attn.qkv_w'),3*E);
    const [q,k,v]=tf.split(qkv,3,-1).map(heads);
    const prob=tf.softmax(tf.matMul(rot(q),rot(k),false,true).mul(1/Math.sqrt(D)).add(maskT));
    const z=tf.matMul(prob,v).transpose([0,2,1,3]).reshape([n,L,E]);
    x=x.add(mm(z,key('attn.out_w'),E));
    const y=normT(x,key('ln2.w')),g=mm(y,key('mlp.gate_w'),F);
    x=x.add(mm(g.mul(tf.sigmoid(g)).mul(mm(y,key('mlp.up_w'),F)),key('mlp.down_w'),E));
  }
  return mm(normT(x,'ln_f.w'),'head.weight',V);
}
// ---- data helpers ----
const makePrompt=(a,b)=>String(a).padStart(a<100?2:4,'0')+'+'+String(b).padStart(b<100?2:4,'0')+'=';
const FMT=cfg.format||'pad3'; // 'pad3' (default, HR-081 legacy) | 'varlen' (no constant hundreds token)
const answerOf=(a,b)=>FMT==='varlen'?String(a+b):String(a+b).padStart(3,'0');
const targetOf=(a,b)=>{
  if(cfg.arm==='b1'){ // B1 carry-token scratchpad: (digit,carry-out) x2 LSD-first, then '=' + varlen answer
    assert(a<100&&b<100,'b1 operands must be <=99');
    let carry=0,trace='';
    for(let k=0;k<2;k++){const s=(Math.floor(a/10**k)%10)+(Math.floor(b/10**k)%10)+carry;trace+=String(s%10)+String(Math.floor(s/10));carry=Math.floor(s/10);}
    return trace+'='+String(a+b);
  }
  return cfg.arm==='lsd'?[...answerOf(a,b)].reverse().join(''):answerOf(a,b);
};
const isCarry=x=>(x.a%10+x.b%10)>=10;
const anchorPool=stream.filter(x=>x.a<50&&x.b<50);
const carryPool=stream.filter(isCarry),noCarryPool=stream.filter(x=>!isCarry(x));
// Cell-balanced pools (Haiku R27 missing mechanism #1): tens-position cells (sorted digit pair, carry-in from units).
const tensCellPools=new Map();
for(const x of stream){
  const d0lo=Math.min(x.a%10,x.b%10),d0hi=Math.max(x.a%10,x.b%10),cin1=((x.a%10)+(x.b%10))>=10?1:0;
  const d1lo=Math.min(Math.floor(x.a/10)%10,Math.floor(x.b/10)%10),d1hi=Math.max(Math.floor(x.a/10)%10,Math.floor(x.b/10)%10);
  const key=d1lo+','+d1hi+','+cin1;
  if(!tensCellPools.has(key))tensCellPools.set(key,[]);
  tensCellPools.get(key).push(x);
}
const cellKeys=[...tensCellPools.keys()];
const cellsDrawn=new Set();
const counts={hl:0,hr:0,carry:0,noCarry:0,anchor:0,mainTask:0,rows:0,cellDraws:0};
const r=rngFactory((cfg.seed??17)*1009+7919);
const pick=(rr,n)=>Math.floor(rr()*n);
function drawPair(deckHL){
  // anchor first (independent), then carry-balanced or uniform main pool
  if(cfg.anchorFrac>0&&anchorPool.length&&r()<cfg.anchorFrac){counts.anchor++;const x=anchorPool[pick(r,anchorPool.length)];counts.mainTask++;return finish(x,deckHL);}
  let pool=stream;
  if(cfg.sampler==='cellbalanced'){
    const key=cellKeys[pick(r,cellKeys.length)];cellsDrawn.add(key);counts.cellDraws++;
    counts.mainTask++;return finish(tensCellPools.get(key)[pick(r,tensCellPools.get(key).length)],deckHL);
  }
  if(cfg.carryBalanced){const useCarry=r()<(cfg.carryFrac??0.45);pool=useCarry?carryPool:noCarryPool;if(useCarry)counts.carry++;else counts.noCarry++;}
  counts.mainTask++;return finish(pool[pick(r,pool.length)],deckHL);
}
function finish(x,deckHL){
  let a=x.a,b=x.b;
  if(cfg.sampler==='stratified'){const hl=deckHL;if(hl){if(b>a)[a,b]=[b,a];counts.hl++;}else{if(a>b)[a,b]=[b,a];counts.hr++;}}
  else{const sw=r()<0.5;if(sw)[a,b]=[b,a];if(a>=b)counts.hl++;else counts.hr++;}
  counts.rows++;return{a,b};
}
function packRow(prompt,target,idx){const ctx=charIds(prompt+target.slice(0,idx));assert(ctx.length<=L,'ctx overflow');return{ctx,y:vocab.indexOf(target[idx]),pos:ctx.length-1};}
// ---- greedy eval (TF, batched) ----
function tfGreedy(prompts,width){
  let seqs=prompts.map(p=>charIds(p)),outs=prompts.map(()=> '');
  for(let s=0;s<width;s++){
    const xx=new Int32Array(seqs.length*L);seqs.forEach((ids,i)=>xx.set(ids,i*L));
    const logits=forwardT(tf.tensor2d(xx,[seqs.length,L],'int32'));
    const lastPos=new Int32Array(seqs.map(ids=>ids.length-1));
    const sel=tf.oneHot(tf.tensor1d(lastPos,'int32'),L).expandDims(-1);
    const chosen=logits.mul(sel).sum(1).dataSync();
    seqs.forEach((ids,i)=>{const k=argmax(Array.from(chosen.slice(i*V,(i+1)*V)));outs[i]+=vocab[k];ids.push(k);});
    logits.dispose();
  }
  return outs;
}
function evaluate(items){
  if(!items||!items.length)return null;
  const prompts=[],golds=[];
  for(const x of items){for(const [a,b] of [[x.a,x.b],[x.b,x.a]]){prompts.push(makePrompt(a,b));golds.push(answerOf(a,b));}}
  const raw=tfGreedy(prompts,cfg.arm==='b1'?8:3); // B1 worst case: 4 trace + '=' + 3 answer = 8 tokens; ctx: 6 prompt + 8 = 14 <= 32
  let exact=0,invalid=0,units=0,traceCorrect=0;const perDigit=[0,0,0];const detail=[];
  raw.forEach((rr,i)=>{
    const seg=rr.split('\n')[0];
    const p0=prompts[i].split('+'); const oa=+p0[0], ob=+p0[1].slice(0,-1);
    let valid,scored,traceOk=false;
    if(cfg.arm==='b1'){
      const eq=seg.indexOf('=');
      const tp=eq>=0?seg.slice(0,eq):seg, ap=eq>=0?seg.slice(eq+1):'';
      valid=/^\d{4}$/.test(tp)&&/^\d+$/.test(ap);
      scored=ap;
      if(valid){let carry=0,g='';for(let k=0;k<2;k++){const s=(Math.floor(oa/10**k)%10)+(Math.floor(ob/10**k)%10)+carry;g+=String(s%10)+String(Math.floor(s/10));carry=Math.floor(s/10);}traceOk=(tp===g);}
    }else{
      valid=FMT==='varlen'?/^\d+$/.test(seg):/^\d{3}$/.test(seg);
      scored=cfg.arm==='lsd'?[...seg].reverse().join(''):seg;
    }
    if(!valid)invalid++;
    const gold=golds[i];
    const ok=valid&&scored===gold;if(ok)exact++;
    const uok=valid&&scored.at(-1)===gold.at(-1);if(uok)units++;
    const dfr=(str,p)=>p<str.length?str[str.length-1-p]:null;
    if(valid)for(let d=0;d<3;d++)if(dfr(scored,2-d)===dfr(gold,2-d))perDigit[d]++;
    if(traceOk)traceCorrect++;
    detail.push({a:oa,b:ob,correct:ok,valid,units:uok,traceOk,raw:seg});
  });
  const n=prompts.length;
  return{n,exact,accuracy:exact/n,invalidRate:invalid/n,unitsAccuracy:units/n,perDigitAccuracy:perDigit.map(v=>v/n),traceAccuracy:cfg.arm==='b1'?traceCorrect/n:null,detail};
}
// ---- train ----
const t0=performance.now();
const variables=Object.values(vars),opt=tf.train.adam(0.001);
let lossFirst=null,lossLast=null;const curve=[];const checkpointsOut=[];const steps=cfg.steps??600;
for(let step=1;step<=steps;step++){
  let deck=null;
  if(cfg.sampler==='stratified'){deck=Array.from({length:16},(_,i)=>i<8);for(let i=15;i>0;i--){const j=pick(r,i+1);[deck[i],deck[j]]=[deck[j],deck[i]];}}
  const rows=[];
  for(let i=0;i<16;i++){
    const {a,b}=drawPair(deck?deck[i]:null);
    const prompt=makePrompt(a,b),target=targetOf(a,b);
    rows.push(packRow(prompt,target,pick(r,target.length)));
  }
  const xx=new Int32Array(16*L),yy=new Int32Array(16),pp=new Int32Array(16);
  rows.forEach((z,i)=>{xx.set(z.ctx,i*L);yy[i]=z.y;pp[i]=z.pos;});
  const x=tf.tensor2d(xx,[16,L],'int32'),y=tf.tensor1d(yy,'int32'),pos=tf.tensor1d(pp,'int32');
  const lossValue=opt.minimize(()=>tf.tidy(()=>{const logits=forwardT(x),sel=tf.oneHot(pos,L).expandDims(-1),chosen=logits.mul(sel).sum(1);return tf.neg(tf.logSoftmax(chosen).mul(tf.oneHot(y,V)).sum(-1).mean());}),true,variables);
  const val=lossValue.dataSync()[0];lossValue.dispose();x.dispose();y.dispose();pos.dispose();
  assert(Number.isFinite(val),'nonfinite loss step '+step);
  if(step===1)lossFirst=val;lossLast=val;
  if(step===1||step%100===0||step===steps)curve.push({step,loss:val});
  if(cfg.checkpoints&&cfg.checkpoints.includes(step)&&cfg.checkpointItems&&cfg.checkpointItems.length){
    const ce=evaluate(cfg.checkpointItems);
    checkpointsOut.push({step,n:ce.n,accuracy:ce.accuracy,unitsAccuracy:ce.unitsAccuracy,invalidRate:ce.invalidRate,traceAccuracy:ce.traceAccuracy??null});
  }
}
const evalRes=cfg.skipEval?null:evaluate(cfg.primary);
// ---- export artifact ----
// Rebuild [out,in] flat from TF vars: for matrices transpose back; tok.weight stored [V,E] direct.
const parts=[];
for(const [name,o,i] of SPEC){
  const v=vars[name];
  if(i===null||name==='tok.weight')parts.push(Float32Array.from(v.dataSync()));
  else{const m=v.dataSync(),out=new Float32Array(o*i);for(let rr=0;rr<o;rr++)for(let cc=0;cc<i;cc++)out[rr*i+cc]=m[cc*o+rr];parts.push(out);}
}
const all=new Float32Array(parts.reduce((s,a)=>s+a.length,0));let off=0;for(const a of parts){all.set(a,off);off+=a.length;}
const bytes=new Uint8Array(all.buffer,all.byteOffset,all.byteLength);
const outPath=cfg.outDir+'/'+cfg.outName+'.bin';
await fs.writeFile(outPath,bytes);
const sha=await hashBytes(bytes.slice().buffer);
const manifest={name:cfg.outName,cfg:{sizeTag:cfg.sizeTag,E,layers,H,F,arm:cfg.arm,sampler:cfg.sampler,carryBalanced:!!cfg.carryBalanced,carryFrac:cfg.carryFrac??null,anchorFrac:cfg.anchorFrac??0,init:cfg.init,initSeed:cfg.initSeed??null,seed:cfg.seed??17,steps,parentSha:cfg._parentSha??null},params:expected,spec:SPEC,bytes:bytes.length,sha256:sha};
await fs.writeTextFile(cfg.outDir+'/'+cfg.outName+'.json',JSON.stringify(manifest));
opt.dispose();for(const v of variables)v.dispose();
return{cfg:{sizeTag:cfg.sizeTag,E,layers,H,F,arm:cfg.arm,format:FMT,sampler:cfg.sampler,carryBalanced:!!cfg.carryBalanced,anchorFrac:cfg.anchorFrac??0,init:cfg.init,seed:cfg.seed??17,steps},params:expected,parentParity,lossFirst,lossLast,curve,checkpoints:checkpointsOut,counts:{...counts,cellsCovered:cellsDrawn.size,cellKeysTotal:cellKeys.length},eval:evalRes,artifact:{path:outPath,pattern:`hr-${cfg.sizeTag}-*.bin`,sha256:sha,bytes:bytes.length},wallSec:(performance.now()-t0)/1000};

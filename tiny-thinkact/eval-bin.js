// eval-bin.js — evaluate a pushed HR bin checkpoint without retraining.
// Usage: globalThis.EVAL_CFG = {binPath, arm:'msd'|'lsd'|'b1', items:[{a,b}], E,layers,H,F}
// Loads <binPath> (concat f32, SPEC order [out,in]) + optional <binPath .json manifest>, TF greedy both orientations.
const cfg = globalThis.EVAL_CFG;
const assert=(x,m)=>{if(!x)throw Error(m)};
const {E,layers,H,F}=cfg; const V=13,L=32,D=E/H;
const SPEC=[['tok.weight',V,E],['ln_f.w',E,null],['head.weight',V,E]];
for(let l=0;l<layers;l++){const g=n=>'blk.'+l+'.'+n;SPEC.push([g('ln1.w'),E,null],[g('attn.qkv_w'),3*E,E],[g('attn.out_w'),E,E],[g('ln2.w'),E,null],[g('mlp.gate_w'),F,E],[g('mlp.up_w'),F,E],[g('mlp.down_w'),E,F]);}
const binBytes = await fs.readFile(cfg.binPath);
const flat = new Float32Array(binBytes.buffer.slice(binBytes.byteOffset, binBytes.byteOffset+binBytes.byteLength));
const total = SPEC.reduce((s,[,o,i])=>s+o*(i??1),0);
assert(flat.length===total, `bin floats ${flat.length} != spec ${total}`);
const weights={}; let off=0;
for(const [name,o,i] of SPEC){const n=o*(i??1);weights[name]=flat.slice(off,off+n);off+=n;}
const vocab=['\n','+','0','1','2','3','4','5','6','7','8','9','='];
const charIds=s=>[...s].map(c=>{const z=vocab.indexOf(c);assert(z>=0,'char absent '+c);return z;});
const trig=Array.from({length:L},(_,t)=>Array.from({length:D/2},(_,j)=>{const f=t*10000**(-2*j/D);return[Math.cos(f),Math.sin(f)];}));
const tf=await import('https://esm.sh/@tensorflow/tfjs@4.22.0?bundle');await tf.setBackend('cpu');await tf.ready();
const cosT=tf.tensor(trig.flatMap(row=>row.map(v=>v[0])),[1,1,L,D/2]),sinT=tf.tensor(trig.flatMap(row=>row.map(v=>v[1])),[1,1,L,D/2]),maskT=tf.tensor(Array.from({length:L*L},(_,i)=>i%L>Math.floor(i/L)?-1e9:0),[1,1,L,L]);
const vars={};
for(const [name,o,i] of SPEC){
  vars[name] = i===null ? tf.variable(tf.tensor(Array.from(weights[name]),[o]),true,name)
             : name==='tok.weight' ? tf.variable(tf.tensor(Array.from(weights[name]),[o,i]),true,name)
             : tf.variable(tf.tensor(Array.from(weights[name]),[o,i]).transpose(),true,name);
}
function mm(x,name,out){return tf.matMul(x.reshape([-1,x.shape.at(-1)]),vars[name],false,false).reshape([...x.shape.slice(0,-1),out]);}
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
const makePrompt=(a,b)=>String(a).padStart(a<100?2:4,'0')+'+'+String(b).padStart(b<100?2:4,'0')+'=';
const answerOf=(a,b)=>String(a+b).padStart(3,'0');
const argmax=a=>a.reduce((best,x,i)=>x>a[best]?i:best,0);
function tfGreedy(prompts,width){
  let seqs=prompts.map(p=>charIds(p)),outs=prompts.map(()=>'');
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
const prompts=[],golds=[],meta=[];
for(const x of cfg.items){for(const [a,b] of [[x.a,x.b],[x.b,x.a]]){prompts.push(makePrompt(a,b));golds.push(answerOf(a,b));meta.push({a,b});}}
const raw=tfGreedy(prompts,cfg.arm==='b1'?8:3); // B1 worst case 4 trace + '=' + 3 answer = 8 (mirrors hr-trainer.js evaluate)
let exact=0,invalid=0,units=0,traceCorrect=0;const perDigit=[0,0,0];const detail=[];
raw.forEach((rr,i)=>{
  let valid,scored,traceOk=false;
  if(cfg.arm==='b1'){
    const seg=rr.split('\n')[0];
    const eq=seg.indexOf('=');
    const tp=eq>=0?seg.slice(0,eq):seg, ap=eq>=0?seg.slice(eq+1):'';
    valid=/^\d{4}$/.test(tp)&&/^\d+$/.test(ap);
    scored=ap;
    if(valid){let carry=0,g='';const oa=meta[i].a,ob=meta[i].b;for(let k=0;k<2;k++){const s=(Math.floor(oa/10**k)%10)+(Math.floor(ob/10**k)%10)+carry;g+=String(s%10)+String(Math.floor(s/10));carry=Math.floor(s/10);}traceOk=(tp===g);}
    if(!valid)invalid++;
    const gold=golds[i];
    const ok=valid&&scored===gold;if(ok)exact++;
    const uok=valid&&scored.at(-1)===gold.at(-1);if(uok)units++;
    const dfr=(str,p)=>p<str.length?str[str.length-1-p]:null;
    if(valid)for(let d=0;d<3;d++)if(dfr(scored,2-d)===dfr(gold,2-d))perDigit[d]++;
    if(traceOk)traceCorrect++;
    detail.push({a:meta[i].a,b:meta[i].b,correct:ok,valid,units:uok,traceOk,raw:rr});
    return;
  }
  valid=/^\d{3}$/.test(rr);if(!valid)invalid++;
  scored=cfg.arm==='lsd'?[...rr].reverse().join(''):rr;
  const ok=valid&&scored===golds[i];if(ok)exact++;
  const uok=valid&&scored[2]===golds[i][2];if(uok)units++;
  if(valid)for(let d=0;d<3;d++)if(scored[d]===golds[i][d])perDigit[d]++;
  detail.push({a:meta[i].a,b:meta[i].b,correct:ok,valid,units:uok,traceOk,raw:rr});
});
const n=prompts.length;
for(const v of Object.values(vars))v.dispose();
return {n,exact,accuracy:exact/n,invalidRate:invalid/n,unitsAccuracy:units/n,perDigitAccuracy:perDigit.map(v=>v/n),traceAccuracy:cfg.arm==='b1'?traceCorrect/n:null,detail};

// audio-metrics.js
// ---------------------------------------------------------------------------
// Reusable, dependency-free in-browser audio analysis library.
//
// Everything here is a pure audio function over Float32Array sample buffers —
// no DOM, no UI, no globals beyond a lazily-created AudioContext. Drop this file
// into any project and import the pieces you need.
//
// Public API:
//   decodeAudioFile(fileOrBlob)        -> { mono, sr, dur }
//   resampleTo16k(mono, sr)            -> Float32Array @ 16 kHz
//   analyzeExpressiveness(samples, sr) -> { arousal, expressiveness, ...features }
//   analyzeFile(fileOrBlob)            -> { sr, dur, ...features }   (decode→resample→analyze)
//
// Lower-level DSP (also exported for reuse): rmsTrack, pyinF0, onsetEnvelope, peakPick.
//
// The two headline scores both range 0..1:
//   arousal        = mean(loudness, pitch-variation, speaking-rate)
//   expressiveness = mean(pitch-range, loudness-variation, pitch-variation)
// ---------------------------------------------------------------------------

(function (global) {
"use strict";

const TARGET_SR = 16000;

/* ============================ decode + resample ============================ */
let _audioCtx = null;
function audioCtx(){ return _audioCtx || (_audioCtx = new (window.AudioContext || window.webkitAudioContext)()); }

// Decode any browser-supported audio file/blob and downmix to a mono Float32Array.
async function decodeAudioFile(file){
  const buf = await file.arrayBuffer();
  const audio = await audioCtx().decodeAudioData(buf.slice(0));
  const n = audio.length, ch = audio.numberOfChannels;
  const mono = new Float32Array(n);
  for(let c=0;c<ch;c++){ const d=audio.getChannelData(c); for(let i=0;i<n;i++) mono[i]+=d[i]; }
  if(ch>1) for(let i=0;i<n;i++) mono[i]/=ch;
  return { mono, sr: audio.sampleRate, dur: audio.duration };
}

// Resample a mono buffer to 16 kHz via an OfflineAudioContext (deterministic).
async function resampleTo16k(mono, sr){
  if(sr===TARGET_SR) return mono;
  const len = Math.max(1, Math.round(mono.length*TARGET_SR/sr));
  const off = new OfflineAudioContext(1, len, TARGET_SR);
  const b = off.createBuffer(1, mono.length, sr); b.copyToChannel(mono,0);
  const src = off.createBufferSource(); src.buffer=b; src.connect(off.destination); src.start();
  const rendered = await off.startRendering();
  return rendered.getChannelData(0);
}

/* ===================== expressiveness / arousal DSP =======================
   Analysis runs at 16 kHz with centered framing and zero padding.
   - Pitch (F0): probabilistic YIN — CMNDF -> beta/Boltzmann trough
     probabilities -> banded Viterbi over 2*279 states.
   - Rhythm: mel-power onset-strength flux in dB + a peak-picking state machine.
   - Loudness: framewise RMS energy.
   These reproduce the reference Python pipeline to ~1e-4 on test signals; any
   residual on real files comes from browser audio decode/resample, not the math. */
const FRAME=2048, HOP=512, ASR=16000;
const FMIN=80, FMAX=400, NBPS=10, NPB=279;            // bins-per-semitone, n_pitch_bins
const MINP=Math.floor(ASR/FMAX), MAXP=Math.min(Math.ceil(ASR/FMIN), FRAME-1);
const BOLTZ=2, NO_TROUGH_PROB=0.01, SWITCH_PROB=0.01, TRANS_WIDTH=141, TCENTER=TRANS_WIDTH>>1, NEG=-1e30;
const TINY=2.2250738585072014e-308;
const BETA_PROBS=[0.015273761,0.039342189,0.055339106,0.065127207,0.070210532,0.071795275,0.070841339,0.06810589,0.064180047,0.059519675,0.054471142,0.049292768,0.044172619,0.039243203,0.034593531,0.03027898,0.0263293,0.022755066,0.019552844,0.016709293,0.014204377,0.012013864,0.01011123,0.0084690933,0.0070602642,0.0058584884,0.0048389558,0.0039786194,0.0032563732,0.0026531218,0.0021517705,0.0017371597,0.0013959599,0.0011165423,0.00088883619,0.00070417955,0.00055517111,0.00043552641,0.00033994178,0.00026396784,0.00020389362,0.00015664184,0.00011967524,9.0913711e-05,6.866168e-05,5.1544901e-05,3.8456011e-05,2.8507909e-05,2.099416e-05,1.5355599e-05,1.1152353e-05,8.0405697e-06,5.7531955e-06,4.0841948e-06,2.875695e-06,2.0075783e-06,1.3891182e-06,9.5230283e-07,6.4654649e-07,4.3452935e-07,2.8895083e-07,1.9001526e-07,1.2350048e-07,7.9286665e-08,5.0245406e-08,3.1408387e-08,1.9351227e-08,1.1741252e-08,7.0090265e-09,4.112381e-09,2.3688173e-09,1.3379253e-09,7.3993878e-10,4.0009074e-10,2.1114377e-10,1.0854884e-10,5.424583e-11,2.6287306e-11,1.2318813e-11,5.5649929e-12,2.4147351e-12,1.0021983e-12,3.9590553e-13,1.4799273e-13,5.206946e-14,1.7097435e-14,5.1070259e-15,1.4432899e-15,3.3306691e-16,1.110223e-16,0,0,0,0,0,0,0,0,0,0];

function mean(a){ let s=0,n=0; for(const v of a){ if(v===v){s+=v;n++;} } return n?s/n:0; }
function std(a){ const m=mean(a); let s=0,n=0; for(const v of a){ if(v===v){const d=v-m;s+=d*d;n++;} } return n?Math.sqrt(s/n):0; }
function amin(a){ let m=Infinity; for(const v of a) if(v<m)m=v; return m; }
function amax(a){ let m=-Infinity; for(const v of a) if(v>m)m=v; return m; }
function frameSig(x){ const pad=FRAME>>1,N=x.length; const y=new Float64Array(N+2*pad); y.set(x,pad); return {y, nF:1+Math.floor(N/HOP)}; }

function fft(re,im){ const n=re.length;
  for(let i=1,j=0;i<n;i++){ let bit=n>>1; for(;j&bit;bit>>=1) j^=bit; j^=bit;
    if(i<j){ const tr=re[i];re[i]=re[j];re[j]=tr; const ti=im[i];im[i]=im[j];im[j]=ti; } }
  for(let len=2;len<=n;len<<=1){ const ang=-2*Math.PI/len, wr=Math.cos(ang), wi=Math.sin(ang), h=len>>1;
    for(let i=0;i<n;i+=len){ let cr=1,ci=0;
      for(let k=0;k<h;k++){ const ur=re[i+k],ui=im[i+k];
        const vr=re[i+k+h]*cr-im[i+k+h]*ci, vi=re[i+k+h]*ci+im[i+k+h]*cr;
        re[i+k]=ur+vr; im[i+k]=ui+vi; re[i+k+h]=ur-vr; im[i+k+h]=ui-vi;
        const ncr=cr*wr-ci*wi; ci=cr*wi+ci*wr; cr=ncr; } } } }

// ---------- framewise RMS energy ----------
function rmsTrack(x){ const {y,nF}=frameSig(x); const out=new Float64Array(nF);
  for(let i=0;i<nF;i++){ let s=0; const o=i*HOP; for(let j=0;j<FRAME;j++){const v=y[o+j]; s+=v*v;} out[i]=Math.sqrt(s/FRAME); } return out; }

// ---------- F0 via probabilistic YIN ----------
let _ac=null;
function autocorr(frame, maxLag){ let M=1; while(M<frame.length*2) M<<=1;
  if(!_ac || _ac.re.length!==M) _ac={re:new Float64Array(M), im:new Float64Array(M)};
  const re=_ac.re, im=_ac.im; re.fill(0); im.fill(0);
  for(let i=0;i<frame.length;i++) re[i]=frame[i];
  fft(re,im); for(let i=0;i<M;i++){ re[i]=re[i]*re[i]+im[i]*im[i]; im[i]=0; } fft(re,im); // Re(ifft(X))=Re(fft(X)) for real X
  const acf=new Float64Array(maxLag+1); for(let k=0;k<=maxLag;k++) acf[k]=re[k]/M; return acf; }
function cmndf(frame){ const acf=autocorr(frame, MAXP), W=frame.length;
  const d=new Float64Array(MAXP+1); let e=0; const cum=new Float64Array(W);
  for(let n=0;n<W;n++){ e+=frame[n]*frame[n]; cum[n]=e; }
  for(let k=1;k<=MAXP;k++) d[k]=2*(acf[0]-acf[k]) - cum[k-1];
  let run=0; const cd=new Float64Array(MAXP+1); for(let k=1;k<=MAXP;k++){ run+=d[k]; cd[k]=run; }
  const L=MAXP-MINP+1, out=new Float64Array(L);
  for(let p=MINP;p<=MAXP;p++) out[p-MINP]=d[p]/(cd[p]/p + TINY); return out; }
function parabolicShifts(y){ const L=y.length, s=new Float64Array(L);
  for(let n=1;n<L-1;n++){ const a=y[n-1],b=y[n],c=y[n+1], den=a-2*b+c;
    if(den!==0){ const sh=0.5*(a-c)/den; if(sh>=-1 && sh<=1) s[n]=sh; } } return s; }
function boltzmann(k,N){ if(N<=0) return 0; const den=1-Math.exp(-BOLTZ*N); return den>0?(1-Math.exp(-BOLTZ))*Math.exp(-BOLTZ*k)/den:0; }
function localminFlags(y){ const L=y.length, t=new Array(L).fill(false);
  for(let i=1;i<L-1;i++) t[i]=(y[i]<y[i-1])&&(y[i]<=y[i+1]); t[L-1]=y[L-1]<y[L-2]; t[0]=y[0]<y[1]; return t; }
function frameObs(yinf, sh){ const obs=new Float64Array(2*NPB), flags=localminFlags(yinf);
  const tIdx=[]; for(let i=0;i<flags.length;i++) if(flags[i]) tIdx.push(i);
  if(tIdx.length===0){ for(let s=NPB;s<2*NPB;s++) obs[s]=1/NPB; return obs; }
  const h=tIdx.map(i=>yinf[i]), nT=tIdx.length, probs=new Float64Array(nT);
  for(let k=0;k<100;k++){ const thr=(k+1)/100; let cnt=0; for(let t=0;t<nT;t++) if(h[t]<thr) cnt++;
    let pos=-1; for(let t=0;t<nT;t++) if(h[t]<thr){ pos++; probs[t]+=boltzmann(pos,cnt)*BETA_PROBS[k]; } }
  let gm=0; for(let t=1;t<nT;t++) if(h[t]<h[gm]) gm=t;
  let nc=0; for(let k=0;k<100;k++) if(!(h[gm]<(k+1)/100)) nc++;
  let bsum=0; for(let k=0;k<nc;k++) bsum+=BETA_PROBS[k]; probs[gm]+=NO_TROUGH_PROB*bsum;
  for(let t=0;t<nT;t++){ const period=MINP+tIdx[t]+sh[tIdx[t]], f0=ASR/period;
    let bin=Math.round(12*NBPS*Math.log2(f0/FMIN)); if(bin<0)bin=0; if(bin>NPB)bin=NPB; obs[bin]=probs[t]; }
  let vp=0; for(let b=0;b<NPB;b++) vp+=obs[b]; if(vp>1)vp=1; if(vp<0)vp=0;
  for(let s=NPB;s<2*NPB;s++) obs[s]=(1-vp)/NPB; return obs; }
// fixed transition matrix: local triangular pitch transition (width 141)
// combined with a 2-state voiced/unvoiced loop (1 - switch_prob on the diagonal)
const TRI=(()=>{ const M=TRANS_WIDTH, half=(M+1)>>1, r=[]; for(let n=1;n<=half;n++) r.push(2*n/(M+1)); return r.concat(r.slice(0,-1).reverse()); })();
const LOGT=(()=>{ const rows=[];
  for(let i=0;i<NPB;i++){ const lo=Math.max(0,i-TCENTER), hi=Math.min(NPB-1,i+TCENTER); let sum=0; const tmp=new Float64Array(NPB);
    for(let j=lo;j<=hi;j++){ const w=TRI[j-i+TCENTER]; tmp[j]=w; sum+=w; }
    const lr=new Float64Array(NPB).fill(NEG); if(sum>0) for(let j=lo;j<=hi;j++) if(tmp[j]>0) lr[j]=Math.log(tmp[j]/sum); rows.push(lr); }
  return rows; })();
const LSW=[[Math.log(1-SWITCH_PROB),Math.log(SWITCH_PROB)],[Math.log(SWITCH_PROB),Math.log(1-SWITCH_PROB)]];
const FREQS=(()=>{ const f=new Float64Array(NPB); for(let i=0;i<NPB;i++) f[i]=FMIN*Math.pow(2, i/(12*NBPS)); return f; })();
function viterbi(obs){ const nF=obs.length, S=2*NPB, lp=(p)=>p>0?Math.log(p):NEG, li=Math.log(1/S);
  let prev=new Float64Array(S), cur=new Float64Array(S); const back=Array.from({length:nF},()=>new Int32Array(S));
  for(let s=0;s<S;s++) prev[s]=li+lp(obs[0][s]);
  for(let t=1;t<nF;t++){ const ot=obs[t];
    for(let c=0;c<S;c++){ const ac=c>=NPB?1:0, ic=c%NPB, lo=Math.max(0,ic-TCENTER), hi=Math.min(NPB-1,ic+TCENTER);
      let best=NEG, bj=0;
      for(let ap=0;ap<2;ap++){ const sw=LSW[ap][ac], base=ap*NPB;
        for(let ip=lo;ip<=hi;ip++){ const lt=LOGT[ip][ic]; if(lt<=NEG) continue; const val=prev[base+ip]+sw+lt; if(val>best){best=val;bj=base+ip;} } }
      cur[c]=best+lp(ot[c]); back[t][c]=bj; }
    const tmp=prev; prev=cur; cur=tmp; }
  let bs=0,bv=-Infinity; for(let s=0;s<S;s++) if(prev[s]>bv){bv=prev[s];bs=s;}
  const st=new Int32Array(nF); st[nF-1]=bs; for(let t=nF-1;t>0;t--){ bs=back[t][bs]; st[t-1]=bs; } return st; }
function pyinF0(x){ const {y,nF}=frameSig(x), obs=new Array(nF), fr=new Float64Array(FRAME);
  for(let i=0;i<nF;i++){ const o=i*HOP; for(let j=0;j<FRAME;j++) fr[j]=y[o+j]; const yf=cmndf(fr); obs[i]=frameObs(yf, parabolicShifts(yf)); }
  const st=viterbi(obs), f0=new Float64Array(nF); for(let t=0;t<nF;t++) f0[t]= st[t]<NPB ? FREQS[st[t]] : NaN; return f0; }

// ---------- onset_strength (mel-power dB flux) + peak picking ----------
function hz2mel(f){ const fsp=200/3, mlh=1000, mlm=mlh/fsp, ls=Math.log(6.4)/27; return f>=mlh ? mlm+Math.log(f/mlh)/ls : f/fsp; }
function mel2hz(m){ const fsp=200/3, mlh=1000, mlm=mlh/fsp, ls=Math.log(6.4)/27; return m>=mlm ? mlh*Math.exp(ls*(m-mlm)) : m*fsp; }
const MEL=(()=>{ const nM=128, B=(FRAME>>1)+1, fmax=ASR/2, ff=new Float64Array(B);
  for(let k=0;k<B;k++) ff[k]=k*ASR/FRAME; const m0=hz2mel(0), m1=hz2mel(fmax), mf=new Float64Array(nM+2);
  for(let i=0;i<nM+2;i++) mf[i]=mel2hz(m0+(m1-m0)*i/(nM+1));
  const W=[]; for(let m=0;m<nM;m++){ const row=new Float64Array(B), d1=mf[m+1]-mf[m], d2=mf[m+2]-mf[m+1];
    for(let k=0;k<B;k++){ let v=Math.min((ff[k]-mf[m])/d1,(mf[m+2]-ff[k])/d2); if(v<0)v=0; row[k]=v; }
    const en=2/(mf[m+2]-mf[m]); for(let k=0;k<B;k++) row[k]*=en; W.push(row); } return W; })();
const HANN=(()=>{ const w=new Float64Array(FRAME); for(let i=0;i<FRAME;i++) w[i]=0.5-0.5*Math.cos(2*Math.PI*i/FRAME); return w; })();
function onsetEnvelope(x){ const {y,nF}=frameSig(x), B=(FRAME>>1)+1, nM=128, re=new Float64Array(FRAME), im=new Float64Array(FRAME);
  const Sdb=[]; let gmax=-Infinity;
  for(let i=0;i<nF;i++){ const o=i*HOP; for(let j=0;j<FRAME;j++){ re[j]=y[o+j]*HANN[j]; im[j]=0; } fft(re,im);
    const md=new Float64Array(nM);
    for(let m=0;m<nM;m++){ const row=MEL[m]; let s=0; for(let k=0;k<B;k++){ const p=re[k]*re[k]+im[k]*im[k]; s+=row[k]*p; }
      const db=10*Math.log10(Math.max(s,1e-10)); md[m]=db; if(db>gmax)gmax=db; } Sdb.push(md); }
  const floor=gmax-80; for(const md of Sdb) for(let m=0;m<nM;m++) if(md[m]<floor) md[m]=floor;
  // lag-1 rectified flux; front-pad by lag + n_fft//(2*hop) (=3) for centered framing, then truncate
  const env=new Float64Array(nF), padw=1+Math.floor(FRAME/(2*HOP));
  for(let i=0;i+1<nF;i++){ let s=0; const a=Sdb[i+1], b=Sdb[i]; for(let m=0;m<nM;m++){ const df=a[m]-b[m]; if(df>0) s+=df; } const t=padw+i; if(t<nF) env[t]=s/nM; }
  return env; }
function rMax(x,a,b){ let m=-Infinity; for(let i=a;i<b;i++) if(x[i]>m)m=x[i]; return m; }
function rMean(x,a,b){ let s=0; for(let i=a;i<b;i++) s+=x[i]; return s/(b-a); }
function peakPick(x){ const PRE_MAX=3,POST_MAX=3,PRE_AVG=3,POST_AVG=5,DELTA=0.5,WAIT=10, n=x.length, peaks=[]; if(n===0) return peaks;
  let p0 = x[0]>=rMax(x,0,Math.min(POST_MAX,n)); p0 = p0 && (x[0]>=rMean(x,0,Math.min(POST_AVG,n))+DELTA);
  let i; if(p0){ peaks.push(0); i=WAIT+1; } else i=1;
  while(i<n){ const mx=rMax(x,Math.max(0,i-PRE_MAX),Math.min(i+POST_MAX,n));
    if(x[i]!==mx){ i++; continue; }
    if(x[i]>=rMean(x,Math.max(0,i-PRE_AVG),Math.min(i+POST_AVG,n))+DELTA){ peaks.push(i); i+=WAIT+1; } else i++; }
  return peaks; }

// ---------- composite scores ----------
function analyzeExpressiveness(x, sr=ASR){
  const rms=rmsTrack(x), rmsMean=mean(rms), intensityCV=rmsMean>0?std(rms)/rmsMean:0;
  const f0=pyinF0(x); const voiced=[]; for(let i=0;i<f0.length;i++) if(f0[i]===f0[i]) voiced.push(f0[i]);
  let f0mean=0,f0std=0,f0min=0,f0max=0,pdq=0,f0cv=0;
  if(voiced.length>0){ f0mean=mean(voiced); f0std=std(voiced); f0min=amin(voiced); f0max=amax(voiced);
    pdq=f0mean>0?(f0max-f0min)/f0mean:0; f0cv=f0mean>0?f0std/f0mean:0; }
  const env=onsetEnvelope(x), peaks=peakPick(env), dur=x.length/sr, rate=dur>0?peaks.length/dur:0;
  const energy=Math.min(rmsMean*10,1), pitch=Math.min(f0cv,1), tempo=Math.min(rate/10,1);
  const arousal=(energy+pitch+tempo)/3;
  const expressiveness=(Math.min(pdq,1)+Math.min(intensityCV,1)+pitch)/3;
  return { arousal, expressiveness, f0mean, f0std, f0min, f0max, pdq, f0cv, rmsMean, intensityCV, rate,
           nVoiced:voiced.length, nFrames:f0.length, nPeaks:peaks.length };
}

// Convenience: decode → resample to 16 kHz → analyze. Returns native sr/dur + scores.
async function analyzeFile(file){
  const dec = await decodeAudioFile(file);
  const samples16k = await resampleTo16k(dec.mono, dec.sr);
  const metrics = analyzeExpressiveness(samples16k, TARGET_SR);
  return { sr: dec.sr, dur: dec.dur, ...metrics };
}

/* ---- export the library ---- */
const AudioMetrics = { TARGET_SR, decodeAudioFile, resampleTo16k, rmsTrack, pyinF0, onsetEnvelope, peakPick, analyzeExpressiveness, analyzeFile };
global.AudioMetrics = AudioMetrics;
if (typeof module !== "undefined" && module.exports) module.exports = AudioMetrics;  // also usable in Node/bundlers
})(typeof window !== "undefined" ? window : globalThis);

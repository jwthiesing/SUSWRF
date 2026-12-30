'use strict';
// Exercise the actual snapshot swap and mix scheduler without a graphics context.
const assert = require('node:assert/strict'), vm = require('node:vm');
const src = require('node:fs').readFileSync(__dirname+'/../web/js/chase/render.js','utf8');
const part = (a,b) => {
  const i = src.indexOf(a), j = src.indexOf(b,i+1);
  assert(i >= 0 && j > i);
  return src.slice(i,j);
};
const slots = () => Array.from({length:4}, () => ({}));
let now = 0;
const c = {
  gl:{createTexture:()=>({})}, performance:{now:()=>now}, head:null, box:null, loadSeq:0, volData:null,
  volA:{},volB:{},volTex:{},lightA:{},lightB:{},lightTex:{},windA:{},windB:{},
  insA:slots(),insB:slots(),insTex:slots(),wInsA:slots(),wInsB:slots(),dsim:{slot:slots()},
  perf:{slow:false},hasWind:false,NEST_EASE:1,BASE_TEX:0,SWIRL:0,flowEpoch:0,gMap:null,WARP_MAX:240,OVERRUN:1.75,SHARE_END:0.8,shareOf:f=>Math.min(1,Math.max(0,f)/0.8),MIX_MAIN:125,MIX_INS:50,
  mixSt:{dirty:false,tB:null,tMain:null,tIns:null,fIns:0,fMain:0,insBlend:[],insWarp:[],insBoxA:[],wBoxA:[],wBoxB:[],insVel:[],tSrcIns:[],tWindIns:[]},
  unpack:header=>({header,data:new Uint8Array(4000)}), dustVolume(){}, buildLight(){c.mixSt.lightB=c.loadSeq;return false;},
  alloc3D(t,fmt,nx,ny,nz){t.dims=[nx,ny,nz];}, mixInto(){}, composed:[], composeInto(t,g){t.dims=[g.nx,g.ny,g.nz];c.composed.push([t,g]);}, fadeTex:[],
};
vm.runInNewContext(part('  const sameBox =','  function init(')+part('  function checkPacket','  // The tornado\'s dust, simulated')+
  part('  // where each nest\'s sub-grid detail','  // the ground\'s height (m above'),c);
function inset(dx,x=0,nx=4){
  return {box:[x,0,x+nx*dx,4*dx],nx,ny:4,nz:4,wind:[2,2,2],ztop:4000,dx};
}
function upload(t,insets){
  c.setVolume([0,0,1,1],{t,insets,channels:2,wind:{dims:[2,2,2]},nx:4,ny:4,nz:4,box:[0,0,1000,1000],ztop:10000},1000);
}
const m=c.mixSt;
upload(10,[inset(75)]); c.advance();
// (nothing but the newest volume is shown: the next blend starts from that volume itself, not from a drawn copy)
const old=c.insB[0], oldWind=c.wInsB[0];
upload(20,[inset(37),inset(75,30,3)]);
assert.equal(c.insA[1],old);
assert.equal(c.wInsA[1],oldWind);
assert.deepEqual(old.dims,[4,4,4]);
// the nest that is new starts from the picture shown there, on its own grid and its own wind
assert.equal(c.composed.length,1);
assert.equal(c.insA[0],c.composed[0][0]);
assert.deepEqual(c.insA[0].dims,[4,4,4]);
assert.equal(m.insBlend[0],true);
assert.equal(m.tWindIns[0],20);
assert.equal(m.insWarp[1],true);
assert.equal(new Set(c.insA).size,4);
c.advance(); c.advance(); c.advance(); c.advance();
now=70; c.advance();
assert.equal(m.tMain,10);
assert.equal(m.tIns,10.7);
now=135; c.advance();
assert.equal(m.tMain,11.35);
assert.equal(m.tIns,10.7);
now=155; upload(30,[inset(75)]);
assert.equal(m.tA,11.35);
assert.equal(m.tAIns,10.7);
assert.equal(m.tPrev,20);
// half-mixed pictures cannot be replaced by the raw volume; their moment is the shown one
assert.equal(m.tSrc,11.35);
assert.equal(m.tSrcIns[1],10.7);
// the 37 m nest that went away stays for one blend, its end what the others show there
const h=c.head.insets;
assert.deepEqual(Array.from(h,q=>[q.dx,!!q.ghost]),[[37,true],[75,false]]);
assert.equal(c.composed.at(-1)[0],c.insB[0]);
assert.equal(m.insWarp[1],true);
c.advance(); c.advance(); c.advance(); c.advance();
now=155+900; c.advance(); now+=60; c.advance(); now+=60; c.advance();
const rawVol=c.volB, rawIns=c.insB[1], shown=c.volTex;
upload(40,[inset(75)]);
assert.equal(c.volA,rawVol,'the whole share is the newest: no copy of a copy');
assert.notEqual(c.volA,shown);
assert.equal(c.insA[0],rawIns);
assert.equal(m.tSrc,30);
assert.equal(c.head.insets.length,1,'the nest that faded is gone');
// a priority step: the box on fewer points still blends, drawn on the finer grid
c.advance(); now+=900; c.advance(); now+=130; c.advance();
c.setVolume([0,0,1,1],{t:50,insets:[],channels:2,wind:{dims:[1,1,1]},nx:3,ny:3,nz:2,box:[0,0,1000,1000],ztop:10000},1000);
assert.equal(m.dur,1000); assert.equal(m.warp,true);
assert.deepEqual([m.dims.nx,m.dims.ny,m.dims.nz],[4,4,4]);
assert.deepEqual(Array.from(c.volA.dims),[4,4,4]);
c.advance(); c.advance(); c.advance(); c.advance();
// a packet older than the picture (carried on past a late one): time goes on, slower
now+=1700; c.advance(); now+=130; c.advance();
const at=Math.max(m.tMain,m.tIns); assert(at>55);
upload(52,[inset(75)]);
assert.equal(m.warp,true); assert(m.tT>at && m.tT<at+1,'forward and slow'); assert.equal(m.tB,52);
upload(53,[inset(75)]);
assert.equal(m.dur,0,'never mix from an undrawn frame');
c.advance(); c.advance(); c.advance(); c.advance();
upload(5,[inset(75)]);
assert.equal(m.dur,0,'seek backwards');
c.advance(); c.advance(); c.advance(); c.advance();
upload(6,[inset(75,2000)]);
assert.deepEqual(Array.from(c.head.insets,q=>!!q.ghost),[false,true],'two different vortices: one fades in, one out');
assert.equal(c.dsim.slot[0].a,null);
{
  // the travel of a vortex found from its wind alone, with the nest's box stepping differently
  const field=(x0,y0,cx,cy,gust)=>{const n=40,d=new Uint8Array(n*n*2*3);
    for(let k=0;k<2;k++)for(let j=0;j<n;j++)for(let i=0;i<n;i++){const x=x0+(i+.5)*100-cx,y=y0+(j+.5)*100-cy,r=Math.hypot(x,y)||1,v=50*(r<200?r/200:200/r),o=3*((k*n+j)*n+i),g=gust*Math.sin(i*7.1+j*3.3);
      d[o]=Math.round(128+2*(-v*y/r+12+g));d[o+1]=Math.round(128+2*(v*x/r+6-g));d[o+2]=128;}
    return {box:[x0,y0,x0+4000,y0+4000],ztop:3000,dims:[n,n,2],data:d};};
  for(const travel of [true,false]){                                    // (3.4.10's centre and 3.4.9's parabola)
    c.TX={travel};
    const v=c.rotationTravel(field(0,0,1900,2000,2),field(220,-60,2060,2090,2),10,[0,0]);
    assert(Math.hypot(v[0]-16,v[1]-9)<2,'travel '+v);
  }
  assert.equal(c.rotationTravel(field(0,0,-9000,0,0),field(0,0,2000,2000,0),10,[0,0]),null);
}
console.log('PASS snapshot clocks, wind and texture permutation, clipped, new and going nests, grid changes, late packets and seeks');
{
  // a nest recentred on its tornado: its detail's box starts from where it was shown and glides over the blend
  const at = () => c.detBoxes(c.head.insets)[0][0];
  now += 5000; upload(100,[inset(50)]); now += 5000; c.advance(); assert.equal(at(),0);
  upload(110,[inset(50,60)]); assert(Math.abs(at()) < 1e-9);
  now += 500; const mid = at(); assert(Math.abs(mid-37.5) < 1e-6, 'half way (it arrives when the newest is all that shows, at 0.8): '+mid);
  c.advance(); upload(120,[inset(50,90)]); assert(Math.abs(at()-mid) < 1e-6, 'a new packet part way does not jump');
  now += 5000; assert.equal(at(),90);
  upload(130,[inset(50,90),inset(25,1000)]); assert.equal(c.detBoxes(c.head.insets)[c.head.insets.findIndex(q=>q.dx===25)][0],1000);   // a new nest: its own place
}
{
  // (3.4.11) a new nest's own scale of detail comes in from 0 over its blend, a going one's leaves; the box's cell too
  const ease = dx => c.detEase(c.head.insets)[c.head.insets.findIndex(q=>q.dx===dx)];
  for (const l of [[inset(50,90)],[inset(50,90)],[inset(50,90),inset(25,1000)]]) { now += 5000; c.advance(); upload(m.tB+1,l); }
  assert.equal(ease(25),0); assert.equal(ease(50),1); now += 500; assert(Math.abs(ease(25)-0.5)<1e-6);
  c.advance(); upload(140,[inset(50,90),inset(25,1000)]); assert(Math.abs(ease(25)-0.5)<1e-6,'a new packet part way does not jump'); now += 5000; assert.equal(ease(25),1);
  c.advance(); upload(150,[inset(50,90)]); assert.equal(ease(25),1); now += 5000; assert.equal(ease(25),0,'the going nest'); assert.equal(c.cellEase(),1);
  c.advance();
  const finer = t => c.setVolume([0,0,1,1],{t,insets:[],channels:2,wind:{dims:[2,2,2]},nx:8,ny:8,nz:4,box:[0,0,1000,1000],ztop:10000},1000);
  finer(160); assert.equal(c.cellEase(),0); assert.equal(c.reachCell()[0],1/4); now += 500; const half = c.cellEase(); assert(Math.abs(half-0.5)<1e-6);
  c.advance(); finer(170); assert(Math.abs(c.cellEase()-half)<1e-6); now += 5000; assert.equal(c.cellEase(),1); c.advance(); finer(180); assert.equal(c.reachCell()[0],1/8);
}
console.log('PASS a moved nest\'s detail glides, a new one\'s and a finer box\'s come in over the blend');

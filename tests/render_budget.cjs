const assert=require('node:assert/strict'), P=require('../web/js/chase/priority.js');
const run={status:'running',run_id:'a',speed:1};
const read=(p,mode='auto',now=10000)=>p.read(true,mode,false,now);
for (const [speed,level,fps,scale,gap] of [[1.5,0,60,1,1000],[1,1,45,.85,1500],[.8,2,30,.75,2000],[.45,3,30,.65,3000],[.1,4,24,.6,4000]]) {
  const p=P.create();
  p.update({...run,speed},0);
  const a=read(p);
  assert.deepEqual([a.level,a.fps,a.scale,a.gap],[level,fps,scale,gap]);
  assert.equal(p.read(false,'auto',false,0),null);
  assert.equal(read(p,'off'),null);
  assert.equal(read(p,'on').level,2);
  assert(read(p,'sim').level>=2);
}
const p=P.create();
for(const ex of [{testdrive:true},{replay:{}},{status:'paused'}]){
  p.update({...run,...ex},0);assert.equal(read(p),null);
}
p.update({...run,speed:.1,settings:{speed_limit:.1}},0);
assert.equal(read(p).level,0);
p.update({...run,speed:.1,run_ahead:{lead:2}},0);
assert.equal(read(p).level,0);
p.update({...run,tornado:{id:1}},0);
assert(read(p,'auto',1000).starting);assert(!read(p).starting);
p.update({...run,realtime:{on:true,speed:.1}},1);
assert.equal(read(p).level,4);
for(let i=1;i<=8;i++){
  p.update({...run,speed:2},i*4000);
  assert.equal(read(p).level,4-Math.floor(i/2));
}
console.log('PASS priority levels, caps, modes, zoom and recovery');
const fine=P.create();
for (const zoom of [{nests:[1,2,3]},{tornado:{dx:55}},{tornado:{dx:37}}]) {
  fine.update({...run,...zoom,speed:2},0);
  assert.equal(read(fine).level,1);
  assert.equal(read(fine).fps,45);
  assert.equal(read(fine).tier,0);
  assert.equal(read(fine,'sim').fps,30);
  assert.equal(read(fine,'off'),null);
}
fine.update({...run,speed:2},15000);
assert.equal(read(fine,'auto',22000).level,0);
console.log('PASS fine zoom and recovery');
// 3.4.8 temporal clouds: the cloud resolution cap per level (Simulation Priority lower, Graphics Priority none)
{
  assert.deepEqual([0,1,2,3,4].map(P.cloudCap),[1,.85,.67,.6,.5]);
  assert.equal(P.cloudCap(-3),1); assert.equal(P.cloudCap(9),.5);
  const c=P.create(); c.update({...run,speed:1.5},0);
  assert.equal(read(c).cloud,1);
  assert(read(c,'sim').cloud<=.67);
  assert.equal(read(c,'on').cloud,.67);
  assert.equal(read(c,'off'),null);
  for (let l=0;l<5;l++) assert(P.cloudCap(l)<=1 && P.cloudCap(l)>=.5);
}
console.log('PASS cloud resolution caps');
{
  const p=P.create(), big={...run,nests:[1,2,3],speed:2};
  p.update(big,0);
  const cap=(time=8000,ms=6,active=true,host=false,mode='auto')=>p.read(true,mode,host,time,active,ms).fps;
  assert.equal(cap(),60);
  assert.equal(cap(2000),30);
  assert.equal(cap(8000,0),45);
  assert.equal(cap(8000,13),45);
  assert.equal(cap(8000,6,false),45);
  assert.equal(cap(8000,6,true,true),45);
  assert.equal(cap(8000,6,true,false,'sim'),30);
  p.update({...big,speed:.7},9000);
  assert.equal(cap(9001),30);
}
{
  // held to 1x by the clock: what the model could do decides, ahead of the clock or not
  const at=(capacity,speed=1,more={})=>{ const p=P.create(); p.update({...run,nests:[1,2,3],speed,realtime:{on:true,speed,capacity},...more},0); return p.read(true,'auto',false,8000,true,6); };
  assert.equal(at(5).fps,60); assert.equal(at(5,1,{run_ahead:{lead:20}}).fps,60);
  assert.equal(at(1.1).fps,45); assert.equal(at(1.1,1,{run_ahead:{lead:20}}).fps,45); assert.equal(at(null).fps,45);
  assert.deepEqual([at(2.4).fps,at(2.4).scale,at(1.5).scale],[60,1,.85]);      // (twice what it needs: no floor for a fine zoom)
  const q=P.create(), scale=c=>{ q.update({...run,nests:[1,2,3],realtime:{on:true,speed:1,capacity:c}},0); return q.read(true,'auto',false,8000).scale; };
  assert.deepEqual([1.9,2.1,1.8,1.7,1.5,1.9,2].map(scale),[.85,1,1,1,.85,.85,1]);
  assert.equal(q.read(true,'auto',true,8000).scale,.85); assert.equal(q.read(true,'sim',false,8000).fps,30);
  assert.equal(at(5,.7).level,2);                    // (behind the clock: slow, whatever it could do)
}
{
  // the 60 fps lift: 10 ms to enter, 14 ms to leave, so an average near one threshold cannot flip the cap
  const p=P.create(); p.update({...run,nests:[1,2,3],speed:2},0);
  const cap=ms=>p.read(true,'auto',false,8000,true,ms).fps;
  assert.deepEqual([12,9.5,12,13.5,12,14.5,12,11,9].map(cap),[45,60,60,60,60,45,45,45,60]);
}
{
  // the weather grid (tier): not for one slow poll or a starting zoom; sustained load does change it, once
  const p=P.create(), t=(m='auto',now=60000)=>p.read(true,m,false,now).tier;
  p.update({...run,speed:2},0); p.update({...run,speed:.8},4000);
  assert.equal(read(p,'auto',60000).level,2); assert.equal(t(),0);
  p.update({...run,speed:2},8000); assert.equal(t(),0);
  for(let i=0;i<3;i++) p.update({...run,speed:.7},12000+i*4000);
  assert.equal(t(),1);
  let flips=0, last=1;
  for(let i=0;i<20;i++){ p.update({...run,speed:i&1?.7:1.6},30000+i*4000); if(t()!==last){flips++;last=t();} }
  assert.equal(flips,0);
  for(let i=0;i<12;i++) p.update({...run,speed:2},200000+i*4000);
  assert.equal(t(),0); assert.equal(t('sim'),1);
  p.update({...run,speed:2,tornado:{id:1}},300000);
  assert(read(p,'auto',301000).starting); assert.equal(t('auto',301000),0);
  const q=P.create(); q.update({...run,speed:.1},0); assert.equal(q.read(true,'auto',false,60000).tier,2);
  assert.equal(q.read(true,'on',false,60000).tier,1);
}
console.log('PASS cap and weather-grid hysteresis');

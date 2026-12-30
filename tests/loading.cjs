const fs=require('fs'),vm=require('vm'),assert=require('assert/strict');
const src=fs.readFileSync('web/js/chase/render.js','utf8');
const env={};
vm.runInNewContext(src.slice(src.indexOf('  function checkPacket'),src.indexOf('  function setVolume(')),env);
const h={nx:4,ny:4,nz:4,channels:2,ground:true,ztop:18000,wind:{dims:[2,2,2]},insets:[{nx:2,ny:2,nz:2,wind:[1,1,1]}]};
env.checkPacket(h,new Uint8Array(203));
assert.throws(()=>env.checkPacket(h,new Uint8Array(202)),/Incomplete/);
assert.throws(()=>env.checkPacket({...h,nx:0},new Uint8Array(203)),/Invalid/);
const cv={clientWidth:1440,clientHeight:900,width:1440,height:900};
const frame=src.slice(src.indexOf('    const dyn = budget(view)'),src.indexOf('    if (!head || !box) { gl.viewport'));
const condition=src.match(/if \((previous && .*keep > 0)\)/)[1];
function canBlend(scale,gfx,fresh,keep=.3){
 const e={keep,perf:{slow:false},view:{scale:1,res:0,gfx,blend:.3},cv,budget:()=>scale,window:{},gl:{isContextLost:()=>false},bl:{on:true,outProg:true,fresh},historyReady:true,bloom:gfx};
 return vm.runInNewContext('(()=>{'+frame+'return '+condition+'})()',e);
}
assert.equal(canBlend(.75,true,true),false);
assert.equal(cv.width,1440);
assert.equal(canBlend(.75,true,false),true);
assert.equal(canBlend(.75,true,false,0),false);
assert.equal(canBlend(.75,false,false),false);
assert.equal(cv.width,1080);
console.log('Fresh frame, dynamic resize and incomplete weather tests passed');

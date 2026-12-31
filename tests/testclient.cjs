const fs=require('fs'), vm=require('vm'),assert=require('assert');
let time=0,lag=100;
const window={addEventListener(){}};
const env={window, location:{hostname:'remote.test',search:''},URLSearchParams,AbortSignal,performance:{now:()=>time},console,fetch:async(path,opt)=>{
 time+=lag;return {ok:true,json:async()=>({hosting:true,players:[],spectators:[],chat:[],now:time/1000,sync_ms:1})}
}};
vm.runInNewContext(fs.readFileSync('web/js/chase/net.js','utf8'),env);
const net=window.Net;
net.st.joined=true;net.st.spectating=true;
async function sample(ms,n){lag=ms;for(let i=0;i<n;i++){time+=50;await net.tick(null,{name:'Test'});assert(!net.st.err,net.st.err)} console.log(ms, net.st.tier,net.st.rtt)}
(async()=>{await sample(100,5);assert.equal(net.st.tier,0);await sample(230,8);assert.equal(net.st.tier,1);await sample(1200,1);assert.equal(net.st.tier,2);await sample(100,180);assert.equal(net.st.tier,0);for(const lag of [20,50,100,200,500])await sample(lag,15);assert.equal(net.st.tier,2);
// Recovery requires ten healthy seconds per tier. Each tick here advances 70 ms.
await sample(20,180);assert.equal(net.st.tier,1);
await sample(20,180);assert.equal(net.st.tier,0)})()


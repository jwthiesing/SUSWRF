'use strict';
// A state poll is normally four seconds apart. Drop load quickly, then require
// two good polls per recovery step. Never change simulation or saved graphics settings.
const ChasePriority = (() => {
  const levels = [
    {fps:60, scale:1,    gap:1000, tier:0, cloud:1},
    {fps:45, scale:0.85, gap:1500, tier:0, cloud:0.85},
    {fps:30, scale:0.75, gap:2000, tier:1, cloud:0.67},
    {fps:30, scale:0.65, gap:3000, tier:1, cloud:0.6},
    {fps:24, scale:0.60, gap:4000, tier:2, cloud:0.5}
  ];
  // 3.4.8 temporal clouds: 'cloud' is the most the clouds' own internal resolution may be at each level, a cap on the
  // player's Cloud resolution as 'scale' caps the render scale. Simulation Priority (floor L2) therefore allows a lower
  // cloud resolution; Graphics Priority (read() -> null, no budget) leaves the player's choice untouched.
  const cloudCap = level => levels[Math.max(0, Math.min(levels.length - 1, level | 0))].cloud;
  function create() {
    let id, average, active=false, level=0, good=0, zoom=false, heavy=false, defer=0;
    let tier=0, tierUp=0, tierDown=0, lifted=false, spare=false;
    function update(run, now) {
      const limit = +run?.settings?.speed_limit;
      active = !!(run && run.status === 'running' && !run.testdrive && !run.replay);
      if (!active || run.run_id !== id) {
        id = run?.run_id;
        average = undefined;
        level = good = defer = 0;
        tier = tierUp = tierDown = 0; lifted = false;
        zoom = spare = false;
      }
      if (!active) return;
      const next = !!run.tornado || !!run.nests?.length;
      if (next && !zoom) defer = now + 6000;
      zoom = next;
      // Fine tornado zooms can cost substantial model throughput even above 1x.
      heavy = run.nests?.length >= 3 || (run.tornado?.dx > 0 && run.tornado.dx <= 60);
      let speed = run.realtime?.on ? run.realtime.speed ?? run.speed : run.speed;
      // held to the clock, a run never goes over 1x: once it keeps up, what it could do (speedgov.py) says if it has time to spare
      const could = run.realtime?.on ? +run.realtime.capacity || 0 : 0;
      if (speed >= .95 && could > speed) speed = could;
      // twice what it needs: a fine zoom takes nothing from it (measured at 55 m: 60 fps at full scale, the model 30 s ahead all along)
      spare = could >= (spare ? 1.6 : 2) && (speed >= .95 || run.run_ahead?.lead > 0.5);
      if (run.run_ahead?.lead > 0.5 || (limit > 0 && limit < 1)) {
        average = could || undefined;
        level = good = 0;
        settleTier(0);
        return;
      }
      if (!Number.isFinite(speed) || speed < 0) return;
      average = average === undefined ? speed : 0.65*speed + 0.35*average;
      const x = Math.min(speed, average);
      const desired = x < .3 ? 4 : x < .6 ? 3 : x < .9 ? 2 : x <= 1.2 ? 1 : 0;
      if (desired >= level) { level=desired; good=0; }
      else if (++good >= 2) { level--; good=0; }
      settleTier(levels[level].tier);
    }
    // The tier picks the weather grid. Another grid cannot be blended into the
    // one shown, so the whole sky changes at once: follow a level that lasts,
    // three polls down (at once at the lowest), four good ones back. Frame rate,
    // scale and cadence still yield to the model on the first poll.
    function settleTier(want) {
      tierUp = want > tier ? tierUp + 1 : 0;
      tierDown = want < tier ? tierDown + 1 : 0;
      if (tierUp >= 3 || want === 2 && tierUp || tierDown >= 4) { tier = want; tierUp = tierDown = 0; }
    }
    function read(local, mode, hosting, now, temporalReady=false, gpuMs=0) {
      if (!local || mode === 'off') return null;
      if (mode === 'on') return {level:2, ...levels[2], fixed:true};
      if (!active) return null;
      const starting = now < defer;
      const index = Math.max(level, mode === 'sim' ? 2 : hosting ? 1 : 0, starting ? 2 : heavy && !spare ? 1 : 0);
      // Lift only the fine-nest floor. Keep the L1 render scale and weather
      // cadence, and yield immediately to a measured simulation slowdown.
      const fast = mode === 'auto' && !hosting && !starting && heavy && level === 0 &&
        average > 1.2 && temporalReady && gpuMs > 0 && gpuMs < (lifted ? 14 : 10);
      // (two thresholds: the same frame takes longer at 45 fps, where the driver lowers the GPU's clocks)
      lifted = fast;
      // (a starting zoom slows the pace only: its few seconds are not worth two changes of grid)
      return {level:index, ...levels[index], tier:Math.max(tier, mode === 'sim' ? levels[2].tier : 0),
        fps:fast ? 60 : levels[index].fps, starting, zoom};
    }
    return {read,update};
  }
  return {create, cloudCap};
})();
if (typeof module !== 'undefined') module.exports=ChasePriority;

// The same counting rule as src/busstop/occupancy.py, so the zone can be edited here.
// Tested against the Python version in tests/test_demo.py.
(function (root) {
  function inside(zone, x, y) {
    let hit = false;
    for (let i = 0, j = zone.length - 1; i < zone.length; j = i++) {
      const [xi, yi] = zone[i];
      const [xj, yj] = zone[j];
      if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
    }
    return hit;
  }

  // Returns, for every frame, the set of ids that count as waiting.
  function recount(data, zone) {
    const frames = (s) => Math.max(1, Math.round(s * data.fps));
    const enter = frames(data.rules.enter);
    const leaveOutside = frames(data.rules.leaveOutside);
    const leaveUnseen = frames(data.rules.leaveUnseen);
    const people = new Map();
    return data.frames.map((frame) => {
      const seen = new Set();
      for (const [, id, , , [x, y], , canStart] of frame.p) {
        seen.add(id);
        let p = people.get(id);
        if (!p) people.set(id, (p = { counted: false, in: 0, out: 0, unseen: 0 }));
        p.unseen = 0;
        if (inside(zone, x, y)) {
          if (p.counted || canStart) p.in += 1;
          p.out = 0;
          if (p.in >= enter) p.counted = true;
        } else {
          p.out += 1;
          if (p.out >= leaveOutside) { p.counted = false; p.in = 0; }
        }
      }
      const counted = new Set();
      for (const [id, p] of people) {
        if (!seen.has(id)) {
          p.unseen += 1;
          if (p.unseen + p.out >= leaveUnseen) { p.counted = false; p.in = 0; }
        }
        if (p.counted) counted.add(id);
      }
      return counted;
    });
  }

  root.Counter = { inside, recount };
  if (typeof module !== "undefined") module.exports = root.Counter;
})(typeof window === "undefined" ? globalThis : window);

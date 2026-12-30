"use strict";
/* Progress. Kept in this browser, and in the page's private per-person store when the host offers one. */
const Store = (() => {
  const KEY = "rl-revisited-1", blank = () => ({ done: {}, goals: {}, cards: {}, notes: {}, track: "all", last: "" });
  let d = blank(), doc = null, timer = 0, ready = false;
  const merge = (a, b) => { // union of two progress records; for exercises the later answer wins
    const o = blank(); o.track = a.track && a.track !== "all" ? a.track : b.track || "all"; o.last = a.last || b.last;
    for (const k of ["done", "goals"]) o[k] = { ...(b[k] || {}), ...(a[k] || {}) };
    o.notes = { ...(b.notes || {}), ...(a.notes || {}) }; o.cards = { ...(b.cards || {}) };
    for (const [k, c] of Object.entries(a.cards || {})) if (!o.cards[k] || (c.at || 0) >= (o.cards[k].at || 0)) o.cards[k] = c;
    return o;
  };
  try { d = merge(JSON.parse(localStorage.getItem(KEY)) || {}, {}); } catch { /* storage may be blocked */ }
  const local = () => { try { localStorage.setItem(KEY, JSON.stringify(d)); return true; } catch { return false; } };
  let busy = false, again = false;
  const push = async () => { // one write at a time; changes made meanwhile go into the next one
    if (!doc || !ready) return; if (busy) { again = true; return; } busy = true;
    try { await doc.set(JSON.parse(JSON.stringify(d))); } catch (e) { console.warn("progress not synced", e); }
    busy = false; if (again) { again = false; push(); }
  };
  return {
    get d() { return d; }, onremote: null,
    save() { local(); clearTimeout(timer); timer = setTimeout(push, 2500); },
    goal: (id, i) => !!d.goals[`${id}:${i}`],
    setGoal(id, i) { d.goals[`${id}:${i}`] = 1; this.save(); },
    wipe() { d = blank(); this.save(); },
    where: () => ready ? "Your progress is saved with this page, privately for you, and reaches your other devices." : local() ? "Your progress is saved in this browser only." : "This browser blocks storage, so progress is lost when you close the page.",
    async connect() {
      if (!window.claude?.use) return;
      try {
        const [db, user] = await Promise.all([window.claude.use("db"), window.claude.use("user")]); if (!db || !user) return;
        const id = await user.id(); if (!id) return; const ref = db.doc(`data/users/${id}/progress`), snap = await ref.get();
        if (!snap.exists && snap.metadata?.fromCache) return;
        const remote = snap.exists ? JSON.parse(JSON.stringify(snap.data())) : null; // stored data arrives frozen
        doc = ref; ready = true; if (remote) d = merge(d, remote); local(); push(); this.onremote?.();
      } catch (e) { console.warn("progress store unavailable", e); }
    },
  };
})();

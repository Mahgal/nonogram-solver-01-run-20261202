// Nonogram solver: exact line DP (automaton forward/backward) for propagation, belief
// propagation over weighted line DPs to guide decimation, and DFS backtracking over the
// decimation choices. Work is budgeted by counted DP operations, never by the clock,
// so two runs agree byte for byte.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNK = 0, FIL = 1, EMP = 2;
const CAP = 1e15;
const LINE_BRANCH_MAX = 32;
const BP_BATCH = 0.999;

let work = 0;
let workLimit = 0;
let lastConflict = -1;
let lastConflictLines = null;
let propTrail = [];
class Budget extends Error {}

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => {
    const t = (l ?? '0').trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [], cols = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}

// Automaton for one line: A_j = ready for block j, B_{j,t} = inside block j with t filled,
// C_j = block j just finished (next cell must be empty or the line ends).
function buildLine(clue, cells) {
  const k = clue.length;
  const A = [], B = [], C = [];
  let S = 0;
  for (let j = 0; j <= k; j++) A.push(S++);
  for (let j = 0; j < k; j++) {
    B.push([]);
    for (let t = 1; t < clue[j]; t++) B[j].push(S++);
    C.push(S++);
  }
  const tF = new Int16Array(S).fill(-1);
  const tE = new Int16Array(S).fill(-1);
  const accept = new Uint8Array(S);
  accept[A[k]] = 1;
  tE[A[k]] = A[k];
  if (k > 0) accept[C[k - 1]] = 1;
  for (let j = 0; j < k; j++) {
    tE[A[j]] = A[j];
    tF[A[j]] = clue[j] === 1 ? C[j] : B[j][0];
    for (let t = 1; t < clue[j]; t++) tF[B[j][t - 1]] = t + 1 === clue[j] ? C[j] : B[j][t];
    tE[C[j]] = A[j + 1];
  }
  const n = cells.length;
  return {
    clue, cells, n, S, tF, tE, accept, start: A[0],
    fwd: new Int16Array((n + 1) * S), fwdCnt: new Int32Array(n + 1),
    fwdMark: new Int32Array((n + 1) * S),
    bwdMark: new Int32Array((n + 1) * S),
    fwdC: new Float64Array((n + 1) * S), bwdC: new Float64Array((n + 1) * S),
    forced: new Int8Array(n), cntF: new Float64Array(n), cntE: new Float64Array(n),
    wF: new Float64Array(n), wE: new Float64Array(n),
    stamp: 0, total: 0, cache: new Map(),
  };
}

// Forward/backward DP over the line automaton, over reachable states only, weighted by
// L.wF/L.wE per cell. Fills forced[] (0 = free, FIL/EMP = forced, -1 = contradiction),
// cntF/cntE (weighted completion sums) and total.
function computeDP(L, grid) {
  const { n, S, tF, tE, accept, cells } = L;
  const st = ++L.stamp;
  const fwd = L.fwd, fwdCnt = L.fwdCnt, fwdMark = L.fwdMark, bwdMark = L.bwdMark;
  const fwdC = L.fwdC, bwdC = L.bwdC;
  fwdCnt[0] = 1;
  fwd[0] = L.start;
  fwdMark[L.start] = st;
  fwdC[L.start] = 1;
  let ops = 0;
  for (let i = 0; i < n; i++) {
    const cell = grid[cells[i]];
    const base = i * S, nbase = (i + 1) * S;
    let cnt = 0;
    const cur = fwdCnt[i];
    ops += cur;
    for (let q = 0; q < cur; q++) {
      const s = fwd[base + q];
      const c = fwdC[base + s];
      if (cell !== EMP) {
        const ns = tF[s];
        if (ns >= 0) {
          const add = c * L.wF[i];
          if (fwdMark[nbase + ns] !== st) { fwdMark[nbase + ns] = st; fwd[nbase + cnt++] = ns; fwdC[nbase + ns] = add; }
          else fwdC[nbase + ns] = Math.min(CAP, fwdC[nbase + ns] + add);
        }
      }
      if (cell !== FIL) {
        const ns = tE[s];
        if (ns >= 0) {
          const add = c * L.wE[i];
          if (fwdMark[nbase + ns] !== st) { fwdMark[nbase + ns] = st; fwd[nbase + cnt++] = ns; fwdC[nbase + ns] = add; }
          else fwdC[nbase + ns] = Math.min(CAP, fwdC[nbase + ns] + add);
        }
      }
    }
    fwdCnt[i + 1] = cnt;
    if (cnt === 0) { work += ops; if (work > workLimit) throw new Budget(); return false; }
  }
  let total = 0;
  const nbase = n * S;
  for (let q = 0; q < fwdCnt[n]; q++) {
    const s = fwd[nbase + q];
    if (accept[s]) { total += fwdC[nbase + s]; bwdMark[nbase + s] = st; bwdC[nbase + s] = 1; }
  }
  if (total === 0) { work += ops; if (work > workLimit) throw new Budget(); return false; }
  L.total = Math.min(CAP, total);
  for (let i = n - 1; i >= 0; i--) {
    const cell = grid[cells[i]];
    const base = i * S, nbase2 = (i + 1) * S;
    const cur = fwdCnt[i];
    ops += cur;
    let canF = false, canE = false, cntF = 0, cntE = 0;
    for (let q = 0; q < cur; q++) {
      const s = fwd[base + q];
      const fc = fwdC[base + s];
      let c = 0, ok = false;
      if (cell !== EMP) {
        const ns = tF[s];
        if (ns >= 0 && bwdMark[nbase2 + ns] === st) { ok = true; c += L.wF[i] * bwdC[nbase2 + ns]; canF = true; cntF += fc * L.wF[i] * bwdC[nbase2 + ns]; }
      }
      if (cell !== FIL) {
        const ns = tE[s];
        if (ns >= 0 && bwdMark[nbase2 + ns] === st) { ok = true; c += L.wE[i] * bwdC[nbase2 + ns]; canE = true; cntE += fc * L.wE[i] * bwdC[nbase2 + ns]; }
      }
      if (ok) { bwdMark[base + s] = st; bwdC[base + s] = Math.min(CAP, c); }
    }
    L.cntF[i] = Math.min(CAP, cntF);
    L.cntE[i] = Math.min(CAP, cntE);
    L.forced[i] = canF && canE ? 0 : canF ? FIL : canE ? EMP : -1;
    if (L.forced[i] === -1) { work += ops; if (work > workLimit) throw new Budget(); return false; }
  }
  work += ops;
  if (work > workLimit) throw new Budget();
  return true;
}

// Cached exact line result: forced cells + completion count for the line's known pattern.
function lineResult(L, grid) {
  let f0 = 0, f1 = 0, f2 = 0, e0 = 0, e1 = 0, e2 = 0;
  for (let i = 0; i < L.n; i++) {
    const v = grid[L.cells[i]];
    L.wF[i] = v === EMP ? 0 : 1;
    L.wE[i] = v === FIL ? 0 : 1;
    if (v === UNK) continue;
    const bit = 1 << (i & 31), word = i >> 5;
    if (v === FIL) { if (word === 0) f0 |= bit; else if (word === 1) f1 |= bit; else f2 |= bit; }
    else { if (word === 0) e0 |= bit; else if (word === 1) e1 |= bit; else e2 |= bit; }
  }
  work += L.n;
  if (work > workLimit) throw new Budget();
  const key = f0 + ',' + f1 + ',' + f2 + ',' + e0 + ',' + e1 + ',' + e2;
  const hit = L.cache.get(key);
  if (hit) return hit;
  if (!computeDP(L, grid)) {
    const bad = { total: 0, forced: null };
    if (L.cache.size < 300000) L.cache.set(key, bad);
    return bad;
  }
  const res = { total: L.total, forced: L.forced.slice() };
  if (L.cache.size < 300000) L.cache.set(key, res);
  return res;
}

function makeSolver(p) {
  const { w, h } = p;
  const lines = [];
  for (let y = 0; y < h; y++) {
    const cells = new Int32Array(w);
    for (let x = 0; x < w; x++) cells[x] = y * w + x;
    lines.push(buildLine(p.rows[y], cells));
  }
  for (let x = 0; x < w; x++) {
    const cells = new Int32Array(h);
    for (let y = 0; y < h; y++) cells[y] = y * w + x;
    lines.push(buildLine(p.cols[x], cells));
  }
  const NL = lines.length;
  const rowOf = (idx) => (idx / w) | 0;
  const colOf = (idx) => idx % w;

  function newState() {
    const unk = new Int32Array(NL);
    for (let li = 0; li < NL; li++) unk[li] = lines[li].n;
    return {
      g: new Int8Array(w * h), totals: new Float64Array(NL), unk, known: 0,
      rowMsg: new Float64Array(w * h).fill(0.5), colMsg: new Float64Array(w * h).fill(0.5), pending: null,
    };
  }
  function copyState(st) {
    return {
      g: st.g.slice(), totals: st.totals.slice(), unk: st.unk.slice(), known: st.known,
      rowMsg: st.rowMsg ? st.rowMsg.slice() : null,
      colMsg: st.colMsg ? st.colMsg.slice() : null,
      pending: null, decisionIdx: -1,
    };
  }
  function setCell(st, idx, v) {
    st.g[idx] = v;
    st.known++;
    st.unk[rowOf(idx)]--;
    st.unk[h + colOf(idx)]--;
  }

  function propagate(st, initial) {
    propTrail = [];
    const inQ = new Uint8Array(NL);
    const queue = [];
    for (const li of initial) if (!inQ[li]) { inQ[li] = 1; queue.push(li); }
    for (let head = 0; head < queue.length; head++) {
      const li = queue[head];
      inQ[li] = 0;
      const L = lines[li];
      const res = lineResult(L, st.g);
      if (!res.forced) {
        lastConflict = li;
        lastConflictLines = new Set([li]);
        for (const cidx of propTrail) { lastConflictLines.add(rowOf(cidx)); lastConflictLines.add(h + colOf(cidx)); }
        return false;
      }
      st.totals[li] = res.total;
      for (let i = 0; i < L.n; i++) {
        const f = res.forced[i];
        if (f === 0) continue;
        const idx = L.cells[i];
        if (st.g[idx] !== UNK) continue;
        setCell(st, idx, f);
        propTrail.push(idx);
        const perp = li < h ? h + colOf(idx) : rowOf(idx);
        if (!inQ[perp]) { inQ[perp] = 1; queue.push(perp); }
      }
    }
    return true;
  }

  // Belief propagation over line factors. msgs.row/col hold factor->cell P(filled).
  // Returns beliefs (Float64Array of P(filled)) or null on exact contradiction.
  let bpParams = { damp: 0.5, order: 0, thr: BP_BATCH };
  function runBP(st) {
    const { rowMsg, colMsg } = st;
    let converged = false;
    let unstableIdx = -1;
    for (let it = 0; it < 80; it++) {
      let maxDelta = 0;
      for (let lix = 0; lix < NL; lix++) {
        const li = bpParams.order === 1 ? (lix + h) % NL : lix;
        if (st.unk[li] === 0) continue;
        const L = lines[li];
        const isRow = li < h;
        for (let i = 0; i < L.n; i++) {
          const idx = L.cells[i];
          const v = st.g[idx];
          if (v === FIL) { L.wF[i] = 1; L.wE[i] = 0; }
          else if (v === EMP) { L.wF[i] = 0; L.wE[i] = 1; }
          else {
            const other = isRow ? colMsg[idx] : rowMsg[idx];
            L.wF[i] = other;
            L.wE[i] = 1 - other;
          }
        }
        if (!computeDP(L, st.g)) { lastConflict = li; lastConflictLines = new Set([li]); return null; }
        const msg = isRow ? rowMsg : colMsg;
        for (let i = 0; i < L.n; i++) {
          const idx = L.cells[i];
          if (st.g[idx] !== UNK) continue;
          const wF = L.wF[i], wE = L.wE[i];
          let mF = wF > 0 ? L.cntF[i] / wF : 0;
          let mE = wE > 0 ? L.cntE[i] / wE : 0;
          const sum = mF + mE;
          if (sum === 0) continue;
          mF /= sum;
          const old = msg[idx];
          const damped = bpParams.damp * old + (1 - bpParams.damp) * mF;
          const d = Math.abs(damped - old);
          if (d > maxDelta) { maxDelta = d; unstableIdx = idx; }
          msg[idx] = damped < 1e-12 ? 1e-12 : damped > 1 - 1e-12 ? 1 - 1e-12 : damped;
        }
      }
      if (maxDelta < 5e-4) { converged = true; break; }
    }
    const b = new Float64Array(w * h);
    for (let idx = 0; idx < w * h; idx++) {
      const v = st.g[idx];
      if (v === FIL) { b[idx] = 1; continue; }
      if (v === EMP) { b[idx] = 0; continue; }
      const f = rowMsg[idx] * colMsg[idx];
      const e = (1 - rowMsg[idx]) * (1 - colMsg[idx]);
      b[idx] = f / (f + e);
    }
    b.converged = converged;
    b.unstableIdx = unstableIdx;
    return b;
  }

  function enumeratePlacements(L, grid, cap) {
    const out = [];
    const acc = new Int8Array(L.n);
    const order = [];
    for (let i = 0; i < L.n; i++) {
      if (grid[L.cells[i]] !== UNK) { order.push(grid[L.cells[i]]); continue; }
      order.push(L.cntF[i] >= L.cntE[i] ? FIL : EMP);
    }
    function rec(i, s) {
      if (out.length >= cap) return;
      if (i === L.n) {
        if (L.accept[s]) out.push(acc.slice());
        return;
      }
      const cell = grid[L.cells[i]];
      const first = order[i], second = first === FIL ? EMP : FIL;
      for (const v of [first, second]) {
        if (cell !== UNK && cell !== v) continue;
        const ns = v === FIL ? L.tF[s] : L.tE[s];
        if (ns < 0 || L.bwdMark[(i + 1) * L.S + ns] !== L.stamp) continue;
        acc[i] = v;
        rec(i + 1, ns);
        if (out.length >= cap) return;
      }
    }
    rec(0, L.start);
    return out;
  }


  // Exact solver for the remaining unknowns, decomposed into independent components
  // (unknown cells linked by shared lines). Returns {solved, state} or
  // {solved:false, conflictLines} naming the lines of an unsatisfiable component.
  function solveTail(st) {
    const visited = new Uint8Array(w * h);
    let cur = st;
    for (let start = 0; start < w * h; start++) {
      if (cur.g[start] !== UNK || visited[start]) continue;
      const compCells = [];
      const compLines = new Set();
      const bfs = [start];
      visited[start] = 1;
      while (bfs.length > 0) {
        const idx = bfs.pop();
        compCells.push(idx);
        for (const li of [rowOf(idx), h + colOf(idx)]) {
          if (compLines.has(li)) continue;
          compLines.add(li);
          const L = lines[li];
          for (let i = 0; i < L.n; i++) {
            const c2 = L.cells[i];
            if (cur.g[c2] === UNK && !visited[c2]) { visited[c2] = 1; bfs.push(c2); }
          }
        }
      }
      const compLineArr = [...compLines];
      const stack2 = [cur];
      let solvedState = null;
      while (stack2.length > 0) {
        const s2 = stack2.pop();
        let allKnown = true;
        for (const idx of compCells) if (s2.g[idx] === UNK) { allKnown = false; break; }
        if (allKnown) { solvedState = s2; break; }
        let bl = -1, bt = Infinity;
        for (const li of compLineArr) {
          if (s2.unk[li] > 0 && s2.totals[li] < bt) { bt = s2.totals[li]; bl = li; }
        }
        if (bl < 0) { solvedState = s2; break; }
        // Probing: a value whose propagation contradicts fixes the other value.
        let probeDead = false, probeFixed = true;
        while (probeFixed && !probeDead) {
          probeFixed = false;
          const PL = lines[bl];
          for (let i = 0; i < PL.n && !probeDead; i++) {
            const idx = PL.cells[i];
            if (s2.g[idx] !== UNK) continue;
            for (const v of [FIL, EMP]) {
              const trial = copyState(s2);
              setCell(trial, idx, v);
              if (!propagate(trial, [rowOf(idx), h + colOf(idx)])) {
                setCell(s2, idx, v === FIL ? EMP : FIL);
                probeFixed = true;
                if (!propagate(s2, [rowOf(idx), h + colOf(idx)])) probeDead = true;
                break;
              }
            }
          }
          if (probeFixed && !probeDead) {
            bl = -1; bt = Infinity;
            for (const li of compLineArr) {
              if (s2.unk[li] > 0 && s2.totals[li] < bt) { bt = s2.totals[li]; bl = li; }
            }
            if (bl < 0) break;
          }
        }
        if (probeDead) continue;
        if (bl < 0) { solvedState = s2; break; }
        {
          let allKnown2 = true;
          for (const idx of compCells) if (s2.g[idx] === UNK) { allKnown2 = false; break; }
          if (allKnown2) { solvedState = s2; break; }
        }
        const L = lines[bl];
        for (let i = 0; i < L.n; i++) {
          const v = s2.g[L.cells[i]];
          L.wF[i] = v === EMP ? 0 : 1;
          L.wE[i] = v === FIL ? 0 : 1;
        }
        if (!computeDP(L, s2.g)) continue;
        s2.totals[bl] = L.total;
        if (L.total <= 64) {
          const pls = enumeratePlacements(L, s2.g, 64);
          for (let pi = pls.length - 1; pi >= 0; pi--) {
            const child = copyState(s2);
            const touched = new Set();
            for (let i = 0; i < L.n; i++) {
              const idx = L.cells[i];
              if (child.g[idx] === UNK) {
                setCell(child, idx, pls[pi][i]);
                touched.add(rowOf(idx));
                touched.add(h + colOf(idx));
              }
            }
            if (propagate(child, [...touched])) stack2.push(child);
          }
        } else {
          let cellIdx = -1, cellVal = FIL, bestScore = -1;
          for (let i = 0; i < L.n; i++) {
            const idx = L.cells[i];
            if (s2.g[idx] !== UNK) continue;
            const score = Math.min(L.cntF[i], L.cntE[i]);
            if (score > bestScore) { bestScore = score; cellIdx = idx; cellVal = L.cntF[i] >= L.cntE[i] ? FIL : EMP; }
          }
          for (const v of [cellVal === FIL ? EMP : FIL, cellVal]) {
            const child = copyState(s2);
            setCell(child, cellIdx, v);
            if (propagate(child, [rowOf(cellIdx), h + colOf(cellIdx)])) stack2.push(child);
          }
        }
      }
      if (!solvedState) return { solved: false, conflictLines: compLines };
      cur = solvedState;
    }
    return { solved: true, state: cur };
  }

  function solve(budget) {
    work = 0;
    workLimit = budget;
    const root = newState();
    let best = root;
    try {
      if (!propagate(root, lines.map((_, i) => i))) return { grid: root.g, solved: false };
      const attempts = [
        { damp: 0.5, order: 0, thr: 0.999, frac: 0.45, initSeed: 0, mode: 'bp' },
        { damp: 0.3, order: 1, thr: 0.9999, frac: 0.65, initSeed: 101, mode: 'bp' },
        { damp: 0.7, order: 0, thr: 0.999, frac: 0.82, initSeed: 202, mode: 'bp' },
        { damp: 0.5, order: 1, thr: 0.99999, frac: 1.0, initSeed: 303, mode: 'exact' },
      ];
      for (const attempt of attempts) {
        bpParams = attempt;
        const attemptLimit = Math.floor(budget * attempt.frac);
        const r = searchAttempt(root, attemptLimit);
        if (r.state.known > best.known) best = r.state;
        if (r.solved) return { grid: r.state.g, solved: true };
        if (work >= budget) break;
      }
    } catch (e) {
      if (!(e instanceof Budget)) throw e;
    }
    return { grid: best.g, solved: false };
  }

  function searchAttempt(root, attemptLimit) {
    const savedLimit = workLimit;
    workLimit = attemptLimit;
    let best = root;
    try {
      const st0 = copyState(root);
      if (bpParams.initSeed) {
        let a = (bpParams.initSeed * 2654435761) >>> 0;
        const rnd = () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
        st0.rowMsg = new Float64Array(w * h);
        st0.colMsg = new Float64Array(w * h);
        for (let i = 0; i < w * h; i++) { st0.rowMsg[i] = 0.3 + 0.4 * rnd(); st0.colMsg[i] = 0.3 + 0.4 * rnd(); }
      }
      const stack = [st0];
      let forcedNext = null;
      while (stack.length > 0 || forcedNext) {
        let st = forcedNext ?? stack.pop();
        forcedNext = null;
        if (!st.rowMsg) {
          st.rowMsg = new Float64Array(w * h).fill(0.5);
          st.colMsg = new Float64Array(w * h).fill(0.5);
        }
        if (st.pending) {
          const pend = st.pending;
          st.pending = null;
          if (!propagate(st, pend)) continue;
        }
        let dead = false;
        let conflictLines = null;
        while (!dead) {
          if (st.known > best.known) best = st;
          if (st.known === w * h) { workLimit = savedLimit; return { state: st, solved: true }; }
          if (bpParams.mode === 'exact' && w * h - st.known >= 400) {
            // Exact mode: probe the line with the fewest completions, then branch on it.
            let bl = -1, bt = Infinity;
            for (let li = 0; li < NL; li++) if (st.unk[li] > 0 && st.totals[li] < bt) { bt = st.totals[li]; bl = li; }
            if (bl < 0) break;
            let exactDead = false;
            for (let round = 0; round < 4 && !exactDead; round++) {
              const PL = lines[bl];
              let fixedAny = false;
              for (let i = 0; i < PL.n; i++) {
                const idx = PL.cells[i];
                if (st.g[idx] !== UNK) continue;
                for (const v of [FIL, EMP]) {
                  const trial = copyState(st);
                  setCell(trial, idx, v);
                  if (!propagate(trial, [rowOf(idx), h + colOf(idx)])) {
                    setCell(st, idx, v === FIL ? EMP : FIL);
                    fixedAny = true;
                    if (!propagate(st, [rowOf(idx), h + colOf(idx)])) { conflictLines = lastConflictLines ?? new Set([lastConflict]); exactDead = true; }
                    break;
                  }
                }
                if (exactDead) break;
              }
              if (!fixedAny) break;
              bl = -1; bt = Infinity;
              for (let li = 0; li < NL; li++) if (st.unk[li] > 0 && st.totals[li] < bt) { bt = st.totals[li]; bl = li; }
              if (bl < 0) break;
            }
            if (exactDead) break;
            if (st.known === w * h) { workLimit = savedLimit; return { state: st, solved: true }; }
            if (bl < 0) break;
            const L = lines[bl];
            for (let i = 0; i < L.n; i++) {
              const v = st.g[L.cells[i]];
              L.wF[i] = v === EMP ? 0 : 1;
              L.wE[i] = v === FIL ? 0 : 1;
            }
            if (!computeDP(L, st.g)) { conflictLines = new Set([bl]); break; }
            st.totals[bl] = L.total;
            if (L.total <= 64) {
              const pls = enumeratePlacements(L, st.g, 64);
              for (let pi = pls.length - 1; pi >= 0; pi--) {
                const child = copyState(st);
                const touched = new Set();
                let firstIdx = -1;
                for (let i = 0; i < L.n; i++) {
                  const idx = L.cells[i];
                  if (child.g[idx] === UNK) {
                    if (firstIdx < 0) firstIdx = idx;
                    setCell(child, idx, pls[pi][i]);
                    touched.add(rowOf(idx));
                    touched.add(h + colOf(idx));
                  }
                }
                child.pending = [...touched];
                child.decisionIdx = firstIdx;
                stack.push(child);
              }
            } else {
              let cellIdx = -1, cellVal = FIL, bestScore = -1;
              for (let i = 0; i < L.n; i++) {
                const idx = L.cells[i];
                if (st.g[idx] !== UNK) continue;
                const score = Math.min(L.cntF[i], L.cntE[i]);
                if (score > bestScore) { bestScore = score; cellIdx = idx; cellVal = L.cntF[i] >= L.cntE[i] ? FIL : EMP; }
              }
              for (const v of [cellVal === FIL ? EMP : FIL, cellVal]) {
                const child = copyState(st);
                setCell(child, cellIdx, v);
                child.pending = [rowOf(cellIdx), h + colOf(cellIdx)];
                child.decisionIdx = cellIdx;
                stack.push(child);
              }
            }
            break;
          }
          const beliefs = w * h - st.known < 400 ? null : runBP(st);
          if (!beliefs && w * h - st.known >= 400) { conflictLines = lastConflictLines ?? new Set([lastConflict]); break; }
          // Confident cells, most confident first.
          const batch = [];
          let topIdx = -1, topConf = -1;
          if (beliefs) {
            for (let idx = 0; idx < w * h; idx++) {
              if (st.g[idx] !== UNK) continue;
              const conf = Math.abs(beliefs[idx] - 0.5) * 2;
              if (conf > topConf) { topConf = conf; topIdx = idx; }
              const thr = beliefs.converged ? bpParams.thr : 0.99999;
              if (beliefs[idx] > thr || beliefs[idx] < 1 - thr) batch.push(idx);
            }
            if (topIdx < 0) { workLimit = savedLimit; return { state: st, solved: true }; }
            batch.sort((a, b2) => Math.abs(beliefs[b2] - 0.5) - Math.abs(beliefs[a] - 0.5) || a - b2);
          }
          const decisions = !beliefs ? [] : batch.length > 0 ? batch : [beliefs.converged ? topIdx : (beliefs.unstableIdx >= 0 && st.g[beliefs.unstableIdx] === UNK ? beliefs.unstableIdx : topIdx)];
          if (!beliefs || (batch.length === 0 && topConf < 0.04)) {
            const tail = solveTail(st);
            if (tail.solved) { workLimit = savedLimit; return { state: tail.state, solved: true }; }
            conflictLines = tail.conflictLines;
            dead = true;
            break;
          }
          for (const idx of decisions) {
            if (st.g[idx] !== UNK) continue;
            const believed = beliefs[idx] >= 0.5 ? FIL : EMP;
            const opp = believed === FIL ? EMP : FIL;
            const alt = copyState(st);
            setCell(alt, idx, opp);
            alt.pending = [rowOf(idx), h + colOf(idx)];
            alt.decisionIdx = idx;
            stack.push(alt);
            const trial = copyState(st);
            trial.rowMsg = st.rowMsg;
            trial.colMsg = st.colMsg;
            setCell(trial, idx, believed);
            if (propagate(trial, [rowOf(idx), h + colOf(idx)])) {
              st = trial;
            } else {
              setCell(st, idx, opp);
              if (!propagate(st, [rowOf(idx), h + colOf(idx)])) { conflictLines = lastConflictLines ?? new Set([lastConflict]); dead = true; break; }
            }
            if (st.known === w * h) { workLimit = savedLimit; return { state: st, solved: true }; }
          }
        }
        if (conflictLines) {
          for (let si = stack.length - 1; si >= 0; si--) {
            const d = stack[si].decisionIdx;
            if (d !== undefined && d >= 0 && (conflictLines.has(rowOf(d)) || conflictLines.has(h + colOf(d)))) {
              forcedNext = stack.splice(si, 1)[0];
              break;
            }
          }
        }
      }
    } catch (e) {
      if (!(e instanceof Budget)) throw e;
    }
    workLimit = savedLimit;
    return { state: best, solved: false };
  }

  return { solve };
}

function budgetFor(w, h) {
  const area = w * h;
  if (area <= 700) return 15_000_000;
  if (area <= 1400) return 30_000_000;
  if (area <= 2800) return 80_000_000;
  return 120_000_000;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, p: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
puzzles.sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h || (a.id < b.id ? -1 : 1));
let carry = 0;
for (const { id, p } of puzzles) {
  const cap = budgetFor(p.w, p.h) + carry;
  const { grid } = makeSolver(p).solve(cap);
  carry = cap - work;
  const rows = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === FIL ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}

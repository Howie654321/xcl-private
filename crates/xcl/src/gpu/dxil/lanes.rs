//! Lane masks and cross-lane values.
//!
//! Every lane mask (EXEC, VCC, compare results, carries) is a wave-uniform
//! value built with `WaveActiveBallot`; a lane tests its own bit
//! ([`Lw::lanebit`], cached per block). In the split form (a wave64 console
//! program on a GPU with 32-lane waves only, `docs/wave64-on-wave32.md`) the
//! two hardware halves of a console wave exchange one word each: ballot words
//! and `v_readlane` values. Those of a compute or mesh group meet through
//! bounded groupshared counters (`Partner::Spin`), however many console waves
//! it has; only the ES phase of a geometry pass (direct only with
//! `XCL_SAFE_BARRIER=0`) and the tests' kernel form meet at a group barrier.
//! Lane reads the ISA keeps inside a 32-lane half (DPP, `ds_swizzle`,
//! permlane) need no exchange.

use super::lower::{Lw, Partner, VAR_BAR_ALIVE, VAR_XLW};
use super::module::{BinOp, Pred, RmwOp, Value};
use super::ops::barrier;

impl Lw {
    /// Groupshared storage, created in the entry block before anything else:
    /// the program's LDS (`lds_words` > 0), multi-wave safe-barrier counters
    /// (`safe_bar`, 2 words), and, in the split form, the halves' exchange
    /// words — in the top of the LDS block when there is one (D3D12 allows
    /// 32 KB, the whole LDS), as the HLSL kernel lays it out.
    pub fn setup_storage(&mut self, lds: bool, slot: u32, safe_bar: bool, declared_words: Option<u32>) {
        let i32 = self.s.m.i32();
        self.xslot = slot.max(1);
        if lds {
            let slots = 4 * self.xslot * self.waves;
            let private_words = slots + 2 * self.waves + 1 + if safe_bar { 2 } else { 0 };
            // Only a split compute program with a fixed, representable allocation
            // gets the compact layout. Unknown sizes retain the legacy bounds.
            let words = declared_words.filter(|&n| self.split && n > 0)
                .and_then(|n| n.checked_add(private_words))
                .filter(|&n| n <= 8192)
                .unwrap_or(8192);
            let g = self.s.groupshared("xcl_lds", i32, u64::from(words));
            self.lds = Some(g);
            if safe_bar {
                // ALIVE, STATE, followed by the thread-id allocation word.
                self.safe_bar = Some((g, words - 3));
            }
            if self.split {
                // HLSL: exchange base = 8192 - slots - counters - 1 (- 2 if safe_bar)
                // (slots = 4 · slot per console wave, 2 counters each); program LDS stops below it.
                let base = words - private_words;
                self.lds_top = base - 1;
                self.xs = Some((g, base));
                self.xc = Some((g, base + slots));
                self.xw = Some((g, words - 1));
            } else {
                self.lds_top = if safe_bar { 8188 } else { 8191 };
            }
        } else {
            if self.split {
                let w = self.s.groupshared("xcl_xw", i32, 1);
                self.xw = Some((w, 0));
                if self.waves > 1 || self.partner == Partner::Spin {
                    let x = self.s.groupshared("xcl_xs", i32, (4 * self.xslot * self.waves) as u64);
                    self.xs = Some((x, 0));
                    let c = self.s.groupshared("xcl_xc", i32, 2 * self.waves as u64);
                    self.xc = Some((c, 0));
                }
            }
            if safe_bar {
                let b = self.s.groupshared("xcl_bar", i32, 2);
                self.safe_bar = Some((b, 0));
            }
        }
    }

    /// Lane setup at the start of the entry block (after [`Lw::setup_storage`]).
    pub fn setup_lanes(&mut self) {
        let lane = if self.split {
            // each hardware wave takes the next 32 console lanes as it arrives (the PC need
            // not form waves from consecutive thread indices): a groupshared counter
            let (xw, at) = self.xw.expect("split storage");
            let z = self.c(0);
            let ai = self.c(at);
            let p = self.s.gs_ptr(xw, ai);
            self.s.m.store(p, z, 4);
            self.s.barrier(barrier::GROUP_SYNC);
            let first = self.s.wave_is_first_lane();
            let k = self.selc(first, 32, z);
            let got = self.s.m.atomic_rmw(RmwOp::Add, p, k);
            let base = self.s.wave_read_lane_first(got);
            let hw = self.s.wave_lane_index();
            self.add(base, hw)
        } else if self.wave64 {
            self.s.flattened_thread_id_in_group()
        } else {
            self.s.wave_lane_index()
        };
        self.lane = lane;
        self.lane31 = self.andc(lane, 31);
        self.upper = self.cmpc(Pred::UGe, lane, 32);
        self.half = self.lshrc(lane, 5);
    }

    /// Compute-mode lane setup (the HLSL compute entry's): the console thread index in the
    /// group (`gi` as the program sees it) and the thread id components; also sets the
    /// console lane. Split wave64: hardware waves take the next 32 console threads as they
    /// arrive (`xcl_x_thread`); 2-D / 3-D groups in native waves: the next `lanes` threads
    /// of full waves (`XCL_WT`).
    pub fn setup_lanes_compute(&mut self, threads: [u32; 3], lds_top_word: bool) -> (Value, [Value; 3]) {
        let [x, y, z] = threads;
        let total = x * y * z;
        let lanes: u32 = if self.wave64 { 64 } else { 32 };
        let zero = self.c(0);
        let tid = if self.split {
            let (xw, at) = self.xw.expect("split storage");
            let ai = self.c(at);
            let p = self.s.gs_ptr(xw, ai);
            self.s.m.store(p, zero, 4);
            if let Some((xc, cb)) = self.xc {
                // the arrival counters start at 0 (`if (gi < 2 * waves) XCL_XC(gi) = 0`)
                let gi = self.s.flattened_thread_id_in_group();
                let last = self.c(2 * self.waves - 1);
                let i = self.umin(gi, last);
                let i = self.addc(i, cb);
                let q = self.s.gs_ptr(xc, i);
                self.s.m.store(q, zero, 4);
            }
            self.s.barrier(barrier::GROUP_SYNC);
            let t = self.s.m.i1c(true);
            let n = self.s.wave_all_bit_count(t);
            let full = self.cmpc(Pred::Eq, n, 32);
            let first = self.s.wave_is_first_lane();
            let take = self.land(first, full);
            let k = self.selc(take, 32, zero);
            let got = self.s.m.atomic_rmw(RmwOp::Add, p, k);
            let dflt = self.c(total & !31);
            let base = self.sel(take, got, dflt);
            let base = self.s.wave_read_lane_first(base);
            let t = self.s.m.i1c(true);
            let rank = self.s.wave_prefix_bit_count(t);
            self.add(base, rank)
        } else if y * z > 1 {
            let i32 = self.s.m.i32();
            let (g, at) = match (self.lds, lds_top_word) {
                (Some(l), true) => (l, 8191),
                _ => (self.s.groupshared("xcl_wt", i32, 1), 0),
            };
            let ai = self.c(at);
            let p = self.s.gs_ptr(g, ai);
            let index = self.s.flattened_thread_id_in_group();
            let first_thread = self.cmpc(Pred::Eq, index, 0);
            let init = self.block(Some(1));
            let ready = self.block(Some(2));
            self.cond_br(first_thread, init, ready);
            self.s.m.set_block(init);
            self.s.m.store(p, zero, 4);
            self.br(ready);
            self.s.m.set_block(ready);
            self.s.barrier(barrier::GROUP_SYNC);
            let hw = self.s.wave_lane_index();
            let t = self.s.m.i1c(true);
            let n = self.s.wave_all_bit_count(t);
            let full = self.cmpc(Pred::Eq, n, lanes);
            let first = self.s.wave_is_first_lane();
            let take = self.land(first, full);
            let k = self.selc(take, lanes, zero);
            let got = self.s.m.atomic_rmw(RmwOp::Add, p, k);
            let dflt = self.c(total & !(lanes - 1));
            let base = self.sel(take, got, dflt);
            let base = self.s.wave_read_lane_first(base);
            let tid = self.add(base, hw);
            self.s.barrier(barrier::GROUP_SYNC);
            tid
        } else {
            self.s.flattened_thread_id_in_group()
        };
        if self.split {
            self.cw = self.lshrc(tid, 6);
            // lanes of the partner half: threads > ((tid & ~31) ^ 32) ? min(32, threads - ..) : 0
            let other = self.andc(tid, !31);
            let k32 = self.c(32);
            let other = self.xor(other, k32);
            let t = self.c(total);
            let has = self.cmp(Pred::UGt, t, other);
            let left = self.sub(t, other);
            let n = self.umin(left, k32);
            let z = self.c(0);
            self.xn = self.sel(has, n, z);
        }
        let lane = if self.split {
            self.andc(tid, 63)
        } else {
            self.s.wave_lane_index()
        };
        self.lane = lane;
        self.lane31 = self.andc(lane, 31);
        self.upper = self.cmpc(Pred::UGe, lane, 32);
        self.half = self.lshrc(lane, 5);
        let gtid = if self.split || y * z > 1 {
            let kx = self.c(x);
            let kxy = self.c(x * y);
            let ky = self.c(y);
            let gx = self.bin(BinOp::URem, tid, kx);
            let q = self.bin(BinOp::UDiv, tid, kx);
            let gy = self.bin(BinOp::URem, q, ky);
            let gz = self.bin(BinOp::UDiv, tid, kxy);
            [gx, gy, gz]
        } else {
            [self.s.thread_id_in_group(0), self.s.thread_id_in_group(1), self.s.thread_id_in_group(2)]
        };
        (tid, gtid)
    }

    /// This lane's bit of the mask (lo, hi), cached per block.
    pub fn lanebit(&mut self, lo: Value, hi: Value) -> Value {
        // the launch EXEC once the lanes outside it have left: set in every lane still here
        if self.live_exec == Some((lo, hi)) {
            return self.b(true);
        }
        if self.wave64 {
            match (self.s.m.const_u64(lo), self.s.m.const_u64(hi)) {
                (Some(0xFFFF_FFFF), Some(0xFFFF_FFFF)) => return self.b(true),
                (Some(0), Some(0)) => return self.b(false),
                _ => {}
            }
        } else {
            match self.s.m.const_u64(lo) {
                Some(0xFFFF_FFFF) => return self.b(true),
                Some(0) => return self.b(false),
                _ => {}
            }
        }
        let key = (self.cur(), lo, hi);
        if let Some(&v) = self.exec_cache.get(&key) {
            return v;
        }
        if let Some(v) = self.own_bit(lo, hi, 4) {
            self.exec_cache.insert(key, v);
            return v;
        }
        let w = if self.wave64 {
            let u = self.upper;
            self.sel(u, hi, lo)
        } else {
            lo
        };
        if let Some(k) = self.s.m.const_u64(w) {
            if k == 0xFFFF_FFFF {
                return self.b(true);
            }
            if k == 0 {
                return self.b(false);
            }
        }
        let l = self.lane31;
        let sh = self.bin(BinOp::LShr, w, l);
        let b = self.andc(sh, 1);
        let v = self.nz(b);
        self.exec_cache.insert(key, v);
        v
    }

    /// Records that this lane's bit of the mask (lo, hi) is the predicate `p` (defined before
    /// the mask): masks made by a ballot of `p`.
    pub(super) fn note_own_bit(&mut self, lo: Value, hi: Value, p: Value) {
        let hi = if self.wave64 { hi } else { self.c(0) };
        self.own_bits.entry((lo, hi)).or_insert(p);
    }

    /// This lane's bit of (lo, hi) from what made the mask, when that is known without its
    /// word: a ballot ([`Lw::own_bits`]), a constant, or an `and` / `or` / `xor` / `select` of
    /// masks word by word (in wave64 the same in both words) whose bits are all known that way.
    /// A lane's bit of such a mask is the same operation on its bits of the operands.
    fn own_bit(&mut self, lo: Value, hi: Value, depth: u32) -> Option<Value> {
        let z = self.c(0);
        let hi = if self.wave64 { hi } else { z };
        if let Some(&v) = self.own_bits.get(&(lo, hi)) {
            return Some(v);
        }
        if self.live_exec == Some((lo, hi)) {
            return Some(self.b(true));
        }
        if let Some(&v) = self.exec_cache.get(&(self.cur(), lo, hi)) {
            return Some(v);
        }
        let (kl, kh) = (self.s.m.const_u64(lo), if self.wave64 { self.s.m.const_u64(hi) } else { None });
        match (kl, kh, self.wave64) {
            (Some(0xFFFF_FFFF), _, false) | (Some(0xFFFF_FFFF), Some(0xFFFF_FFFF), true) => return Some(self.b(true)),
            (Some(0), _, false) | (Some(0), Some(0), true) => return Some(self.b(false)),
            _ => {}
        }
        if depth == 0 {
            return None;
        }
        if let Some((op, a, b)) = self.s.m.bin_of(lo).filter(|e| matches!(e.0, BinOp::And | BinOp::Or | BinOp::Xor)) {
            let (ah, bh) = if self.wave64 {
                match self.s.m.bin_of(hi) {
                    Some((o, ah, bh)) if o == op => (ah, bh),
                    _ => return None,
                }
            } else {
                (z, z)
            };
            let x = self.own_bit(a, ah, depth - 1)?;
            let y = self.own_bit(b, bh, depth - 1)?;
            return Some(self.bin(op, x, y));
        }
        if let Some((c, t, f)) = self.s.m.select_of(lo) {
            let (th, fh) = if self.wave64 {
                match self.s.m.select_of(hi) {
                    Some((c2, th, fh)) if c2 == c => (th, fh),
                    _ => return None,
                }
            } else {
                (z, z)
            };
            let x = self.own_bit(t, th, depth - 1)?;
            let y = self.own_bit(f, fh, depth - 1)?;
            return Some(self.sel(c, x, y));
        }
        None
    }

    /// The bit of lane `l` (uniform or per-lane i32) of the mask (lo, hi).
    pub fn lanebit_at(&mut self, lo: Value, hi: Value, l: Value) -> Value {
        let w = if self.wave64 {
            let up = self.cmpc(Pred::UGe, l, 32);
            self.sel(up, hi, lo)
        } else {
            lo
        };
        let l31 = self.andc(l, 31);
        let sh = self.bin(BinOp::LShr, w, l31);
        let b = self.andc(sh, 1);
        self.nz(b)
    }

    /// Group barrier for the split form's exchanges.
    fn meet(&mut self) {
        self.s.barrier(barrier::GROUP_SYNC);
        self.lds_met();
    }

    /// The halves met (an exchange, a group barrier): each has made its LDS writes so far.
    pub fn lds_met(&mut self) {
        if self.writes_lds {
            let z = self.c(0);
            self.wr(VAR_XLW, z);
        }
    }

    /// Split form, before the LDS access `name` (lower case): the console runs a wave's LDS
    /// accesses in order for all 64 lanes, the halves do not. A read first meets the other half
    /// when either may have written LDS since they last met, a write when either may have read
    /// it (`VAR_XLW`'s bits: the same in both halves, which run the same instructions; every
    /// meet clears them; `recomp::emit::x64_lds_order`, the HLSL `xcl_x_lw`). Not in the
    /// per-lane form's bridge (`local_masks`), whose blocks one half may enter alone.
    pub fn lds_in_order(&mut self, name: &str) -> super::lower::LResult<()> {
        if !self.writes_lds || self.local_masks || matches!(self.partner, Partner::Missing) {
            return Ok(());
        }
        let (wait, set) = crate::gpu::recomp::emit::x64_lds_order(name);
        if wait != 0 {
            let w = self.rd(VAR_XLW);
            // known while lowering in straight-line code: no test
            match self.s.m.const_u64(w) {
                Some(v) if v as u32 & wait == 0 => {}
                Some(_) => self.meet_only(),
                None => {
                    let b = self.andc(w, wait);
                    let c = self.nz(b);
                    self.guarded(c, &mut |lw| {
                        lw.meet_only();
                        Ok(())
                    })?;
                }
            }
        }
        if set != 0 {
            let w = self.rd(VAR_XLW);
            let v = match self.s.m.const_u64(w) {
                Some(v) => self.c(v as u32 | set),
                None => {
                    let k = self.c(set);
                    self.or(w, k)
                }
            };
            self.wr(VAR_XLW, v);
        }
        Ok(())
    }

    /// An independent run of compares under the same EXEC. No intervening operand
    /// reads a pending destination. Both halves exchange the words in guest order.
    pub(super) fn batch_ballot(&mut self, dst: super::lower::Dst, cond: Value, last: bool) {
        let word = self.s.wave_ballot(cond)[0];
        self.pending_masks.push((dst, word));
        if last {
            let mut pending = std::mem::take(&mut self.pending_masks);
            let words: Vec<_> = pending.iter().map(|&(_, w)| w).collect();
            let other = self.exchange_n(&words);
            for ((dst, own), partner) in pending.drain(..).zip(other) {
                let lo = self.sel(self.upper, partner, own);
                let hi = self.sel(self.upper, own, partner);
                self.write64(&dst, lo, hi);
            }
            self.pending_masks = pending;
        }
    }

    /// The halves meet with nothing to exchange.
    fn meet_only(&mut self) {
        match self.partner {
            Partner::Present => self.meet(),
            Partner::Spin => {
                let _ = self.spin_exchange(&[], &[]);
            }
            _ => {}
        }
    }

    /// Split form: this half gives `vals` (uniform in the half), gets the other half's.
    pub fn exchange_n(&mut self, vals: &[Value]) -> Vec<Value> {
        match self.partner.clone() {
            Partner::Present => {}
            Partner::Spin => return self.exchange_spin(vals),
            Partner::Missing => return vals.iter().map(|_| self.c(0)).collect(),
        }
        let (xs, base) = self.xs_storage();
        let slot = self.xslot;
        assert!(vals.len() as u32 <= slot, "exchange of {} words, slot {slot}", vals.len());
        let h = self.half;
        let k = self.c(slot);
        let mine = self.mul(h, k);
        let mine = self.addc(mine, base);
        for (i, &v) in vals.iter().enumerate() {
            let at = self.addc(mine, i as u32);
            let p = self.s.gs_ptr(xs, at);
            self.s.m.store(p, v, 4);
        }
        self.meet();
        let one = self.c(1);
        let o = self.xor(h, one);
        let theirs = self.mul(o, k);
        let theirs = self.addc(theirs, base);
        let mut out = Vec::new();
        for i in 0..vals.len() {
            let at = self.addc(theirs, i as u32);
            let q = self.s.gs_ptr(xs, at);
            out.push(self.s.m.load(q, 4));
        }
        self.meet();
        out
    }

    /// The spin exchange (a compute or mesh group, of one console wave or several): the HLSL
    /// `xcl_x_meet` with `XCL_X_SPIN`. Each half stores its words in its slot (double-buffered by the parity
    /// of the exchange count), fences, adds its lane count to its arrival counter and waits
    /// (one lane, bounded) for the partner's counter. A timed-out half sets the high bit of
    /// the shared partner counter with compare-exchange; both halves observe that marker and
    /// stop consuming exchanged values, so failure is dispatch-wide rather than half-local.
    fn exchange_spin(&mut self, vals: &[Value]) -> Vec<Value> {
        let stores: Vec<(Value, Value)> = vals.iter().enumerate().map(|(i, &v)| (self.c(i as u32), v)).collect();
        let loads: Vec<Value> = (0..vals.len()).map(|i| self.c(i as u32)).collect();
        self.spin_exchange(&stores, &loads)
    }

    /// The spin exchange with explicit slot offsets: this half stores `(offset, value)`
    /// pairs (per lane allowed), then reads the partner's slot at `loads`.
    fn spin_exchange(&mut self, stores: &[(Value, Value)], loads: &[Value]) -> Vec<Value> {
        use super::lower::{VAR_XDEAD, VAR_XK};
        let (xs, base) = self.xs.expect("spin slots");
        let (xc, cbase) = self.xc.expect("spin counters");
        let slot = self.xslot;
        let k = self.rd(VAR_XK);
        let k1 = self.addc(k, 1);
        self.wr(VAR_XK, k1);
        // (whether or not the partner is there: one that is not has nothing to wait for)
        self.lds_met();
        let (cw, h, xn) = (self.cw, self.half, self.xn);
        let par = self.andc(k, 1);
        let at = |lw: &mut Lw, half: Value| -> Value {
            let x = lw.shlc(cw, 1);
            let x = lw.add(x, half);
            let x = lw.shlc(x, 1);
            let x = lw.add(x, par);
            let ks = lw.c(slot);
            let x = lw.mul(x, ks);
            lw.addc(x, base)
        };
        let mine = at(self, h);
        for &(o, v) in stores {
            let a = self.add(mine, o);
            let p = self.s.gs_ptr(xs, a);
            self.s.m.store(p, v, 4);
        }
        let met = self.tmp_var();
        let z = self.c(0);
        self.wr(met, z);
        let dead = self.rd(VAR_XDEAD);
        let alive = self.cmpc(Pred::Eq, dead, 0);
        let has = self.cmpc(Pred::Ne, xn, 0);
        let go = self.land(alive, has);
        let _ = self.guarded(go, &mut |lw| {
            lw.s.barrier(barrier::TGSM_FENCE);
            let t = lw.s.m.i1c(true);
            let lanes = lw.s.wave_all_bit_count(t);
            let ok = lw.tmp_var();
            let one = lw.c(1);
            lw.wr(ok, one);
            let first = lw.s.wave_is_first_lane();
            let need = lw.mul(k1, xn);
            let own = lw.shlc(cw, 1);
            let own = lw.add(own, h);
            let own = lw.addc(own, cbase);
            let one_ = lw.c(1);
            let ho = lw.xor(h, one_);
            let other = lw.shlc(cw, 1);
            let other = lw.add(other, ho);
            let other = lw.addc(other, cbase);
            lw.guarded(first, &mut |lw| {
                const FAIL: u32 = 0x8000_0000;
                let old = lw.s.gs_atomic(super::module::RmwOp::Add, xc, own, lanes);
                let after = lw.add(old, lanes);
                let bounds = lw.or(old, after);
                let bounds = lw.or(bounds, need);
                let bounds_high = lw.andc(bounds, FAIL);
                let bounds_fail = lw.cmpc(Pred::Ne, bounds_high, 0);
                let pre = lw.cur();
                let lp = lw.block(Some(3));
                let check_done = lw.block(Some(1));
                let check_timeout = lw.block(Some(1));
                let timeout = lw.block(Some(1));
                let check_race = lw.block(Some(1));
                let retry = lw.block(Some(1));
                let success = lw.block(Some(2));
                let failure = lw.block(Some(3));
                let ex = lw.block(Some(2));
                lw.cond_br(bounds_fail, failure, lp);
                lw.s.m.set_block(lp);
                let i32 = lw.s.m.i32();
                let n = lw.s.m.phi(i32);
                let z = lw.c(0);
                lw.s.m.add_incoming(n, z, pre);
                let c = lw.s.gs_atomic(super::module::RmwOp::Add, xc, other, z);
                let partner_high = lw.andc(c, FAIL);
                let partner_failed = lw.cmpc(Pred::Ne, partner_high, 0);
                lw.cond_br(partner_failed, failure, check_done);

                lw.s.m.set_block(check_done);
                let done = lw.cmp(Pred::UGe, c, need);
                lw.cond_br(done, success, check_timeout);

                lw.s.m.set_block(check_timeout);
                let n1 = lw.addc(n, 1);
                let out = lw.cmpc(Pred::UGe, n1, 1 << 20);
                let keep_polling = lw.cur();
                lw.cond_br(out, timeout, lp);
                lw.s.m.add_incoming(n, n1, keep_polling);

                lw.s.m.set_block(timeout);
                let marked = lw.orc(c, FAIL);
                let actual = lw.s.gs_cmpxchg(xc, other, c, marked);
                let marked_partner = lw.cmp(Pred::Eq, actual, c);
                let actual_high = lw.andc(actual, FAIL);
                let already_failed = lw.cmpc(Pred::Ne, actual_high, 0);
                let failed = lw.lor(marked_partner, already_failed);
                lw.cond_br(failed, failure, check_race);

                lw.s.m.set_block(check_race);
                let raced_done = lw.cmp(Pred::UGe, actual, need);
                lw.cond_br(raced_done, success, retry);

                lw.s.m.set_block(retry);
                let retry_from = lw.cur();
                lw.br(lp);
                lw.s.m.add_incoming(n, n1, retry_from);

                lw.s.m.set_block(success);
                lw.wr(ok, one);
                lw.br(ex);

                lw.s.m.set_block(failure);
                let zero = lw.c(0);
                lw.wr(ok, zero);
                lw.br(ex);

                lw.s.m.set_block(ex);
                Ok(())
            })?;
            let okv = lw.rd(ok);
            let okf = lw.s.wave_read_lane_first(okv);
            let fail = lw.cmpc(Pred::Eq, okf, 0);
            let d0 = lw.rd(VAR_XDEAD);
            let d1 = lw.selc(fail, 1, d0);
            lw.wr(VAR_XDEAD, d1);
            lw.s.barrier(barrier::TGSM_FENCE);
            lw.wr(met, okf);
            Ok(())
        });
        let one = self.c(1);
        let ho = self.xor(h, one);
        let theirs = at(self, ho);
        let metv = self.rd(met);
        let ok = self.nz(metv);
        let mut out = Vec::new();
        for &o in loads {
            let a = self.add(theirs, o);
            let q = self.s.gs_ptr(xs, a);
            let v = self.s.m.load(q, 4);
            let z = self.c(0);
            out.push(self.sel(ok, v, z));
        }
        out
    }

    /// Early-exit-safe multi-wave barrier setup at threadgroup entry (`Block(0)`).
    /// Branchless so `Block(0)` stays unsplit for `Init::first` / `Init::slot`.
    pub fn safe_barrier_init(&mut self) {
        let Some((bar, base)) = self.safe_bar else { return };
        let zero = self.c(0);
        let alive_idx = self.c(base);
        let state_idx = self.c(base + 1);
        let p_alive = self.s.gs_ptr(bar, alive_idx);
        let p_state = self.s.gs_ptr(bar, state_idx);
        self.s.m.store(p_alive, zero, 4);
        self.s.m.store(p_state, zero, 4);
        self.s.barrier(barrier::GROUP_SYNC);
        let first = self.s.wave_is_first_lane();
        let k = self.selc(first, 1, zero);
        self.s.m.atomic_rmw(RmwOp::Add, p_alive, k);
        self.s.barrier(barrier::GROUP_SYNC);
    }

    /// Decrement `XCL_BAR_ALIVE` once when a hardware wave leaves the program
    /// (`s_endpgm`, loop budget exhaustion, or normal return), matching `xcl_s_barrier_exit`.
    pub fn safe_barrier_exit(&mut self) {
        let Some((bar, base)) = self.safe_bar else { return };
        let alive = self.rd(VAR_BAR_ALIVE);
        let is_alive = self.nz(alive);
        let _ = self.guarded(is_alive, &mut |lw| {
            let z = lw.c(0);
            lw.wr(VAR_BAR_ALIVE, z);
            let t = lw.s.m.i1c(true);
            let act = lw.s.wave_all_bit_count(t);
            let has_act = lw.cmpc(Pred::Ne, act, 0);
            let first = lw.s.wave_is_first_lane();
            let go = lw.land(first, has_act);
            lw.guarded(go, &mut |lw| {
                let alive_idx = lw.c(base);
                let neg1 = lw.c(0xFFFF_FFFF);
                lw.s.gs_atomic(RmwOp::Add, bar, alive_idx, neg1);
                Ok(())
            })
        });
    }

    /// Bounded, early-exit-safe workgroup barrier (`xcl_s_barrier`), matching
    /// `recomp::emit::PRELUDE_SAFE_BARRIER`.
    pub fn safe_barrier_sync(&mut self) {
        let Some((bar, base)) = self.safe_bar else { return };
        // groupshared memory only, as the HLSL path's `xcl_s_barrier` (`GroupMemoryBarrier`)
        let mem_fence = barrier::TGSM_FENCE;
        self.s.barrier(mem_fence);
        let alive_v = self.rd(VAR_BAR_ALIVE);
        let is_alive = self.nz(alive_v);
        let _ = self.guarded(is_alive, &mut |lw| {
            let t = lw.s.m.i1c(true);
            let lanes = lw.s.wave_all_bit_count(t);
            let ok_var = lw.tmp_var();
            let one = lw.c(1);
            lw.wr(ok_var, one);
            let first = lw.s.wave_is_first_lane();
            let has_lanes = lw.cmpc(Pred::Ne, lanes, 0);
            let go = lw.land(first, has_lanes);
            lw.guarded(go, &mut |lw| {
                let alive_idx = lw.c(base);
                let state_idx = lw.c(base + 1);
                let one = lw.c(1);
                let old = lw.s.gs_atomic(RmwOp::Add, bar, state_idx, one);
                let gen = lw.lshrc(old, 12);
                let g1 = lw.addc(gen, 1);
                let g1m = lw.andc(g1, 0xF_FFFF);
                let next_state = lw.shlc(g1m, 12);

                let pre = lw.cur();
                let lp = lw.block(Some(2));
                let chk_alive = lw.block(Some(1));
                let do_cas = lw.block(Some(1));
                let chk_timeout = lw.block(Some(2));
                let do_timeout = lw.block(Some(1));
                let ex = lw.block(Some(3));
                lw.br(lp);

                lw.s.m.set_block(lp);
                let i32 = lw.s.m.i32();
                let n = lw.s.m.phi(i32);
                let z = lw.c(0);
                lw.s.m.add_incoming(n, z, pre);
                let s_val = lw.s.gs_atomic(RmwOp::Add, bar, state_idx, z);
                let s_gen = lw.lshrc(s_val, 12);
                let gen_done = lw.cmp(Pred::Ne, s_gen, gen);
                lw.cond_br(gen_done, ex, chk_alive);

                lw.s.m.set_block(chk_alive);
                let z2 = lw.c(0);
                let alive_cnt = lw.s.gs_atomic(RmwOp::Add, bar, alive_idx, z2);
                let no_alive = lw.cmp(Pred::SLe, alive_cnt, z2);
                let arrived = lw.andc(s_val, 0xFFF);
                let all_here = lw.cmp(Pred::UGe, arrived, alive_cnt);
                let ready = lw.lor(no_alive, all_here);
                lw.cond_br(ready, do_cas, chk_timeout);

                lw.s.m.set_block(do_cas);
                let orig = lw.s.gs_cmpxchg(bar, state_idx, s_val, next_state);
                let won = lw.cmp(Pred::Eq, orig, s_val);
                lw.cond_br(won, ex, chk_timeout);

                lw.s.m.set_block(chk_timeout);
                let timed_out = lw.cmpc(Pred::UGe, n, 1 << 20);
                let n1 = lw.addc(n, 1);
                let me = lw.cur();
                lw.s.m.add_incoming(n, n1, me);
                lw.cond_br(timed_out, do_timeout, lp);

                lw.s.m.set_block(do_timeout);
                let z3 = lw.c(0);
                lw.wr(ok_var, z3);
                let neg1 = lw.c(0xFFFF_FFFF);
                lw.s.gs_atomic(RmwOp::Add, bar, alive_idx, neg1);
                lw.s.gs_cmpxchg(bar, state_idx, s_val, next_state);
                lw.br(ex);

                lw.s.m.set_block(ex);
                Ok(())
            })?;
            let okv = lw.rd(ok_var);
            let okf = lw.s.wave_read_lane_first(okv);
            let fail = lw.cmpc(Pred::Eq, okf, 0);
            let cur_alive = lw.rd(VAR_BAR_ALIVE);
            let new_alive = lw.selc(fail, 0, cur_alive);
            lw.wr(VAR_BAR_ALIVE, new_alive);
            lw.s.barrier(mem_fence);
            Ok(())
        });
    }

    /// The exchange words (created on first use when the program has no LDS).
    fn xs_storage(&mut self) -> (super::ops::GroupShared, u32) {
        if let Some(x) = self.xs {
            return x;
        }
        let i32 = self.s.m.i32();
        let x = self.s.groupshared("xcl_xs", i32, 2 * self.xslot as u64);
        self.xs = Some((x, 0));
        (x, 0)
    }

    pub fn exchange(&mut self, v: Value) -> Value {
        self.exchange_n(&[v])[0]
    }

    /// Split form: `v` of any lane `l` of the console wave (`ds_bpermute`): every lane
    /// gives its value, 32 words per half.
    pub fn read_lane_any(&mut self, v: Value, l: Value) -> Value {
        if !self.split {
            return self.rla(v, l);
        }
        if self.partner == Partner::Spin {
            let l31 = self.lane31;
            let src31 = self.andc(l, 31);
            let other = self.spin_exchange(&[(l31, v)], &[src31])[0];
            let own = self.s.wave_read_lane_at(v, src31);
            let lh = self.lshrc(l, 5);
            let h = self.half;
            let same = self.cmp(Pred::Eq, lh, h);
            return self.sel(same, own, other);
        }
        if self.partner != Partner::Present {
            // no partner half: only this half's lanes (the others read 0)
            let _ = self.exchange_n(&[]);
            let src31 = self.andc(l, 31);
            let own = self.s.wave_read_lane_at(v, src31);
            let lh = self.lshrc(l, 5);
            let h = self.half;
            let same = self.cmp(Pred::Eq, lh, h);
            let z = self.c(0);
            return self.sel(same, own, z);
        }
        let (xs, base) = self.xs_storage();
        let h = self.half;
        let mine = self.shlc(h, 5);
        let mine = self.addc(mine, base);
        let l31 = self.lane31;
        let at = self.add(mine, l31);
        let p = self.s.gs_ptr(xs, at);
        self.s.m.store(p, v, 4);
        self.meet();
        let one = self.c(1);
        let o = self.xor(h, one);
        let theirs = self.shlc(o, 5);
        let theirs = self.addc(theirs, base);
        let src31 = self.andc(l, 31);
        let at = self.add(theirs, src31);
        let q = self.s.gs_ptr(xs, at);
        let other = self.s.m.load(q, 4);
        self.meet();
        let own = self.s.wave_read_lane_at(v, src31);
        let lh = self.lshrc(l, 5);
        let same = self.cmp(Pred::Eq, lh, h);
        self.sel(same, own, other)
    }

    /// Whether this shader is a pixel shader (has helper lanes under `s_wqm`).
    pub fn is_pixel(&self) -> bool {
        self.gfx.as_ref().is_some_and(|g| g.ps.is_some())
    }

    /// Live lanes of the current wave (`WaveActiveBallot(true)`), matching HLSL `ballot(true)`.
    pub fn live_lanes(&mut self) -> (Value, Value) {
        let t = self.s.m.i1c(true);
        let w = self.s.wave_ballot(t);
        if !self.wave64 {
            let z = self.c(0);
            if let Some(h) = self.gfx_half {
                return (self.sel(h, w[1], w[0]), z);
            }
            return (w[0], z);
        }
        (w[0], w[1])
    }

    /// The program's ballot of `cond` → (lo, hi) mask words.
    pub fn ballot(&mut self, cond: Value) -> (Value, Value) {
        if self.is_pixel() {
            return self.ballot_ps(cond);
        }
        let w = self.s.wave_ballot(cond);
        if !self.wave64 {
            let z = self.c(0);
            // a wave32 program in 64-lane hardware: each half is its own wave
            let lo = if let Some(h) = self.gfx_half { self.sel(h, w[1], w[0]) } else { w[0] };
            self.note_own_bit(lo, z, cond);
            return (lo, z);
        }
        if !self.split {
            self.note_own_bit(w[0], w[1], cond);
            return (w[0], w[1]);
        }
        let m = w[0];
        let o = self.exchange(m);
        let u = self.upper;
        let lo = self.sel(u, o, m);
        let hi = self.sel(u, m, o);
        (lo, hi)
    }

    /// Pixel-shader mask with only the live lanes' bits right besides this lane's own
    /// (`recomp::ps_masks`; parity with HLSL `ballot_px_local`): `WaveActiveBallot`, which
    /// leaves helper lanes out, OR this lane's bit; `own_only` leaves out the ballot too.
    pub fn ballot_ps_local(&mut self, cond: Value, own_only: bool) -> (Value, Value) {
        let z = self.c(0);
        let b = self.u(cond);
        let l31 = self.lane31;
        let b = self.bin(BinOp::Shl, b, l31);
        let (mut lo, mut hi) = if self.wave64 {
            let u = self.upper;
            (self.sel(u, z, b), self.sel(u, b, z))
        } else {
            (b, z)
        };
        if !own_only {
            let w = self.s.wave_ballot(cond);
            let (wl, wh) = match (self.wave64, self.gfx_half) {
                (true, _) => (w[0], w[1]),
                (false, Some(h)) => (self.sel(h, w[1], w[0]), z),
                (false, None) => (w[0], z),
            };
            lo = self.or(lo, wl);
            hi = self.or(hi, wh);
        }
        self.note_own_bit(lo, hi, cond);
        (lo, hi)
    }

    /// Each live lane contributes four predicate bits for its quad, including helper
    /// lanes. OR contributions into that quad's nibble of the hardware ballot word.
    pub fn ballot_ps_quad(&mut self, q: Value) -> (Value, Value) {
        use super::ops::WaveBit;
        let z = self.c(0);
        if self.s.m.const_u64(q) == Some(0) {
            return (z, z);
        }
        let shift = self.andc(self.lane, 28);
        let bits = self.bin(BinOp::Shl, q, shift);
        let upper = if self.wave64 {
            self.upper
        } else if let Some(upper) = self.gfx_half {
            upper
        } else {
            return (self.s.wave_active_bit(bits, WaveBit::Or), z);
        };
        let low_bits = self.sel(upper, z, bits);
        let high_bits = self.sel(upper, bits, z);
        let lo = self.s.wave_active_bit(low_bits, WaveBit::Or);
        let hi = self.s.wave_active_bit(high_bits, WaveBit::Or);
        if self.wave64 { (lo, hi) } else { (self.sel(upper, hi, lo), z) }
    }

    /// Pixel-shader ballot including helper lanes (parity with HLSL `ballot_px` in
    /// `recomp/emit.rs`): each quad collects its 4 bits through `QuadReadAcross*`
    /// (which see helper lanes) and feeds them to [`Lw::ballot_ps_quad`]. Entry `EXEC` in
    /// `setup_pixel` runs before `self.gfx` is set, so it stays live-lanes-only.
    fn ballot_ps(&mut self, cond: Value) -> (Value, Value) {
        let z = self.c(0);
        if self.s.m.const_u64(cond) == Some(0) {
            return (z, z);
        }
        let qbit = self.andc(self.lane, 3);
        let own_b = self.u(cond);
        let own = self.bin(BinOp::Shl, own_b, qbit);
        let qx = self.s.quad_op(own, super::ops::QuadDir::ReadAcrossX);
        let qy = self.s.quad_op(own, super::ops::QuadDir::ReadAcrossY);
        let qd = self.s.quad_op(own, super::ops::QuadDir::ReadAcrossDiagonal);
        let q0 = self.or(own, qx);
        let q1 = self.or(qy, qd);
        let q = self.or(q0, q1);
        let (lo, hi) = self.ballot_ps_quad(q);
        self.note_own_bit(lo, hi, cond);
        (lo, hi)
    }

    /// The hardware lane of console lane `l` (`l + 32 · xcl_half` for a wave32 program in
    /// 64-lane hardware).
    fn hw_lane(&mut self, l: Value) -> Value {
        match self.gfx_half {
            Some(h) => {
                let k = self.c(32);
                let z = self.c(0);
                let o = self.sel(h, k, z);
                self.add(l, o)
            }
            None => l,
        }
    }

    /// `v` of lane `l` (the same index in every lane: v_readlane, v_readfirstlane).
    pub fn read_lane_uniform(&mut self, v: Value, l: Value) -> Value {
        if !self.split {
            return self.rla(v, l);
        }
        let l31 = self.andc(l, 31);
        let m = self.s.wave_read_lane_at(v, l31);
        let o = self.exchange(m);
        let lh = self.lshrc(l, 5);
        let mine = self.cmp(Pred::Eq, lh, self.half);
        self.sel(mine, m, o)
    }

    /// `v` of lane `l` within the reader's 32-lane half (DPP, swizzle, permlane).
    pub fn read_lane_half(&mut self, v: Value, l: Value) -> Value {
        if self.split {
            let l31 = self.andc(l, 31);
            self.s.wave_read_lane_at(v, l31)
        } else {
            self.rla(v, l)
        }
    }

    /// The guest selects each quad member with two bits of the instruction.
    /// QuadReadLaneAt accepts a per-lane index and includes active helper lanes.
    pub fn read_quad_permutation(&mut self, v: Value, perm: u32) -> Value {
        let src = match perm {
            0xe4 => return v,
            0x00 | 0x55 | 0xaa | 0xff => self.c(perm & 3),
            _ => {
                let member = self.andc(self.lane, 3);
                let shift = self.shlc(member, 1);
                let table = self.c(perm);
                let bits = self.bin(BinOp::LShr, table, shift);
                self.andc(bits, 3)
            }
        };
        self.s.quad_read_lane_at(v, src)
    }

    /// The HLSL `rla(v, l)`: `WaveReadLaneAt(v, l + 32 · xcl_half)`; in a pixel shader, lanes
    /// of the reader's own quad through quad reads (they see helper lanes, wave reads do
    /// not), and a helper lane of another quad through a live lane of that quad.
    pub fn rla(&mut self, v: Value, l: Value) -> Value {
        let h = self.hw_lane(l);
        let w = self.s.wave_read_lane_at(v, h);
        if !self.is_pixel() {
            return w;
        }
        let q: Vec<Value> = (0..4u32).map(|k| {
            let kk = self.c(k);
            self.s.quad_read_lane_at(v, kk)
        }).collect();
        let pick = |lw: &mut Lw, r: &[Value]| -> Value {
            let b1 = lw.andc(l, 1);
            let b1 = lw.nz(b1);
            let b2 = lw.andc(l, 2);
            let b2 = lw.nz(b2);
            let hi = lw.sel(b1, r[3], r[2]);
            let lo = lw.sel(b1, r[1], r[0]);
            lw.sel(b2, hi, lo)
        };
        let qv = pick(self, &q);
        let t = self.s.m.i1c(true);
        let lv = self.s.wave_ballot(t);
        let wi = self.lshrc(h, 5);
        let k3 = self.c(3);
        let wi = self.umin(wi, k3);
        let lvw = {
            let mut x = lv[3];
            for k in (0..3).rev() {
                let is = self.cmpc(Pred::Eq, wi, k);
                x = self.sel(is, lv[k as usize], x);
            }
            x
        };
        let sh = self.andc(h, 28);
        let nib = self.bin(BinOp::LShr, lvw, sh);
        let nib = self.andc(nib, 15);
        let qbase = self.andc(h, !3);
        let fl = self.firstbitlow(nib);
        let src = self.add(qbase, fl);
        let r: Vec<Value> = q.iter().map(|&qq| self.s.wave_read_lane_at(qq, src)).collect();
        let rv = pick(self, &r);
        let h3 = self.andc(h, 3);
        let own = self.bin(BinOp::LShr, nib, h3);
        let own = self.andc(own, 1);
        let helper = self.cmpc(Pred::Eq, own, 0);
        let nnz = self.nz(nib);
        let use_r = self.land(nnz, helper);
        let w = self.sel(use_r, rv, w);
        let lq = self.lshrc(l, 2);
        let mq = self.lshrc(self.lane, 2);
        let same = self.cmp(Pred::Eq, lq, mq);
        self.sel(same, qv, w)
    }

    /// First set lane of (lo, hi), 0 when none (the recompiler's `first_lane`, or
    /// `first_lane_live` in a pixel shader: prefer a live lane when one is set).
    pub fn first_lane(&mut self, mut lo: Value, mut hi: Value) -> Value {
        if self.is_pixel() {
            let (lv_lo, lv_hi) = self.live_lanes();
            let mlo = self.and(lo, lv_lo);
            if self.wave64 {
                let mhi = self.and(hi, lv_hi);
                let both = self.or(mlo, mhi);
                let has = self.nz(both);
                lo = self.sel(has, mlo, lo);
                hi = self.sel(has, mhi, hi);
            } else {
                let has = self.nz(mlo);
                lo = self.sel(has, mlo, lo);
            }
        }
        let fl = self.firstbitlow(lo);
        let fh = self.firstbitlow(hi);
        let fh = self.addc(fh, 32);
        let hnz = self.nz(hi);
        let z = self.c(0);
        let hv = self.sel(hnz, fh, z);
        let lnz = self.nz(lo);
        self.sel(lnz, fl, hv)
    }
}

#[cfg(test)]
mod ps_ballot_tests {
    use super::super::kernel::{self, KernelOptions};
    use super::super::validate;
    use crate::gpu::dxbc::SigElement;
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::{dxc, runner, PsInterface};

    const V: u64 = 256;

    fn el(name: &str, index: u32, sv: u32, ct: u32, reg: u32, mask: u8) -> SigElement {
        SigElement { name: name.into(), index, system_value: sv, component_type: ct, register: reg, mask, rw_mask: mask, stream: 0 }
    }

    fn ps_interface() -> PsInterface {
        PsInterface { inputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF)], outputs: vec![el("SV_Target", 0, 64, 3, 0, 0xF)], input_ena: 0x302, attrs: None }
    }

    /// Pixel shader exercising `s_wqm`, `v_cndmask` + DPP `ddx`, `s_and_saveexec` + DPP `ddy`,
    /// and a waterfall loop over `v_readfirstlane` of `pos.x` (parity with
    /// `recomp::tests::helper_lane_masks_ps`).
    fn helper_lane_masks_ps_code(wave64: bool, ds_swizzle: bool) -> Vec<u8> {
        let (mov, wqm, and_save, xor) = if wave64 {
            ("S_MOV_B64", "S_WQM_B64", "S_AND_SAVEEXEC_B64", "S_XOR_B64")
        } else {
            ("S_MOV_B32", "S_WQM_B32", "S_AND_SAVEEXEC_B32", "S_XOR_B32")
        };
        let sop1 = |n: &'static str, d: u64, s: u64| (n, "ENC_SOP1", vec![("SDST", d), ("SSRC0", s)], None);
        type Inst = (&'static str, &'static str, Vec<(&'static str, u64)>, Option<u32>);
        let shuffle = |dst, src, perm| {
            if ds_swizzle {
                ("DS_SWIZZLE_B32", "ENC_DS", vec![("VDST", dst), ("ADDR", src), ("OFFSET0", perm), ("OFFSET1", 0x80)], None)
            } else {
                ("V_MOV_B32", "VOP1_VOP_DPP16", vec![("VDST", dst), ("SRC0", 0xFA), ("VSRC0", src), ("DPP_CTRL", perm), ("ROW_MASK", 0xF), ("BANK_MASK", 0xF)], None)
            }
        };
        let head: Vec<Inst> = vec![
            sop1(mov, 20, 126),
            sop1(wqm, 126, 126),
            ("V_CMP_LT_F32", "ENC_VOPC", vec![("SRC0", 128), ("VSRC1", 2)], None),
            ("V_CNDMASK_B32", "ENC_VOP2", vec![("VDST", 4), ("SRC0", 128), ("VSRC1", 2)], None),
            shuffle(5, 4, 0xB1),
            ("V_SUB_F32", "ENC_VOP2", vec![("VDST", 6), ("SRC0", V + 5), ("VSRC1", 4)], None),
            ("V_CMP_LT_F32", "ENC_VOPC", vec![("SRC0", 128), ("VSRC1", 3)], None),
            sop1(and_save, 22, 106),
            ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 7), ("SRC0", V + 3)], None),
            sop1(mov, 126, 22),
            shuffle(8, 7, 0x4E),
            ("V_SUB_F32", "ENC_VOP2", vec![("VDST", 9), ("SRC0", V + 8), ("VSRC1", 7)], None),
            ("S_MOV_B32", "ENC_SOP1", vec![("SDST", 8), ("SSRC0", 128)], None),
            sop1(mov, 24, 126),
        ];
        let body: Vec<Inst> = vec![
            ("V_READFIRSTLANE_B32", "ENC_VOP1", vec![("VDST", 4), ("SRC0", V + 2)], None),
            ("V_CMP_EQ_F32", "ENC_VOPC", vec![("SRC0", 4), ("VSRC1", 2)], None),
            sop1(and_save, 26, 106),
            ("S_ADD_U32", "ENC_SOP2", vec![("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)], None),
            (xor, "ENC_SOP2", vec![("SDST", 126), ("SSRC0", 26), ("SSRC1", 126)], None),
        ];
        let tail: Vec<Inst> = vec![
            sop1(mov, 126, 24),
            ("V_CVT_F32_U32", "ENC_VOP1", vec![("VDST", 10), ("SRC0", 8)], None),
            ("V_MOV_B32", "ENC_VOP1", vec![("VDST", 11), ("SRC0", 242)], None),
            sop1(mov, 126, 20),
            ("EXP", "ENC_EXP", vec![("TGT", 0), ("EN", 0xF), ("VSRC0", 6), ("VSRC1", 9), ("VSRC2", 10), ("VSRC3", 11), ("DONE", 1), ("VM", 1)], None),
        ];
        let enc = |l: &[Inst]| -> Vec<u8> { l.iter().flat_map(|(n, e, f, x)| encode(n, e, f, *x).unwrap_or_else(|err| panic!("{n}: {err}"))).collect() };
        let body_code = enc(&body);
        let back = (-((body_code.len() as i64 + 4) / 4)) as u16 as u64;
        let mut ps_code = enc(&head);
        ps_code.extend(&body_code);
        ps_code.extend(encode("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", back)], None).unwrap());
        ps_code.extend(enc(&tail));
        ps_code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        ps_code
    }

    #[test]
    fn direct_ps_ballot_uses_quad_ops_and_keeps_entry_exec_live_only() {
        let psi = ps_interface();
        for wave64 in [false, true] {
            let opt = KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 };
            let k = kernel::translate_pixel(&helper_lane_masks_ps_code(wave64, false), opt, &psi).expect("translate PS");
            validate::validate(&k.dxil).expect("validate PS");
            let dis = validate::disassemble(&k.dxil).expect("disassemble PS");
            // #134: VOPC masks quad-read the VGPR operands (`quadReadLaneAt`), never the
            // compare predicate (`quadOp`), avoiding AMD RDNA2/3/4 amdxc64 PSO crashes.
            assert!(dis.contains("dx.op.quadReadLaneAt.i32"), "wave64 {wave64}: PS VOPC must quad-read VGPR operands via quadReadLaneAt:\n{dis}");
            assert!(!dis.contains("dx.op.quadOp"), "wave64 {wave64}: PS VOPC must not emit quadOp on compare results (#134):\n{dis}");

            // Standalone VOPC with no DPP / readfirstlane (so `rla` is never called), whose
            // mask only `v_cndmask` reads: the lane's own bit (`recomp::ps_masks`), no quad ops.
            let mut vopc_only = Vec::new();
            vopc_only.extend(encode(if wave64 { "S_WQM_B64" } else { "S_WQM_B32" }, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None).unwrap());
            vopc_only.extend(encode("V_CMP_LT_F32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 2)], None).unwrap());
            vopc_only.extend(encode("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 128), ("VSRC1", 2)], None).unwrap());
            vopc_only.extend(encode("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 3), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None).unwrap());
            vopc_only.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
            let kv = kernel::translate_pixel(&vopc_only, opt, &psi).expect("translate VOPC-only PS");
            validate::validate(&kv.dxil).expect("validate VOPC-only PS");
            let vdis = validate::disassemble(&kv.dxil).expect("disassemble VOPC-only PS");
            assert_eq!(vdis.matches("call i32 @dx.op.quadReadLaneAt.i32(").count(), 0, "wave64 {wave64}: V_CMP_LT_F32(0, v2) read only by v_cndmask needs no quad reads:\n{vdis}");
            assert!(!vdis.contains("dx.op.quadOp"), "wave64 {wave64}: VOPC-only PS must not emit quadOp:\n{vdis}");

            // Entry EXEC alone (no post-entry ballot) must stay live-lanes-only (no quad reads).
            let mut trivial = Vec::new();
            trivial.extend(encode("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 2), ("VSRC1", 3), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None).unwrap());
            trivial.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
            let kt = kernel::translate_pixel(&trivial, opt, &psi).expect("translate trivial PS");
            validate::validate(&kt.dxil).expect("validate trivial PS");
            let tdis = validate::disassemble(&kt.dxil).expect("disassemble trivial PS");
            assert!(
                !tdis.contains("dx.op.quadOp") && !tdis.contains("dx.op.quadReadLaneAt"),
                "wave64 {wave64}: entry EXEC ballot must stay live-lanes-only:\n{tdis}"
            );
        }
    }

    #[test]
    fn direct_ps_constant_false_ballot_skips_quad_ops() {
        let psi = ps_interface();
        let mut code = Vec::new();
        code.extend(encode("S_WQM_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None).unwrap());
        code.extend(encode("V_CMP_F_F32", "ENC_VOPC", &[("SRC0", V + 2), ("VSRC1", 3)], None).unwrap());
        code.extend(encode("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 128), ("VSRC1", 2)], None).unwrap());
        code.extend(encode("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 3), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None).unwrap());
        code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let k = kernel::translate_pixel(&code, KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 }, &psi).expect("translate false-cmp PS");
        validate::validate(&k.dxil).expect("validate false-cmp PS");
        let dis = validate::disassemble(&k.dxil).expect("disassemble false-cmp PS");
        assert!(
            !dis.contains("dx.op.quadOp") && !dis.contains("dx.op.quadReadLaneAt"),
            "constant-false PS ballot should short-circuit to 0:\n{dis}"
        );
    }

    #[test]
    fn direct_ps_non_vopc_carry_ballot_uses_quad_op() {
        let psi = ps_interface();
        let mut code = Vec::new();
        code.extend(encode("S_WQM_B32", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None).unwrap());
        code.extend(encode("V_ADD_CO_U32", "VOP3_SDST_ENC", &[("VDST", 4), ("SDST", 106), ("SRC0", V + 2), ("SRC1", V + 3)], None).unwrap());
        code.extend(encode("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 128), ("VSRC1", 4)], None).unwrap());
        code.extend(encode("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 5), ("VSRC1", 3), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None).unwrap());
        code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let k = kernel::translate_pixel(&code, KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 }, &psi).expect("translate carry PS");
        validate::validate(&k.dxil).expect("validate carry PS");
        let dis = validate::disassemble(&k.dxil).expect("disassemble carry PS");
        assert!(dis.contains("dx.op.quadOp.i32"), "non-VOPC PS carry ballot must preserve helper lanes via quadOp:\n{dis}");
    }

    /// This lane's bit of a mask made from its own predicate is that predicate (`Lw::own_bits`),
    /// also through `s_and_saveexec` (an `and` of such masks): the masked `v_mov` tests no mask
    /// word, so no shift of one by the lane index is left in the DXIL.
    #[test]
    fn direct_lane_bits_of_own_masks_skip_the_mask_word() {
        let psi = ps_interface();
        for wave64 in [false, true] {
            let (saveexec, or) = if wave64 { ("S_AND_SAVEEXEC_B64", "S_OR_B64") } else { ("S_AND_SAVEEXEC_B32", "S_OR_B32") };
            let mut code = Vec::new();
            code.extend(encode("V_CMP_LT_F32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 2)], None).unwrap());
            code.extend(encode(saveexec, "ENC_SOP1", &[("SDST", 0), ("SSRC0", 106)], None).unwrap());
            code.extend(encode("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 242)], None).unwrap());
            code.extend(encode(or, "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 0)], None).unwrap());
            code.extend(encode("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 3), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)], None).unwrap());
            code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
            let k = kernel::translate_pixel(&code, KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 }, &psi).expect("translate own-mask PS");
            validate::validate(&k.dxil).expect("validate own-mask PS");
            let dis = validate::disassemble(&k.dxil).expect("disassemble own-mask PS");
            let sel = dis.lines()
                .find(|l| l.contains("select i1 ") && l.contains("1065353216"))
                .unwrap_or_else(|| panic!("wave64 {wave64}: the masked v_mov keeps its lane guard:\n{dis}"));
            let cond = sel.split("select i1 ").nth(1).unwrap().split(',').next().unwrap().trim();
            let def = dis.lines().find(|l| l.trim_start().starts_with(&format!("{cond} ="))).unwrap_or("");
            assert!(
                !def.contains("icmp ne"),
                "wave64 {wave64}: lane bits of own-predicate masks must not test the mask word (select cond {def}):\n{dis}"
            );
        }
    }

    #[test]
    fn gpu_direct_ps_masks_hold_helper_lanes_on_triangle_edges() {
        match (runner::adapter(), runner::wave64_programs_supported(), dxc::location()) {
            (Ok(_), Ok(true), Ok(_)) => {}
            (a, w, d) => {
                runner::skip_test(if a.is_err() || w.is_err() {
                    "no GPU"
                } else if d.is_err() {
                    "no DXC"
                } else {
                    "no wave64"
                });
                return;
            }
        }
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT;
        let vs = dxc::compile("float4 main(float2 p : POSITION) : SV_Position { return float4(p, 0.5, 1.0); }\n", "main", "vs_6_6", &[]).unwrap();
        let psi = ps_interface();
        let quad = [-1.0f32, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
        let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
        let size = 32usize;
        for (wave64, ds_swizzle) in [(false, false), (false, true), (true, false), (true, true)] {
            let opt = KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 };
            let ps = kernel::translate_pixel(&helper_lane_masks_ps_code(wave64, ds_swizzle), opt, &psi).expect("translate PS");
            let px = runner::draw(&vs, &ps.dxil, &layout, &quad, 8, &[], &[], size as u32, [9.0; 4]).unwrap();
            let lanes = if wave64 { 64.0 } else { 32.0 };
            let bad: Vec<(usize, usize, [f32; 4])> = (0..size * size)
                .filter(|&i| {
                    let p = px[i];
                    p[0].abs() != 1.0 || p[1].abs() != 1.0 || !(1.0..=lanes).contains(&p[2]) || p[3] != 1.0
                })
                .map(|i| (i % size, i / size, px[i]))
                .collect();
            let count = |k: usize, ok: &dyn Fn(f32) -> bool| px.iter().filter(|p| !ok(p[k])).count();
            let (dx, dy, it) = (count(0, &|v| v.abs() == 1.0), count(1, &|v| v.abs() == 1.0), count(2, &|v| (1.0..=lanes).contains(&v)));
            assert!(
                bad.is_empty(),
                "wave64 {wave64}, ds_swizzle {ds_swizzle}: {} pixels wrong (ddx {dx}, ddy {dy}, loop {it}), first {:?}",
                bad.len(),
                &bad[..bad.len().min(6)]
            );
        }
    }

    #[test]
    fn direct_ps_readfirstlane_filters_exec_by_live_lanes() {
        let (psi, ins) = (ps_interface(), |n, e, f: &[(&str, u64)]| encode(n, e, f, None).unwrap());
        for wave64 in [false, true] {
            let ps = [
                ins(if wave64 { "S_WQM_B64" } else { "S_WQM_B32" }, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)]),
                ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 2)]),
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 4)]),
                ins("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 3), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1), ("VM", 1)]),
                ins("S_ENDPGM", "ENC_SOPP", &[]),
            ].concat();
            let k = kernel::translate_pixel(&ps, KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 }, &psi).expect("translate PS");
            validate::validate(&k.dxil).expect("validate PS");
            let dis = validate::disassemble(&k.dxil).expect("disassemble PS");
            let sels: Vec<&str> = dis.lines().filter(|l| l.contains(" = select i1 ")).collect();
            let fbl_from_sel = dis.lines().any(|l| {
                l.contains("@dx.op.unaryBits.i32(i32 32, i32 ") && sels.iter().any(|s| s.split('=').next().is_some_and(|v| l.contains(&format!(", i32 {})", v.trim()))))
            });
            assert!(fbl_from_sel, "wave64 {wave64}: PS first_lane must select live-masked EXEC before firstbitlow:\n{dis}");
        }
        let cs = [ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V)]), ins("S_ENDPGM", "ENC_SOPP", &[])].concat();
        let kc = runner::direct_kernel_full(&cs, false).expect("translate CS");
        validate::validate(&kc.dxil).expect("validate CS");
        assert!(!validate::disassemble(&kc.dxil).unwrap().contains("dx.op.waveActiveBallot(i32 116, i1 true)"));
    }

    #[test]
    fn direct_ps_mask_and_scc_counts_live_lanes_only() {
        let (psi, ins) = (ps_interface(), |n, e, f: &[(&str, u64)]| encode(n, e, f, None).unwrap());
        let ballots = |dis: &str| dis.matches("dx.op.waveActiveBallot(i32 116, i1 true)").count();
        for (wave64, op, dst, s0, s1, want) in [
            (false, "S_ANDN2_B32", 10, 10, 106, 2), (false, "S_AND_B32", 10, 10, 126, 2),
            (false, "S_AND_B32", 125, 10, 126, 2), (true, "S_ANDN2_B64", 10, 10, 106, 2),
            (false, "S_AND_B32", 10, 10, 143, 1), // non-mask SGPR op: entry EXEC ballot only
        ] {
            let c = [
                ins(if wave64 { "S_MOV_B64" } else { "S_MOV_B32" }, "ENC_SOP1", &[("SDST", 10), ("SSRC0", 126)]),
                ins(if wave64 { "S_WQM_B64" } else { "S_WQM_B32" }, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)]),
                ins("V_CMP_LT_F32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 2)]),
                // Split basic block so block-local CSE keeps `op`'s live-lane ballot distinct from entry EXEC
                // (the skipped s14 is exported: a dead block would be merged away and the two
                // identical ballots folded once the optimizer runs again)
                ins("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 128)]),
                ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 1)]),
                ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 14), ("SSRC0", 14), ("SSRC1", 129)]),
                ins(op, "ENC_SOP2", &[("SDST", dst), ("SSRC0", s0), ("SSRC1", s1)]),
                ins("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 11), ("SSRC0", 129), ("SSRC1", 128)]),
                ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 11)]),
                ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 14)]),
                ins("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 3), ("VSRC2", 2), ("VSRC3", 5), ("DONE", 1), ("VM", 1)]),
                ins("S_ENDPGM", "ENC_SOPP", &[]),
            ].concat();
            let k = kernel::translate_pixel(&c, KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 }, &psi).expect("translate PS");
            validate::validate(&k.dxil).expect("validate PS");
            let dis = validate::disassemble(&k.dxil).expect("disassemble PS");
            assert_eq!(ballots(&dis), want, "wave64 {wave64} {op} dst={dst} s1={s1}:\n{dis}");
        }
        let cs = [ins("S_ANDN2_B32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 106)]), ins("S_ENDPGM", "ENC_SOPP", &[])].concat();
        let kc = runner::direct_kernel_full(&cs, false).expect("translate CS");
        validate::validate(&kc.dxil).expect("validate CS");
        assert_eq!(ballots(&validate::disassemble(&kc.dxil).unwrap()), 0);
    }

    #[test]
    fn gpu_direct_ps_readfirstlane_and_mask_live_on_triangle_edges() {
        match (runner::adapter(), runner::wave32_supported(), dxc::location()) {
            (Ok(_), Ok(true), Ok(_)) => {}
            (a, w, d) => return runner::skip_test(if a.is_err() || w.is_err() { "no GPU" } else if d.is_err() { "no DXC" } else { "no wave32" }),
        }
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT;
        let vs = dxc::compile("float4 main(float2 p : POSITION) : SV_Position { return float4(p, 0.5, 1.0); }\n", "main", "vs_6_6", &[]).unwrap();
        let (psi, ins) = (ps_interface(), |n, e, f: &[(&str, u64)], x| encode(n, e, f, x).unwrap());
        let (quad, layout) = ([-1.0f32, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0], [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }]);
        for &wave64 in if runner::wave64_programs_supported() == Ok(true) { &[false, true][..] } else { &[false][..] } {
            let (mov, wqm, and, andn2, or, xor) = if wave64 { ("S_MOV_B64", "S_WQM_B64", "S_AND_B64", "S_ANDN2_B64", "S_OR_B64", "S_XOR_B64") } else { ("S_MOV_B32", "S_WQM_B32", "S_AND_B32", "S_ANDN2_B32", "S_OR_B32", "S_XOR_B32") };
            let march = [
                ins("V_ADD_F32", "ENC_VOP2", &[("VDST", 9), ("SRC0", 242), ("VSRC1", 9)], None),
                ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)], None),
                ins("V_CMP_LE_F32", "ENC_VOPC", &[("SRC0", 255), ("VSRC1", 9)], Some(0x40C0_0000)),
                ins(andn2, "ENC_SOP2", &[("SDST", 14), ("SSRC0", 14), ("SSRC1", 106)], None),
            ].concat();
            let back = (-((march.len() as i64 + 4) / 4)) as u16 as u64;
            let c = [
                ins(mov, "ENC_SOP1", &[("SDST", 20), ("SSRC0", 126)], None),
                ins(wqm, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)], None),
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 242)], None), // helpers = 1.0
                ins(mov, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 20)], None),
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 244)], None), // live = 2.0
                ins(wqm, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 20)], None),
                ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", V + 4)], None),
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 5), ("SRC0", 4)], None),
                // s[10:11] = EXEC & ~live (helper bits only): SCC must be 0, while dst preserves helper bits.
                ins(andn2, "ENC_SOP2", &[("SDST", 10), ("SSRC0", 126), ("SSRC1", 20)], None),
                ins("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 16), ("SSRC0", 129), ("SSRC1", 128)], None),
                ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 6), ("SRC0", 16)], None),
                ins(or, "ENC_SOP2", &[("SDST", 12), ("SSRC0", 10), ("SSRC1", 20)], None),
                ins(xor, "ENC_SOP2", &[("SDST", 12), ("SSRC0", 12), ("SSRC1", 126)], None),
                ins("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 17), ("SSRC0", 128), ("SSRC1", 129)], None),
                ins(and, "ENC_SOP2", &[("SDST", 14), ("SSRC0", 20), ("SSRC1", 126)], None),
                ins("S_CSELECT_B32", "ENC_SOP2", &[("SDST", 18), ("SSRC0", 17), ("SSRC1", 128)], None),
                ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 18)], None),
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)], None),
                ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 128)], None),
                ins(mov, "ENC_SOP1", &[("SDST", 14), ("SSRC0", 126)], None),
                march,
                ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", back)], None),
                ins(mov, "ENC_SOP1", &[("SDST", 126), ("SSRC0", 20)], None),
                ins("V_CVT_F32_U32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 8)], None),
                ins("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 5), ("VSRC1", 6), ("VSRC2", 7), ("VSRC3", 8), ("DONE", 1), ("VM", 1)], None),
                ins("S_ENDPGM", "ENC_SOPP", &[], None),
            ].concat();
            let ps = kernel::translate_pixel(&c, KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 }, &psi).expect("translate PS");
            let px = runner::draw(&vs, &ps.dxil, &layout, &quad, 8, &[], &[], 32, [9.0; 4]).unwrap();
            let bad: Vec<(usize, usize, [f32; 4])> = (0..1024).filter(|&i| px[i] != [2.0, 0.0, 1.0, 6.0]).map(|i| (i % 32, i / 32, px[i])).collect();
            assert!(bad.is_empty(), "wave64 {wave64}: {} of 1024 pixels wrong, first {:?}", bad.len(), &bad[..bad.len().min(6)]);
        }
    }
}

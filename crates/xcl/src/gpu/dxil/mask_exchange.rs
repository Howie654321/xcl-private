//! Whole-wave demand through scalar mask operations in a split compute shader.
//! A half-local pair has the right bits in its own dword. Aligned moves and bitwise
//! operations preserve that property, including at CFG joins. A scalar observer
//! needs both words, so it forces the contributing ballots to exchange.
use std::collections::BTreeMap;

use super::cfg::{Cfg, Term};
use crate::gpu::{rdna2::{self, Decoded, Variant}, recomp::x64_masks};

const EXEC: u128 = 3 << 126;
const SCC: u128 = 1 << 125; // NULL in the ISA operands, SCC in the lowering
const VCC: u128 = 3 << 106;

#[derive(Default)]
pub(super) struct Plan {
    pub demand: BTreeMap<u64, u128>,
    // A member queues its ballot word. The last member exchanges and writes all destinations.
    pub batch_end: BTreeMap<u64, bool>,
    pub words: u32,
}

#[derive(Clone, Copy)]
struct Uses {
    read: u128,
    written: u128,
    // Transfer inputs whose whole value is required only when these outputs are observed.
    if_live: u128,
    inputs: u128,
    save: u128,
}

impl Uses {
    fn before(self, live: u128) -> u128 {
        let mut before = self.read | (live & !self.written);
        if live & self.if_live != 0 { before |= self.inputs; }
        if live & self.save != 0 { before |= EXEC; }
        before
    }
}

fn uses(d: &Decoded) -> Uses {
    let (mut read, regs) = x64_masks::uses(d);
    // A multiword SGPR destination can span NULL (125). write64 skips that
    // dword. Only a real SCC definition may kill demand for SCC here.
    let mut written = regs & !SCC;
    let name = d.inst.name;
    // Relative operands, B32 EXEC updates and special control instructions do not
    // necessarily read/replace the registers described by the ordinary operand list.
    let opaque = || Uses { read: !0, written: 0, if_live: 0, inputs: 0, save: 0 };
    if name.contains("MOVREL") || name.contains("SETREG") || name.contains("WREXEC")
        || (name.contains("SAVEEXEC") && name != "S_AND_SAVEEXEC_B64")
        || name.starts_with("DS_") || d.enc.name == "ENC_SOPK" {
        return opaque();
    }
    let field = |f| rdna2::field_value(d.enc, &d.words, f);
    // Keep the other word of a partially overwritten pair authoritative.
    const EVEN: u128 = u128::MAX / 3;
    let neighbors = ((written & EVEN) << 1) | ((written & !EVEN) >> 1);
    read |= neighbors & !written & !(SCC | (1 << 124));
    for o in d.ienc.operands {
        if o.ty == "OPR_SSRC_SPECIAL_SCC" {
            if o.input { read |= SCC; }
            // Only kill SCC for operations whose lowering unconditionally sets it.
            if o.output && (name.starts_with("S_CMP_") || matches!(name, "S_AND_SAVEEXEC_B64"
                | "S_AND_B64" | "S_OR_B64" | "S_XOR_B64" | "S_ANDN2_B64" | "S_ORN2_B64" | "S_NAND_B64"
                | "S_NOR_B64" | "S_XNOR_B64" | "S_NOT_B64" | "S_AND_B32"
                | "S_XOR_B32" | "S_ADD_I32" | "S_SUB_I32" | "S_ADD_U32" | "S_ADDC_U32"
                | "S_LSHL_B32" | "S_LSHR_B32" | "S_ASHR_I32" | "S_LSHL_B64")) { written |= SCC; }
        }
        if o.input && o.field.and_then(field) == Some(253) { read |= SCC; }
    }
    if d.variant != Variant::Plain { read |= SCC | EXEC; }
    if name == "V_READFIRSTLANE_B32" { read |= EXEC; }
    if name.starts_with("S_CBRANCH_VCC") { read |= VCC; }
    if name.starts_with("S_CBRANCH_EXEC") { read |= EXEC; }
    if name.starts_with("S_CBRANCH_SCC") || name.starts_with("S_CMOV")
        || matches!(name, "S_CSELECT_B32" | "S_CSELECT_B64" | "S_ADDC_U32" | "S_SUBB_U32") { read |= SCC; }
    // A mask read in a shifted pair no longer lines up with a producer's native word.
    if matches!(name, "V_CNDMASK_B32" | "V_ADD_CO_CI_U32" | "V_SUB_CO_CI_U32" | "V_SUBREV_CO_CI_U32") {
        if let Some(r) = field("SRC2").filter(|&r| r < 127 && r % 2 != 0) { read |= 3 << r; }
    }

    let mut u = Uses { read, written, if_live: 0, inputs: 0, save: 0 };
    let save = name == "S_AND_SAVEEXEC_B64";
    if save || matches!(name, "S_MOV_B64" | "S_AND_B64" | "S_OR_B64" | "S_XOR_B64" | "S_ANDN2_B64" | "S_ORN2_B64"
        | "S_NAND_B64" | "S_NOR_B64" | "S_XNOR_B64" | "S_NOT_B64" | "S_CSELECT_B64") {
        // Odd pairs change which half owns a bit. Pseudo-sources like EXECZ reduce both words.
        let aligned = |r: u64| (r <= 122 || r == 126) && r % 2 == 0;
        let safe_src = |r| aligned(r) || (128..=248).contains(&r) || r == 255;
        if field("SDST").is_some_and(aligned) && ["SSRC0", "SSRC1"].iter().filter_map(|&s| field(s)).all(safe_src) {
            u.read &= SCC; // CSELECT must see the same selector even for a lane-local result
            u.inputs = read & !SCC;
            u.if_live = written;
            if save {
                u.save = written & !(SCC | EXEC);
                u.if_live = SCC | EXEC;
                u.inputs |= EXEC;
            }
        }
    }
    u
}

fn cmp_dst(d: &Decoded, u: Uses) -> Option<u128> {
    if d.inst.name.starts_with("V_CMPX_") && d.variant == Variant::Plain && u.written == EXEC { return Some(EXEC); }
    let r = u.written.trailing_zeros();
    (d.inst.name.starts_with("V_CMP_") && d.variant == Variant::Plain &&
        r <= 122 && r % 2 == 0 && u.written == 3u128 << r).then_some(u.written)
}

pub(super) fn plan(cfg: &Cfg) -> Plan {
    let info: Vec<_> = cfg.insts.iter().map(uses).collect();
    let mut entry = vec![0; cfg.blocks.len()];
    let mut after = vec![0; cfg.insts.len()];
    loop {
        let mut changed = false;
        for &b in cfg.rpo.iter().rev() {
            let block = &cfg.blocks[b];
            let mut live = match block.term {
                Term::End => 0, // compute has no scalar-register return
                Term::Jump(t) => entry[t],
                Term::Cond(i, t, f) => info[i].before(entry[t] | entry[f]),
            };
            for &i in block.insts.iter().rev() {
                // Irreducible CFGs can contain several copies of one guest block.
                // The per-PC lowering must satisfy demand in every copy.
                after[i] |= live;
                live = info[i].before(live);
            }
            changed |= entry[b] != live;
            entry[b] = live;
        }
        if !changed { break; }
    }
    let mut p = Plan::default();
    for &b in &cfg.rpo {
        let mut group = Vec::with_capacity(3);
        let (mut read, mut written) = (0, 0);
        let finish = |p: &mut Plan, group: &mut Vec<u64>| {
            if group.len() > 1 {
                p.words = p.words.max(group.len() as u32);
                let last = group.last();
                for pc in group.iter() { p.batch_end.insert(*pc, Some(pc) == last); }
            }
            group.clear();
        };
        for &i in &cfg.blocks[b].insts {
            let d = &cfg.insts[i];
            let u = info[i];
            let dst = cmp_dst(d, u);
            if let Some(mask) = dst { p.demand.insert(d.pc, after[i] & mask); }
            let whole = dst.filter(|&mask| mask != EXEC && after[i] & mask != 0);
            if whole.is_none() || group.len() == 3 || written & (u.read | u.written) != 0 || read & u.written != 0 {
                finish(&mut p, &mut group);
                (read, written) = (0, 0);
            }
            if let Some(mask) = whole {
                group.push(d.pc);
                read |= u.read;
                written |= mask;
            }
        }
        finish(&mut p, &mut group);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ins(n: &str, enc: &str, operands: &[(&str, u64)]) -> Vec<u8> {
        rdna2::encode(n, enc, operands, None).unwrap()
    }
    fn cmp(dst: u64, src: u64) -> Vec<u8> {
        ins("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", dst), ("SRC0", src), ("SRC1", 256)])
    }
    fn mov64(dst: u64, src: u64) -> Vec<u8> {
        ins("S_MOV_B64", "ENC_SOP1", &[("SDST", dst), ("SSRC0", src)])
    }
    fn saveexec(dst: u64, src: u64) -> Vec<u8> {
        ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", dst), ("SSRC0", src)])
    }
    fn program(body: &[Vec<u8>]) -> Cfg {
        let mut code = body.concat();
        code.extend(ins("S_ENDPGM", "ENC_SOPP", &[]));
        Cfg::build(&code).unwrap()
    }
    fn scalar(dst: u64, src: u64) -> Vec<u8> {
        ins("S_MOV_B32", "ENC_SOP1", &[("SDST", dst), ("SSRC0", src)])
    }

    #[test]
    fn split_wave64_mask_demands_follow_saved_exec_and_scc() {
        // Save the exact old EXEC, use a local mask as EXEC and restore the saved pair.
        let masked = [cmp(2, 130), mov64(4, 2), saveexec(6, 4), mov64(126, 6)];
        assert!(plan(&program(&masked)).demand[&0] == 0);
        let observed = |op| {
            let mut body = masked.to_vec();
            body.insert(3, op);
            plan(&program(&body)).demand[&0] != 0
        };
        assert!(observed(scalar(8, 253))); // SCC from the new EXEC
        assert!(observed(scalar(8, 252))); // EXECZ before restoring the saved EXEC
        assert!(observed(ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256)])));
        assert!(!observed(scalar(8, 6))); // the saved old EXEC is independent of the compare
        assert!(plan(&program(&[cmp(2, 130), scalar(2, 128)])).demand[&0] != 0);
        let across_null = [cmp(2, 130), saveexec(6, 2), mov64(124, 128), scalar(8, 253)];
        assert_ne!(plan(&program(&across_null)).demand[&0], 0);
    }

    #[test]
    fn split_wave64_compare_batch_requires_independent_operands_and_one_block() {
        let mut body = vec![cmp(2, 128), cmp(4, 132), cmp(6, 160), scalar(10, 2), scalar(10, 4), scalar(10, 7)];
        let p = plan(&program(&body));
        assert_eq!(p.batch_end.values().copied().collect::<Vec<_>>(), [false, false, true]);
        body[0] = cmp(2, 4); // the second compare overwrites the first compare's source
        assert_eq!(plan(&program(&body)).batch_end.len(), 2);
        body[0] = cmp(2, 128);
        body[1] = cmp(4, 2); // reads the first destination
        assert_eq!(plan(&program(&body)).batch_end.len(), 2);
        body.insert(2, ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 2)]));
        assert!(plan(&program(&body)).batch_end.is_empty());
    }

    #[test]
    fn gpu_split_wave64_compare_batch_preserves_both_words() {
        use super::super::kernel::{self, KernelOptions};
        use crate::gpu::recomp::{runner, CsInterface, KERNEL_SGPRS};
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        let code = [
            cmp(2, 128), cmp(4, 132), cmp(6, 160), // masks of lanes 0, 4, 32
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 2), ("SSRC1", 4)]),
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 7)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 10)]),
            cmp(2, 130), // lane 2 alone takes the following vector write
            mov64(4, 2), saveexec(6, 4),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 170)]),
            mov64(126, 6),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat();
        for threads in [32, 64] {
            let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
            let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
            let k = kernel::translate_compute(&code, o, &cs).unwrap();
            let mem = runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; threads as usize]).unwrap();
            for (lane, &v) in mem[..threads as usize].iter().enumerate() {
                let expected = if lane == 2 { 42 } else { 17 + u32::from(threads == 64) };
                assert_eq!(v, expected, "lane {lane} of {threads}");
            }
        }
    }
}

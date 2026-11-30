//! Determinism of the direct translator (same input → byte-identical containers, in
//! separate translator instances and threads) and builder misuse reported as errors.

use super::kernel::{self, KernelOptions};
use crate::gpu::dxbc::SigElement as S;
use crate::gpu::rdna2::encode;
use crate::gpu::recomp::{CsInterface, PsInterface, VsInterface};

fn prog(list: &[(&str, &str, &[(&str, u64)], Option<u32>)]) -> Vec<u8> {
    let mut v = Vec::new();
    for (n, e, f, l) in list {
        v.extend(encode(n, e, f, *l).unwrap_or_else(|x| panic!("{n}: {x}")));
    }
    v.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    v
}

#[test]
fn compute_scratch_allocates_before_the_dispatch_limit_branch() {
    use crate::gpu::recomp::runner;

    let code = prog(&[
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 8), ("SRC0", 130), ("VSRC1", 0)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 128)], None),
        ("SCRATCH_STORE_DWORD", "ENC_FLAT_SCRATCH", &[("ADDR", 8), ("DATA", 0), ("SADDR", 127)], None),
        ("SCRATCH_LOAD_DWORD", "ENC_FLAT_SCRATCH", &[("VDST", 3), ("ADDR", 8), ("SADDR", 127)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 8), ("DATA", 3), ("SADDR", 125)], None),
    ]);
    let cs = CsInterface { threads: [32, 1, 1], tid_components: 1, ..Default::default() };
    let options = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
    let shader = kernel::translate_compute(&code, options, &cs).expect("direct compute with scratch");
    if !crate::gpu::recomp::lower::tests::gpu_waves() {
        runner::skip_test("no GPU with 32-lane waves");
        return;
    }
    let initial = [u32::MAX; 32];
    for limit in [0, 17] {
        let mut io = [0; 128];
        io[crate::gpu::recomp::IO_THREAD_LIMIT[0]] = limit;
        let result = runner::dispatch(&shader.dxil, [1, 1, 1], &io, &initial).unwrap();
        let mut expected = initial;
        let active = if limit == 0 { initial.len() } else { limit as usize };
        for (lane, word) in expected[..active].iter_mut().enumerate() {
            *word = lane as u32;
        }
        assert_eq!(&result[..initial.len()], &expected, "DispatchX thread limit {limit}");
    }
}

#[test]
fn direct_compute_multidimensional_threads_match_console_order() {
    use crate::gpu::recomp::lower::tests::{encode_line, gpu_waves, ids_cs, ids_program, run_compute_waves, ID_SHAPES};
    use crate::gpu::recomp::runner;

    if !gpu_waves() {
        runner::skip_test("no GPU with 32-lane waves");
        return;
    }
    let native_wave64 = runner::wave64_supported() == Ok(true);
    for (wave64, split) in [(false, false), (true, true), (true, false)] {
        if wave64 && !split && !native_wave64 {
            runner::skip_test("no native wave64");
            continue;
        }
        for threads in ID_SHAPES {
            let lines = ids_program(threads, wave64);
            let code: Vec<u8> = lines.iter().flat_map(encode_line).collect();
            let cs = ids_cs(threads);
            let options = KernelOptions { wave64, split, mem_windows: 1, sampler_base: 0 };
            let shader = kernel::translate_compute(&code, options, &cs).unwrap();
            let mem = [0u32; 256];
            let gpu = runner::dispatch(&shader.dxil, [2, 1, 1], &[100, 0], &mem).unwrap();
            let cpu = run_compute_waves(&lines, &cs, wave64, 2, &[100, 0], &mem);
            assert_eq!(&gpu[..128], &cpu[..128], "{threads:?}, wave64={wave64}, split={split}");
        }
    }
}

fn el(name: &str, index: u32, sv: u32, ct: u32, reg: u32, mask: u8) -> S {
    S { name: name.into(), index, system_value: sv, component_type: ct, register: reg, mask, rw_mask: mask, stream: 0 }
}

/// Programs touching many registers (hash-map keyed state), branches, guarded memory,
/// LDS, cross-lane reads, and VS / PS signatures.
fn translate_all() -> Vec<Vec<u8>> {
    const V: u64 = 256;
    let branchy = prog(&[
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 0), ("SSRC0", 128)], None),
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 1), ("SSRC0", 138)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 0), ("SSRC1", 1)], None),
        ("S_SUB_U32", "ENC_SOP2", &[("SDST", 1), ("SSRC0", 1), ("SSRC1", 129)], None),
        ("S_CMP_LG_U32", "ENC_SOPC", &[("SSRC0", 1), ("SSRC1", 128)], None),
        ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0xFFFC)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 0)], None),
        ("V_CMP_GT_U32", "ENC_VOPC", &[("SRC0", 160), ("VSRC1", 0)], None),
        ("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 20), ("SSRC0", 106)], None),
        ("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("VDST", 5), ("ADDR", 0), ("SADDR", 0x7D), ("OFFSET", 8)], None),
        ("V_ADD_F32", "ENC_VOP2", &[("VDST", 10), ("SRC0", V + 5), ("VSRC1", 2)], None),
        ("V_READLANE_B32", "ENC_VOP3", &[("VDST", 30), ("SRC0", V + 10), ("SRC1", 129)], None),
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 20)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 30)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 31)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 14), ("SRC0", 32)], None),
    ]);
    let vs_code = prog(&[
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 4)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V + 5)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
        ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1)], None),
        ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 8), ("VSRC1", 9), ("VSRC2", 10), ("VSRC3", 11)], None),
        ("EXP", "ENC_EXP", &[("TGT", 33), ("EN", 0x3), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 0), ("VSRC3", 0)], None),
    ]);
    let vsi = VsInterface {
        inputs: vec![el("POSITION", 0, 0, 3, 0, 3), el("COLOR", 0, 0, 3, 1, 0xF)],
        outputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF), el("COLOR", 0, 0, 3, 1, 0xF), el("TEXCOORD", 3, 0, 3, 2, 0x3)],
        attr_base: 4,
        params: None,
    };
    let ps_code = prog(&[
        ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 0)], None),
        ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 5), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 1)], None),
        ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 6), ("VSRC", 1), ("ATTR", 1), ("ATTRCHAN", 0)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 242)], None),
        ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None),
    ]);
    let psi = PsInterface {
        inputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF), el("COLOR", 0, 0, 3, 1, 0xF), el("TEXCOORD", 3, 0, 3, 2, 0x3)],
        outputs: vec![el("SV_Target", 0, 64, 3, 0, 0xF)],
        input_ena: 0x302,
        attrs: None,
    };
    let cs = CsInterface { threads: [64, 1, 1], user_sgprs: 4, tgid: [true, false, false], tg_size: false, tid_components: 1 };
    let o = |wave64, split| KernelOptions { wave64, split, mem_windows: 1, sampler_base: 0 };
    let mut out = Vec::new();
    for (w, s) in [(false, false), (true, true), (true, false)] {
        out.push(kernel::translate(&branchy, o(w, s)).expect("kernel"));
        out.push(kernel::translate_compute(&branchy, o(w, s), &cs).expect("compute").dxil);
    }
    out.push(kernel::translate_vertex(&vs_code, o(true, false), &vsi).expect("vs").dxil);
    out.push(kernel::translate_pixel(&ps_code, o(true, false), &psi).expect("ps").dxil);
    out
}

#[test]
fn translation_is_byte_identical_across_runs_and_threads() {
    let first = translate_all();
    for _ in 0..3 {
        assert!(translate_all() == first, "a second translation differs");
    }
    // Every translate already runs on its own 256 MiB-stack worker. Keep genuine concurrent
    // translator coverage without adding four redundant 64 MiB outer stacks or crowding the
    // other direct-DXIL tests which the harness runs in parallel.
    let threads: Vec<_> = (0..2).map(|_| std::thread::spawn(translate_all)).collect();
    for t in threads {
        assert!(t.join().unwrap() == first, "a translation on another thread differs");
    }
}

/// A group barrier in a compute or mesh group of several hardware waves translates directly
/// using the early-exit-safe, bounded groupshared arrival barrier (`xcl_bar` / `xcl_lds`),
/// while one-wave groups keep the plain `dx.op.barrier` without extra counters.
#[test]
fn a_group_barrier_of_several_hardware_waves_uses_safe_barrier_directly() {
    // (`XCL_SAFE_BARRIER=0`: the plain group barrier in both translators)
    if !crate::gpu::recomp::emit::safe_barrier_wanted() {
        return;
    }
    let code = prog(&[("S_BARRIER", "ENC_SOPP", &[], None)]);
    let o = |wave64, split| KernelOptions { wave64, split, mem_windows: 1, sampler_base: 0 };
    let cs = |threads| CsInterface { threads, user_sgprs: 4, tgid: [true, false, false], tg_size: false, tid_components: 1 };
    // 16 x 16 threads: 8 hardware waves in the split form, 4 native 64-lane ones, 8 of a
    // 32-lane program; and the two 32-lane halves of one console wave
    for (wave64, split, threads) in [(true, true, [16, 16, 1]), (true, false, [16, 16, 1]), (false, false, [16, 16, 1]), (true, true, [64, 1, 1])] {
        let k = kernel::translate_compute(&code, o(wave64, split), &cs(threads))
            .unwrap_or_else(|e| panic!("failed to translate wave64 {wave64}, split {split}, {threads:?}: {e}"));
        let dis = super::validate::disassemble(&k.dxil).expect("disassemble");
        assert!(dis.contains("@xcl_bar = external addrspace(3) global [2 x i32]"), "expected safe barrier storage: {dis}");
        assert!(dis.contains("cmpxchg"), "expected safe barrier cmpxchg: {dis}");
    }
    // one hardware wave has nobody to wait for: no safe-barrier counters needed
    let one64 = kernel::translate_compute(&code, o(true, false), &cs([64, 1, 1])).expect("one 64-lane wave");
    assert!(!super::validate::disassemble(&one64.dxil).expect("dis").contains("@xcl_bar"));
    let one32 = kernel::translate_compute(&code, o(false, false), &cs([32, 1, 1])).expect("one 32-lane wave");
    assert!(!super::validate::disassemble(&one32.dxil).expect("dis").contains("@xcl_bar"));
    // (the kernel form of the tests is no thread group of a title's: its barrier stays)
    kernel::translate(&code, o(true, true)).expect("kernel");
    // a mesh program's compute pass: two console waves a group, as a retail title's
    let ms = |threads| crate::gpu::recomp::MsInterface { outputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF)], threads, max_vertices: 64, max_primitives: 64 };
    for split in [true, false] {
        let k = kernel::translate_mesh(&code, o(true, split), &ms(128))
            .unwrap_or_else(|e| panic!("mesh pass failed (split {split}): {e}"));
        let dis = super::validate::disassemble(&k.dxil).expect("disassemble");
        assert!(dis.contains("@xcl_bar = external addrspace(3) global [2 x i32]"), "mesh safe barrier storage (split {split}): {dis}");
        assert!(dis.contains("cmpxchg"), "mesh safe barrier cmpxchg (split {split}): {dis}");
    }
    let one_ms = kernel::translate_mesh(&code, o(true, false), &ms(64)).expect("a mesh pass of one 64-lane wave");
    assert!(!super::validate::disassemble(&one_ms.dxil).expect("dis").contains("@xcl_bar"));
    // With LDS, safe barrier counters live inside xcl_lds[8189..8190] so total groupshared never
    // exceeds D3D12's 32 KiB limit (no extra @xcl_bar allocation).
    let with_lds = prog(&[
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 0)], None),
        ("S_BARRIER", "ENC_SOPP", &[], None),
        ("DS_READ_B32", "ENC_DS", &[("VDST", 2), ("ADDR", 1)], None),
    ]);
    for split in [true, false] {
        let k = kernel::translate_mesh(&with_lds, o(true, split), &ms(128))
            .unwrap_or_else(|e| panic!("mesh+LDS safe barrier failed (split {split}): {e}"));
        let dis = super::validate::disassemble(&k.dxil).expect("disassemble");
        assert!(dis.contains("@xcl_lds = external addrspace(3) global [8192 x i32]"), "expected xcl_lds: {dis}");
        assert!(!dis.contains("@xcl_bar"), "LDS shader must not allocate extra @xcl_bar past 32 KiB: {dis}");
        assert!(dis.contains("cmpxchg"), "expected safe barrier cmpxchg in LDS shader: {dis}");
    }
}

/// The translator's own variables after the loop budget each have a slot of their own (the
/// multi-wave barrier's once shared `VAR_F32_MODE`'s), below the image-store slots.
#[test]
fn the_translator_variables_have_slots_of_their_own() {
    use super::lower::{VAR_BAR_ALIVE, VAR_BUDGET, VAR_FP16_RM, VAR_IMG_WRITE, VAR_WIN, VAR_XDEAD, VAR_XK, VAR_XLW};
    use super::lower_round::VAR_F32_MODE;
    let vars = [VAR_BUDGET, VAR_FP16_RM, VAR_WIN, VAR_XK, VAR_XDEAD, VAR_F32_MODE, VAR_XLW, VAR_BAR_ALIVE];
    for (i, a) in vars.iter().enumerate() {
        assert!(*a < VAR_IMG_WRITE, "slot {a} inside the image-store slots");
        for b in &vars[i + 1..] {
            assert_ne!(a, b, "two translator variables in slot {a}");
        }
    }
}

/// The barrier's count of waves still in the group has a variable of its own: a program that
/// directs f32 rounding (so it keeps its MODE bits in a variable, `lower_round`) and sets them
/// to 0 before a barrier (`s_round_mode 0` / `s_denorm_mode 0`) still waits for the other waves. The upper half of the group spins
/// before its LDS write, so a wave that passed the barrier early reads LDS before it is written.
#[test]
fn gpu_a_multi_wave_barrier_after_the_f32_mode_is_set_to_zero_still_waits() {
    use crate::gpu::recomp::{runner, KERNEL_SGPRS};
    if !crate::gpu::recomp::emit::safe_barrier_wanted() {
        return;
    }
    match runner::wave32_supported() {
        Ok(true) => {}
        Ok(false) => return runner::skip_test("no wave32"),
        Err(e) => return runner::skip_test(&e),
    }
    const V: u64 = 256;
    let code = prog(&[
        ("S_DENORM_MODE", "ENC_SOPP", &[("SIMM16", 0)], None),
        ("S_ROUND_MODE", "ENC_SOPP", &[("SIMM16", 0)], None),
        ("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 20), ("SRC0", V)], None), // s20 = the wave's first thread
        ("S_MOV_B32", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 128)], None),
        ("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 20), ("SSRC1", 192)], None), // threads 0..63: no spin
        ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 4)], None),
        ("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 129)], None),
        ("S_CMP_LG_U32", "ENC_SOPC", &[("SSRC0", 10), ("SSRC1", 255)], Some(20_000)),
        ("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0xFFFC)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 130), ("VSRC1", 0)], None), // v1 = tid * 4
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 255), ("VSRC1", 0)], Some(0x100)), // v6 = tid + 0x100
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 1), ("DATA0", 6)], None),
        ("S_BARRIER", "ENC_SOPP", &[], None),
        ("V_XOR_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 192), ("VSRC1", 0)], None), // v3 = tid ^ 64
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 130), ("VSRC1", 3)], None),
        ("DS_READ_B32", "ENC_DS", &[("VDST", 4), ("ADDR", 3)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 1), ("DATA", 4), ("SADDR", 0x7D)], None),
        // a directed rounding mode somewhere: the program keeps its f32 mode in a variable
        ("S_ROUND_MODE", "ENC_SOPP", &[("SIMM16", 1)], None),
    ]);
    let threads = 128u32;
    let cs = CsInterface { threads: [threads, 1, 1], user_sgprs: 2, tgid: [false; 3], tg_size: false, tid_components: 1 };
    for (wave64, split) in [(false, false), (true, true)] {
        let o = KernelOptions { wave64, split, mem_windows: 1, sampler_base: 0 };
        let k = kernel::translate_compute(&code, o, &cs).unwrap_or_else(|e| panic!("wave64 {wave64}: {e}"));
        let mem = runner::dispatch(&k.dxil, [1, 1, 1], &vec![0u32; KERNEL_SGPRS], &vec![0xFFFF_FFFFu32; threads as usize]).expect("GPU run");
        for tid in 0..threads as usize {
            assert_eq!(mem[tid], ((tid ^ 64) + 0x100) as u32, "wave64 {wave64}, thread {tid}: read before the other wave's write");
        }
    }
}

#[test]
fn split_wave64_real_lds_is_left_to_the_hlsl_path() {
    let write = prog(&[("DS_WRITE_B32", "ENC_DS", &[("ADDR", 0), ("DATA0", 1)], None)]);
    let swizzle = prog(&[("DS_SWIZZLE_B32", "ENC_DS", &[("VDST", 1), ("ADDR", 0), ("OFFSET0", 0x1F), ("OFFSET1", 4)], None)]);
    let cs = CsInterface { threads: [64, 1, 1], user_sgprs: 4, tgid: [true, false, false], tg_size: false, tid_components: 1 };
    let o = |wave64, split| KernelOptions { wave64, split, mem_windows: 1, sampler_base: 0 };

    // the direct translator orders split LDS itself (`XCL_X_LDS_ORDER`, on by default); without
    // that order the program is left to the HLSL path
    let split = kernel::translate_compute(&write, o(true, true), &cs);
    if crate::gpu::recomp::emit::lds_order_wanted() {
        split.expect("split LDS in order");
    } else {
        let e = split.err().expect("split LDS translated without its order");
        assert!(e.contains("split wave64 LDS access needs the HLSL path"), "{e}");
    }
    kernel::translate_compute(&write, o(true, false), &cs).expect("native wave64 LDS");
    kernel::translate_compute(&write, o(false, false), &cs).expect("native wave32 LDS");
    kernel::translate_compute(&swizzle, o(true, true), &cs).expect("split cross-lane DS");
}

#[test]
fn split_wave64_spin_uses_fail_closed_direct_dxil() {
    const V: u64 = 256;
    let code = prog(&[("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V)], None)]);
    let cs = CsInterface { threads: [128, 1, 1], user_sgprs: 2, tgid: [false; 3], tg_size: false, tid_components: 1 };
    let options = |split| KernelOptions { wave64: true, split, mem_windows: 1, sampler_base: 0 };
    kernel::translate_compute(&code, options(true), &cs).expect("counter-paired direct DXIL translation");
    kernel::translate_compute(&code, options(false), &cs).expect("native wave64 translation");
}

#[test]
fn real_lds_classification_excludes_cross_lane_ds_and_gds() {
    let one = |name, fields: &[(&str, u64)]| {
        let bytes = encode(name, "ENC_DS", fields, None).unwrap();
        crate::gpu::rdna2::decode(&bytes, 0).unwrap()
    };
    assert!(kernel::real_lds_access(&one("DS_READ_B32", &[("VDST", 1), ("ADDR", 0)])));
    assert!(!kernel::real_lds_access(&one("DS_READ_B32", &[("VDST", 1), ("ADDR", 0), ("GDS", 1)])));
    for (name, fields) in [
        ("DS_SWIZZLE_B32", &[("VDST", 1), ("ADDR", 0)][..]),
        ("DS_BPERMUTE_B32", &[("VDST", 1), ("ADDR", 0), ("DATA0", 1)][..]),
        ("DS_PERMUTE_B32", &[("VDST", 1), ("ADDR", 0), ("DATA0", 1)][..]),
        ("DS_NOP", &[][..]),
    ] {
        assert!(!kernel::real_lds_access(&one(name, fields)), "{name}");
    }
}

// ---- builder misuse: recorded as the first error, finish fails instead of panicking

use super::container::Stage;
use super::module::{BinOp, FnAttrs, Module};
use super::shader::Shader;

/// A compute shader with `misuse` applied fails to finish with an error containing `want`.
fn finish_fails(want: &str, misuse: impl FnOnce(&mut Shader)) {
    let mut s = Shader::new(Stage::Compute, (6, 6));
    misuse(&mut s);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.try_finish([1, 1, 1], None)));
    let e = r.expect("try_finish panicked").expect_err("misuse was not reported");
    assert!(e.contains(want), "error {e:?} does not name {want:?}");
}

#[test]
fn forward_reference_outside_a_phi_is_an_error() {
    finish_fails("forward reference", |s| {
        let later = s.m.new_block();
        let entry = s.m.current_block();
        s.m.set_block(later);
        let one = s.m.i32c(1);
        let two = s.m.i32c(2);
        let v = s.m.bin(BinOp::Add, one, two);
        s.m.ret();
        s.m.set_block(entry);
        let _ = s.m.bin(BinOp::Add, v, one);
        s.m.br(later);
    });
}

#[test]
fn instruction_after_a_terminator_is_an_error() {
    finish_fails("after a terminator", |s| {
        s.m.ret();
        let one = s.m.i32c(1);
        let _ = s.m.bin(BinOp::Add, one, one);
    });
}

#[test]
fn unknown_overload_suffix_is_an_error() {
    finish_fails("overload suffix", |s| {
        let i32 = s.m.i32();
        let arr = s.m.array(4, i32);
        let _ = s.type_suffix(arr);
    });
}

#[test]
fn gep_and_extractvalue_into_wrong_types_are_errors() {
    finish_fails("gep into", |s| {
        let i32 = s.m.i32();
        let g = s.m.global("g", i32, 3, None, false, 4);
        let z = s.m.i32c(0);
        let _ = s.m.gep(g, &[z, z]);
    });
    finish_fails("gep: struct field", |s| {
        let i32 = s.m.i32();
        let st = s.m.named_struct("S", &[i32]);
        let g = s.m.global("g", st, 3, None, false, 4);
        let z = s.m.i32c(0);
        let k = s.m.i32c(5);
        let _ = s.m.gep_fields(g, &[z, k]);
    });
    finish_fails("not a pointer", |s| {
        let one = s.m.i32c(1);
        let _ = s.m.load(one, 4);
    });
    finish_fails("extractvalue", |s| {
        let one = s.m.i32c(1);
        let _ = s.m.extract(one, 0);
    });
}

#[test]
fn redeclared_function_and_bad_calls_are_errors() {
    finish_fails("redeclared", |s| {
        let v = s.m.void();
        let i32 = s.m.i32();
        let a = s.m.func_ty(v, &[]);
        let b = s.m.func_ty(v, &[i32]);
        s.m.declare("f", a, FnAttrs::None);
        s.m.declare("f", b, FnAttrs::None);
    });
    finish_fails("arguments", |s| {
        let v = s.m.void();
        let t = s.m.func_ty(v, &[]);
        let f = s.m.declare("f", t, FnAttrs::None);
        let one = s.m.i32c(1);
        s.m.call(f, &[one]);
    });
    finish_fails("second defined function", |s| {
        s.m.define_entry("other");
    });
}

#[test]
fn bad_constants_phis_and_stores_are_errors() {
    finish_fails("const_int", |s| {
        let f = s.m.f32();
        s.m.const_int(f, 1);
    });
    finish_fails("const_float", |s| {
        let i = s.m.i32();
        s.m.const_float(i, 1);
    });
    finish_fails("non-phi", |s| {
        let one = s.m.i32c(1);
        let v = s.m.bin(BinOp::Add, one, one);
        let b = s.m.current_block();
        s.m.add_incoming(v, one, b);
    });
    finish_fails("rawBufferStore of 5", |s| {
        let u = s.raw_uav(0, 0);
        let z = s.m.i32c(0);
        s.raw_store(u, z, &[z; 5]);
    });
}

#[test]
fn use_of_a_void_value_and_wrong_finish_are_errors() {
    finish_fails("void instruction", |s| {
        let u = s.raw_uav(0, 0);
        let z = s.m.i32c(0);
        s.raw_store(u, z, &[z]);
        // the store's (void) result as an operand
        let st = super::module::Value::Inst(s.m.block_insts(s.m.current_block()).last().copied().unwrap());
        let i32 = s.m.i32();
        let _ = s.m.cast(super::module::CastOp::BitCast, st, i32);
    });
    let s = Shader::new(Stage::Pixel, (6, 6));
    assert!(s.try_finish([1, 1, 1], None).is_err());
    let mut m = Module::new();
    m.ret();
    m.ret();
    assert!(m.try_to_bitcode("dxil-ms-dx", "").is_err());
}

/// In the 32 KiB fallback layout the native barrier borrows the last words of LDS.
/// Its phase must never be visible through a guest DS read, including in a partial wave.
#[test]
fn gpu_native_lds_read_cannot_observe_barrier_state() {
    use crate::gpu::recomp::{runner, KERNEL_SGPRS};
    if !crate::gpu::recomp::emit::safe_barrier_wanted() {
        return;
    }
    if runner::wave32_supported() != Ok(true) {
        return runner::skip_test("no wave32");
    }
    let code = prog(&[
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 130), ("VSRC1", 0)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
        // Distinct addresses for 33 writers. Thread 32 writes the last guest word (8188).
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 255), ("VSRC1", 1)], Some(4 * (8188 - 32))),
        ("DS_WRITE_B32", "ENC_DS", &[("ADDR", 3), ("DATA0", 0)], None),
        ("S_BARRIER", "ENC_SOPP", &[], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 255)], Some(4 * 8190)),
        ("DS_READ_B32", "ENC_DS", &[("VDST", 4), ("ADDR", 3)], None),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 1), ("DATA", 4), ("SADDR", 0x7D)], None),
    ]);
    let cs = CsInterface { threads: [33, 1, 1], tid_components: 1, ..Default::default() };
    let o = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
    let k = kernel::translate_compute(&code, o, &cs).unwrap();
    let out = runner::dispatch(&k.dxil, [1, 1, 1], &[0; KERNEL_SGPRS], &[u32::MAX; 33]).unwrap();
    assert_eq!(&out[..33], &[32; 33]);
}

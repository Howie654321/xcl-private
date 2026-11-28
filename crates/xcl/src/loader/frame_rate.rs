//! Frame timing sites from VIctory NVIDIA's `victory-loader/src/frame_rate.rs` (GPL-3.0).
//! Adapted 2026-11-28 to validate all three sites and change only XCL's private PE input.

use crate::pe::{self, Layout, Pe};

struct Site {
    rva: u32,
    len: u32,
    fingerprint: &'static str,
    replacement: &'static [u8],
}

// The two settings reads get the title's unlimited rate (0). Its simulation calculation
// reads the effective rate instead (1000), so a faster presentation does not speed up game time.
const UNLIMITED_SETTING: &[u8] = &[0xb8, 0, 0, 0, 0, 0x90];
const SITES: [Site; 3] = [
    Site {
        rva: 0x1e0fc62, len: 56,
        fingerprint: "cd1788fdbef9991dd4f69d96f68c438bd9b739b149e532c4839db140f95ad6e7",
        replacement: UNLIMITED_SETTING,
    },
    Site {
        rva: 0x224359a, len: 58,
        fingerprint: "dbf806417dd47b8d671825844b93516843e04d5c43cc3bc157cd473d9b905e50",
        replacement: UNLIMITED_SETTING,
    },
    Site {
        rva: 0x2241fdb, len: 25,
        fingerprint: "8f23569c5501b2bf3c68aab953ce563647a47e6d2c872e4273b51a9d7f2365f1",
        replacement: &[0xb8, 0xe8, 0x03, 0, 0, 0xeb, 0x0d],
    },
];

pub(super) fn uncap(file: &mut [u8]) -> Result<(), String> {
    let image = Pe::parse(file, Layout::File).map_err(|e| e.to_string())?;
    let mut offsets = [0; SITES.len()];
    for (slot, site) in offsets.iter_mut().zip(&SITES) {
        let end = site.rva + site.len;
        let section = image.sections.iter().find(|s| {
            s.characteristics & pe::SCN_MEM_EXECUTE != 0 && site.rva >= s.va
                && end - s.va <= s.raw_size.min(s.mapped_size())
        });
        let range = section.and_then(|s| {
            let offset = s.raw_ptr as usize + (site.rva - s.va) as usize;
            Some((offset, file.get(offset..offset + site.len as usize)?))
        });
        let Some((offset, bytes)) = range else {
            return Err(format!("frame timing site {:#x} is outside file-backed executable code", site.rva));
        };
        if blake3::hash(bytes).to_hex().as_str() != site.fingerprint {
            return Err(format!("frame timing site {:#x} differs on this title build", site.rva));
        }
        *slot = offset;
    }

    for (offset, site) in offsets.into_iter().zip(&SITES) {
        file[offset..offset + site.replacement.len()].copy_from_slice(site.replacement);
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn retail_frame_rate_patch_validates_all_sites_before_editing() {
    let Some(path) = std::env::var_os("XCL_SAMPLE_FRAME_RATE_EXE") else {
        eprintln!("XCL_SAMPLE_FRAME_RATE_EXE not set – skipping");
        return;
    };
    let mut file = std::fs::read(path).unwrap();
    let pe = Pe::parse(&file, Layout::File).unwrap();
    let offsets = SITES.each_ref().map(|site| pe.rva_to_offset(site.rva).unwrap());
    let preceding = offsets[..2].iter().map(|&at| file[at..at + 6].to_vec()).collect::<Vec<_>>();
    file[offsets[2]] ^= 1;
    assert!(uncap(&mut file).is_err(), "the last site's fingerprint must match");
    for (at, original) in offsets[..2].iter().copied().zip(preceding) {
        assert_eq!(&file[at..at + original.len()], original);
    }
    file[offsets[2]] ^= 1;
    uncap(&mut file).unwrap();
    for (offset, site) in offsets.into_iter().zip(&SITES) {
        assert_eq!(&file[offset..offset + site.replacement.len()], site.replacement);
    }
    assert!(uncap(&mut file).is_err(), "changed instructions are rejected");
}

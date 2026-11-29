//! Opt-in accounting for the two indirect paths of split compute programs.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};

const MAX_ENTRIES: usize = 8192;
pub(super) const MAX_LIST_TAGS: usize = 64;

static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("XCL_SHADER_CODE_TRACE").is_ok_and(|v| v.trim() == "1"));
static NEXT_CHAIN: AtomicU64 = AtomicU64::new(1);
static LOST: AtomicU64 = AtomicU64::new(0);

pub(super) fn enabled() -> bool {
    *ON
}

pub(super) fn next_chain() -> u64 {
    if enabled() { NEXT_CHAIN.fetch_add(1, Ordering::Relaxed) } else { 0 }
}

pub(super) fn lost() {
    LOST.fetch_add(1, Ordering::Relaxed);
}

#[derive(Clone, Copy, Default)]
pub(super) struct Bank {
    count: usize,
    sized: usize,
    bytes: usize,
}

impl Bank {
    pub(super) fn add(&mut self, size: Option<usize>) {
        self.count += 1;
        if let Some(bytes) = size {
            self.sized += 1;
            self.bytes += bytes;
        }
    }

    fn merge(&mut self, other: Self) {
        self.count += other.count;
        self.sized += other.sized;
        self.bytes += other.bytes;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Lane {
    DirectWhole,
    IndirectWhole,
    IndirectPieces,
}

#[derive(Clone, Copy)]
pub(super) struct Tag {
    pub chain: u64,
    pub record: u64,
    pub lane: Lane,
    pub bank: Bank,
}

#[derive(Clone, Copy)]
struct Submission {
    tag: Tag,
    returned: bool,
}

static SUBMITTED: LazyLock<Mutex<HashMap<(u64, Lane), Submission>>> = LazyLock::new(Default::default);

/// This runs at the native ExecuteCommandLists boundary, before any fence-marker outcome.
pub(super) fn note<'a>(tags: impl Iterator<Item = &'a Tag>, returned: bool) {
    let mut tags = tags.peekable();
    if tags.peek().is_none() {
        return;
    }
    let Ok(mut submitted) = SUBMITTED.try_lock() else {
        lost();
        return;
    };
    for &tag in tags {
        if let Some(entry) = submitted.get_mut(&(tag.chain, tag.lane)) {
            entry.returned |= returned;
        } else if submitted.len() < MAX_ENTRIES {
            submitted.insert((tag.chain, tag.lane), Submission { tag, returned });
        } else {
            lost();
        }
    }
}

pub(super) fn report(at: &str) {
    if !enabled() {
        return;
    }
    let entries = match SUBMITTED.try_lock() {
        Ok(entries) => entries.values().copied().collect::<Vec<_>>(),
        Err(_) => {
            crate::xlog_warn!("split shader code at {at}: submission counts unavailable");
            return;
        }
    };
    let mut direct = HashSet::new();
    let mut indirect = HashSet::new();
    for lane in [Lane::DirectWhole, Lane::IndirectWhole, Lane::IndirectPieces] {
        let mut entered = Bank::default();
        let mut returned = Bank::default();
        let mut chains = 0;
        for entry in entries.iter().filter(|entry| entry.tag.lane == lane) {
            chains += 1;
            entered.merge(entry.tag.bank);
            if entry.returned {
                returned.merge(entry.tag.bank);
                if entry.tag.record != 0 {
                    match lane {
                        Lane::DirectWhole => direct.insert(entry.tag.record),
                        Lane::IndirectWhole | Lane::IndirectPieces => indirect.insert(entry.tag.record),
                    };
                }
            }
        }
        crate::xlog_info!("split shader code at {at}, {lane:?}: {chains} chain generations; native entry {} PSOs, {} known / {} bytes; native return {} PSOs, {} known / {} bytes",
            entered.count, entered.sized, entered.bytes, returned.count, returned.sized, returned.bytes);
    }
    let mut overlap_direct = Bank::default();
    let mut overlap_indirect = Bank::default();
    for entry in entries.iter().filter(|entry| entry.returned && direct.contains(&entry.tag.record) && indirect.contains(&entry.tag.record)) {
        match entry.tag.lane {
            Lane::DirectWhole => overlap_direct.merge(entry.tag.bank),
            Lane::IndirectWhole | Lane::IndirectPieces => overlap_indirect.merge(entry.tag.bank),
        }
    }
    crate::xlog_info!("split shader code at {at}: {} guest records returned on both paths; direct {} known bytes ({} unknown PSOs), indirect {} known bytes ({} unknown PSOs); {} dropped observations; cumulative serialized driver blob sizes",
        direct.intersection(&indirect).count(), overlap_direct.bytes, overlap_direct.count - overlap_direct.sized,
        overlap_indirect.bytes, overlap_indirect.count - overlap_indirect.sized, LOST.load(Ordering::Relaxed));
}

//! Buffered CPU timestamps of successful swap-chain submissions initiated by a title.
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use windows::core::HRESULT;
use windows::Win32::Foundation::S_OK;

struct Csv<W> {
    writer: W,
    preceding: Option<Instant>,
    flushed: Option<Instant>,
}

impl<W: Write> Csv<W> {
    fn new(mut writer: W) -> io::Result<Self> {
        writeln!(writer, "log_seconds,boundary,token,interval_ns")?;
        Ok(Self { writer, preceding: None, flushed: None })
    }

    fn sample(&mut self, now: Instant, log_seconds: f64, boundary: u64, token: u64) -> io::Result<()> {
        write!(self.writer, "{log_seconds:.9},{boundary},{token},")?;
        if let Some(last) = self.preceding {
            write!(self.writer, "{}", now.duration_since(last).as_nanos())?;
        }
        writeln!(self.writer)?;
        self.preceding = Some(now);
        if self.flushed.is_none_or(|last| now.duration_since(last) >= Duration::from_secs(1)) {
            self.writer.flush()?;
            self.flushed = Some(now);
        }
        Ok(())
    }
}

type SharedCsv = Mutex<Option<Csv<BufWriter<File>>>>;
static OUTPUT: OnceLock<Option<SharedCsv>> = OnceLock::new();

fn open() -> Option<SharedCsv> {
    let path = std::env::var_os("XCL_PRESENT_TIMINGS_CSV").filter(|p| !p.is_empty())?;
    match File::create_new(&path).and_then(|file| Csv::new(BufWriter::new(file))) {
        Ok(csv) => Some(Mutex::new(Some(csv))),
        Err(error) => {
            crate::xlog_warn!("present timings: cannot create {:?}: {error}", path);
            None
        }
    }
}

fn accepted(title: Option<(u64, u64)>, status: HRESULT) -> Option<(u64, u64)> {
    if status == S_OK { title } else { None }
}

pub(super) fn record(title: Option<(u64, u64)>, status: HRESULT, now: Instant) {
    let Some((boundary, token)) = accepted(title, status) else { return };
    let Some(output) = OUTPUT.get_or_init(open) else { return };
    let mut slot = output.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(csv) = slot.as_mut() {
        if let Err(error) = csv.sample(now, crate::log::uptime_at(now), boundary, token) {
            *slot = None;
            crate::xlog_warn!("present timings: stopped writing CSV: {error}");
        }
    }
}

pub(crate) fn flush() {
    let Some(Some(output)) = OUTPUT.get() else { return };
    // A crash report can run on another thread while the presenter is stopped in a write.
    let Ok(mut slot) = output.try_lock() else { return };
    if let Some(csv) = slot.as_mut() {
        if let Err(error) = csv.writer.flush() {
            *slot = None;
            crate::xlog_warn!("present timings: could not flush CSV: {error}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::{DXGI_STATUS_OCCLUDED, E_FAIL};

    #[test]
    fn present_timings_exclude_guessed_occluded_and_failed_presents() {
        assert_eq!(accepted(Some((17, 2)), S_OK), Some((17, 2)));
        assert_eq!(accepted(None, S_OK), None);
        assert_eq!(accepted(Some((18, 2)), DXGI_STATUS_OCCLUDED), None);
        assert_eq!(accepted(Some((19, 3)), E_FAIL), None);
    }

    #[test]
    fn present_timings_preserve_nanosecond_precision_stalls_and_tokens() {
        let start = Instant::now();
        let mut csv = Csv::new(Vec::new()).unwrap();
        csv.sample(start, 0.5, 10, 7).unwrap();
        csv.sample(start + Duration::from_nanos(33_333_334), 0.533333334, 11, 7).unwrap();
        csv.sample(start + Duration::from_nanos(1_033_333_339), 1.533333339, 17, 0).unwrap();
        assert_eq!(std::str::from_utf8(&csv.writer).unwrap(),
            "log_seconds,boundary,token,interval_ns\n0.500000000,10,7,\n0.533333334,11,7,33333334\n1.533333339,17,0,1000000005\n");
    }

    #[test]
    fn present_timings_propagate_a_partial_row_write_failure() {
        let mut bytes = [0u8; 42];
        let mut csv = Csv::new(io::Cursor::new(&mut bytes[..])).unwrap();
        let error = csv.sample(Instant::now(), 0.5, 10, 7).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::WriteZero);
        assert!(csv.preceding.is_none());
    }
}

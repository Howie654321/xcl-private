use std::fs::{File, OpenOptions};
use std::io;
use std::ops::Deref;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::Path;
use std::ptr;
use windows_sys::Win32::Storage::FileSystem::FILE_SHARE_READ;
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, FILE_MAP_READ, MEMORY_MAPPED_VIEW_ADDRESS,
    PAGE_READONLY,
};

/// A read-only view whose file-backed pages can be shared by preparation processes.
pub(super) struct PackMapping {
    view: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    // Deny write/delete sharing for the lifetime of the view, including during worker startup.
    _file: File,
}

// SAFETY: The view is read-only, its backing file is kept open without write/delete sharing,
// and the view is released only after the last borrow of the owner ends.
unsafe impl Send for PackMapping {}
unsafe impl Sync for PackMapping {}

impl PackMapping {
    pub(super) fn open(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).share_mode(FILE_SHARE_READ).open(path)?;
        let len = file.metadata()?.len();
        if len > isize::MAX as u64 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "shader archive is too large to map"));
        }
        let len = len as usize;
        if len == 0 {
            return Ok(Self { view: MEMORY_MAPPED_VIEW_ADDRESS { Value: ptr::null_mut() }, len, _file: file });
        }
        // SAFETY: The source is a live read-only file and zero maximum size uses its length.
        let mapping = unsafe { CreateFileMappingW(file.as_raw_handle(), ptr::null(), PAGE_READONLY, 0, 0, ptr::null()) };
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: Own the newly created handle. The view itself retains the mapping.
        let mapping = unsafe { OwnedHandle::from_raw_handle(mapping) };
        let view = unsafe { MapViewOfFile(mapping.as_raw_handle(), FILE_MAP_READ, 0, 0, len) };
        if view.Value.is_null() {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { view, len, _file: file })
    }
}

impl Deref for PackMapping {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: This read-only view spans len bytes and stays valid for this borrow.
        unsafe { std::slice::from_raw_parts(self.view.Value.cast(), self.len) }
    }
}

impl Drop for PackMapping {
    fn drop(&mut self) {
        if self.len != 0 {
            // SAFETY: The view is owned by this value and was mapped exactly once.
            unsafe { UnmapViewOfFile(self.view) };
        }
    }
}

#[cfg(test)]
#[test]
fn read_only_mappings_can_coexist_and_exclude_writers() {
    let path = std::env::temp_dir().join(format!("xcl-pack-map-{}.rpf", std::process::id()));
    std::fs::write(&path, b"9FPR sample").unwrap();
    let one = PackMapping::open(&path).unwrap();
    let two = PackMapping::open(&path).unwrap();
    assert_eq!(&*one, &*two);
    assert_eq!(&*one, b"9FPR sample");
    assert!(OpenOptions::new().write(true).open(&path).is_err());
    drop((one, two));
    std::fs::write(&path, []).unwrap();
    assert!(PackMapping::open(&path).unwrap().is_empty());
    std::fs::remove_file(path).unwrap();
}

//! Concurrent graphics variants can need the same cold compute pass. Keep the result
//! available to callers already building those variants until they finish publishing it.

use std::sync::{Arc, Mutex, Weak};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ComputePassDevice {
    pub(super) device: usize,
    pub(super) root: usize,
    pub(super) node_mask: u32,
}

pub(super) struct Flights<T>(Mutex<Vec<Weak<Flight<T>>>>);

impl<T> Flights<T> {
    pub(super) const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    pub(super) fn join(&self, device: ComputePassDevice, dxil: &[u8]) -> Arc<Flight<T>> {
        let mut active = self.0.lock().unwrap_or_else(|error| error.into_inner());
        active.retain(|entry| entry.strong_count() != 0);
        if let Some(flight) = active.iter().filter_map(Weak::upgrade)
            .find(|flight| flight.device == device && flight.dxil.as_ref() == dxil) {
            return flight;
        }
        let flight = Arc::new(Flight { device, dxil: dxil.into(), built: Mutex::new(None) });
        active.push(Arc::downgrade(&flight));
        flight
    }
}

pub(super) struct Flight<T> {
    device: ComputePassDevice,
    dxil: Box<[u8]>,
    built: Mutex<Option<T>>,
}

impl<T: Clone> Flight<T> {
    /// The owner runs an ungated native call. Errors (including thread-local driver
    /// fallback state) stay with that caller; after failure or panic another caller can try.
    pub(super) fn get_or_build<E>(&self, create: impl FnOnce() -> Result<T, E>) -> Result<(T, bool), E> {
        let mut built = self.built.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(pipeline) = built.as_ref() {
            return Ok((pipeline.clone(), true));
        }
        let pipeline = create()?;
        *built = Some(pipeline.clone());
        Ok((pipeline, false))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    const DEVICE: ComputePassDevice = ComputePassDevice { device: 1, root: 2, node_mask: 1 };

    #[test]
    fn cold_variants_share_one_native_build_and_take_independent_refs() {
        let flights = Flights::new();
        let first = flights.join(DEVICE, &[3, 4]);
        let second = flights.join(DEVICE, &[3, 4]);
        let pipeline = Arc::new(7);
        let (entered, building) = mpsc::channel();
        let (release, proceed) = mpsc::channel();
        let weak = Arc::downgrade(&pipeline);
        let (a, b) = std::thread::scope(|scope| {
            let owner = scope.spawn(move || first.get_or_build::<()>(|| {
                entered.send(()).unwrap();
                proceed.recv().unwrap();
                Ok(pipeline)
            }).unwrap());
            building.recv().unwrap();
            let follower = scope.spawn(move || second.get_or_build::<()>(|| {
                panic!("a concurrent graphics variant recompiled the shared compute pass")
            }).unwrap());
            release.send(()).unwrap();
            (owner.join().unwrap(), follower.join().unwrap())
        });
        assert!(!a.1 && b.1 && Arc::ptr_eq(&a.0, &b.0));
        drop(a);
        assert_eq!(*b.0, 7);
        drop(b);
        assert!(weak.upgrade().is_none(), "registry retained a native object");
    }

    #[test]
    fn device_root_node_and_shader_contents_distinguish_flights() {
        let flights = Flights::<usize>::new();
        let original = flights.join(DEVICE, &[30, 40]);
        for different in [
            ComputePassDevice { device: 9, ..DEVICE },
            ComputePassDevice { root: 9, ..DEVICE },
            ComputePassDevice { node_mask: 9, ..DEVICE },
        ] {
            assert!(!Arc::ptr_eq(&original, &flights.join(different, &[30, 40])));
        }
        assert!(!Arc::ptr_eq(&original, &flights.join(DEVICE, &[30, 41])));
        assert!(Arc::ptr_eq(&original, &flights.join(DEVICE, &[30, 40])));
        assert_eq!(original.get_or_build(|| Err::<usize, _>(123)), Err(123));
        let unwind = std::panic::catch_unwind(|| original.get_or_build::<()>(|| panic!("native build aborted")));
        assert!(unwind.is_err());
        assert_eq!(original.get_or_build(|| Ok::<_, ()>(72)), Ok((72, false)));
    }
}

//! Ownership of a runtime context and of everything the runtime reads through it.

use crate::error::Error;
use crate::rknn_sys;
use std::{os::raw::c_void, ptr, ptr::NonNull, sync::Arc};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ContextKind {
    Model,
    Matmul,
}

/// One runtime context handle, destroyed exactly once when the last owner goes away.
///
/// A `Context` lives behind an `Arc`. Every [`crate::prelude::RknnTensorMemory`] made from it
/// holds a clone, so memory is always released through a live context. A context created
/// by sharing weights (`rknn_dup_context`, `RKNN_FLAG_SHARE_WEIGHT_MEM`) holds a clone of
/// the context it reads its weights from, so that one is destroyed last.
pub(crate) struct Context {
    pub(crate) handle: rknn_sys::rknn_context,
    kind: ContextKind,
    /// Weight and internal memory given to the runtime with `rknn_set_weight_mem` /
    /// `rknn_set_internal_mem`. Released before the context itself.
    owned_mems: Vec<NonNull<rknn_sys::rknn_tensor_mem>>,
    /// Context whose weights this one uses.
    _parent: Option<Arc<Context>>,
    /// Decryption key handed to `rknn_init`. Kept for the lifetime of the context in
    /// case the runtime keeps a pointer to it.
    _key: Option<DecryptKey>,
}

impl Context {
    pub(crate) fn new(
        handle: rknn_sys::rknn_context,
        kind: ContextKind,
        parent: Option<Arc<Context>>,
        key: Option<DecryptKey>,
    ) -> Self {
        Context {
            handle,
            kind,
            owned_mems: Vec::new(),
            _parent: parent,
            _key: key,
        }
    }

    /// Allocates memory that the context itself owns until it is destroyed, and hands it
    /// to `set` (for example `rknn_set_internal_mem`).
    pub(crate) fn give_runtime_mem(
        &mut self,
        size: u64,
        alloc_flags: u64,
        what: &str,
        set: unsafe extern "C" fn(
            rknn_sys::rknn_context,
            *mut rknn_sys::rknn_tensor_mem,
        ) -> std::os::raw::c_int,
    ) -> Result<(), Error> {
        // SAFETY: plain allocation call on a live context.
        let raw = unsafe { rknn_sys::rknn_create_mem2(self.handle, size, alloc_flags) };
        let raw = NonNull::new(raw)
            .ok_or_else(|| Error(format!("rknn_create_mem2 for {} memory failed.", what)))?;
        // Owned from here on, so it is released on every path below.
        self.owned_mems.push(raw);
        // SAFETY: `raw` was just returned by the runtime for this context and stays alive
        // until `Drop`, which releases it before destroying the context.
        let result = unsafe { set(self.handle, raw.as_ptr()) };
        if result != 0 {
            return crate::rkerr!(format!("Setting {} memory failed.", what), result);
        }
        Ok(())
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        for mem in self.owned_mems.drain(..) {
            // SAFETY: created for this context by `give_runtime_mem` and released only here.
            unsafe { rknn_sys::rknn_destroy_mem(self.handle, mem.as_ptr()) };
        }
        // SAFETY: the handle came from a successful init call and is destroyed only here.
        // Every memory and child context holds an `Arc` to this one, so none outlives it.
        unsafe {
            match self.kind {
                ContextKind::Model => {
                    rknn_sys::rknn_destroy(self.handle);
                }
                ContextKind::Matmul => {
                    rknn_sys::rknn_matmul_destroy(self.handle);
                }
            }
        }
    }
}

impl std::fmt::Debug for Context {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Context")
            .field("handle", &self.handle)
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
}

// SAFETY: a `Context` has no methods that call the runtime except `give_runtime_mem`,
// which needs `&mut` before the context is shared, and `Drop`, which runs once on the
// thread that drops the last `Arc`. Every other runtime call goes through the single
// `Rknn` or `RknnMatmul` that owns the handle, and those types are not `Sync`, so calls on
// one handle never overlap. Other `Arc` clones only keep the context alive.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

/// A copy of the model decryption key in a heap buffer that does not move.
pub(crate) struct DecryptKey {
    bytes: Box<[u8]>,
    pub(crate) mem: Box<rknn_sys::rknn_decrypt_key_mem>,
}

impl DecryptKey {
    pub(crate) fn new(key: &[u8]) -> Result<Self, Error> {
        if key.is_empty() {
            return Err(Error("Decryption key is empty.".to_string()));
        }
        let key_size = u32::try_from(key.len())
            .map_err(|_| Error("Decryption key is larger than 4 GiB.".to_string()))?;
        let mut bytes: Box<[u8]> = key.into();
        // A boxed slice never moves its heap buffer, so this pointer stays valid for as
        // long as `bytes` lives, even when the `DecryptKey` itself is moved.
        let mem = Box::new(rknn_sys::rknn_decrypt_key_mem {
            key_data: bytes.as_mut_ptr() as *mut c_void,
            key_size,
        });
        Ok(DecryptKey { bytes, mem })
    }
}

impl Drop for DecryptKey {
    fn drop(&mut self) {
        // Wipe the key material before it is freed.
        for b in self.bytes.iter_mut() {
            // SAFETY: `b` is a valid, aligned `&mut u8`.
            unsafe { ptr::write_volatile(b, 0) };
        }
    }
}

impl std::fmt::Debug for DecryptKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print key material.
        f.debug_struct("DecryptKey")
            .field("len", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

// SAFETY: the key bytes and the struct pointing at them are written once in
// `DecryptKey::new` and never touched again from Rust until they are wiped in `drop`,
// which needs ownership. The raw pointer inside only ever points into `bytes`.
unsafe impl Send for DecryptKey {}
unsafe impl Sync for DecryptKey {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::slice;

    #[test]
    fn decrypt_key_rejects_empty_key() {
        assert!(DecryptKey::new(&[]).is_err());
    }

    #[test]
    fn decrypt_key_owns_a_copy_and_points_at_it() {
        let mut caller = vec![1u8, 2, 3, 4, 5];
        let key = DecryptKey::new(&caller).unwrap();
        // The caller's buffer can change or go away without touching the key.
        caller.iter_mut().for_each(|b| *b = 0);
        drop(caller);

        assert_eq!(key.mem.key_size, 5);
        assert_eq!(key.mem.key_data as *const u8, key.bytes.as_ptr());
        assert_eq!(&*key.bytes, &[1, 2, 3, 4, 5]);

        // Moving the owner keeps the heap buffers, so the pointer stays valid.
        let key = std::hint::black_box(key);
        let data = unsafe {
            slice::from_raw_parts(key.mem.key_data as *const u8, key.mem.key_size as usize)
        };
        assert_eq!(data, &[1, 2, 3, 4, 5]);
    }

    #[test]
    fn decrypt_key_debug_hides_key_bytes() {
        let key = DecryptKey::new(&[0xAB; 8]).unwrap();
        let shown = format!("{:?}", key);
        assert!(shown.contains("len: 8"));
        assert!(!shown.contains("171"));
    }
}

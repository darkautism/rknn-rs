//! Tensor memory allocated by the runtime.

use crate::context::Context;
use crate::error::Error;
use crate::rkerr;
use crate::rknn_sys;
use crate::tensor::RknnMemSyncMode;
use bytemuck::Pod;
use std::{marker::PhantomData, ptr, ptr::NonNull, slice, sync::Arc};

/// Memory allocated by the RKNN runtime (`rknn_create_mem`), released when dropped.
///
/// New memory is zero-filled, so its bytes are always initialised. The memory keeps its
/// context alive, and the lifetime ties it to the [`crate::prelude::Rknn`] it came from so
/// it stays on that `Rknn`'s thread:
///
/// ```compile_fail
/// # fn f(rknn: &rknn_rs::prelude::Rknn) -> Result<(), rknn_rs::prelude::Error> {
/// let mem = rknn.create_mem(16)?;
/// std::thread::spawn(move || drop(mem)); // error: not `Send`
/// # Ok(()) }
/// ```
pub struct RknnTensorMemory<'a> {
    ctx: Arc<Context>,
    raw: NonNull<rknn_sys::rknn_tensor_mem>,
    _owner: PhantomData<&'a ()>,
}

impl RknnTensorMemory<'_> {
    /// Allocates `size` bytes. `alloc_flags` of `None` uses `rknn_create_mem`, `Some` uses
    /// `rknn_create_mem2` with those `RknnMemAllocFlags`.
    pub(crate) fn alloc(
        ctx: &Arc<Context>,
        size: u64,
        alloc_flags: Option<u64>,
    ) -> Result<Self, Error> {
        let raw = match alloc_flags {
            None => {
                let size = u32::try_from(size).map_err(|_| {
                    Error(format!("{} bytes is too large for rknn_create_mem.", size))
                })?;
                // SAFETY: plain allocation call on a live context.
                unsafe { rknn_sys::rknn_create_mem(ctx.handle, size) }
            }
            // SAFETY: plain allocation call on a live context.
            Some(flags) => unsafe { rknn_sys::rknn_create_mem2(ctx.handle, size, flags) },
        };
        let raw = NonNull::new(raw).ok_or_else(|| Error("rknn_create_mem failed.".to_string()))?;
        let mem = RknnTensorMemory {
            ctx: ctx.clone(),
            raw,
            _owner: PhantomData,
        };
        // Make sure safe code never reads uninitialised bytes.
        let len = mem.raw_ref().size as usize;
        let ptr = mem.raw_ref().virt_addr;
        if len > 0 {
            if ptr.is_null() {
                return Err(Error(
                    "rknn_create_mem returned memory without a CPU address.".to_string(),
                ));
            }
            // SAFETY: the runtime mapped `size` bytes at `virt_addr` for this memory.
            unsafe { ptr::write_bytes(ptr as *mut u8, 0, len) };
        }
        if (len as u64) < size {
            return Err(Error(format!(
                "rknn_create_mem returned {} bytes, {} were asked for.",
                len, size
            )));
        }
        Ok(mem)
    }

    /// Re-labels the lifetime. Only for memory that the owning type keeps private.
    pub(crate) fn into_static(self) -> RknnTensorMemory<'static> {
        let this = std::mem::ManuallyDrop::new(self);
        RknnTensorMemory {
            // SAFETY: read out of a `ManuallyDrop`, so the `Arc` is moved, not duplicated.
            ctx: unsafe { ptr::read(&this.ctx) },
            raw: this.raw,
            _owner: PhantomData,
        }
    }

    pub(crate) fn raw_ptr(&self) -> *mut rknn_sys::rknn_tensor_mem {
        self.raw.as_ptr()
    }

    fn raw_ref(&self) -> &rknn_sys::rknn_tensor_mem {
        // SAFETY: `raw` points at the runtime's descriptor, which lives until `Drop`. The
        // runtime never changes it after allocation.
        unsafe { self.raw.as_ref() }
    }

    fn bytes_ptr(&self) -> Result<(*mut u8, usize), Error> {
        let raw = self.raw_ref();
        let size = raw.size as usize;
        if size == 0 {
            return Ok((NonNull::<u8>::dangling().as_ptr(), 0));
        }
        if raw.virt_addr.is_null() {
            return Err(Error("Tensor memory points to a null buffer.".to_string()));
        }
        Ok((raw.virt_addr as *mut u8, size))
    }

    /// Size in bytes.
    pub fn size(&self) -> Result<u32, Error> {
        Ok(self.raw_ref().size)
    }

    /// DMA-BUF file descriptor of this memory. It stays owned by the runtime.
    pub fn fd(&self) -> Result<i32, Error> {
        Ok(self.raw_ref().fd)
    }

    pub fn as_bytes(&self) -> Result<&[u8], Error> {
        let (ptr, size) = self.bytes_ptr()?;
        // SAFETY: `size` initialised bytes (zeroed at allocation) live at `ptr` until
        // `Drop`. The NPU only writes them during a run, which needs `&mut` on the owner,
        // so no run can happen while this shared borrow lives.
        Ok(unsafe { slice::from_raw_parts(ptr as *const u8, size) })
    }

    pub fn as_bytes_mut(&mut self) -> Result<&mut [u8], Error> {
        let (ptr, size) = self.bytes_ptr()?;
        // SAFETY: as in `as_bytes`, and `&mut self` makes this the only borrow.
        Ok(unsafe { slice::from_raw_parts_mut(ptr, size) })
    }

    pub fn as_slice<T: Pod>(&self) -> Result<&[T], Error> {
        bytemuck::try_cast_slice(self.as_bytes()?).map_err(|e| {
            Error(format!(
                "Tensor memory cannot be viewed as {}: {:?}",
                std::any::type_name::<T>(),
                e
            ))
        })
    }

    pub fn as_mut_slice<T: Pod>(&mut self) -> Result<&mut [T], Error> {
        bytemuck::try_cast_slice_mut(self.as_bytes_mut()?).map_err(|e| {
            Error(format!(
                "Tensor memory cannot be viewed as mutable {}: {:?}",
                std::any::type_name::<T>(),
                e
            ))
        })
    }

    /// Copies `data` to the start of the memory.
    pub fn write_slice<T: Pod>(&mut self, data: &[T]) -> Result<(), Error> {
        let src: &[u8] = bytemuck::cast_slice(data);
        let dst = self.as_bytes_mut()?;
        if src.len() > dst.len() {
            return Err(Error(format!(
                "Input data is too large: {} bytes > {} bytes",
                src.len(),
                dst.len()
            )));
        }
        dst[..src.len()].copy_from_slice(src);
        Ok(())
    }

    /// Flushes or invalidates the CPU cache for this memory (`rknn_mem_sync`).
    ///
    /// Takes `&mut self` because syncing from the device can change the bytes, so no
    /// slice of this memory may be alive meanwhile.
    pub fn sync(&mut self, mode: RknnMemSyncMode) -> Result<(), Error> {
        // SAFETY: memory and context are alive, and `&mut self` means no slice is.
        let result = unsafe {
            rknn_sys::rknn_mem_sync(
                self.ctx.handle,
                self.raw.as_ptr(),
                mode as rknn_sys::rknn_mem_sync_mode,
            )
        };
        if result != 0 {
            return rkerr!("rknn_mem_sync failed.", result);
        }
        Ok(())
    }
}

impl Drop for RknnTensorMemory<'_> {
    fn drop(&mut self) {
        // SAFETY: created for this context, released exactly once, and the `Arc` keeps the
        // context alive until after this call.
        unsafe { rknn_sys::rknn_destroy_mem(self.ctx.handle, self.raw.as_ptr()) };
    }
}

impl std::fmt::Debug for RknnTensorMemory<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let raw = self.raw_ref();
        f.debug_struct("RknnTensorMemory")
            .field("size", &raw.size)
            .field("fd", &raw.fd)
            .finish_non_exhaustive()
    }
}

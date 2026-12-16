//! Loading a model and running inference.

use crate::context::{Context, ContextKind, DecryptKey};
use crate::error::Error;
use crate::memory::RknnTensorMemory;
use crate::rkerr;
use crate::rknn_sys;
use crate::tensor::*;
use bytemuck::Pod;
use std::{
    cell::Cell,
    collections::HashSet,
    ffi::CString,
    marker::PhantomData,
    mem,
    os::raw::c_void,
    path::Path,
    ptr::{self, null_mut},
    slice,
    sync::Arc,
    time::Duration,
};

/// Scheduling priority of a context (`RKNN_FLAG_PRIOR_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RknnPriority {
    #[default]
    High,
    Medium,
    Low,
}

/// Who allocates the model's weight and internal memory.
///
/// The memory is allocated by this crate with the given [`RknnMemAllocFlags`] right after
/// the model loads, handed to the runtime, and released with the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RknnOutsideMem {
    /// `RKNN_FLAG_INTERNAL_ALLOC_OUTSIDE`: internal (intermediate tensor) memory.
    Internal { alloc_flags: u64 },
    /// `RKNN_FLAG_MEM_ALLOC_OUTSIDE`: weights, internal memory, and also every input and
    /// output. In this mode `inputs_set` / `outputs_get` are not available, and every input
    /// and output must be bound with [`Rknn::set_io_mem`] (or `bind_*_mem`) before
    /// [`Rknn::run`].
    WeightsAndInternal {
        weight_flags: u64,
        internal_flags: u64,
    },
}

/// Options for loading a model: every `rknn_init` flag and extension this crate can offer
/// safely.
///
/// ```no_run
/// use rknn_rs::prelude::*;
/// let mut rknn = RknnOptions::new()
///     .priority(RknnPriority::Medium)
///     .collect_perf(true)
///     .load("model.rknn")?;
/// rknn.run()?;
/// println!("{}", rknn.perf_detail()?);
/// # Ok::<(), Error>(())
/// ```
#[derive(Debug, Default)]
pub struct RknnOptions<'a> {
    priority: RknnPriority,
    collect_perf: bool,
    model_info_only: bool,
    gpu_fallback: bool,
    enable_sram: bool,
    share_sram: bool,
    disable_proc_high_priority: bool,
    skip_input_cache_flush: bool,
    skip_output_cache_flush: bool,
    outside_mem: Option<RknnOutsideMem>,
    key: Option<Result<DecryptKey, String>>,
    share_weights_with: Option<&'a Rknn>,
}

impl<'a> RknnOptions<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn priority(mut self, priority: RknnPriority) -> Self {
        self.priority = priority;
        self
    }

    /// `RKNN_FLAG_COLLECT_PERF_MASK`: record per-layer timing for [`Rknn::perf_detail`].
    pub fn collect_perf(mut self, on: bool) -> Self {
        self.collect_perf = on;
        self
    }

    /// `RKNN_FLAG_COLLECT_MODEL_INFO_ONLY`: load only enough to query the model (for example
    /// [`Rknn::mem_size`]); such a context cannot run.
    pub fn model_info_only(mut self, on: bool) -> Self {
        self.model_info_only = on;
        self
    }

    /// `RKNN_FLAG_EXECUTE_FALLBACK_PRIOR_DEVICE_GPU`: run unsupported layers on the GPU.
    pub fn gpu_fallback(mut self, on: bool) -> Self {
        self.gpu_fallback = on;
        self
    }

    /// `RKNN_FLAG_ENABLE_SRAM`: let the runtime place internal memory in SRAM.
    pub fn enable_sram(mut self, on: bool) -> Self {
        self.enable_sram = on;
        self
    }

    /// `RKNN_FLAG_SHARE_SRAM`: share SRAM with other contexts.
    pub fn share_sram(mut self, on: bool) -> Self {
        self.share_sram = on;
        self
    }

    /// `RKNN_FLAG_DISABLE_PROC_HIGH_PRIORITY`.
    pub fn disable_proc_high_priority(mut self, on: bool) -> Self {
        self.disable_proc_high_priority = on;
        self
    }

    /// `RKNN_FLAG_DISABLE_FLUSH_INPUT_MEM_CACHE`: the runtime no longer flushes bound input
    /// memory; call [`RknnIoMem::sync`] with `ToDevice` after writing it.
    pub fn skip_input_cache_flush(mut self, on: bool) -> Self {
        self.skip_input_cache_flush = on;
        self
    }

    /// `RKNN_FLAG_DISABLE_FLUSH_OUTPUT_MEM_CACHE`: the runtime no longer invalidates bound
    /// output memory; call [`RknnIoMem::sync`] with `FromDevice` before reading it.
    pub fn skip_output_cache_flush(mut self, on: bool) -> Self {
        self.skip_output_cache_flush = on;
        self
    }

    /// Allocate weight and/or internal memory in this crate instead of in the runtime.
    pub fn outside_mem(mut self, outside: RknnOutsideMem) -> Self {
        self.outside_mem = Some(outside);
        self
    }

    /// Key for a model encrypted with RKNN Toolkit 2.5.0 or newer. The key is copied, kept
    /// for as long as the model is loaded, and wiped from memory afterwards.
    pub fn decrypt_key(mut self, key: &[u8]) -> Self {
        self.key = Some(DecryptKey::new(key).map_err(|e| e.0));
        self
    }

    /// `RKNN_FLAG_SHARE_WEIGHT_MEM`: reuse the weights already loaded by `other` (same
    /// model). `other` is kept alive for as long as the new model exists.
    pub fn share_weights_with(mut self, other: &'a Rknn) -> Self {
        self.share_weights_with = Some(other);
        self
    }

    fn flags(&self) -> u32 {
        let mut flags = match self.priority {
            RknnPriority::High => rknn_sys::RKNN_FLAG_PRIOR_HIGH,
            RknnPriority::Medium => rknn_sys::RKNN_FLAG_PRIOR_MEDIUM,
            RknnPriority::Low => rknn_sys::RKNN_FLAG_PRIOR_LOW,
        };
        let mut set = |on: bool, flag: u32| {
            if on {
                flags |= flag;
            }
        };
        set(self.collect_perf, rknn_sys::RKNN_FLAG_COLLECT_PERF_MASK);
        set(
            self.model_info_only,
            rknn_sys::RKNN_FLAG_COLLECT_MODEL_INFO_ONLY,
        );
        set(
            self.gpu_fallback,
            rknn_sys::RKNN_FLAG_EXECUTE_FALLBACK_PRIOR_DEVICE_GPU,
        );
        set(self.enable_sram, rknn_sys::RKNN_FLAG_ENABLE_SRAM);
        set(self.share_sram, rknn_sys::RKNN_FLAG_SHARE_SRAM);
        set(
            self.disable_proc_high_priority,
            rknn_sys::RKNN_FLAG_DISABLE_PROC_HIGH_PRIORITY,
        );
        set(
            self.skip_input_cache_flush,
            rknn_sys::RKNN_FLAG_DISABLE_FLUSH_INPUT_MEM_CACHE,
        );
        set(
            self.skip_output_cache_flush,
            rknn_sys::RKNN_FLAG_DISABLE_FLUSH_OUTPUT_MEM_CACHE,
        );
        set(
            self.share_weights_with.is_some(),
            rknn_sys::RKNN_FLAG_SHARE_WEIGHT_MEM,
        );
        match self.outside_mem {
            Some(RknnOutsideMem::Internal { .. }) => {
                flags |= rknn_sys::RKNN_FLAG_INTERNAL_ALLOC_OUTSIDE
            }
            Some(RknnOutsideMem::WeightsAndInternal { .. }) => {
                flags |= rknn_sys::RKNN_FLAG_MEM_ALLOC_OUTSIDE
            }
            None => {}
        }
        flags
    }

    /// Loads a model from a file.
    pub fn load<P: AsRef<Path>>(self, model_path: P) -> Result<Rknn, Error> {
        let path_str = model_path.as_ref().to_string_lossy();
        let path_cstr = CString::new(path_str.as_ref())
            .map_err(|e| Error(format!("Invalid model path: {}", e)))?;
        let mut path_bytes = path_cstr.into_bytes_with_nul();
        // Size 0 tells the runtime that `model` is a NUL-terminated path.
        self.init(path_bytes.as_mut_ptr() as *mut c_void, 0)
    }

    /// Loads a model from memory. The runtime copies the model, so the buffer is dropped
    /// once loading finishes.
    pub fn load_bytes(self, model: impl Into<Vec<u8>>) -> Result<Rknn, Error> {
        let mut model = model.into();
        if model.is_empty() {
            return Err(Error("Model data is empty.".to_string()));
        }
        let size = u32::try_from(model.len())
            .map_err(|_| Error("Model data is larger than 4 GiB.".to_string()))?;
        self.init(model.as_mut_ptr() as *mut c_void, size)
    }

    fn init(self, model: *mut c_void, size: u32) -> Result<Rknn, Error> {
        let flags = self.flags();
        let key = match self.key {
            Some(Ok(key)) => Some(key),
            Some(Err(msg)) => return Err(Error(msg)),
            None => None,
        };
        let parent = self.share_weights_with.map(|other| other.ctx.clone());

        // SAFETY: zero is a valid value for every field of this plain C struct
        // (integers, a null pointer and a byte array).
        let mut extend: rknn_sys::rknn_init_extend = unsafe { mem::zeroed() };
        let mut use_extend = false;
        if let Some(parent) = &parent {
            extend.ctx = parent.handle;
            use_extend = true;
        }
        let mut key = key;
        if let Some(key) = key.as_mut() {
            extend.user_key = &mut *key.mem as *mut rknn_sys::rknn_decrypt_key_mem;
            use_extend = true;
        }
        let extend_ptr = if use_extend {
            &mut extend as *mut rknn_sys::rknn_init_extend
        } else {
            null_mut()
        };

        let mut handle: rknn_sys::rknn_context = 0;
        // SAFETY: `model` points at `size` bytes (or a NUL-terminated path when `size` is
        // 0) that stay alive and unused elsewhere for this call. `extend` and the key it
        // points at outlive the call, and the key is then kept with the context. The
        // parent context is borrowed for the call (`share_weights_with` holds `&Rknn`), so
        // nothing else uses it meanwhile, and its `Arc` is kept by the new context.
        let result = unsafe { rknn_sys::rknn_init(&mut handle, model, size, flags, extend_ptr) };
        if result != 0 {
            let msg = match result {
                rknn_sys::RKNN_ERR_KEY_INVALID => {
                    "rknn_init failed: the decryption key envelope is invalid."
                }
                rknn_sys::RKNN_ERR_DECRYPT_FAILED => {
                    "rknn_init failed: model or key decryption failed."
                }
                rknn_sys::RKNN_ERR_SOC_BIND_FAILED => {
                    "rknn_init failed: the model is bound to a different SoC."
                }
                _ => "rknn_init failed.",
            };
            return rkerr!(msg, result);
        }

        let mut ctx = Context::new(handle, ContextKind::Model, parent, key);
        if let Some(outside) = self.outside_mem {
            let sizes = query_mem_size(handle)?;
            if let RknnOutsideMem::WeightsAndInternal { weight_flags, .. } = outside {
                ctx.give_runtime_mem(
                    sizes.total_weight_size as u64,
                    weight_flags,
                    "weight",
                    rknn_sys::rknn_set_weight_mem,
                )?;
            }
            let internal_flags = match outside {
                RknnOutsideMem::Internal { alloc_flags } => alloc_flags,
                RknnOutsideMem::WeightsAndInternal { internal_flags, .. } => internal_flags,
            };
            ctx.give_runtime_mem(
                sizes.total_internal_size as u64,
                internal_flags,
                "internal",
                rknn_sys::rknn_set_internal_mem,
            )?;
        }
        Rknn::from_context(Arc::new(ctx), self.outside_mem)
    }
}

/// Weight and internal memory sizes (`RKNN_QUERY_MEM_SIZE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RknnMemSize {
    pub total_weight_size: u32,
    pub total_internal_size: u32,
    pub total_dma_allocated_size: u64,
    pub total_sram_size: u32,
    pub free_sram_size: u32,
}

fn query_mem_size(handle: rknn_sys::rknn_context) -> Result<RknnMemSize, Error> {
    // SAFETY: plain C struct of integers.
    let mut raw: rknn_sys::rknn_mem_size = unsafe { mem::zeroed() };
    // SAFETY: `raw` is a valid, writable buffer of exactly the size passed.
    let result = unsafe {
        rknn_sys::rknn_query(
            handle,
            rknn_sys::_rknn_query_cmd_RKNN_QUERY_MEM_SIZE,
            &mut raw as *mut _ as *mut c_void,
            mem::size_of::<rknn_sys::rknn_mem_size>() as u32,
        )
    };
    if result != 0 {
        return rkerr!("rknn_query mem_size failed.", result);
    }
    Ok(RknnMemSize {
        total_weight_size: raw.total_weight_size,
        total_internal_size: raw.total_internal_size,
        total_dma_allocated_size: raw.total_dma_allocated_size,
        total_sram_size: raw.total_sram_size,
        free_sram_size: raw.free_sram_size,
    })
}

/// Which tensor attributes to query (`RKNN_QUERY_*_ATTR`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RknnAttrQuery {
    Input,
    Output,
    /// Native (NC1HWC2) layout, used for zero-copy.
    NativeInput,
    NativeOutput,
    /// Native NHWC layout.
    NativeNhwcInput,
    NativeNhwcOutput,
    /// Current shape of a dynamic-shape model.
    CurrentInput,
    CurrentOutput,
    CurrentNativeInput,
    CurrentNativeOutput,
}

impl RknnAttrQuery {
    const ALL: [RknnAttrQuery; 10] = [
        RknnAttrQuery::Input,
        RknnAttrQuery::NativeInput,
        RknnAttrQuery::NativeNhwcInput,
        RknnAttrQuery::CurrentInput,
        RknnAttrQuery::CurrentNativeInput,
        RknnAttrQuery::Output,
        RknnAttrQuery::NativeOutput,
        RknnAttrQuery::NativeNhwcOutput,
        RknnAttrQuery::CurrentOutput,
        RknnAttrQuery::CurrentNativeOutput,
    ];

    /// True for the input queries.
    pub fn is_input(self) -> bool {
        matches!(
            self,
            RknnAttrQuery::Input
                | RknnAttrQuery::NativeInput
                | RknnAttrQuery::NativeNhwcInput
                | RknnAttrQuery::CurrentInput
                | RknnAttrQuery::CurrentNativeInput
        )
    }

    fn cmd(self) -> rknn_sys::rknn_query_cmd {
        match self {
            RknnAttrQuery::Input => rknn_sys::_rknn_query_cmd_RKNN_QUERY_INPUT_ATTR,
            RknnAttrQuery::Output => rknn_sys::_rknn_query_cmd_RKNN_QUERY_OUTPUT_ATTR,
            RknnAttrQuery::NativeInput => rknn_sys::_rknn_query_cmd_RKNN_QUERY_NATIVE_INPUT_ATTR,
            RknnAttrQuery::NativeOutput => rknn_sys::_rknn_query_cmd_RKNN_QUERY_NATIVE_OUTPUT_ATTR,
            RknnAttrQuery::NativeNhwcInput => {
                rknn_sys::_rknn_query_cmd_RKNN_QUERY_NATIVE_NHWC_INPUT_ATTR
            }
            RknnAttrQuery::NativeNhwcOutput => {
                rknn_sys::_rknn_query_cmd_RKNN_QUERY_NATIVE_NHWC_OUTPUT_ATTR
            }
            RknnAttrQuery::CurrentInput => rknn_sys::_rknn_query_cmd_RKNN_QUERY_CURRENT_INPUT_ATTR,
            RknnAttrQuery::CurrentOutput => {
                rknn_sys::_rknn_query_cmd_RKNN_QUERY_CURRENT_OUTPUT_ATTR
            }
            RknnAttrQuery::CurrentNativeInput => {
                rknn_sys::_rknn_query_cmd_RKNN_QUERY_CURRENT_NATIVE_INPUT_ATTR
            }
            RknnAttrQuery::CurrentNativeOutput => {
                rknn_sys::_rknn_query_cmd_RKNN_QUERY_CURRENT_NATIVE_OUTPUT_ATTR
            }
        }
    }
}

/// Input shapes a dynamic-shape model accepts (`RKNN_QUERY_INPUT_DYNAMIC_RANGE`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RknnInputRange {
    pub index: u32,
    pub name: String,
    pub fmt: RknnTensorFormat,
    /// Every accepted shape, each with `n_dims` entries.
    pub shapes: Vec<Vec<u32>>,
}

/// A loaded model.
///
/// Everything that changes what the runtime reads or writes (`input_set`, `run`,
/// `outputs_get`, binding memory, setting shapes or cores) takes `&mut self`. Output
/// slices and bound memory borrow the model, so they can never be read while a run
/// writes them. `Rknn` is `Send` but not `Sync`: one context is never used from two
/// threads at once. For parallel inference, use [`Rknn::duplicate`] and move each copy to
/// its own thread.
///
/// Outputs cannot be kept across a run:
///
/// ```compile_fail
/// # fn f(mut rknn: rknn_rs::prelude::Rknn) -> Result<(), rknn_rs::prelude::Error> {
/// let out = rknn.outputs_get::<f32>()?;
/// rknn.run()?; // error: `rknn` is still borrowed by `out`
/// println!("{}", out[0]);
/// # Ok(()) }
/// ```
///
/// Bound memory cannot be touched while a run uses it:
///
/// ```compile_fail
/// # fn f(mut rknn: rknn_rs::prelude::Rknn) -> Result<(), rknn_rs::prelude::Error> {
/// let id = rknn.bind_input_mem(0)?;
/// let mut input = rknn.io_mem(id)?;
/// rknn.run()?; // error: `rknn` is still borrowed by `input`
/// input.write_slice(&[0u8; 4])?;
/// # Ok(()) }
/// ```
///
/// And a model cannot be shared between threads:
///
/// ```compile_fail
/// fn needs_sync<T: Sync>() {}
/// needs_sync::<rknn_rs::prelude::Rknn>();
/// ```
#[derive(Debug)]
pub struct Rknn {
    io_mems: BoundIoMems,
    /// Effective input attributes: the current shape for dynamic models, otherwise the
    /// model's input attributes. Refreshed by `set_input_shapes`.
    inputs: Vec<RknnTensorAttr>,
    n_output: u32,
    /// Inputs and outputs that have memory bound (`true` = output).
    bound: HashSet<(bool, u32)>,
    outside_mem: Option<RknnOutsideMem>,
    ctx: Arc<Context>,
    _not_sync: PhantomData<Cell<()>>,
}

/// Memory bound with `rknn_set_io_mem`, owned by the `Rknn` that uses it.
#[derive(Debug, Default)]
struct BoundIoMems(Vec<RknnTensorMemory<'static>>);

// SAFETY: these buffers are reached only through `Rknn::io_mem`, which needs `&mut Rknn`,
// and are released when the `Rknn` drops. They travel together with the one `Rknn` (which
// is not `Sync`), so runtime calls on them never overlap with calls on that context from
// another thread.
unsafe impl Send for BoundIoMems {}

/// Id of memory bound with [`Rknn::set_io_mem`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RknnIoMemId(usize);

/// Bound input or output memory, borrowed from its [`Rknn`] (so no run can happen while it
/// is alive).
#[derive(Debug)]
pub struct RknnIoMem<'a> {
    mem: &'a mut RknnTensorMemory<'static>,
}

impl RknnIoMem<'_> {
    pub fn size(&self) -> Result<u32, Error> {
        self.mem.size()
    }

    pub fn fd(&self) -> Result<i32, Error> {
        self.mem.fd()
    }

    pub fn as_bytes(&self) -> Result<&[u8], Error> {
        self.mem.as_bytes()
    }

    pub fn as_slice<T: Pod>(&self) -> Result<&[T], Error> {
        self.mem.as_slice()
    }

    pub fn as_bytes_mut(&mut self) -> Result<&mut [u8], Error> {
        self.mem.as_bytes_mut()
    }

    pub fn as_mut_slice<T: Pod>(&mut self) -> Result<&mut [T], Error> {
        self.mem.as_mut_slice()
    }

    pub fn write_slice<T: Pod>(&mut self, data: &[T]) -> Result<(), Error> {
        self.mem.write_slice(data)
    }

    /// `rknn_mem_sync` for this memory.
    pub fn sync(&mut self, mode: RknnMemSyncMode) -> Result<(), Error> {
        self.mem.sync(mode)
    }
}

/// Outputs returned by `rknn_outputs_get`, released with `rknn_outputs_release` on drop.
struct RawOutputs {
    handle: rknn_sys::rknn_context,
    raws: Vec<rknn_sys::rknn_output>,
}

impl RawOutputs {
    fn bytes(&self, index: usize) -> Result<&[u8], Error> {
        let raw = self.raws.get(index).ok_or_else(|| {
            Error(format!(
                "Output index {} out of range (model has {} outputs)",
                index,
                self.raws.len()
            ))
        })?;
        let size = raw.size as usize;
        if size == 0 {
            return Ok(&[]);
        }
        if raw.buf.is_null() {
            return Err(Error(format!(
                "rknn_outputs_get returned a null buffer for output {}",
                index
            )));
        }
        // SAFETY: the runtime allocated `size` bytes at `buf` (`is_prealloc` is 0) and keeps
        // them until `rknn_outputs_release` in `Drop`; the returned borrow cannot outlive
        // `self`.
        Ok(unsafe { slice::from_raw_parts(raw.buf as *const u8, size) })
    }
}

impl Drop for RawOutputs {
    fn drop(&mut self) {
        // SAFETY: these outputs came from `rknn_outputs_get` on this context, which is
        // still alive (the owner holds `&mut Rknn`), and are released exactly once.
        unsafe {
            rknn_sys::rknn_outputs_release(
                self.handle,
                self.raws.len() as u32,
                self.raws.as_mut_ptr(),
            );
        }
    }
}

fn cast_output<T: Pod>(bytes: &[u8], index: usize) -> Result<&[T], Error> {
    bytemuck::try_cast_slice(bytes).map_err(|e| {
        Error(format!(
            "Output {} ({} bytes) cannot be viewed as {}: {:?}",
            index,
            bytes.len(),
            std::any::type_name::<T>(),
            e
        ))
    })
}

/// One output of a run. Derefs to `[T]`.
pub struct RknnOutput<'a, T> {
    memory: &'a [T],
    _raw: RawOutputs,
    _rknn: PhantomData<&'a mut Rknn>,
}

impl<T> std::ops::Deref for RknnOutput<'_, T> {
    type Target = [T];
    fn deref(&self) -> &Self::Target {
        self.memory
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for RknnOutput<'_, T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RknnOutput")
            .field("memory", &self.memory)
            .finish()
    }
}

/// All outputs of a run, borrowed from the [`Rknn`] until dropped.
pub struct RknnOutputs<'a> {
    raw: RawOutputs,
    _rknn: PhantomData<&'a mut Rknn>,
}

impl RknnOutputs<'_> {
    pub fn len(&self) -> usize {
        self.raw.raws.len()
    }

    pub fn is_empty(&self) -> bool {
        self.raw.raws.is_empty()
    }

    /// Bytes of output `index`.
    pub fn bytes(&self, index: usize) -> Result<&[u8], Error> {
        self.raw.bytes(index)
    }

    /// Output `index` as `T` (`f32` when loaded with `want_float`). Fails if the size or
    /// alignment does not fit `T`.
    pub fn get<T: Pod>(&self, index: usize) -> Result<&[T], Error> {
        cast_output(self.raw.bytes(index)?, index)
    }

    /// Owned copy of output `index`; works for any size or alignment that `T` divides.
    pub fn to_vec<T: Pod>(&self, index: usize) -> Result<Vec<T>, Error> {
        let bytes = self.raw.bytes(index)?;
        let elem = mem::size_of::<T>();
        if elem == 0 || bytes.len() % elem != 0 {
            return Err(Error(format!(
                "Output {} ({} bytes) is not a whole number of {}",
                index,
                bytes.len(),
                std::any::type_name::<T>()
            )));
        }
        Ok(bytes
            .chunks_exact(elem)
            .map(bytemuck::pod_read_unaligned)
            .collect())
    }
}

impl std::fmt::Debug for RknnOutputs<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RknnOutputs")
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

/// Smallest size that holds a tensor laid out as `attr`, with elements of `bits`.
fn tensor_bytes(attr: &RknnTensorAttr, bits: u64) -> Option<u64> {
    let own_bits = attr.type_.bits()?;
    let dense = attr.type_.bytes_for(attr.n_elems as u64)?;
    let biggest = dense
        .max(attr.size as u64)
        .max(attr.size_with_stride as u64);
    // Scale to the wider element type, rounding up.
    let wide = bits.max(own_bits);
    biggest.checked_mul(wide).map(|b| b.div_ceil(own_bits))
}

/// Bytes to allocate for memory bound with `attr`, given the model's own attributes for that
/// tensor. `None` if `attr`'s layout matches none of them.
fn io_mem_alloc_size(attr: &RknnTensorAttr, model_attrs: &[RknnTensorAttr]) -> Option<u64> {
    let bits = attr.type_.bits()?;
    let mut size = tensor_bytes(attr, bits)?;
    let mut matched = false;
    for m in model_attrs.iter().filter(|m| m.same_layout(attr)) {
        matched = true;
        size = size.max(tensor_bytes(m, bits)?);
    }
    matched.then_some(size)
}

/// Bytes `rknn_inputs_set` will read for an input laid out as `attr` (`pass_through`
/// taken from the call, not from `attr`).
fn input_bytes_needed(
    attr: &RknnTensorAttr,
    native: Option<&RknnTensorAttr>,
    pass_through: bool,
    type_: RknnTensorType,
) -> Option<u64> {
    if pass_through {
        let mut need = (attr.size as u64).max(attr.size_with_stride as u64);
        if let Some(native) = native {
            need = need
                .max(native.size as u64)
                .max(native.size_with_stride as u64);
        }
        Some(need)
    } else {
        type_.bytes_for(attr.n_elems as u64)
    }
}

impl Rknn {
    /// Loads a model file. Same as `RknnOptions::new().load(model_path)`.
    pub fn new<P: AsRef<Path>>(model_path: P) -> Result<Self, Error> {
        RknnOptions::new().load(model_path)
    }

    #[deprecated(since = "0.2.4", note = "use Rknn::new() instead")]
    pub fn rknn_init<P: AsRef<Path>>(model_path: P) -> Result<Self, Error> {
        Self::new(model_path)
    }

    /// Loads a model encrypted with RKNN Toolkit 2.5.0 or newer.
    ///
    /// Needs a librknnrt from RKNN Toolkit 2.5.0 or newer; older runtimes cannot load
    /// encrypted models.
    pub fn new_encrypted<P: AsRef<Path>>(model_path: P, key: &[u8]) -> Result<Self, Error> {
        RknnOptions::new().decrypt_key(key).load(model_path)
    }

    /// Loads a model from memory.
    pub fn from_bytes(model: impl Into<Vec<u8>>) -> Result<Self, Error> {
        RknnOptions::new().load_bytes(model)
    }

    fn from_context(ctx: Arc<Context>, outside_mem: Option<RknnOutsideMem>) -> Result<Self, Error> {
        let mut rknn = Rknn {
            io_mems: BoundIoMems::default(),
            inputs: Vec::new(),
            n_output: 0,
            bound: HashSet::new(),
            outside_mem,
            ctx,
            _not_sync: PhantomData,
        };
        let io = rknn.io_num()?;
        rknn.n_output = io.n_output;
        rknn.refresh_inputs(io.n_input)?;
        Ok(rknn)
    }

    fn refresh_inputs(&mut self, n_input: u32) -> Result<(), Error> {
        let mut inputs = Vec::with_capacity(n_input as usize);
        for i in 0..n_input {
            let attr = match self.tensor_attr(RknnAttrQuery::CurrentInput, i) {
                Ok(attr) if attr.n_elems > 0 => attr,
                _ => self.tensor_attr(RknnAttrQuery::Input, i)?,
            };
            inputs.push(attr);
        }
        self.inputs = inputs;
        Ok(())
    }

    fn handle(&self) -> rknn_sys::rknn_context {
        self.ctx.handle
    }

    /// A second context for the same model that shares its weights
    /// (`rknn_dup_context`). Move it to another thread to run inference in parallel.
    pub fn duplicate(&mut self) -> Result<Rknn, Error> {
        if self.outside_mem.is_some() {
            return Err(Error(
                "duplicate is not available for models loaded with outside memory.".to_string(),
            ));
        }
        let mut handle_in = self.handle();
        let mut handle_out: rknn_sys::rknn_context = 0;
        // SAFETY: `&mut self` means nothing else uses this context during the call, and the
        // new context keeps an `Arc` to this one, so it is destroyed first.
        let result = unsafe { rknn_sys::rknn_dup_context(&mut handle_in, &mut handle_out) };
        if result != 0 {
            return rkerr!("rknn_dup_context failed.", result);
        }
        let ctx = Context::new(handle_out, ContextKind::Model, Some(self.ctx.clone()), None);
        Rknn::from_context(Arc::new(ctx), None)
    }

    // ---------------------------------------------------------------- inputs

    /// Copies one input into the runtime (`rknn_inputs_set`).
    pub fn input_set<T: Pod>(&mut self, input: &RknnInput<T>) -> Result<(), Error> {
        self.input_set_slice(
            input.index,
            &input.buf,
            input.pass_through,
            input.type_,
            input.fmt,
        )
    }

    /// Copies one input into the runtime (`rknn_inputs_set`).
    ///
    /// `buf` must hold the whole tensor: `n_elems` elements of `type_`, or, with
    /// `pass_through`, the model's own input size.
    pub fn input_set_slice<T: Pod>(
        &mut self,
        index: usize,
        buf: &[T],
        pass_through: bool,
        type_: RknnTensorType,
        fmt: RknnTensorFormat,
    ) -> Result<(), Error> {
        self.inputs_set_batch(&[(index, bytemuck::cast_slice(buf), pass_through, type_, fmt)])
    }

    /// Sets several inputs in one `rknn_inputs_set` call.
    ///
    /// The RKNN 2.3.x runtime may behave incorrectly when inputs are set one by one for
    /// models with several inputs; this sets them together.
    pub fn inputs_set_batch(
        &mut self,
        inputs: &[(usize, &[u8], bool, RknnTensorType, RknnTensorFormat)],
    ) -> Result<(), Error> {
        if matches!(
            self.outside_mem,
            Some(RknnOutsideMem::WeightsAndInternal { .. })
        ) {
            return Err(Error(
                "inputs_set is not available with RknnOutsideMem::WeightsAndInternal; bind input memory instead.".to_string(),
            ));
        }
        let mut c_inputs = Vec::with_capacity(inputs.len());
        for &(index, data, pass_through, type_, fmt) in inputs {
            c_inputs.push(self.checked_input(index, data, pass_through, type_, fmt)?);
        }
        let n = u32::try_from(c_inputs.len())
            .map_err(|_| Error("Too many inputs in one call.".to_string()))?;
        // SAFETY: every entry points at a live slice of at least the size the runtime reads
        // for that input (checked above); the runtime copies the data during the call.
        let result = unsafe { rknn_sys::rknn_inputs_set(self.handle(), n, c_inputs.as_mut_ptr()) };
        if result != 0 {
            return rkerr!("rknn_inputs_set failed.", result);
        }
        Ok(())
    }

    fn checked_input(
        &self,
        index: usize,
        data: &[u8],
        pass_through: bool,
        type_: RknnTensorType,
        fmt: RknnTensorFormat,
    ) -> Result<rknn_sys::rknn_input, Error> {
        let attr = self.inputs.get(index).ok_or_else(|| {
            Error(format!(
                "Input index {} out of range (model has {} inputs)",
                index,
                self.inputs.len()
            ))
        })?;
        if type_ == RknnTensorType::TypeMax || fmt == RknnTensorFormat::FormatMax {
            return Err(Error(format!(
                "Input {}: {:?} / {:?} is not a valid type and format.",
                index, type_, fmt
            )));
        }
        let native = if pass_through && fmt == RknnTensorFormat::NC1HWC2 {
            Some(self.tensor_attr(RknnAttrQuery::NativeInput, index as u32)?)
        } else {
            None
        };
        let need = input_bytes_needed(attr, native.as_ref(), pass_through, type_)
            .ok_or_else(|| Error(format!("Input {}: size overflow.", index)))?;
        if (data.len() as u64) < need {
            return Err(Error(format!(
                "Input {} needs at least {} bytes, got {}.",
                index,
                need,
                data.len()
            )));
        }
        let size = u32::try_from(data.len())
            .map_err(|_| Error(format!("Input {} is larger than 4 GiB.", index)))?;
        Ok(rknn_sys::rknn_input {
            index: index as u32,
            buf: data.as_ptr() as *mut c_void,
            size,
            pass_through: pass_through as u8,
            type_: type_ as _,
            fmt: fmt as _,
        })
    }

    /// Sets the input shapes of a dynamic-shape model (`rknn_set_input_shapes`), one shape
    /// per input. Each must be one of [`Rknn::input_dynamic_range`]'s shapes.
    ///
    /// Not available once memory is bound, because the bound buffers were sized for the
    /// earlier shapes. Set shapes first, then bind.
    pub fn set_input_shapes<I, S>(&mut self, shapes: I) -> Result<(), Error>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<[u32]>,
    {
        if !self.io_mems.0.is_empty() {
            return Err(Error(
                "set_input_shapes is not available after memory has been bound.".to_string(),
            ));
        }
        let n_input = self.inputs.len();
        let mut raws = Vec::with_capacity(n_input);
        for (i, shape) in shapes.into_iter().enumerate() {
            let shape = shape.as_ref();
            let base = self.tensor_attr(RknnAttrQuery::Input, i as u32)?;
            // SAFETY: plain C struct of integers and byte arrays.
            let mut raw: rknn_sys::rknn_tensor_attr = unsafe { mem::zeroed() };
            if shape.is_empty() || shape.len() > raw.dims.len() {
                return Err(Error(format!(
                    "Input {}: a shape needs 1 to {} dimensions, got {}.",
                    i,
                    raw.dims.len(),
                    shape.len()
                )));
            }
            raw.index = i as u32;
            raw.n_dims = shape.len() as u32;
            raw.dims[..shape.len()].copy_from_slice(shape);
            raw.fmt = base.fmt as _;
            raw.type_ = base.type_ as _;
            string_to_c_char_array(&base.name, &mut raw.name);
            raws.push(raw);
        }
        if raws.len() != n_input {
            return Err(Error(format!(
                "set_input_shapes needs one shape per input: {} inputs, {} shapes.",
                n_input,
                raws.len()
            )));
        }
        // SAFETY: `raws` holds `n_input` valid attributes for the duration of the call.
        let result = unsafe {
            rknn_sys::rknn_set_input_shapes(self.handle(), n_input as u32, raws.as_mut_ptr())
        };
        if result != 0 {
            return rkerr!("rknn_set_input_shapes failed.", result);
        }
        self.refresh_inputs(n_input as u32)
    }

    // ---------------------------------------------------------------- run / outputs

    /// Runs inference (`rknn_run`).
    pub fn run(&mut self) -> Result<(), Error> {
        if matches!(
            self.outside_mem,
            Some(RknnOutsideMem::WeightsAndInternal { .. })
        ) {
            let missing = (0..self.inputs.len() as u32)
                .map(|i| (false, i))
                .chain((0..self.n_output).map(|i| (true, i)))
                .find(|key| !self.bound.contains(key));
            if let Some((is_output, i)) = missing {
                return Err(Error(format!(
                    "{} {} has no bound memory; with RknnOutsideMem::WeightsAndInternal every input and output must be bound before run.",
                    if is_output { "Output" } else { "Input" },
                    i
                )));
            }
        }
        // SAFETY: `&mut self` means no output or bound-memory borrow is alive, so the
        // runtime may write every buffer it owns.
        let result = unsafe { rknn_sys::rknn_run(self.handle(), null_mut()) };
        if result != 0 {
            return rkerr!("rknn_run failed.", result);
        }
        Ok(())
    }

    fn fetch_outputs(&mut self, want_float: bool) -> Result<RawOutputs, Error> {
        if matches!(
            self.outside_mem,
            Some(RknnOutsideMem::WeightsAndInternal { .. })
        ) {
            return Err(Error(
                "outputs_get is not available with RknnOutsideMem::WeightsAndInternal; read the bound output memory instead.".to_string(),
            ));
        }
        // The RKNN 2.3.x runtime reads every model output regardless of `n_outputs`, so
        // always ask for all of them.
        let n_total = self.n_output;
        let raws = (0..n_total)
            .map(|i| {
                // SAFETY: plain C struct; zero is valid for every field.
                let mut o: rknn_sys::rknn_output = unsafe { mem::zeroed() };
                o.want_float = want_float as u8;
                o.is_prealloc = 0;
                o.index = i;
                o.buf = ptr::null_mut();
                o
            })
            .collect::<Vec<_>>();
        let mut out = RawOutputs {
            handle: self.handle(),
            raws,
        };
        // SAFETY: `out.raws` has one entry per model output; the runtime fills `buf`/`size`
        // and owns the buffers until `rknn_outputs_release` in `RawOutputs::drop`.
        let result = unsafe {
            rknn_sys::rknn_outputs_get(
                self.handle(),
                n_total,
                out.raws.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if result != 0 {
            // Nothing was handed out, so there is nothing to release.
            let _raws = mem::take(&mut out.raws);
            mem::forget(out);
            return rkerr!("rknn_outputs_get failed.", result);
        }
        Ok(out)
    }

    /// All outputs of the last run (`rknn_outputs_get`). `want_float` asks the runtime for
    /// `f32` values.
    pub fn outputs(&mut self, want_float: bool) -> Result<RknnOutputs<'_>, Error> {
        Ok(RknnOutputs {
            raw: self.fetch_outputs(want_float)?,
            _rknn: PhantomData,
        })
    }

    /// One output of the last run, viewed as `T`. Fails if its size or alignment does not
    /// fit `T`; [`Rknn::output_to_vec`] copies instead.
    pub fn outputs_get_by_index<T: Pod>(
        &mut self,
        index: u32,
        want_float: bool,
    ) -> Result<RknnOutput<'_, T>, Error> {
        if index >= self.n_output {
            return Err(Error(format!(
                "output index {} out of range (model has {} outputs)",
                index, self.n_output
            )));
        }
        let raw = self.fetch_outputs(want_float)?;
        let bytes = raw.bytes(index as usize)?;
        let typed: &[T] = cast_output(bytes, index as usize)?;
        // SAFETY: the slice points into the runtime's output buffer, which is released only
        // when `raw` drops, and `raw` is stored next to it in the same `RknnOutput`. The
        // `'a` borrow of `&mut self` keeps the context alive and stops any new run.
        let memory: &[T] = unsafe { slice::from_raw_parts(typed.as_ptr(), typed.len()) };
        Ok(RknnOutput {
            memory,
            _raw: raw,
            _rknn: PhantomData,
        })
    }

    /// Output 0 of the last run as `f32`.
    pub fn outputs_get<T: Pod>(&mut self) -> Result<RknnOutput<'_, T>, Error> {
        self.outputs_get_by_index(0, true)
    }

    /// Owned copy of one output of the last run.
    pub fn output_to_vec<T: Pod>(&mut self, index: u32, want_float: bool) -> Result<Vec<T>, Error> {
        self.outputs(want_float)?.to_vec(index as usize)
    }

    /// Owned copies of every output of the last run.
    pub fn outputs_to_vec<T: Pod>(&mut self, want_float: bool) -> Result<Vec<Vec<T>>, Error> {
        let outputs = self.outputs(want_float)?;
        (0..outputs.len()).map(|i| outputs.to_vec(i)).collect()
    }

    // ---------------------------------------------------------------- config

    pub fn set_batch_core_num(&mut self, core_num: i32) -> Result<(), Error> {
        // SAFETY: plain call on a live context, not used elsewhere (`&mut self`).
        let result = unsafe { rknn_sys::rknn_set_batch_core_num(self.handle(), core_num) };
        if result != 0 {
            return rkerr!("rknn_set_batch_core_num failed.", result);
        }
        Ok(())
    }

    pub fn set_core_mask(&mut self, core_mask: RknnCoreMask) -> Result<(), Error> {
        // SAFETY: plain call on a live context, not used elsewhere (`&mut self`).
        let result = unsafe {
            rknn_sys::rknn_set_core_mask(self.handle(), core_mask as rknn_sys::rknn_core_mask)
        };
        if result != 0 {
            return rkerr!("rknn_set_core_mask failed.", result);
        }
        Ok(())
    }

    // ---------------------------------------------------------------- queries

    /// `rknn_query` into a plain C struct `R`.
    ///
    /// # Safety
    /// `cmd` must be a query whose result is `R`, and every bit pattern of zero must be a
    /// valid `R`.
    unsafe fn query_into<R>(&self, cmd: rknn_sys::rknn_query_cmd, mut info: R) -> Result<R, Error> {
        let result = rknn_sys::rknn_query(
            self.handle(),
            cmd,
            &mut info as *mut R as *mut c_void,
            mem::size_of::<R>() as u32,
        );
        if result != 0 {
            return rkerr!("rknn_query failed.", result);
        }
        Ok(info)
    }

    pub fn sdk_version(&self) -> Result<RknnSdkVersion, Error> {
        // SAFETY: matching query and result type; zero is valid for byte arrays.
        let version: rknn_sys::rknn_sdk_version = unsafe {
            self.query_into(
                rknn_sys::_rknn_query_cmd_RKNN_QUERY_SDK_VERSION,
                mem::zeroed(),
            )?
        };
        Ok(RknnSdkVersion {
            api_version: c_char_array_to_string(&version.api_version),
            drv_version: c_char_array_to_string(&version.drv_version),
        })
    }

    pub fn io_num(&self) -> Result<RknnInputOutputNum, Error> {
        // SAFETY: matching query and result type of two integers.
        let io: rknn_sys::rknn_input_output_num = unsafe {
            self.query_into(
                rknn_sys::_rknn_query_cmd_RKNN_QUERY_IN_OUT_NUM,
                mem::zeroed(),
            )?
        };
        Ok(RknnInputOutputNum {
            n_input: io.n_input,
            n_output: io.n_output,
        })
    }

    /// Attributes of one tensor.
    pub fn tensor_attr(&self, kind: RknnAttrQuery, index: u32) -> Result<RknnTensorAttr, Error> {
        // SAFETY: plain C struct of integers and byte arrays.
        let mut attr: rknn_sys::rknn_tensor_attr = unsafe { mem::zeroed() };
        attr.index = index;
        // SAFETY: every attribute query fills an `rknn_tensor_attr`.
        let attr = unsafe { self.query_into(kind.cmd(), attr)? };
        Ok(attr.into())
    }

    /// Attributes of every input or every output.
    pub fn tensor_attrs(&self, kind: RknnAttrQuery) -> Result<Vec<RknnTensorAttr>, Error> {
        let io = self.io_num()?;
        let count = if kind.is_input() {
            io.n_input
        } else {
            io.n_output
        };
        (0..count).map(|i| self.tensor_attr(kind, i)).collect()
    }

    pub fn input_attrs(&self) -> Result<Vec<RknnTensorAttr>, Error> {
        self.tensor_attrs(RknnAttrQuery::Input)
    }

    pub fn output_attrs(&self) -> Result<Vec<RknnTensorAttr>, Error> {
        self.tensor_attrs(RknnAttrQuery::Output)
    }

    pub fn model_info(&self) -> Result<RknnModelInfo, Error> {
        Ok(RknnModelInfo {
            io_num: self.io_num()?,
            input_attrs: self.input_attrs()?,
            output_attrs: self.output_attrs()?,
        })
    }

    /// Weight and internal memory sizes (`RKNN_QUERY_MEM_SIZE`).
    pub fn mem_size(&self) -> Result<RknnMemSize, Error> {
        query_mem_size(self.handle())
    }

    /// The custom string stored in the model (`RKNN_QUERY_CUSTOM_STRING`).
    pub fn custom_string(&self) -> Result<String, Error> {
        // SAFETY: matching query and result type (a byte array).
        let s: rknn_sys::rknn_custom_string = unsafe {
            self.query_into(
                rknn_sys::_rknn_query_cmd_RKNN_QUERY_CUSTOM_STRING,
                mem::zeroed(),
            )?
        };
        Ok(c_char_array_to_string(&s.string))
    }

    /// Duration of the last run (`RKNN_QUERY_PERF_RUN`).
    pub fn perf_run(&self) -> Result<Duration, Error> {
        // SAFETY: matching query and result type (one integer).
        let perf: rknn_sys::rknn_perf_run = unsafe {
            self.query_into(rknn_sys::_rknn_query_cmd_RKNN_QUERY_PERF_RUN, mem::zeroed())?
        };
        Ok(Duration::from_micros(perf.run_duration.max(0) as u64))
    }

    /// Per-layer timing report of the last run (`RKNN_QUERY_PERF_DETAIL`). Needs
    /// [`RknnOptions::collect_perf`].
    pub fn perf_detail(&self) -> Result<String, Error> {
        // SAFETY: matching query and result type; a null pointer and zero length are valid.
        let perf: rknn_sys::rknn_perf_detail = unsafe {
            self.query_into(
                rknn_sys::_rknn_query_cmd_RKNN_QUERY_PERF_DETAIL,
                mem::zeroed(),
            )?
        };
        if perf.perf_data.is_null() || perf.data_len == 0 {
            return Ok(String::new());
        }
        let len = usize::try_from(perf.data_len)
            .map_err(|_| Error("Performance report is too large.".to_string()))?;
        // SAFETY: the runtime owns `data_len` bytes at `perf_data` until the next call on
        // this context; they are copied before this function returns.
        let bytes = unsafe { slice::from_raw_parts(perf.perf_data as *const u8, len) };
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        Ok(String::from_utf8_lossy(&bytes[..end]).into_owned())
    }

    /// Shapes a dynamic-shape model accepts for one input
    /// (`RKNN_QUERY_INPUT_DYNAMIC_RANGE`).
    pub fn input_dynamic_range(&self, index: u32) -> Result<RknnInputRange, Error> {
        // The struct is about 32 KiB, so build it on the heap.
        let layout = std::alloc::Layout::new::<rknn_sys::rknn_input_range>();
        // SAFETY: non-zero-sized layout; zero is valid for every field (integers and
        // arrays), and the box takes ownership of the allocation with the same layout.
        let mut range: Box<rknn_sys::rknn_input_range> = unsafe {
            let p = std::alloc::alloc_zeroed(layout) as *mut rknn_sys::rknn_input_range;
            if p.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(p)
        };
        range.index = index;
        // SAFETY: `range` is a writable buffer of exactly the size passed.
        let result = unsafe {
            rknn_sys::rknn_query(
                self.handle(),
                rknn_sys::_rknn_query_cmd_RKNN_QUERY_INPUT_DYNAMIC_RANGE,
                &mut *range as *mut _ as *mut c_void,
                mem::size_of::<rknn_sys::rknn_input_range>() as u32,
            )
        };
        if result != 0 {
            return rkerr!("rknn_query input_dynamic_range failed.", result);
        }
        let n_dims = (range.n_dims as usize).min(range.dyn_range[0].len());
        let n_shapes = (range.shape_number as usize).min(range.dyn_range.len());
        Ok(RknnInputRange {
            index: range.index,
            name: c_char_array_to_string(&range.name),
            fmt: RknnTensorFormat::from_int(range.fmt as u32),
            shapes: range.dyn_range[..n_shapes]
                .iter()
                .map(|dims| dims[..n_dims].to_vec())
                .collect(),
        })
    }

    pub fn info(&self) -> Result<(), Error> {
        let info = self.model_info()?;
        println!("{:?}", info.io_num);
        for attr in &info.input_attrs {
            println!("input: {:?}", attr);
        }
        for attr in &info.output_attrs {
            println!("output: {:?}", attr);
        }
        Ok(())
    }

    // ---------------------------------------------------------------- memory

    /// Allocates runtime memory (`rknn_create_mem`), zero-filled. It is not bound to
    /// anything; use [`Rknn::set_io_mem`] to allocate and bind input/output memory.
    pub fn create_mem(&self, size: u32) -> Result<RknnTensorMemory<'_>, Error> {
        RknnTensorMemory::alloc(&self.ctx, size as u64, None)
    }

    /// Like [`Rknn::create_mem`], with [`RknnMemAllocFlags`] (`rknn_create_mem2`).
    pub fn create_mem2(&self, size: u64, alloc_flags: u64) -> Result<RknnTensorMemory<'_>, Error> {
        RknnTensorMemory::alloc(&self.ctx, size, Some(alloc_flags))
    }

    /// Allocates memory for an input or output and binds it (`rknn_set_io_mem`).
    ///
    /// `attr` must describe one of the model's own layouts for that tensor (index, name,
    /// format, dims and strides as returned by [`Rknn::tensor_attr`]); its type,
    /// quantisation and `pass_through` may be changed. The memory is sized for the largest
    /// of those layouts, so the runtime can never write past it. Returns an id for
    /// [`Rknn::io_mem`].
    pub fn set_io_mem(&mut self, attr: &RknnTensorAttr) -> Result<RknnIoMemId, Error> {
        self.bind_io_mem(attr, None)
    }

    /// Like [`Rknn::set_io_mem`], with [`RknnMemAllocFlags`] (`rknn_create_mem2`).
    pub fn set_io_mem2(
        &mut self,
        attr: &RknnTensorAttr,
        alloc_flags: u64,
    ) -> Result<RknnIoMemId, Error> {
        self.bind_io_mem(attr, Some(alloc_flags))
    }

    /// Binds memory for input `index` in its current layout and type.
    pub fn bind_input_mem(&mut self, index: u32) -> Result<RknnIoMemId, Error> {
        let attr = self
            .inputs
            .get(index as usize)
            .cloned()
            .ok_or_else(|| Error(format!("Input index {} out of range.", index)))?;
        self.set_io_mem(&attr)
    }

    /// Binds memory for output `index` in its current layout and type.
    pub fn bind_output_mem(&mut self, index: u32) -> Result<RknnIoMemId, Error> {
        let attr = match self.tensor_attr(RknnAttrQuery::CurrentOutput, index) {
            Ok(attr) if attr.n_elems > 0 => attr,
            _ => self.tensor_attr(RknnAttrQuery::Output, index)?,
        };
        self.set_io_mem(&attr)
    }

    /// The model's own attributes for the tensor `attr` names, and whether it is an output.
    fn model_attrs_for(&self, attr: &RknnTensorAttr) -> Result<(bool, Vec<RknnTensorAttr>), Error> {
        let io = self.io_num()?;
        let mut found: Vec<(bool, RknnTensorAttr)> = Vec::new();
        for kind in RknnAttrQuery::ALL {
            let count = if kind.is_input() {
                io.n_input
            } else {
                io.n_output
            };
            if attr.index >= count {
                continue;
            }
            if let Ok(m) = self.tensor_attr(kind, attr.index) {
                if m.name == attr.name && m.n_elems > 0 {
                    found.push((!kind.is_input(), m));
                }
            }
        }
        let is_output = match found.first() {
            Some((is_output, _)) => *is_output,
            None => {
                return Err(Error(format!(
                    "No input or output {} named {:?} in this model.",
                    attr.index, attr.name
                )))
            }
        };
        if found.iter().any(|(o, _)| *o != is_output) {
            return Err(Error(format!(
                "Tensor name {:?} is both an input and an output; cannot tell which to bind.",
                attr.name
            )));
        }
        Ok((is_output, found.into_iter().map(|(_, m)| m).collect()))
    }

    fn bind_io_mem(
        &mut self,
        attr: &RknnTensorAttr,
        alloc_flags: Option<u64>,
    ) -> Result<RknnIoMemId, Error> {
        let mut raw_attr = attr.to_raw()?;
        let (is_output, model_attrs) = self.model_attrs_for(attr)?;
        let size = io_mem_alloc_size(attr, &model_attrs).ok_or_else(|| {
            Error(format!(
                "Tensor {} ({:?}): format, dims and strides must match one of the model's own layouts for it.",
                attr.index, attr.name
            ))
        })?;
        let memory = RknnTensorMemory::alloc(&self.ctx, size, alloc_flags)?.into_static();
        // SAFETY: the memory holds at least as many bytes as any layout the runtime can use
        // for this tensor, lives in `self.io_mems` until the context is gone, and is only
        // reachable through `&mut self`.
        let result =
            unsafe { rknn_sys::rknn_set_io_mem(self.handle(), memory.raw_ptr(), &mut raw_attr) };
        if result != 0 {
            return rkerr!("rknn_set_io_mem failed.", result);
        }
        self.io_mems.0.push(memory);
        self.bound.insert((is_output, attr.index));
        Ok(RknnIoMemId(self.io_mems.0.len() - 1))
    }

    /// Bound memory by id. The borrow keeps `run` from starting while it is alive.
    pub fn io_mem(&mut self, id: RknnIoMemId) -> Result<RknnIoMem<'_>, Error> {
        self.io_mems
            .0
            .get_mut(id.0)
            .map(|mem| RknnIoMem { mem })
            .ok_or_else(|| Error(format!("No bound tensor memory with id {}.", id.0)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn attr(type_: RknnTensorType, dims: &[u32], size: u32, stride_size: u32) -> RknnTensorAttr {
        RknnTensorAttr {
            index: 0,
            n_dims: dims.len() as u32,
            dims: dims.to_vec(),
            name: "t".to_string(),
            n_elems: dims.iter().product(),
            size,
            fmt: RknnTensorFormat::NHWC,
            type_,
            qnt_type: RknnTensorQntType::AffineAsymmetric,
            fl: 0,
            zp: 0,
            scale: 1.0,
            w_stride: 0,
            size_with_stride: stride_size,
            pass_through: false,
            h_stride: 0,
        }
    }

    #[test]
    fn io_mem_size_rejects_changed_layout() {
        let model = attr(RknnTensorType::Int8, &[1, 4, 4, 3], 48, 64);
        let mut bigger = model.clone();
        bigger.dims[1] = 400;
        bigger.n_elems = 4800;
        assert_eq!(
            io_mem_alloc_size(&bigger, std::slice::from_ref(&model)),
            None
        );
        let mut strided = model.clone();
        strided.w_stride = 1000;
        assert_eq!(io_mem_alloc_size(&strided, &[model]), None);
    }

    #[test]
    fn io_mem_size_grows_with_wider_type() {
        let model = attr(RknnTensorType::Int8, &[1, 4, 4, 3], 48, 64);
        assert_eq!(
            io_mem_alloc_size(&model, std::slice::from_ref(&model)),
            Some(64)
        );
        let mut f32_out = model.clone();
        f32_out.type_ = RknnTensorType::Float32;
        // 64 strided int8 bytes become 256 bytes of f32.
        assert_eq!(
            io_mem_alloc_size(&f32_out, std::slice::from_ref(&model)),
            Some(256)
        );
        // A user-edited size never makes the buffer smaller than the model needs.
        let mut lying = model.clone();
        lying.size = 1;
        lying.size_with_stride = 1;
        assert_eq!(io_mem_alloc_size(&lying, &[model]), Some(64));
    }

    #[test]
    fn io_mem_size_rejects_unknown_type() {
        let model = attr(RknnTensorType::Int8, &[4], 4, 4);
        let mut odd = model.clone();
        odd.type_ = RknnTensorType::TypeMax;
        assert_eq!(io_mem_alloc_size(&odd, &[model]), None);
    }

    #[test]
    fn input_size_check() {
        let a = attr(RknnTensorType::Uint8, &[1, 2, 2, 3], 12, 16);
        assert_eq!(
            input_bytes_needed(&a, None, false, RknnTensorType::Uint8),
            Some(12)
        );
        assert_eq!(
            input_bytes_needed(&a, None, false, RknnTensorType::Float32),
            Some(48)
        );
        assert_eq!(
            input_bytes_needed(&a, None, false, RknnTensorType::Int4),
            Some(6)
        );
        assert_eq!(
            input_bytes_needed(&a, None, true, RknnTensorType::Uint8),
            Some(16)
        );
        let native = attr(RknnTensorType::Uint8, &[1, 1, 2, 2, 16], 64, 64);
        assert_eq!(
            input_bytes_needed(&a, Some(&native), true, RknnTensorType::Uint8),
            Some(64)
        );
        assert_eq!(
            input_bytes_needed(&a, None, false, RknnTensorType::TypeMax),
            None
        );
    }

    #[test]
    fn output_cast_checks_size_and_alignment() {
        let buf = [0u32; 4];
        let bytes: &[u8] = bytemuck::cast_slice(&buf);
        assert_eq!(cast_output::<f32>(bytes, 0).unwrap().len(), 4);
        assert!(cast_output::<f32>(&bytes[1..13], 0).is_err());
        assert!(cast_output::<f32>(&bytes[..6], 0).is_err());
        assert!(cast_output::<()>(bytes, 0).is_err());
    }

    #[test]
    fn rknn_is_send() {
        fn needs_send<T: Send>() {}
        needs_send::<Rknn>();
    }
}

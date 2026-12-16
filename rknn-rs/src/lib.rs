#![allow(non_camel_case_types)]

use rknn_sys_rs as rknn_sys;

pub mod error;

/// Prelude module for RKNN (Rockchip Neural Network) related functionality.
///
/// This module contains commonly used types and functions for interacting with RKNN, making it convenient for use in other modules.
pub mod prelude {
    use super::rknn_sys;
    use std::{
        ffi::CString,
        marker::PhantomData,
        mem,
        os::raw::{c_char, c_void},
        ptr::{self, null_mut, NonNull},
        slice,
    };

    pub use crate::error::Error;
    use crate::rkerr;
    use bytemuck::Pod;

    fn c_char_array_to_string(chars: &[c_char]) -> String {
        let end = chars.iter().position(|&c| c == 0).unwrap_or(chars.len());
        let bytes = unsafe { slice::from_raw_parts(chars.as_ptr().cast::<u8>(), end) };
        String::from_utf8_lossy(bytes).into_owned()
    }

    /// Generic RKNN input structure.
    ///
    /// This struct provides a generic way to define inputs for an RKNN model.
    #[derive(Debug)]
    pub struct RknnInput<T> {
        /// Input index.
        pub index: usize,
        /// Input data buffer.
        pub buf: Vec<T>,
        /// Whether to pass through.
        pub pass_through: bool,
        /// Input data type.
        pub type_: RknnTensorType,
        /// Input data format.
        pub fmt: RknnTensorFormat,
    }

    impl<T> Default for RknnInput<T> {
        fn default() -> Self {
            Self {
                index: Default::default(),
                buf: Default::default(),
                pass_through: Default::default(),
                type_: RknnTensorType::Float32,
                fmt: RknnTensorFormat::Undefined,
            }
        }
    }

    /// RKNN tensor type.
    ///
    /// This enum defines the supported tensor data types in an RKNN model.
    #[derive(Debug, Copy, Clone)]
    pub enum RknnTensorType {
        /// 32-bit floating point.
        Float32 = 0,
        /// 16-bit floating point.
        Float16,
        /// 8-bit signed integer.
        Int8,
        /// 8-bit unsigned integer.
        Uint8,
        /// 16-bit signed integer.
        Int16,
        /// 16-bit unsigned integer.
        Uint16,
        /// 32-bit signed integer.
        Int32,
        /// 32-bit unsigned integer.
        Uint32,
        /// 64-bit signed integer.
        Int64,
        /// Boolean.
        Boolean,
        /// 4-bit integer.
        Int4,
        /// 16-bit brain floating point.
        BFloat16,
        /// Maximum type value (for boundary checking).
        TypeMax,
    }

    impl RknnTensorType {
        pub fn from_int(input: u32) -> Self {
            match input {
                0 => RknnTensorType::Float32,
                1 => RknnTensorType::Float16,
                2 => RknnTensorType::Int8,
                3 => RknnTensorType::Uint8,
                4 => RknnTensorType::Int16,
                5 => RknnTensorType::Uint16,
                6 => RknnTensorType::Int32,
                7 => RknnTensorType::Uint32,
                8 => RknnTensorType::Int64,
                9 => RknnTensorType::Boolean,
                10 => RknnTensorType::Int4,
                11 => RknnTensorType::BFloat16,
                _ => RknnTensorType::TypeMax,
            }
        }
    }

    /// RKNN tensor format.
    ///
    /// This enum defines the supported tensor data formats in an RKNN model.
    #[derive(Debug, Copy, Clone)]
    pub enum RknnTensorFormat {
        /// NCHW format (batch-channel-height-width).
        NCHW = 0,
        /// NHWC format (batch-height-width-channel).
        NHWC,
        /// NC1HWC2 format.
        NC1HWC2,
        /// Undefined format.
        Undefined,
        /// Maximum format value (for boundary checking).
        FormatMax,
    }

    impl RknnTensorFormat {
        /// Convert an integer value to a tensor format.
        ///
        /// # Parameters
        ///
        /// - `input`: The integer value representing the format.
        ///
        /// # Returns
        ///
        /// The corresponding `RknnTensorFormat` value.
        pub fn from_int(input: u32) -> Self {
            match input {
                0 => RknnTensorFormat::NCHW,
                1 => RknnTensorFormat::NHWC,
                2 => RknnTensorFormat::NC1HWC2,
                3 => RknnTensorFormat::Undefined,
                _ => RknnTensorFormat::FormatMax,
            }
        }
    }

    /// Get the string representation of a tensor format.
    ///
    /// # Parameters
    ///
    /// - `fmt`: The tensor format.
    ///
    /// # Returns
    ///
    /// The string representation of the format.
    pub fn get_format_string(fmt: RknnTensorFormat) -> &'static str {
        match fmt {
            RknnTensorFormat::NCHW => "NCHW",
            RknnTensorFormat::NHWC => "NHWC",
            RknnTensorFormat::NC1HWC2 => "NC1HWC2",
            RknnTensorFormat::Undefined => "Undefined",
            RknnTensorFormat::FormatMax => "FormatMax",
        }
    }

    #[derive(Debug, Copy, Clone)]
    pub enum RknnTensorQntType {
        None = 0,
        Dfp = 1,
        AffineAsymmetric = 2,
        QntMax,
    }

    impl RknnTensorQntType {
        pub fn from_int(input: u32) -> Self {
            match input {
                0 => RknnTensorQntType::None,
                1 => RknnTensorQntType::Dfp,
                2 => RknnTensorQntType::AffineAsymmetric,
                _ => RknnTensorQntType::QntMax,
            }
        }
    }

    #[derive(Debug, Clone)]
    pub struct RknnTensorAttr {
        pub index: u32,
        pub n_dims: u32,
        pub dims: Vec<u32>,
        pub name: String,
        pub n_elems: u32,
        pub size: u32,
        pub fmt: RknnTensorFormat,
        pub type_: RknnTensorType,
        pub qnt_type: RknnTensorQntType,
        pub fl: i8,
        pub zp: i32,
        pub scale: f32,
        pub w_stride: u32,
        pub size_with_stride: u32,
        pub pass_through: bool,
        pub h_stride: u32,
    }

    impl From<rknn_sys::_rknn_tensor_attr> for RknnTensorAttr {
        // bindgen picks the C enum's integer type per target (u32 on most, i32 on some),
        // so the `as u32` casts are needed even where clippy sees them as no-ops.
        #[allow(clippy::unnecessary_cast)]
        fn from(raw: rknn_sys::_rknn_tensor_attr) -> Self {
            let dims_len = raw.n_dims.min(raw.dims.len() as u32) as usize;
            RknnTensorAttr {
                index: raw.index,
                n_dims: raw.n_dims,
                dims: raw.dims[..dims_len].to_vec(),
                name: c_char_array_to_string(&raw.name),
                n_elems: raw.n_elems,
                size: raw.size,
                fmt: RknnTensorFormat::from_int(raw.fmt as u32),
                type_: RknnTensorType::from_int(raw.type_ as u32),
                qnt_type: RknnTensorQntType::from_int(raw.qnt_type as u32),
                fl: raw.fl,
                zp: raw.zp,
                scale: raw.scale,
                w_stride: raw.w_stride,
                size_with_stride: raw.size_with_stride,
                pass_through: raw.pass_through != 0,
                h_stride: raw.h_stride,
            }
        }
    }

    impl RknnTensorAttr {
        fn to_raw(&self) -> Result<rknn_sys::_rknn_tensor_attr, Error> {
            let mut raw: rknn_sys::_rknn_tensor_attr = unsafe { mem::zeroed() };
            let n_dims = self.n_dims as usize;
            if n_dims > raw.dims.len() || self.dims.len() < n_dims {
                return Err(Error(format!(
                    "Invalid tensor dimensions: n_dims is {}, but dims contains {} elements",
                    self.n_dims,
                    self.dims.len()
                )));
            }

            raw.index = self.index;
            raw.n_dims = self.n_dims;
            raw.dims[..n_dims].copy_from_slice(&self.dims[..n_dims]);
            raw.n_elems = self.n_elems;
            raw.size = self.size;
            raw.fmt = self.fmt as _;
            raw.type_ = self.type_ as _;
            raw.qnt_type = self.qnt_type as _;
            raw.fl = self.fl;
            raw.zp = self.zp;
            raw.scale = self.scale;
            raw.w_stride = self.w_stride;
            raw.size_with_stride = self.size_with_stride;
            raw.pass_through = self.pass_through as u8;
            raw.h_stride = self.h_stride;

            let name = self.name.as_bytes();
            let name_len = name.len().min(raw.name.len().saturating_sub(1));
            for (dst, src) in raw.name.iter_mut().zip(&name[..name_len]) {
                *dst = *src as c_char;
            }
            Ok(raw)
        }
    }

    #[derive(Debug, Clone)]
    pub struct RknnSdkVersion {
        pub api_version: String,
        pub drv_version: String,
    }

    #[derive(Debug, Copy, Clone)]
    pub struct RknnInputOutputNum {
        pub n_input: u32,
        pub n_output: u32,
    }

    #[derive(Debug, Clone)]
    pub struct RknnModelInfo {
        pub io_num: RknnInputOutputNum,
        pub input_attrs: Vec<RknnTensorAttr>,
        pub output_attrs: Vec<RknnTensorAttr>,
    }

    #[derive(Debug, Copy, Clone)]
    #[repr(u32)]
    pub enum RknnCoreMask {
        Auto = 0,
        Core0 = 1,
        Core1 = 2,
        Core2 = 4,
        Core0_1 = 3,
        Core0_1_2 = 7,
        All = 0xffff,
        Undefined = 0x1_0000,
    }

    pub struct RknnMemAllocFlags;
    impl RknnMemAllocFlags {
        pub const DEFAULT: u64 = 0;
        pub const CACHEABLE: u64 = 1 << 0;
        pub const NON_CACHEABLE: u64 = 1 << 1;
        pub const TRY_ALLOC_SRAM: u64 = 1 << 2;
    }

    #[derive(Debug, Copy, Clone)]
    #[repr(u32)]
    pub enum RknnMemSyncMode {
        ToDevice = 0x1,
        FromDevice = 0x2,
        Bidirectional = 0x3,
    }

    #[derive(Debug)]
    pub struct RknnTensorMemory<'a> {
        context: rknn_sys::rknn_context,
        raw: *mut rknn_sys::rknn_tensor_mem,
        _owner: PhantomData<&'a Rknn>,
    }

    impl<'a> Drop for RknnTensorMemory<'a> {
        fn drop(&mut self) {
            if !self.raw.is_null() {
                unsafe {
                    rknn_sys::rknn_destroy_mem(self.context, self.raw);
                }
                self.raw = ptr::null_mut();
            }
        }
    }

    impl<'a> RknnTensorMemory<'a> {
        fn raw_ref(&self) -> Result<&rknn_sys::rknn_tensor_mem, Error> {
            unsafe { self.raw.as_ref() }
                .ok_or_else(|| Error("RknnTensorMemory has been released.".to_string()))
        }

        fn raw_mut_ref(&mut self) -> Result<&mut rknn_sys::rknn_tensor_mem, Error> {
            unsafe { self.raw.as_mut() }
                .ok_or_else(|| Error("RknnTensorMemory has been released.".to_string()))
        }

        fn raw_bytes_ptr(virt_addr: *mut c_void, size: usize) -> Result<*mut u8, Error> {
            if size == 0 {
                return Ok(NonNull::<u8>::dangling().as_ptr());
            }
            if virt_addr.is_null() {
                return Err(Error("Tensor memory points to a null buffer.".to_string()));
            }
            Ok(virt_addr as *mut u8)
        }

        pub fn size(&self) -> Result<u32, Error> {
            Ok(self.raw_ref()?.size)
        }

        pub fn fd(&self) -> Result<i32, Error> {
            Ok(self.raw_ref()?.fd)
        }

        pub fn as_bytes(&self) -> Result<&[u8], Error> {
            let raw = self.raw_ref()?;
            let size = raw.size as usize;
            let ptr = Self::raw_bytes_ptr(raw.virt_addr, size)?;
            Ok(unsafe { slice::from_raw_parts(ptr as *const u8, size) })
        }

        pub fn as_bytes_mut(&mut self) -> Result<&mut [u8], Error> {
            let raw = self.raw_mut_ref()?;
            let size = raw.size as usize;
            let ptr = Self::raw_bytes_ptr(raw.virt_addr, size)?;
            Ok(unsafe { slice::from_raw_parts_mut(ptr, size) })
        }

        pub fn as_slice<T: Pod>(&self) -> Result<&[T], Error> {
            let bytes = self.as_bytes()?;
            bytemuck::try_cast_slice(bytes).map_err(|_| {
                Error(format!(
                    "Tensor memory cannot be viewed as {}",
                    std::any::type_name::<T>()
                ))
            })
        }

        pub fn as_mut_slice<T: Pod>(&mut self) -> Result<&mut [T], Error> {
            let bytes = self.as_bytes_mut()?;
            bytemuck::try_cast_slice_mut(bytes).map_err(|_| {
                Error(format!(
                    "Tensor memory cannot be viewed as mutable {}",
                    std::any::type_name::<T>()
                ))
            })
        }

        pub fn write_slice<T: Pod>(&mut self, data: &[T]) -> Result<(), Error> {
            let dst = self.as_mut_slice::<T>()?;
            if data.len() > dst.len() {
                return Err(Error(format!(
                    "Input data is too large: {} elements > {} elements",
                    data.len(),
                    dst.len()
                )));
            }
            dst[..data.len()].copy_from_slice(data);
            Ok(())
        }

        pub fn sync(&self, mode: RknnMemSyncMode) -> Result<(), Error> {
            let result = unsafe {
                rknn_sys::rknn_mem_sync(
                    self.context,
                    self.raw,
                    mode as rknn_sys::rknn_mem_sync_mode,
                )
            };
            if result != 0 {
                return rkerr!("rknn_mem_sync failed.", result);
            }
            Ok(())
        }
    }

    /// RKNN output structure.
    ///
    /// This struct holds the output data of an RKNN model and includes internal structures for resource release.
    /// It implements `Drop` to automatically release resources.
    pub struct RknnOutput<'a, T> {
        context: rknn_sys::rknn_context,
        memory: &'a [T],
        // Holds ALL output structs from the rknn_outputs_get call.
        // The RKNN runtime accesses all model outputs regardless of n_outputs,
        // so we must allocate the full array and release it together.
        all_raws: Vec<rknn_sys::rknn_output>,
    }

    impl<'a, T> Drop for RknnOutput<'a, T> {
        fn drop(&mut self) {
            if !self.all_raws.is_empty() {
                unsafe {
                    rknn_sys::rknn_outputs_release(
                        self.context,
                        self.all_raws.len() as u32,
                        self.all_raws.as_mut_ptr(),
                    );
                }
            }
        }
    }

    impl<'a, T> std::ops::Deref for RknnOutput<'a, T> {
        type Target = [T];
        fn deref(&self) -> &Self::Target {
            self.memory
        }
    }

    impl<'a, T: std::fmt::Debug> std::fmt::Debug for RknnOutput<'a, T> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("RknnOutput")
                .field("context", &self.context)
                .field("memory", &self.memory)
                .finish()
        }
    }

    /// RKNN model.
    ///
    /// This struct encapsulates the context of an RKNN model, providing methods to load the model, set inputs, run inference, and retrieve outputs.
    ///
    /// # Examples
    ///
    /// Here’s a simple example of how to use the `Rknn` struct:
    ///
    /// ```no_run
    /// use std::path::Path;
    /// use rknn_rs::prelude::*;
    ///
    /// fn main() -> Result<(), Error> {
    ///     // Initialize the model
    ///     let model_path = Path::new("model.rknn");
    ///     let rknn = Rknn::rknn_init(model_path)?;
    ///
    ///     // Set input
    ///     let input = RknnInput::<f32> {
    ///         index: 0,
    ///         buf: vec![0.0; 100],
    ///         pass_through: false,
    ///         type_: RknnTensorType::Float32,
    ///         fmt: RknnTensorFormat::NCHW,
    ///     };
    ///     rknn.input_set(&input)?;
    ///
    ///     // Run the model
    ///     rknn.run()?;
    ///
    ///     // Get output
    ///     let output = rknn.outputs_get::<f32>()?;
    ///     println!("Output: {:?}", output);
    ///
    ///     Ok(())
    /// }
    /// ```
    #[doc = "Rknn model"]
    #[derive(Debug)]
    pub struct Rknn {
        context: rknn_sys::rknn_context,
        io_mems: BoundIoMems,
        // Declared after `context` on purpose: `Drop for Rknn` destroys the context first,
        // and the key is only released afterwards, so the runtime can never see it freed.
        decrypt_key: Option<DecryptKey>,
    }

    /// Key envelope for an encrypted model, owned by the `Rknn` it was loaded with.
    ///
    /// The runtime gets a pointer to it in `rknn_init`. It is kept, unchanged, until the
    /// context is destroyed, so it stays valid even if the runtime reads it after init.
    struct DecryptKey {
        bytes: Box<[u8]>,
        mem: Box<rknn_sys::rknn_decrypt_key_mem>,
    }

    impl DecryptKey {
        fn new(key: &[u8]) -> Result<Self, Error> {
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

    /// Tensor memory bound with [`Rknn::set_io_mem`], owned by the `Rknn` it is bound to.
    #[derive(Debug, Default)]
    struct BoundIoMems(Vec<RknnTensorMemory<'static>>);

    // SAFETY: the buffers are released only in `Rknn::drop`, and are reached only through
    // `Rknn::io_mem`, which needs `&mut Rknn`. Moving or sharing an `Rknn` between threads
    // therefore never lets two threads touch a buffer at once, or one thread touch it during
    // `run`.
    unsafe impl Send for BoundIoMems {}
    unsafe impl Sync for BoundIoMems {}

    impl Drop for Rknn {
        fn drop(&mut self) {
            // Bound memory goes before the context it was created from.
            self.io_mems.0.clear();
            if self.context != 0 {
                unsafe { rknn_sys::rknn_destroy(self.context) };
            }
        }
    }

    /// Handle to tensor memory bound with [`Rknn::set_io_mem`] or [`Rknn::set_io_mem2`].
    ///
    /// Pass it to [`Rknn::io_mem`] to read or write the buffer.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct RknnIoMemId(usize);

    /// Access to tensor memory bound to a model input or output.
    ///
    /// Returned by [`Rknn::io_mem`]. It borrows the [`Rknn`] mutably, so [`Rknn::run`] cannot
    /// be called, and the buffer cannot be freed, while it is alive. Read access
    /// (`size`, `fd`, `as_bytes`, `as_slice`, `sync`) comes from [`RknnTensorMemory`]
    /// through `Deref`.
    #[derive(Debug)]
    pub struct RknnIoMem<'a> {
        mem: &'a mut RknnTensorMemory<'static>,
    }

    impl std::ops::Deref for RknnIoMem<'_> {
        type Target = RknnTensorMemory<'static>;

        fn deref(&self) -> &Self::Target {
            self.mem
        }
    }

    impl RknnIoMem<'_> {
        pub fn as_bytes_mut(&mut self) -> Result<&mut [u8], Error> {
            self.mem.as_bytes_mut()
        }

        pub fn as_mut_slice<T: Pod>(&mut self) -> Result<&mut [T], Error> {
            self.mem.as_mut_slice()
        }

        pub fn write_slice<T: Pod>(&mut self, data: &[T]) -> Result<(), Error> {
            self.mem.write_slice(data)
        }
    }

    /// Bytes needed to hold a tensor described by `attr`, after any changes the caller made
    /// to its `type_`.
    fn io_mem_size(attr: &RknnTensorAttr) -> Result<u64, Error> {
        let n = attr.n_elems as u64;
        let by_type = match attr.type_ {
            RknnTensorType::Int8 | RknnTensorType::Uint8 | RknnTensorType::Boolean => n,
            RknnTensorType::Float16
            | RknnTensorType::BFloat16
            | RknnTensorType::Int16
            | RknnTensorType::Uint16 => n * 2,
            RknnTensorType::Float32 | RknnTensorType::Int32 | RknnTensorType::Uint32 => n * 4,
            RknnTensorType::Int64 => n * 8,
            RknnTensorType::Int4 => n.div_ceil(2),
            RknnTensorType::TypeMax => {
                return Err(Error(format!(
                    "Unknown tensor type for {}; cannot size its memory.",
                    attr.name
                )))
            }
        };
        Ok(by_type
            .max(attr.size as u64)
            .max(attr.size_with_stride as u64))
    }
    impl Rknn {
        /// Initialize an RKNN model.
        ///
        /// # Parameters
        ///
        /// - `model_path`: The path to the model file.
        ///
        /// # Returns
        ///
        /// If successful, returns an `Rknn` instance; otherwise, returns an `Error`.
        #[deprecated(since = "0.2.4", note = "use Rknn::new() instead")]
        pub fn rknn_init<P: AsRef<std::path::Path>>(model_path: P) -> Result<Self, Error> {
            Self::init_from_path(model_path.as_ref(), None)
        }

        /// Load a plaintext RKNN model from a file.
        pub fn new<P: AsRef<std::path::Path>>(model_path: P) -> Result<Self, Error> {
            Self::init_from_path(model_path.as_ref(), None)
        }

        /// Load an encrypted RKNN model (RKNN Toolkit 2.5.0 model encryption) from a file.
        ///
        /// `key` is the RKKE key envelope that matches the model. It is copied, and the copy
        /// is kept by the returned `Rknn` until it is dropped, then wiped. The caller's buffer
        /// can be reused or dropped as soon as this returns.
        ///
        /// Needs a librknnrt from RKNN Toolkit 2.5.0 or newer; older runtimes cannot load
        /// encrypted models.
        ///
        /// # Errors
        ///
        /// Fails if the key is empty or larger than 4 GiB, if the key envelope cannot be
        /// parsed (`RKNN_ERR_KEY_INVALID`), if decryption fails (`RKNN_ERR_DECRYPT_FAILED`),
        /// or if the model is bound to another SoC (`RKNN_ERR_SOC_BIND_FAILED`).
        pub fn new_encrypted<P: AsRef<std::path::Path>>(
            model_path: P,
            key: &[u8],
        ) -> Result<Self, Error> {
            Self::init_from_path(model_path.as_ref(), Some(DecryptKey::new(key)?))
        }

        fn init_from_path(
            model_path: &std::path::Path,
            decrypt_key: Option<DecryptKey>,
        ) -> Result<Self, Error> {
            let path_str = model_path.to_string_lossy();
            let path_cstr = CString::new(path_str.as_ref())
                .map_err(|e| Error(format!("Invalid model path: {}", e)))?;

            let mut ret = Rknn {
                context: 0,
                io_mems: BoundIoMems::default(),
                decrypt_key,
            };

            // SAFETY: zero is a valid value for every field of this plain C struct
            // (integers, a null pointer and a byte array).
            let mut extend: rknn_sys::rknn_init_extend = unsafe { mem::zeroed() };
            let extend_ptr = match ret.decrypt_key.as_mut() {
                Some(key) => {
                    extend.user_key = &mut *key.mem as *mut rknn_sys::rknn_decrypt_key_mem;
                    &mut extend as *mut rknn_sys::rknn_init_extend
                }
                None => null_mut(),
            };

            let result = unsafe {
                rknn_sys::rknn_init(
                    &mut ret.context,
                    path_cstr.as_ptr() as *mut std::ffi::c_void,
                    0,
                    0,
                    extend_ptr,
                )
            };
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
            Ok(ret)
        }

        /// Set the model's input.
        ///
        /// # Parameters
        ///
        /// - `input`: A reference to the generic input structure `RknnInput<T>`.
        ///
        /// # Returns
        ///
        /// If successful, returns `Ok(()`; otherwise, returns an `Error`.
        pub fn input_set<T: Pod + 'static>(&self, input: &RknnInput<T>) -> Result<(), Error> {
            self.input_set_slice(
                input.index,
                &input.buf,
                input.pass_through,
                input.type_,
                input.fmt,
            )
        }

        pub fn input_set_slice<T: Pod + 'static>(
            &self,
            index: usize,
            buf: &[T],
            pass_through: bool,
            type_: RknnTensorType,
            fmt: RknnTensorFormat,
        ) -> Result<(), Error> {
            let total_bytes = mem::size_of_val(buf) as u32;
            let mut c_input = rknn_sys::rknn_input {
                index: index as u32,
                buf: buf.as_ptr() as *mut c_void,
                size: total_bytes,
                pass_through: if pass_through { 1 } else { 0 },
                type_: type_ as _,
                fmt: fmt as _,
            };

            let result = unsafe { rknn_sys::rknn_inputs_set(self.context, 1, &mut c_input) };
            if result != 0 {
                return rkerr!("rknn_inputs_set failed.", result);
            }
            Ok(())
        }

        /// Set multiple inputs in a single `rknn_inputs_set` call.
        ///
        /// The RKNN 2.3.x runtime may behave incorrectly when inputs are set one-by-one
        /// (n=1 each call) for models with multiple inputs. Use this method to set all
        /// inputs atomically in one call when that is the case.
        ///
        /// Each element of `inputs` is `(index, raw_bytes, pass_through, type_, fmt)`.
        /// Use `bytemuck::cast_slice` or `bytemuck::bytes_of` to obtain `&[u8]` from typed slices.
        pub fn inputs_set_batch(
            &self,
            inputs: &[(usize, &[u8], bool, RknnTensorType, RknnTensorFormat)],
        ) -> Result<(), Error> {
            let mut c_inputs: Vec<rknn_sys::rknn_input> = inputs
                .iter()
                .map(
                    |(idx, data, pass_through, type_, fmt)| rknn_sys::rknn_input {
                        index: *idx as u32,
                        buf: data.as_ptr() as *mut c_void,
                        size: data.len() as u32,
                        pass_through: if *pass_through { 1 } else { 0 },
                        type_: *type_ as _,
                        fmt: *fmt as _,
                    },
                )
                .collect();
            let result = unsafe {
                rknn_sys::rknn_inputs_set(
                    self.context,
                    c_inputs.len() as u32,
                    c_inputs.as_mut_ptr(),
                )
            };
            if result != 0 {
                return rkerr!("rknn_inputs_set failed.", result);
            }
            Ok(())
        }

        /// Run the RKNN model.
        ///
        /// # Returns
        ///
        /// If successful, returns `Ok(()`; otherwise, returns an `Error`.
        pub fn run(&self) -> Result<(), Error> {
            let result = unsafe { rknn_sys::rknn_run(self.context, null_mut()) };
            if result != 0 {
                return rkerr!("rknn_run failed.", result);
            }
            Ok(())
        }

        pub fn set_batch_core_num(&self, core_num: i32) -> Result<(), Error> {
            let result = unsafe { rknn_sys::rknn_set_batch_core_num(self.context, core_num) };
            if result != 0 {
                return rkerr!("rknn_set_batch_core_num failed.", result);
            }
            Ok(())
        }

        pub fn set_core_mask(&self, core_mask: RknnCoreMask) -> Result<(), Error> {
            let result = unsafe {
                rknn_sys::rknn_set_core_mask(self.context, core_mask as rknn_sys::rknn_core_mask)
            };
            if result != 0 {
                return rkerr!("rknn_set_core_mask failed.", result);
            }
            Ok(())
        }

        pub fn sdk_version(&self) -> Result<RknnSdkVersion, Error> {
            let mut version = rknn_sys::_rknn_sdk_version {
                api_version: [0; 256],
                drv_version: [0; 256],
            };
            let result = unsafe {
                rknn_sys::rknn_query(
                    self.context,
                    rknn_sys::_rknn_query_cmd_RKNN_QUERY_SDK_VERSION,
                    &mut version as *mut rknn_sys::_rknn_sdk_version as *mut c_void,
                    mem::size_of::<rknn_sys::_rknn_sdk_version>() as u32,
                )
            };
            if result != 0 {
                return rkerr!("rknn_query sdk_version failed.", result);
            }
            Ok(RknnSdkVersion {
                api_version: c_char_array_to_string(&version.api_version),
                drv_version: c_char_array_to_string(&version.drv_version),
            })
        }

        pub fn io_num(&self) -> Result<RknnInputOutputNum, Error> {
            let mut io_num = rknn_sys::_rknn_input_output_num {
                n_input: 0,
                n_output: 0,
            };
            let result = unsafe {
                rknn_sys::rknn_query(
                    self.context,
                    rknn_sys::_rknn_query_cmd_RKNN_QUERY_IN_OUT_NUM,
                    &mut io_num as *mut rknn_sys::_rknn_input_output_num as *mut c_void,
                    mem::size_of::<rknn_sys::_rknn_input_output_num>() as u32,
                )
            };
            if result != 0 {
                return rkerr!("rknn_query in_out_num failed.", result);
            }
            Ok(RknnInputOutputNum {
                n_input: io_num.n_input,
                n_output: io_num.n_output,
            })
        }

        fn query_tensor_attr(
            &self,
            index: u32,
            query_cmd: rknn_sys::rknn_query_cmd,
        ) -> Result<RknnTensorAttr, Error> {
            let mut attr: rknn_sys::_rknn_tensor_attr = unsafe { mem::zeroed() };
            attr.index = index;
            let result = unsafe {
                rknn_sys::rknn_query(
                    self.context,
                    query_cmd,
                    &mut attr as *mut rknn_sys::_rknn_tensor_attr as *mut c_void,
                    mem::size_of::<rknn_sys::_rknn_tensor_attr>() as u32,
                )
            };
            if result != 0 {
                return rkerr!("rknn_query tensor_attr failed.", result);
            }
            Ok(attr.into())
        }

        fn query_tensor_attrs(
            &self,
            query_cmd: rknn_sys::rknn_query_cmd,
            count: u32,
        ) -> Result<Vec<RknnTensorAttr>, Error> {
            let mut attrs = Vec::with_capacity(count as usize);
            for i in 0..count {
                attrs.push(self.query_tensor_attr(i, query_cmd)?);
            }
            Ok(attrs)
        }

        pub fn input_attrs(&self) -> Result<Vec<RknnTensorAttr>, Error> {
            let io_num = self.io_num()?;
            self.query_tensor_attrs(
                rknn_sys::_rknn_query_cmd_RKNN_QUERY_INPUT_ATTR,
                io_num.n_input,
            )
        }

        pub fn output_attrs(&self) -> Result<Vec<RknnTensorAttr>, Error> {
            let io_num = self.io_num()?;
            self.query_tensor_attrs(
                rknn_sys::_rknn_query_cmd_RKNN_QUERY_OUTPUT_ATTR,
                io_num.n_output,
            )
        }

        pub fn model_info(&self) -> Result<RknnModelInfo, Error> {
            let io_num = self.io_num()?;
            let input_attrs = self.query_tensor_attrs(
                rknn_sys::_rknn_query_cmd_RKNN_QUERY_INPUT_ATTR,
                io_num.n_input,
            )?;
            let output_attrs = self.query_tensor_attrs(
                rknn_sys::_rknn_query_cmd_RKNN_QUERY_OUTPUT_ATTR,
                io_num.n_output,
            )?;
            Ok(RknnModelInfo {
                io_num,
                input_attrs,
                output_attrs,
            })
        }

        pub fn create_mem<'a>(&'a self, size: u32) -> Result<RknnTensorMemory<'a>, Error> {
            let raw = unsafe { rknn_sys::rknn_create_mem(self.context, size) };
            if raw.is_null() {
                return Err(Error("rknn_create_mem failed.".to_string()));
            }
            Ok(RknnTensorMemory {
                context: self.context,
                raw,
                _owner: PhantomData,
            })
        }

        pub fn create_mem2<'a>(
            &'a self,
            size: u64,
            alloc_flags: u64,
        ) -> Result<RknnTensorMemory<'a>, Error> {
            let raw = unsafe { rknn_sys::rknn_create_mem2(self.context, size, alloc_flags) };
            if raw.is_null() {
                return Err(Error("rknn_create_mem2 failed.".to_string()));
            }
            Ok(RknnTensorMemory {
                context: self.context,
                raw,
                _owner: PhantomData,
            })
        }

        /// Allocate tensor memory and bind it to a model input or output for zero-copy
        /// inference (needed on RV1103/RV1106, which have no `rknn_inputs_set` /
        /// `rknn_outputs_get` path).
        ///
        /// `attr` comes from [`Rknn::input_attrs`], [`Rknn::output_attrs`] or
        /// [`Rknn::model_info`]; change its `type_` or `fmt` first if the model expects that.
        /// The buffer is sized from `attr` (including `size_with_stride`) and allocated with
        /// `rknn_create_mem`.
        ///
        /// The memory is owned by this `Rknn` and released only when it is dropped, so the
        /// runtime can never be left pointing at a freed buffer. Binding the same tensor again
        /// keeps the earlier buffer alive until then. Use the returned id with
        /// [`Rknn::io_mem`] to write inputs before [`Rknn::run`] and read outputs after it,
        /// without [`Rknn::outputs_get`].
        pub fn set_io_mem(&mut self, attr: &RknnTensorAttr) -> Result<RknnIoMemId, Error> {
            let mut raw_attr = attr.to_raw()?;
            let size = u32::try_from(io_mem_size(attr)?).map_err(|_| {
                Error(format!(
                    "Tensor {} is too large for rknn_create_mem.",
                    attr.name
                ))
            })?;
            let raw = unsafe { rknn_sys::rknn_create_mem(self.context, size) };
            if raw.is_null() {
                return Err(Error("rknn_create_mem failed.".to_string()));
            }
            self.bind_io_mem(raw, &mut raw_attr)
        }

        /// Same as [`Rknn::set_io_mem`], but allocates with `rknn_create_mem2` and the given
        /// `alloc_flags` (for example cacheable memory, which then needs
        /// [`RknnTensorMemory::sync`]).
        pub fn set_io_mem2(
            &mut self,
            attr: &RknnTensorAttr,
            alloc_flags: u64,
        ) -> Result<RknnIoMemId, Error> {
            let mut raw_attr = attr.to_raw()?;
            let size = io_mem_size(attr)?;
            let raw = unsafe { rknn_sys::rknn_create_mem2(self.context, size, alloc_flags) };
            if raw.is_null() {
                return Err(Error("rknn_create_mem2 failed.".to_string()));
            }
            self.bind_io_mem(raw, &mut raw_attr)
        }

        fn bind_io_mem(
            &mut self,
            raw: *mut rknn_sys::rknn_tensor_mem,
            raw_attr: &mut rknn_sys::_rknn_tensor_attr,
        ) -> Result<RknnIoMemId, Error> {
            // Owns `raw` from here on, so it is released on every path below.
            let memory = RknnTensorMemory {
                context: self.context,
                raw,
                _owner: PhantomData,
            };
            let result = unsafe { rknn_sys::rknn_set_io_mem(self.context, memory.raw, raw_attr) };
            if result != 0 {
                return rkerr!("rknn_set_io_mem failed.", result);
            }
            self.io_mems.0.push(memory);
            Ok(RknnIoMemId(self.io_mems.0.len() - 1))
        }

        /// Read or write memory bound with [`Rknn::set_io_mem`].
        ///
        /// The returned [`RknnIoMem`] borrows `self` mutably, so drop it before calling
        /// [`Rknn::run`].
        pub fn io_mem(&mut self, id: RknnIoMemId) -> Result<RknnIoMem<'_>, Error> {
            self.io_mems
                .0
                .get_mut(id.0)
                .map(|mem| RknnIoMem { mem })
                .ok_or_else(|| Error(format!("No bound tensor memory with id {}.", id.0)))
        }

        /// Retrieve input/output information of the model.
        ///
        /// This method queries the model's input and output tensor attributes and prints them.
        ///
        /// # Returns
        ///
        /// If successful, returns `Ok(()`; otherwise, returns an `Error`.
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

        /// Get the model's output (raw version).
        ///
        /// This method returns raw output data (zero-copy) and delegates resource management to `RknnOutput<T>`.
        /// The returned `RknnOutput` automatically releases resources when dropped.
        ///
        /// # Arguments
        ///
        /// * `index` - Output tensor index (default 0 for single-output models).
        /// * `want_float` - If true, ask the runtime to convert the output to float32.
        ///
        /// # Returns
        ///
        /// If successful, returns a `RknnOutput<'a, T>`; otherwise, returns an `Error`.
        pub fn outputs_get_by_index<'a, T: Pod + Copy + 'static>(
            &'a self,
            index: u32,
            want_float: bool,
        ) -> Result<RknnOutput<'a, T>, Error> {
            // IMPORTANT: The RKNN 2.3.x runtime internally iterates ALL model outputs
            // regardless of the n_outputs argument. We must allocate a full array
            // (size = n_model_output) so that the runtime never reads past the end.
            let n_total = self.io_num()?.n_output;
            if index >= n_total {
                return Err(Error(format!(
                    "output index {} out of range (model has {} outputs)",
                    index, n_total
                )));
            }

            // Zero all structs (including padding) to ensure the runtime reads clean data.
            let mut all_raws: Vec<rknn_sys::rknn_output> = (0..n_total)
                .map(|i| {
                    let mut o: rknn_sys::rknn_output = unsafe { mem::zeroed() };
                    o.want_float = if want_float { 1 } else { 0 };
                    o.is_prealloc = 0;
                    o.index = i;
                    o.buf = std::ptr::null_mut();
                    o.size = 0;
                    o
                })
                .collect();

            let result = unsafe {
                rknn_sys::rknn_outputs_get(
                    self.context,
                    n_total,
                    all_raws.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            if result != 0 {
                return rkerr!("rknn_outputs_get failed.", result);
            }

            let desired = &all_raws[index as usize];
            if desired.buf.is_null() {
                // Release all before returning error
                unsafe {
                    rknn_sys::rknn_outputs_release(self.context, n_total, all_raws.as_mut_ptr());
                }
                return Err(Error(format!(
                    "rknn_outputs_get returned null buffer for output index {}",
                    index
                )));
            }
            let element_size = mem::size_of::<T>();
            let num_elements = desired.size as usize / element_size;
            let t_slice = unsafe { slice::from_raw_parts(desired.buf as *const T, num_elements) };

            Ok(RknnOutput {
                context: self.context,
                memory: t_slice,
                all_raws,
            })
        }

        /// Get the model's first output as float32.
        ///
        /// Convenience wrapper around [`Self::outputs_get_by_index`] for single-output models.
        /// Asks the runtime to convert the output to float32 (`want_float = true`).
        pub fn outputs_get<'a, T: Pod + Copy + 'static>(
            &'a self,
        ) -> Result<RknnOutput<'a, T>, Error> {
            self.outputs_get_by_index(0, true)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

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
}

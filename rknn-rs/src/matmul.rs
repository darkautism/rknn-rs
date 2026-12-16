//! Matrix multiplication on the NPU (`rknn_matmul_api.h`).
//!
//! [`RknnMatmul`] owns the context and the A, B and C buffers, so nothing needs to be
//! allocated, bound or released by hand:
//!
//! ```no_run
//! use rknn_rs::prelude::*;
//! let info = RknnMatmulInfo::new(4, 64, 32, RknnMatmulType::Int8MmInt8ToInt32);
//! let mut mm = RknnMatmul::new(&info)?;
//! mm.a_mut::<i8>()?.fill(1);
//! mm.b_mut::<i8>()?.fill(2);
//! mm.run()?;
//! let c: &[i32] = mm.c()?;
//! # let _ = c;
//! # Ok::<(), Error>(())
//! ```

use crate::context::{Context, ContextKind};
use crate::error::Error;
use crate::memory::RknnTensorMemory;
use crate::rkerr;
use crate::rknn_sys;
use crate::tensor::{c_char_array_to_string, string_to_c_char_array, RknnCoreMask, RknnTensorType};
use bytemuck::Pod;
use std::{cell::Cell, marker::PhantomData, mem, os::raw::c_void, ptr, sync::Arc};

/// Data types of A, B and C (`rknn_matmul_type`), named `A_MM_B_TO_C`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum RknnMatmulType {
    Float16MmFloat16ToFloat32 = 1,
    Int8MmInt8ToInt32 = 2,
    Int8MmInt8ToInt8 = 3,
    Float16MmFloat16ToFloat16 = 4,
    Float16MmInt8ToFloat32 = 5,
    Float16MmInt8ToFloat16 = 6,
    Float16MmInt4ToFloat32 = 7,
    Float16MmInt4ToFloat16 = 8,
    Int8MmInt8ToFloat32 = 9,
    Int4MmInt4ToInt16 = 10,
    Int8MmInt4ToInt32 = 11,
    Float16MmInt4ToBfloat16 = 12,
    Int8MmInt4ToFloat16 = 15,
}

impl RknnMatmulType {
    /// Bits per element of A, B and C.
    pub fn bits(self) -> (u64, u64, u64) {
        use RknnMatmulType::*;
        match self {
            Float16MmFloat16ToFloat32 => (16, 16, 32),
            Int8MmInt8ToInt32 => (8, 8, 32),
            Int8MmInt8ToInt8 => (8, 8, 8),
            Float16MmFloat16ToFloat16 => (16, 16, 16),
            Float16MmInt8ToFloat32 => (16, 8, 32),
            Float16MmInt8ToFloat16 => (16, 8, 16),
            Float16MmInt4ToFloat32 => (16, 4, 32),
            Float16MmInt4ToFloat16 => (16, 4, 16),
            Int8MmInt8ToFloat32 => (8, 8, 32),
            Int4MmInt4ToInt16 => (4, 4, 16),
            Int8MmInt4ToInt32 => (8, 4, 32),
            Float16MmInt4ToBfloat16 => (16, 4, 16),
            Int8MmInt4ToFloat16 => (8, 4, 16),
        }
    }
}

/// Memory layout of B, or of A and C (`rknn_matmul_layout`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum RknnMatmulLayout {
    #[default]
    Normal = 0,
    /// The NPU's own layout. Convert B with [`RknnMatmul::write_b_normal`].
    Native = 1,
    /// Transposed normal layout.
    TransposedNormal = 2,
}

/// Quantisation of B (`rknn_matmul_quant_type`). A and C only support `PerLayerSym`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum RknnMatmulQuantType {
    #[default]
    PerLayerSym = 0,
    PerLayerAsym = 1,
    PerChannelSym = 2,
    PerChannelAsym = 3,
    /// Needs [`RknnMatmulInfo::group_size`].
    PerGroupSym = 4,
    PerGroupAsym = 5,
}

/// M, K and N of one matrix multiplication (`rknn_matmul_shape`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RknnMatmulShape {
    pub m: i32,
    pub k: i32,
    pub n: i32,
}

/// Matrix multiplication settings (`rknn_matmul_info`). See the RKNN docs for the
/// alignment each SoC needs for K and N.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RknnMatmulInfo {
    pub m: i32,
    pub k: i32,
    pub n: i32,
    pub type_: RknnMatmulType,
    pub b_layout: RknnMatmulLayout,
    pub b_quant_type: RknnMatmulQuantType,
    pub ac_layout: RknnMatmulLayout,
    pub ac_quant_type: RknnMatmulQuantType,
    pub iommu_domain_id: i32,
    /// Group size for per-group quantisation of B.
    pub group_size: i16,
}

impl RknnMatmulInfo {
    /// Normal layouts and per-layer quantisation.
    pub fn new(m: i32, k: i32, n: i32, type_: RknnMatmulType) -> Self {
        RknnMatmulInfo {
            m,
            k,
            n,
            type_,
            b_layout: RknnMatmulLayout::Normal,
            b_quant_type: RknnMatmulQuantType::PerLayerSym,
            ac_layout: RknnMatmulLayout::Normal,
            ac_quant_type: RknnMatmulQuantType::PerLayerSym,
            iommu_domain_id: 0,
            group_size: 0,
        }
    }

    fn to_raw(self) -> rknn_sys::rknn_matmul_info {
        // SAFETY: plain C struct of integers; zero is valid for each.
        let mut raw: rknn_sys::rknn_matmul_info = unsafe { mem::zeroed() };
        raw.M = self.m;
        raw.K = self.k;
        raw.N = self.n;
        raw.type_ = self.type_ as _;
        raw.B_layout = self.b_layout as i16;
        raw.B_quant_type = self.b_quant_type as i16;
        raw.AC_layout = self.ac_layout as i16;
        raw.AC_quant_type = self.ac_quant_type as i16;
        raw.iommu_domain_id = self.iommu_domain_id;
        raw.group_size = self.group_size;
        raw
    }

    fn check(&self) -> Result<(), Error> {
        if self.m <= 0 || self.k <= 0 || self.n <= 0 {
            return Err(Error(format!(
                "M, K and N must be positive, got {}x{}x{}.",
                self.m, self.k, self.n
            )));
        }
        if matches!(
            self.b_quant_type,
            RknnMatmulQuantType::PerGroupSym | RknnMatmulQuantType::PerGroupAsym
        ) && self.group_size <= 0
        {
            return Err(Error(
                "Per-group quantisation needs a positive group_size.".to_string(),
            ));
        }
        Ok(())
    }
}

/// Attributes of A, B or C (`rknn_matmul_tensor_attr`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RknnMatmulTensorAttr {
    pub name: String,
    pub dims: Vec<u32>,
    /// Size in bytes.
    pub size: u32,
    pub type_: RknnTensorType,
}

impl From<&rknn_sys::rknn_matmul_tensor_attr> for RknnMatmulTensorAttr {
    fn from(raw: &rknn_sys::rknn_matmul_tensor_attr) -> Self {
        let n_dims = (raw.n_dims as usize).min(raw.dims.len());
        RknnMatmulTensorAttr {
            name: c_char_array_to_string(&raw.name),
            dims: raw.dims[..n_dims].to_vec(),
            size: raw.size,
            type_: RknnTensorType::from_int(raw.type_ as _),
        }
    }
}

/// Attributes of A, B and C for one shape (`rknn_matmul_io_attr`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RknnMatmulIoAttr {
    pub a: RknnMatmulTensorAttr,
    pub b: RknnMatmulTensorAttr,
    pub c: RknnMatmulTensorAttr,
}

/// One of the three matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RknnMatmulOperand {
    A,
    B,
    C,
}

/// Quantisation parameters of one matrix (`rknn_quant_params`). An empty `zp` is passed
/// as none.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RknnMatmulQuantParams {
    pub scale: Vec<f32>,
    pub zp: Vec<i32>,
}

/// A matrix multiplication context with its A, B and C buffers.
///
/// The buffers belong to the context and are released with it. `run` and every write
/// take `&mut self`, and C can only be read through `&self`, so no buffer is ever read or
/// written while the NPU uses it. `RknnMatmul` is `Send` but not `Sync`.
///
/// ```compile_fail
/// fn needs_sync<T: Sync>() {}
/// needs_sync::<rknn_rs::prelude::RknnMatmul>();
/// ```
#[derive(Debug)]
pub struct RknnMatmul {
    a: RknnTensorMemory<'static>,
    b: RknnTensorMemory<'static>,
    c: RknnTensorMemory<'static>,
    ctx: Arc<Context>,
    info: RknnMatmulInfo,
    shapes: Vec<RknnMatmulShape>,
    raw_attrs: Vec<rknn_sys::rknn_matmul_io_attr>,
    current: usize,
    dynamic: bool,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: the buffers and the context handle are used only through this one value, which
// needs `&mut self` to call the runtime and is not `Sync`, so moving it to another thread
// moves every user of the handle with it.
unsafe impl Send for RknnMatmul {}

fn operand_attr(
    io: &rknn_sys::rknn_matmul_io_attr,
    which: RknnMatmulOperand,
) -> &rknn_sys::rknn_matmul_tensor_attr {
    match which {
        RknnMatmulOperand::A => &io.A,
        RknnMatmulOperand::B => &io.B,
        RknnMatmulOperand::C => &io.C,
    }
}

impl RknnMatmul {
    /// Creates a context for one fixed shape (`rknn_matmul_create`) and allocates and
    /// binds A, B and C.
    pub fn new(info: &RknnMatmulInfo) -> Result<Self, Error> {
        info.check()?;
        let mut raw_info = info.to_raw();
        // SAFETY: plain C struct of integers and byte arrays.
        let mut io: rknn_sys::rknn_matmul_io_attr = unsafe { mem::zeroed() };
        let mut handle: rknn_sys::rknn_matmul_ctx = 0;
        // SAFETY: all three pointers are valid for the call.
        let result = unsafe { rknn_sys::rknn_matmul_create(&mut handle, &mut raw_info, &mut io) };
        if result != 0 {
            return rkerr!("rknn_matmul_create failed.", result);
        }
        let ctx = Arc::new(Context::new(handle, ContextKind::Matmul, None, None));
        let shape = RknnMatmulShape {
            m: info.m,
            k: info.k,
            n: info.n,
        };
        Self::with_buffers(ctx, *info, vec![shape], vec![io], false)
    }

    /// Creates a context that can switch between `shapes`
    /// (`rknn_matmul_create_dynamic_shape`). The buffers are sized for the largest shape;
    /// the first shape is selected. `info`'s own M, K and N are ignored.
    pub fn new_dynamic(info: &RknnMatmulInfo, shapes: &[RknnMatmulShape]) -> Result<Self, Error> {
        let first = shapes
            .first()
            .ok_or_else(|| Error("new_dynamic needs at least one shape.".to_string()))?;
        let mut info = *info;
        info.m = first.m;
        info.k = first.k;
        info.n = first.n;
        for s in shapes {
            RknnMatmulInfo {
                m: s.m,
                k: s.k,
                n: s.n,
                ..info
            }
            .check()?;
        }
        let shape_num = i32::try_from(shapes.len())
            .map_err(|_| Error("Too many matmul shapes.".to_string()))?;
        let mut raw_info = info.to_raw();
        let mut raw_shapes: Vec<rknn_sys::rknn_matmul_shape> = shapes
            .iter()
            .map(|s| rknn_sys::rknn_matmul_shape {
                M: s.m,
                K: s.k,
                N: s.n,
            })
            .collect();
        // SAFETY: plain C structs of integers and byte arrays.
        let mut ios: Vec<rknn_sys::rknn_matmul_io_attr> = (0..shapes.len())
            .map(|_| unsafe { mem::zeroed() })
            .collect();
        let mut handle: rknn_sys::rknn_matmul_ctx = 0;
        // SAFETY: `raw_shapes` and `ios` both hold `shape_num` entries; every pointer is
        // valid for the call.
        let result = unsafe {
            rknn_sys::rknn_matmul_create_dynamic_shape(
                &mut handle,
                &mut raw_info,
                shape_num,
                raw_shapes.as_mut_ptr(),
                ios.as_mut_ptr(),
            )
        };
        if result != 0 {
            return rkerr!("rknn_matmul_create_dynamic_shape failed.", result);
        }
        let ctx = Arc::new(Context::new(handle, ContextKind::Matmul, None, None));
        Self::with_buffers(ctx, info, shapes.to_vec(), ios, true)
    }

    fn with_buffers(
        ctx: Arc<Context>,
        info: RknnMatmulInfo,
        shapes: Vec<RknnMatmulShape>,
        raw_attrs: Vec<rknn_sys::rknn_matmul_io_attr>,
        dynamic: bool,
    ) -> Result<Self, Error> {
        let max = |which| {
            raw_attrs
                .iter()
                .map(|io| operand_attr(io, which).size as u64)
                .max()
                .unwrap_or(0)
        };
        let a = RknnTensorMemory::alloc(&ctx, max(RknnMatmulOperand::A), None)?.into_static();
        let b = RknnTensorMemory::alloc(&ctx, max(RknnMatmulOperand::B), None)?.into_static();
        let c = RknnTensorMemory::alloc(&ctx, max(RknnMatmulOperand::C), None)?.into_static();
        let mut mm = RknnMatmul {
            a,
            b,
            c,
            ctx,
            info,
            shapes,
            raw_attrs,
            current: 0,
            dynamic,
            _not_sync: PhantomData,
        };
        mm.select(0)?;
        Ok(mm)
    }

    fn handle(&self) -> rknn_sys::rknn_matmul_ctx {
        self.ctx.handle
    }

    /// Selects shape `index` (and binds the buffers for it).
    fn select(&mut self, index: usize) -> Result<(), Error> {
        let shape = self.shapes[index];
        if self.dynamic {
            let mut raw = rknn_sys::rknn_matmul_shape {
                M: shape.m,
                K: shape.k,
                N: shape.n,
            };
            // SAFETY: `raw` is one of the shapes the context was created with.
            let result =
                unsafe { rknn_sys::rknn_matmul_set_dynamic_shape(self.handle(), &mut raw) };
            if result != 0 {
                return rkerr!("rknn_matmul_set_dynamic_shape failed.", result);
            }
        }
        let mut io = self.raw_attrs[index];
        for (mem, attr) in [
            (&self.a, &mut io.A),
            (&self.b, &mut io.B),
            (&self.c, &mut io.C),
        ] {
            // SAFETY: every buffer is at least as large as the largest size the runtime
            // reported for that matrix, belongs to this context, and lives as long as
            // `self`; `&mut self` keeps every other use of them out during the call.
            let result =
                unsafe { rknn_sys::rknn_matmul_set_io_mem(self.handle(), mem.raw_ptr(), attr) };
            if result != 0 {
                return rkerr!("rknn_matmul_set_io_mem failed.", result);
            }
        }
        self.current = index;
        Ok(())
    }

    /// Switches a dynamic context to another of its shapes. A, B and C keep their bytes,
    /// laid out for the old shape, so write A and B again before running.
    pub fn set_shape(&mut self, shape: RknnMatmulShape) -> Result<(), Error> {
        let index = self
            .shapes
            .iter()
            .position(|s| *s == shape)
            .ok_or_else(|| Error(format!("{:?} is not one of this context's shapes.", shape)))?;
        if !self.dynamic && index != self.current {
            return Err(Error("This context has a fixed shape.".to_string()));
        }
        self.select(index)
    }

    /// Every shape this context accepts.
    pub fn shapes(&self) -> &[RknnMatmulShape] {
        &self.shapes
    }

    /// The selected shape.
    pub fn shape(&self) -> RknnMatmulShape {
        self.shapes[self.current]
    }

    /// Attributes of A, B and C for the selected shape.
    pub fn io_attr(&self) -> RknnMatmulIoAttr {
        let io = &self.raw_attrs[self.current];
        RknnMatmulIoAttr {
            a: (&io.A).into(),
            b: (&io.B).into(),
            c: (&io.C).into(),
        }
    }

    fn current_size(&self, which: RknnMatmulOperand) -> usize {
        operand_attr(&self.raw_attrs[self.current], which).size as usize
    }

    fn bytes_of<'m>(mem: &'m RknnTensorMemory<'static>, size: usize) -> Result<&'m [u8], Error> {
        Ok(&mem.as_bytes()?[..size])
    }

    fn bytes_of_mut<'m>(
        mem: &'m mut RknnTensorMemory<'static>,
        size: usize,
    ) -> Result<&'m mut [u8], Error> {
        Ok(&mut mem.as_bytes_mut()?[..size])
    }

    /// A for the selected shape.
    pub fn a_bytes_mut(&mut self) -> Result<&mut [u8], Error> {
        let size = self.current_size(RknnMatmulOperand::A);
        Self::bytes_of_mut(&mut self.a, size)
    }

    /// B for the selected shape.
    pub fn b_bytes_mut(&mut self) -> Result<&mut [u8], Error> {
        let size = self.current_size(RknnMatmulOperand::B);
        Self::bytes_of_mut(&mut self.b, size)
    }

    /// C (the result) for the selected shape.
    pub fn c_bytes(&self) -> Result<&[u8], Error> {
        Self::bytes_of(&self.c, self.current_size(RknnMatmulOperand::C))
    }

    /// A viewed as `T` (for example `i8`, or `u16` holding f16 bits).
    pub fn a_mut<T: Pod>(&mut self) -> Result<&mut [T], Error> {
        cast_mut(self.a_bytes_mut()?, "A")
    }

    /// B viewed as `T`.
    pub fn b_mut<T: Pod>(&mut self) -> Result<&mut [T], Error> {
        cast_mut(self.b_bytes_mut()?, "B")
    }

    /// C viewed as `T`.
    pub fn c<T: Pod>(&self) -> Result<&[T], Error> {
        bytemuck::try_cast_slice(self.c_bytes()?)
            .map_err(|e| Error(format!("C cannot be viewed as that type: {:?}", e)))
    }

    /// Converts B from normal layout to the native layout and writes it
    /// (`rknn_B_normal_layout_to_native_layout`). Needs `b_layout: Native`; `b_normal` is
    /// K×N elements of B's type for the selected shape.
    pub fn write_b_normal(&mut self, b_normal: &[u8]) -> Result<(), Error> {
        if self.info.b_layout != RknnMatmulLayout::Native {
            return Err(Error(
                "write_b_normal needs b_layout: RknnMatmulLayout::Native; write B directly otherwise."
                    .to_string(),
            ));
        }
        let shape = self.shape();
        let (_, b_bits, _) = self.info.type_.bits();
        let need = (shape.k as u64 * shape.n as u64 * b_bits).div_ceil(8);
        if b_normal.len() as u64 != need {
            return Err(Error(format!(
                "B in normal layout is {} bytes for K={} N={}, got {}.",
                need,
                shape.k,
                shape.n,
                b_normal.len()
            )));
        }
        let out_len = self.current_size(RknnMatmulOperand::B);
        if (out_len as u64) < need {
            return Err(Error(format!(
                "The runtime reported {} bytes for native B, less than the {} bytes of input.",
                out_len, need
            )));
        }
        // Keep the runtime's own reading of the input buffer away from caller memory it
        // might write: hand it a private copy.
        let mut input = b_normal.to_vec();
        let mut raw_info = RknnMatmulInfo {
            m: shape.m,
            k: shape.k,
            n: shape.n,
            ..self.info
        }
        .to_raw();
        let out = self.b_bytes_mut()?.as_mut_ptr();
        // SAFETY: `input` holds the K×N normal-layout matrix; `out` points at the bound B
        // buffer, at least as large as the native size the runtime reported for this
        // shape. Nothing else uses either buffer during the call (`&mut self`).
        let result = unsafe {
            rknn_sys::rknn_B_normal_layout_to_native_layout(
                input.as_mut_ptr() as *mut c_void,
                out as *mut c_void,
                shape.k,
                shape.n,
                &mut raw_info,
            )
        };
        if result != 0 {
            return rkerr!("rknn_B_normal_layout_to_native_layout failed.", result);
        }
        Ok(())
    }

    pub fn set_core_mask(&mut self, core_mask: RknnCoreMask) -> Result<(), Error> {
        // SAFETY: plain call on a live context, not used elsewhere (`&mut self`).
        let result = unsafe {
            rknn_sys::rknn_matmul_set_core_mask(
                self.handle(),
                core_mask as rknn_sys::rknn_core_mask,
            )
        };
        if result != 0 {
            return rkerr!("rknn_matmul_set_core_mask failed.", result);
        }
        Ok(())
    }

    fn raw_params(
        &self,
        which: RknnMatmulOperand,
        scale: &mut Vec<f32>,
        zp: &mut Vec<i32>,
        scale_len: usize,
        zp_len: usize,
    ) -> Result<rknn_sys::rknn_quant_params, Error> {
        let to_i32 = |n: usize| {
            i32::try_from(n).map_err(|_| Error("Too many quantisation values.".to_string()))
        };
        // SAFETY: plain C struct; a zeroed one has null pointers and zero lengths.
        let mut raw: rknn_sys::rknn_quant_params = unsafe { mem::zeroed() };
        let name = c_char_array_to_string(&operand_attr(&self.raw_attrs[self.current], which).name);
        string_to_c_char_array(&name, &mut raw.name);
        raw.scale_len = to_i32(scale_len)?;
        raw.zp_len = to_i32(zp_len)?;
        raw.scale = if scale.is_empty() {
            ptr::null_mut()
        } else {
            scale.as_mut_ptr()
        };
        raw.zp = if zp.is_empty() {
            ptr::null_mut()
        } else {
            zp.as_mut_ptr()
        };
        Ok(raw)
    }

    /// Sets the quantisation of one matrix (`rknn_matmul_set_quant_params`). The runtime
    /// copies the values.
    pub fn set_quant_params(
        &mut self,
        which: RknnMatmulOperand,
        params: &RknnMatmulQuantParams,
    ) -> Result<(), Error> {
        let mut scale = params.scale.clone();
        let mut zp = params.zp.clone();
        let (scale_len, zp_len) = (scale.len(), zp.len());
        let mut raw = self.raw_params(which, &mut scale, &mut zp, scale_len, zp_len)?;
        // SAFETY: `raw` points at private copies holding exactly `scale_len` / `zp_len`
        // values, alive for the call.
        let result = unsafe { rknn_sys::rknn_matmul_set_quant_params(self.handle(), &mut raw) };
        if result != 0 {
            return rkerr!("rknn_matmul_set_quant_params failed.", result);
        }
        Ok(())
    }

    /// Per-channel quantisation of B as the runtime applies it
    /// (`rknn_matmul_get_quant_params`, `Int8MmInt8ToInt32` only). Returns the parameters
    /// the runtime filled in and the single output scale it reports.
    pub fn b_quant_params(
        &mut self,
        params: &RknnMatmulQuantParams,
    ) -> Result<(RknnMatmulQuantParams, f32), Error> {
        // The runtime may write up to one value per column, so every buffer has room for
        // N entries even when fewer are passed in.
        let n = self.shape().n.max(1) as usize;
        let mut scale = params.scale.clone();
        let mut zp = params.zp.clone();
        let (scale_len, zp_len) = (scale.len(), zp.len());
        scale.resize(scale_len.max(n), 0.0);
        zp.resize(zp_len.max(n), 0);
        let mut raw =
            self.raw_params(RknnMatmulOperand::B, &mut scale, &mut zp, scale_len, zp_len)?;
        let mut out = vec![0f32; n];
        // SAFETY: every buffer the runtime may write holds at least N values and stays
        // alive for the call; the values are read back from our own buffers, never from
        // pointers the runtime may have changed in `raw`.
        let result = unsafe {
            rknn_sys::rknn_matmul_get_quant_params(self.handle(), &mut raw, out.as_mut_ptr())
        };
        if result != 0 {
            return rkerr!("rknn_matmul_get_quant_params failed.", result);
        }
        scale.truncate(scale_len);
        zp.truncate(zp_len);
        Ok((RknnMatmulQuantParams { scale, zp }, out[0]))
    }

    /// Runs the multiplication (`rknn_matmul_run`); read the result with [`RknnMatmul::c`].
    pub fn run(&mut self) -> Result<(), Error> {
        // SAFETY: `&mut self` means no borrow of A, B or C is alive while the NPU uses them.
        let result = unsafe { rknn_sys::rknn_matmul_run(self.handle()) };
        if result != 0 {
            return rkerr!("rknn_matmul_run failed.", result);
        }
        Ok(())
    }
}

fn cast_mut<'a, T: Pod>(bytes: &'a mut [u8], what: &str) -> Result<&'a mut [T], Error> {
    bytemuck::try_cast_slice_mut(bytes)
        .map_err(|e| Error(format!("{} cannot be viewed as that type: {:?}", what, e)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn info_rejects_bad_shapes() {
        let ok = RknnMatmulInfo::new(1, 32, 32, RknnMatmulType::Int8MmInt8ToInt32);
        assert!(ok.check().is_ok());
        assert!(RknnMatmulInfo { k: 0, ..ok }.check().is_err());
        assert!(RknnMatmulInfo { m: -1, ..ok }.check().is_err());
        let group = RknnMatmulInfo {
            b_quant_type: RknnMatmulQuantType::PerGroupSym,
            ..ok
        };
        assert!(group.check().is_err());
        assert!(RknnMatmulInfo {
            group_size: 32,
            ..group
        }
        .check()
        .is_ok());
    }

    #[test]
    fn info_to_raw_keeps_fields() {
        let info = RknnMatmulInfo {
            b_layout: RknnMatmulLayout::Native,
            b_quant_type: RknnMatmulQuantType::PerChannelSym,
            group_size: 7,
            ..RknnMatmulInfo::new(2, 64, 96, RknnMatmulType::Float16MmInt4ToFloat32)
        };
        let raw = info.to_raw();
        assert_eq!((raw.M, raw.K, raw.N), (2, 64, 96));
        assert_eq!(raw.type_, 7);
        assert_eq!(raw.B_layout, 1);
        assert_eq!(raw.B_quant_type, 2);
        assert_eq!(raw.group_size, 7);
    }

    #[test]
    fn matmul_is_send() {
        fn needs_send<T: Send>() {}
        needs_send::<RknnMatmul>();
    }
}

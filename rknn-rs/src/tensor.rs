//! Plain data types: tensor attributes, enums and query results.

use crate::error::Error;
use crate::rknn_sys;
use std::{mem, os::raw::c_char, slice};

pub(crate) fn c_char_array_to_string(chars: &[c_char]) -> String {
    let end = chars.iter().position(|&c| c == 0).unwrap_or(chars.len());
    // SAFETY: `end <= chars.len()`, and `c_char` has the size and alignment of `u8`.
    let bytes = unsafe { slice::from_raw_parts(chars.as_ptr().cast::<u8>(), end) };
    String::from_utf8_lossy(bytes).into_owned()
}

pub(crate) fn string_to_c_char_array<const N: usize>(s: &str, out: &mut [c_char; N]) {
    let bytes = s.as_bytes();
    let len = bytes.len().min(N.saturating_sub(1));
    for (dst, src) in out.iter_mut().zip(&bytes[..len]) {
        *dst = *src as c_char;
    }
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
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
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
    /// Bits one element of this type takes, or `None` for [`RknnTensorType::TypeMax`].
    pub fn bits(self) -> Option<u64> {
        match self {
            RknnTensorType::Int4 => Some(4),
            RknnTensorType::Int8 | RknnTensorType::Uint8 | RknnTensorType::Boolean => Some(8),
            RknnTensorType::Float16
            | RknnTensorType::BFloat16
            | RknnTensorType::Int16
            | RknnTensorType::Uint16 => Some(16),
            RknnTensorType::Float32 | RknnTensorType::Int32 | RknnTensorType::Uint32 => Some(32),
            RknnTensorType::Int64 => Some(64),
            RknnTensorType::TypeMax => None,
        }
    }

    /// Bytes that `n_elems` densely packed elements of this type take.
    pub fn bytes_for(self, n_elems: u64) -> Option<u64> {
        let bits = self.bits()?;
        n_elems.checked_mul(bits).map(|b| b.div_ceil(8))
    }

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
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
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

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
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

#[derive(Debug, Clone, PartialEq)]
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
    /// True when both describe the same memory layout: format, shape and strides.
    /// Type, quantisation and `pass_through` may differ.
    pub(crate) fn same_layout(&self, other: &RknnTensorAttr) -> bool {
        self.fmt == other.fmt
            && self.n_dims == other.n_dims
            && self.dims == other.dims
            && self.n_elems == other.n_elems
            && self.w_stride == other.w_stride
            && self.h_stride == other.h_stride
    }

    pub(crate) fn to_raw(&self) -> Result<rknn_sys::_rknn_tensor_attr, Error> {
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

        string_to_c_char_array(&self.name, &mut raw.name);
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

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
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

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum RknnMemSyncMode {
    ToDevice = 0x1,
    FromDevice = 0x2,
    Bidirectional = 0x3,
}

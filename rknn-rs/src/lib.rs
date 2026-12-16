//! Safe bindings for the Rockchip RKNN runtime (`librknnrt`).
//!
//! Everything is in [`prelude`]:
//!
//! - [`prelude::Rknn`] loads a model (from a file, from memory or with
//!   [`prelude::RknnOptions`]), sets inputs, runs it and reads outputs.
//! - [`prelude::RknnMatmul`] runs matrix multiplications on the NPU.
//!
//! Every runtime resource (contexts, tensor memory, outputs, decryption keys) is owned
//! by a Rust value and released when it drops, and borrows keep a buffer from being used
//! while the NPU writes it. No `unsafe` is needed in user code.
#![allow(non_camel_case_types)]

use rknn_sys_rs as rknn_sys;

mod context;
pub mod error;
mod matmul;
mod memory;
mod model;
mod tensor;

/// Prelude module for RKNN (Rockchip Neural Network) related functionality.
///
/// This module contains commonly used types and functions for interacting with RKNN, making it convenient for use in other modules.
pub mod prelude {
    pub use crate::error::Error;
    pub use crate::matmul::*;
    pub use crate::memory::*;
    pub use crate::model::*;
    pub use crate::tensor::*;
}

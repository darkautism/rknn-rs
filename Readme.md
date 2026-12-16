# RKNN for rust [![dependency status](https://deps.rs/repo/github/darkautism/rknn-rs/status.svg)](https://deps.rs/repo/github/darkautism/rknn-rs)

## Features

  * **Rusty API**: Encapsulates the C-based `rknn_api` into safe Rust structs and methods.
  * **Resource Management**: Implements resource release mechanisms to prevent memory leaks.

## Version compatibility

| Component | Version |
| --- | --- |
| rknn-rs | 0.3.0 |
| rknn-sys-rs | 0.2.0 |
| RKNN Toolkit | 2.5.0 |

## Changelog

Migrating to version 0.2.x or 0.3.x involves API changes. Please refer to the Change log for details.

[Changelog](CHANGELOG.md)

## rknnmrt support

Just add the `rknnmrt` feature gate into your `Cargo.toml`.

## Example

```rust
use rknn_rs::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut rknn = Rknn::new("/home/kautism/SenseVoiceSmall-RKNN2/sense-voice-encoder.rknn")?;
    rknn.input_set_slice(
        0,                    // Set according to your input index
        &flattened_input,     // Borrowed input slice (no extra clone)
        false,                // Usually false, unless the model requires special handling
        RknnTensorType::Float32,
        RknnTensorFormat::NCHW,
    )?;
    rknn.run()?;

    let asr_output = rknn.outputs_get::<f32>()?;
    // Do something with the data. `asr_output` borrows `rknn`, so drop it (or copy it
    // with `rknn.output_to_vec`) before the next run.
    Ok(())
}
```

## Loading options

`RknnOptions` covers the `rknn_init` flags: priority, performance collection, SRAM, GPU
fallback, weight sharing, outside memory and the decryption key.

```rust
use rknn_rs::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut rknn = RknnOptions::new()
        .priority(RknnPriority::Medium)
        .collect_perf(true)
        .load("model.rknn")?;
    rknn.run()?;
    println!("{:?}\n{}", rknn.perf_run()?, rknn.perf_detail()?);

    // A second context sharing the weights, for another thread.
    let mut second = rknn.duplicate()?;
    std::thread::spawn(move || second.run()).join().unwrap()?;
    Ok(())
}
```

## Thread safety

`Rknn` and `RknnMatmul` are `Send` but not `Sync`: one context is never used from two threads
at once. Everything that makes the runtime read or write (`input_set`, `run`, `outputs_get`,
binding memory) takes `&mut self`, and outputs and bound memory borrow the model, so they
cannot be read while a run writes them. Use `duplicate` for parallel inference.

## Matrix multiplication

```rust
use rknn_rs::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let info = RknnMatmulInfo::new(4, 64, 32, RknnMatmulType::Int8MmInt8ToInt32);
    let mut mm = RknnMatmul::new(&info)?; // allocates and binds A, B and C
    mm.a_mut::<i8>()?.fill(1);
    mm.b_mut::<i8>()?.fill(2);
    mm.run()?;
    let c: &[i32] = mm.c()?;
    println!("{:?}", &c[..4]);
    Ok(())
}
```

## Encrypted models

RKNN Toolkit 2.5.0 can encrypt a model. Load it with the matching key envelope; this needs a
2.5.0 or newer `librknnrt`.

```rust
use rknn_rs::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let key = std::fs::read("model.key")?;
    let mut rknn = Rknn::new_encrypted("model.rknn", &key)?;
    // The Rknn keeps its own copy of the key, so `key` can be dropped now.
    drop(key);
    // Use `rknn` like any other model.
    Ok(())
}
```

## RV1103 zero-copy inference

RV1103 uses bound tensor memory instead of `input_set` / `outputs_get`. Model loading,
queries, `run`, and resource cleanup use the same `Rknn` API as on other chips.

```rust
use rknn_rs::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut rknn = Rknn::new("model.rknn")?;
    let model_info = rknn.model_info()?;

    // Change type_ / fmt on a cloned attr first if your model needs that.
    let input = rknn.set_io_mem(&model_info.input_attrs[0])?;
    let output = rknn.set_io_mem(&model_info.output_attrs[0])?;

    {
        let mut input_mem = rknn.io_mem(input)?;
        // Input bytes laid out as the input attr describes (fmt, type_). If
        // size_with_stride != size, each row must be padded to w_stride.
        let flattened_input: Vec<u8> = vec![0; input_mem.size()? as usize];
        input_mem.write_slice(&flattened_input)?;
    }

    rknn.run()?;

    // Native output data; interpret it using the output attr's type_ and quantization.
    let output_mem = rknn.io_mem(output)?;
    let _output: &[u8] = output_mem.as_bytes()?;
    // No rknn_outputs_get / outputs_get call is needed.
    Ok(())
}
```

For models with multiple tensors, call `set_io_mem` once per input and output with its
`RknnTensorAttr`. The `Rknn` owns every bound buffer and releases it with `rknn_destroy_mem`
when it is dropped, so the runtime never sees freed memory. `io_mem` borrows the `Rknn`
mutably, which is why the input view above is dropped before `run`.

## LICENSE

MIT

## Contributing

Issues and Pull Requests are welcome\! If you find any missing API bindings or have ideas for better implementations, please feel free to share. Any contributions will be automatically covered under the MIT LICENSE.

## Example project

![Sense Voice Small rknn using rust](https://github.com/darkautism/sensevoice-rs)


## Support the Project

If this project has saved you time or helped you in your workflow, consider supporting its continued development. Your contribution helps me keep the project maintained and feature-rich!

[![][ko-fi-shield]][ko-fi-link]
[![][paypal-shield]][paypal-link]


<!-- Link Definitions -->
[ko-fi-shield]: https://img.shields.io/badge/Ko--fi-F16061?style=for-the-badge&logo=ko-fi&logoColor=white
[ko-fi-link]: https://ko-fi.com/kautism
[paypal-shield]: https://img.shields.io/badge/PayPal-00457C?style=for-the-badge&logo=paypal&logoColor=white
[paypal-link]: https://paypal.me/kautism

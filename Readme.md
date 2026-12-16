# RKNN for rust [![dependency status](https://deps.rs/repo/github/darkautism/rknn-rs/status.svg)](https://deps.rs/repo/github/darkautism/rknn-rs)

## Features

  * **Rusty API**: Encapsulates the C-based `rknn_api` into safe Rust structs and methods.
  * **Resource Management**: Implements resource release mechanisms to prevent memory leaks.

## Version compatibility

| Component | Version |
| --- | --- |
| rknn-rs | 0.2.4 |
| rknn-sys-rs | 0.1.2 |
| RKNN Toolkit | 2.3.2 |

## Changelog

Migrating to version 0.2.x involves API changes. Please refer to the Change log for details.

[Changelog](CHANGELOG.md)

## rknnmrt support

Just add the `rknnmrt` feature gate into your `Cargo.toml`.

## Example

```rust
use rknn_rs::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rknn = Rknn::rknn_init("/home/kautism/SenseVoiceSmall-RKNN2/sense-voice-encoder.rknn")?;
    rknn.input_set_slice(
        0,                    // Set according to your input index
        &flattened_input,     // Borrowed input slice (no extra clone)
        false,                // Usually false, unless the model requires special handling
        RknnTensorType::Float32,
        RknnTensorFormat::NCHW,
    )?;

    let asr_output = rknn.outputs_get::<f32>()?;
    // Do something with the data
    Ok(())
}
```

## RV1103 zero-copy inference

RV1103 uses bound tensor memory instead of `input_set` / `outputs_get`. Model loading,
queries, `run`, and resource cleanup use the same `Rknn` API as on other chips.

```rust
use rknn_rs::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rknn = Rknn::new("model.rknn")?;
    let model_info = rknn.model_info()?;
    let input_attr = &model_info.input_attrs[0];
    let output_attr = &model_info.output_attrs[0];

    let input_size = if input_attr.size_with_stride == 0 {
        input_attr.size
    } else {
        input_attr.size_with_stride
    };
    let mut input_mem = rknn.create_mem(input_size)?;
    let mut output_mem = rknn.create_mem(output_attr.size)?;

    rknn.set_io_mem(&mut input_mem, input_attr)?;
    rknn.set_io_mem(&mut output_mem, output_attr)?;

    // Input bytes laid out as input_attr describes (fmt, type_). If
    // size_with_stride != size, each row must be padded to w_stride.
    let flattened_input: Vec<u8> = vec![0; input_mem.size()? as usize];
    input_mem.write_slice(&flattened_input)?;
    rknn.run()?;

    // Native output data; interpret it using output_attr.type_ and quantization parameters.
    let _output: &[u8] = output_mem.as_bytes()?;
    // Do something with the data. No rknn_outputs_get / outputs_get call is needed.
    Ok(())
}
```

For models with multiple tensors, allocate and bind one `RknnTensorMemory` per input and
output using its corresponding `RknnTensorAttr`. Both allocations are released through
`rknn_destroy_mem` when they go out of scope, so keep every bound `RknnTensorMemory` alive
for as long as you keep calling `run`.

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

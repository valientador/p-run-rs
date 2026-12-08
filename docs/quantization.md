# PRK v1 and quantization

**PRK v1 (`.prk`)** is the unified little-endian binary container for all P-Run models, starting with magic bytes `PRK\0` and a 64-byte-aligned section table supporting multiple architectures:

- `ARCH_HOLOS_V1 = 1`: HolosTTS (Ukrainian 24 kHz, 27 speakers, built-in `ipa-uk` G2P, mixed FP32/FP16/Q8/Q4).
- `ARCH_SUPERTONIC_V3 = 2`: Supertonic 3 (31 languages, 44.1 kHz, 10 voices, 4 ONNX graphs + Unicode table + tensor blobs).

Every PRK v1 file stores the exact 7-byte ASCII packager tag `314rock` (`33 31 34 72 6F 63 6B`, without NUL terminator) in metadata section `SEC_AUTHOR = 8`, separate from tensor data, while preserving original model licenses and provenance in `SEC_MODEL_CONFIG`. [PRK reader](../src/prk.rs) · [HolosTTS exporter](../scripts/export_prk.py) · [Supertonic 3 exporter](../scripts/export_supertonic.py)

Each tensor has a storage type and shape. Floating-point weights can use FP32, FP16, Q8, or Q4. Integer graph constants use I64. A Q4 row stores groups of 32 weights in 18-byte blocks: a two-byte FP16 scale and 16 packed weight bytes. Q8 blocks store the scale and 32 signed bytes.

Float inference decodes stored weights for floating-point computation. W4A8 instead quantizes activations dynamically for eligible Q4 pointwise convolutions in the vector estimator. The same PRK file and denoising scheduler serve both modes. Small, Compact, and Balanced contain compatible Q4 layers. The shipped INT8 and FP32 profiles use Float.

The asymmetric path quantizes each activation group to 8-bit codes and applies the zero-point correction during dequantization. The symmetric WASM path centers activation codes at zero. The kernels use integer products with wider accumulation and convert the group result to FP32 using the activation and weight scales. The AVX2 asymmetric path bounds each product by `255 × 8`. At most 16 products contribute to a signed 16-bit lane before widening, so the worst magnitude is 32,640, within the lane's range. The scalar reference and kernel tests cover extreme codes, batch boundaries, and tails. Different quantization or floating-point operation order can produce different PCM. [Kernel implementations and tests](../src/ops/integer/mod.rs)

## Audio quality

Q4 weight storage reduces model size. W4A8 trades arithmetic precision for faster inference in eligible layers. A change in PCM can affect pronunciation, timing, or prosody. In an earlier native Compact spot check across Ukrainian, English, Korean, and Japanese, normalized Whisper transcripts matched between Float and W4A8 Asym in 16 of 16 cases. Median log-mel RMSE was 0.97 dB. These checks measure transcript and spectral agreement on a small fixture set. Listening is needed to judge naturalness and audible differences. [Matched listening samples](../README.md#listen-to-the-same-phrase)

The listening samples are the original PCM16 renders from the four-thread comparison, using models and M1 voice presets derived from Supertone Supertonic 3. [Model revisions and checksums](../benchmarks/comparative-v1/results/model-manifest.json) · [Model provenance and license](../web/model-notice.txt)

## Export a model

Export HolosTTS (`patriotyk/HolosTTS`) directly to PRK v1 (`quality`, `balanced`, `compact`, `small`, `mini`, `nano`):

```sh
python scripts/export_prk.py holos .local/holos-mlx holostts-compact.prk --profile compact
```

To rebuild Supertonic 3 from the pinned upstream ONNX release, compile the graphs directly into PRK v1:

```sh
python -m pip install numpy onnx huggingface_hub
hf download Supertone/supertonic-3 --revision 724fb5abbf5502583fb520898d45929e62f02c0b --include "onnx/*" --include "voice_styles/*.json" --local-dir .local/assets
python scripts/export_supertonic.py .local/assets supertonic-3-compact.prk --profile compact
python scripts/export_prk.py inspect supertonic-3-compact.prk
```

See the pinned input checksums and license before redistributing exports. [Source checksums](../scripts/supertonic-3.sha256) · [Model license and modifications](../web/model-notice.txt)

# PRK models

This document describes the PRK v1 model format, build variants, and published model revisions.

## 1. Binary Format (`PRK\0` v1.0)

- **Magic**: `PRK\0` (`50 52 4B 00`), `major = 1`, `minor = 0`, little-endian, 64-byte-aligned sections.
- **Architectures**:
  - `ARCH_HOLOS_V1 = 1` (`"holos-v1"`, 24 kHz, 27 voices, built-in `ipa-uk` G2P)
  - `ARCH_SUPERTONIC_V3 = 2` (`"supertonic-3"`, 44.1 kHz, 10 voices, 31 languages)
- **Author metadata (`SEC_AUTHOR = 8`)**: exact 7 ASCII bytes `314rock` (`33 31 34 72 6F 63 6B`) — no NUL terminator, no extra characters, exact lowercase, completely separate from tensor data (`SEC_TENSOR_DATA = 5`).
- **Upstream licenses & provenance**: preserved verbatim in `SEC_MODEL_CONFIG`, `LICENSE`, and `NOTICE` (`bigscience-openrail-m` / Copyright (c) 2026 Supertone Inc. for Supertonic 3; `MIT` / `patriotyk/HolosTTS` for HolosTTS).

## 2. Cargo Build Variants

One codebase, zero duplicated kernels:

| Build | Cargo invocation | WebAssembly build |
| --- | --- | --- |
| **Universal** (default) | `cargo build --release` | `python scripts/build-web.py --variant universal` |
| **Supertonic-only** | `cargo build --release --no-default-features --features supertonic` | `python scripts/build-web.py --variant supertonic` |
| **Holos-only** | `cargo build --release --no-default-features --features holos` | `python scripts/build-web.py --variant holos` |

## 3. Profiles and checksums

### `314rock/supertonic-3-prk`


| Profile | Filename | Size (bytes) | Size (MiB) | W4A8 | SHA-256 |
| --- | --- | ---: | ---: | --- | --- |
| Small | `supertonic-3-small.prk` | 74,139,520 | 70.70 | Yes | `9930f1d2c7b080baa5271fbda285995fb7366b2cf7768f8bbb285cbdcb4e42ee` |
| Compact | `supertonic-3-compact.prk` | 81,901,696 | 78.11 | Yes | `e2df8ba64eda4785d1c5e952183424fea23a1f95cc08f61207107f681a576c69` |
| Balanced | `supertonic-3-balanced.prk` | 104,579,200 | 99.73 | Yes | `913bc85ed788993e949b45a0065369c527726c9fa8f93cc80d28543be90b0f93` |
| INT8 | `supertonic-3-int8.prk` | 133,939,328 | 127.73 | No | `8307b76041f06b692739fb8169f408e4cedba19a493dd2d06952d7cecad39ccc` |
| FP32 | `supertonic-3-fp32.prk` | 397,594,624 | 379.18 | No | `b4b29bcd4c574177e1e07167adc5ea9d4e5e8ae2064b73fef8677ea22be1ab6b` |

### `314rock/holostts-prk`

Six listening-verified Ukrainian HolosTTS profiles (All-Q4 excluded):

| Profile | Filename | Size (bytes) | Size (MiB) | Integer | SHA-256 |
| --- | --- | ---: | ---: | --- | --- |
| Quality | `holostts-quality.prk` | 150,974,272 | 143.98 | Yes | `df7d4c269c3eaf63ce8d5d83851c032fdabd4cdb9d3ae4851e964bb89adcf7e0` |
| Balanced | `holostts-balanced.prk` | 127,010,624 | 121.13 | Yes | `f4079f2c60c0b283b3559396be493b6f18f7b7d0d64d0355b8a5321686777b51` |
| Compact | `holostts-compact.prk` | 121,849,664 | 116.20 | Yes | `8ca9bf4adb7b2202b65b328d937eab45b26f4ca899f4acb6ae21f49fc60d772f` |
| Small | `holostts-small.prk` | 116,992,320 | 111.57 | Yes | `6c7309bfe1c78719b9873c748ab5f4722240f84137af985792be8709f2d4d2ba` |
| Mini | `holostts-mini.prk` | 110,734,656 | 105.60 | Yes | `a0376c21c1f711e2749ecd2cc97721b650cc3cf3d70f95f13c07bb26ee87132e` |
| Nano | `holostts-nano.prk` | 98,151,744 | 93.60 | Yes | `ae74a44c80a23f3ccb6e63259daa3b9edfab147f8cbfa3d14d82ccd032fa3b01` |

## 4. Published Model Revisions

| Model repository | Revision |
| --- | --- |
| [Supertonic 3 PRK](https://huggingface.co/314rock/supertonic-3-prk/tree/01b3645b77d22abbe96d25c3e6b66697326eca56) | `01b3645b77d22abbe96d25c3e6b66697326eca56` |
| [HolosTTS PRK](https://huggingface.co/314rock/holostts-prk/tree/3b553a1d6e5661bd0ff96d9569c246a19f427d87) | `3b553a1d6e5661bd0ff96d9569c246a19f427d87` |

The SDK pins these revisions. The Pages workflow verifies the downloaded sizes and SHA-256 digests and derives the site catalogue from the same SDK profiles. When publishing a future model revision, update the affected URLs and digests in the SDK, service worker, and documentation together. [SDK profiles](../web/profiles.mjs) · [Service worker](../web/sw.js)

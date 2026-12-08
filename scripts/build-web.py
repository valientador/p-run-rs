"""Reproducibly build all WebAssembly binaries used by the browser SDK and public demo."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

TARGET = "wasm32-unknown-unknown"
PINNED_NIGHTLY = Path(__file__).with_name("wasm-nightly.txt").read_text(encoding="utf-8").strip()

STABLE_BUILDS = (
    ("simd128", "+simd128", "c-api"),
    ("relaxed-simd", "+simd128,+relaxed-simd", "c-api"),
    ("relaxed-sdot", "+simd128,+relaxed-simd", "c-api,wasm-relaxed-sdot"),
)

THREADED_BUILDS = (
    ("simd128-threads", "+simd128,+atomics,+bulk-memory,+mutable-globals", "c-api"),
    ("relaxed-simd-threads", "+simd128,+relaxed-simd,+atomics,+bulk-memory,+mutable-globals", "c-api"),
    ("relaxed-sdot-threads", "+simd128,+relaxed-simd,+atomics,+bulk-memory,+mutable-globals", "c-api,wasm-relaxed-sdot"),
)

THREAD_LINK_FLAGS = (
    "-C link-arg=--shared-memory "
    "-C link-arg=--import-memory "
    "-C link-arg=--max-memory=1073741824 "
    "-C link-arg=--export=__stack_pointer "
    "-C link-arg=--export=__wasm_init_tls "
    "-C link-arg=--export=__tls_size "
    "-C link-arg=--export=__tls_align"
)


def has_nightly_build_std(root: Path, env: dict[str, str], toolchain: str) -> bool:
    try:
        res = subprocess.run(
            ["rustc", f"+{toolchain}", "--print", "sysroot"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            return False
        sysroot = Path(res.stdout.strip())
        rust_src = sysroot / "lib" / "rustlib" / "src" / "rust" / "library" / "std"
        return rust_src.exists()
    except OSError:
        return False


VARIANT_FEATURES = {
    "universal": (False, None),
    "supertonic": (True, "supertonic"),
    "holos": (True, "holos"),
}


def build_one(
    root: Path,
    assets: Path,
    name: str,
    features_flag: str,
    cargo_features: str,
    *,
    variant: str,
    threaded: bool,
    nightly_toolchain: str,
    offline: bool,
    base_env: dict[str, str],
) -> Path:
    no_default, arch_feature = VARIANT_FEATURES[variant]
    full_features = f"{arch_feature},{cargo_features}" if arch_feature else cargo_features
    target_suffix = name if variant == "universal" else f"{variant}-{name}"
    target_dir = root / "target" / f"web-{target_suffix}"
    rustflags = f"-C target-feature={features_flag}"
    if threaded:
        rustflags = f"{rustflags} {THREAD_LINK_FLAGS}"
    env = dict(base_env, RUSTFLAGS=rustflags)
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)

    cmd = ["cargo"]
    if threaded:
        cmd.append(f"+{nightly_toolchain}")
    cmd.append("rustc")
    if offline:
        cmd.append("--offline")
    cmd.extend(["--release", "--target", TARGET])
    if threaded:
        cmd.extend(["-Z", "build-std=panic_abort,std"])
    cmd.extend([
        "--target-dir", str(target_dir),
        "--lib", "--crate-type=cdylib",
    ])
    if no_default:
        cmd.append("--no-default-features")
    cmd.extend(["--features", full_features])
    subprocess.run(cmd, cwd=root, env=env, check=True)
    destination = assets / f"p-run-{name}.wasm"
    shutil.copyfile(target_dir / TARGET / "release" / "p_run.wasm", destination)
    print(f"{destination} ({destination.stat().st_size} B) [variant={variant}]", flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description="Build P-Run WebAssembly binaries.")
    parser.add_argument(
        "--variant",
        choices=("universal", "supertonic", "holos"),
        default="universal",
        help="Architecture feature set to compile: universal (default), supertonic, or holos.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for built .wasm files (default: web/assets).",
    )
    parser.add_argument("--require-threads", action="store_true", help="Fail if nightly + rust-src is unavailable.")
    parser.add_argument("--no-threads", action="store_true", help="Build only stable single-threaded WASM binaries.")
    parser.add_argument("--nightly", default=os.environ.get("PRUN_NIGHTLY_TOOLCHAIN", PINNED_NIGHTLY),
                        help="Rustup nightly toolchain name for shared-memory threads builds.")
    parser.add_argument("--offline", action="store_true", help="Pass --offline to cargo (e.g. with vendored rust-src).")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    assets = args.out_dir if args.out_dir is not None else (root / "web" / "assets")
    assets.mkdir(parents=True, exist_ok=True)
    base_env = dict(os.environ)

    for name, tf, features in STABLE_BUILDS:
        build_one(
            root, assets, name, tf, features,
            variant=args.variant, threaded=False, nightly_toolchain=args.nightly,
            offline=args.offline, base_env=base_env,
        )

    if args.no_threads:
        return

    if not has_nightly_build_std(root, base_env, args.nightly):
        msg = (
            f"Skipping shared-memory WASM threads builds: toolchain '+{args.nightly}' with 'rust-src' component "
            "was not found."
        )
        if args.require_threads:
            print(f"ERROR: {msg}", file=sys.stderr)
            sys.exit(1)
        print(f"NOTE: {msg}", file=sys.stderr)
        return

    for name, tf, features in THREADED_BUILDS:
        build_one(
            root, assets, name, tf, features,
            variant=args.variant, threaded=True, nightly_toolchain=args.nightly,
            offline=args.offline, base_env=base_env,
        )


if __name__ == "__main__":
    main()

# Security

The active supported line is the latest alpha release of **P-Run**. Use PRK (`.prk`) packages from sources you trust and verify their SHA-256 checksums before loading. The parser checks container structure, section alignment, and bounds. Parser fuzzing and a comprehensive audit of unsafe SIMD and thread-pool code are pending.

## Reporting a vulnerability

If you already have a private channel to a maintainer, use it. GitHub private reporting may be unavailable prior to public release. You can open a [GitHub issue](https://github.com/314rock/P-Run/issues/new) titled **Private security contact requested**. Share technical details, model files, or reproduction inputs only after a maintainer establishes a private channel.

Include the affected revision, platform, runtime mode, and model provenance in the private report. Keep user text and other sensitive inputs out of the reproduction.

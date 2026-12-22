# APEX Public Sanitized Workflows

Public CI and verification workflows for the private `Grimm67123/apex` repository.

- `ci-cross-platform.yml`: macOS Apple Silicon M1 (Clang + Metal UMA), Ubuntu x86_64 (Release + Lavapipe Vulkan + ASan/UBSan), Windows x64 (MSVC).
- `verify-stage2-kld.yml`: Stage-2 parity and real-model KLD checks.
- `x86-pure-ram-head2head.yml`: x86_64 Pure-RAM head-to-head verification.

Triggered Phase 6B ARM64/Metal baseline verification: 2026-12-22T18:51Z (post-PAT refresh).

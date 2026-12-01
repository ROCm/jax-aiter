# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Immutable JIT-asset identity embedded in the alpha2 wheel.

Update this file whenever a hard JIT input changes. CPU CI checks these values
against ``ci/jit_libs_manifest.py`` so a stale wheel binding cannot publish.
"""

AITER_SHA = "e18203bb64ec58e719f61fc6eeb84fea017e08bb"
GPU_ARCHS = "gfx950"
ROCM_VERSION = "10.0.0"
ASSET_CONTRACT_VERSION = 2
JIT_RECIPE_HASH = (
    "sha256:fb05c8fa98b2a9462168fae743ca30a881302c72e674feb658f9060acded00b4"
)
CACHE_ID = "c77bad91655a47de"
RELEASE_TAG = f"jit-libs-{CACHE_ID}"

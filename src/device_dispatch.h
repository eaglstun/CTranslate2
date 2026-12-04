#pragma once

#include <stdexcept>

#include "ctranslate2/devices.h"

#define UNSUPPORTED_DEVICE_CASE(DEVICE)                       \
  case DEVICE: {                                              \
    throw std::runtime_error("unsupported device " #DEVICE);  \
    break;                                                    \
  }

#define DEVICE_CASE(DEVICE, STMT)               \
  case DEVICE: {                                \
    constexpr Device D = DEVICE;                \
    STMT;                                       \
    break;                                      \
  }

#define SINGLE_ARG(...) __VA_ARGS__

#ifdef CT2_WITH_METAL
#  include "metal/utils.h"
#endif

// Metal bring-up uses the CPU implementation as a reference backend. On Apple Silicon's
// unified memory, a Metal buffer's contents pointer is CPU-addressable, so binding
// constexpr Device D = Device::CPU here runs the existing CPU primitives/op kernels
// directly on Metal-resident data — correct, just not yet GPU-accelerated. This avoids
// instantiating primitives<Device::METAL>/compute<Device::METAL,T> at all ~50 dispatch
// sites. Later milestones graduate individual hot paths (e.g. GEMM via MPS) to real
// Metal kernels via targeted routing. When CT2_WITH_METAL is not defined, Metal is an
// explicit unsupported case (also silences -Wswitch).
#ifdef CT2_WITH_METAL
// Before running the CPU reference on Metal-resident memory, flush any pending GPU work so
// the CPU sees up-to-date data (no-op when nothing is queued). This is the coherence point
// that makes command-buffer batching safe.
#  define METAL_DEVICE_CASE(STMTS)              \
  case Device::METAL: {                         \
    ctranslate2::metal::flush();                \
    constexpr Device D = Device::CPU;           \
    STMTS;                                       \
    break;                                       \
  }
#else
#  define METAL_DEVICE_CASE(STMTS) UNSUPPORTED_DEVICE_CASE(Device::METAL)
#endif


#if defined(CT2_WITH_CUDA) && defined(CT2_WITH_MPS)
#  define DEVICE_DISPATCH(DEVICE, STMTS)                \
  switch (DEVICE) {                                     \
    METAL_DEVICE_CASE(SINGLE_ARG(STMTS))                \
    DEVICE_CASE(Device::CUDA, SINGLE_ARG(STMTS))        \
    DEVICE_CASE(Device::MPS, SINGLE_ARG(STMTS))         \
    DEVICE_CASE(Device::CPU, SINGLE_ARG(STMTS))         \
  }
#  define GPU_DEVICE_DISPATCH(DEVICE, STMTS)            \
  switch (DEVICE) {                                     \
    UNSUPPORTED_DEVICE_CASE(Device::METAL)                \
    DEVICE_CASE(Device::CUDA, SINGLE_ARG(STMTS))        \
    DEVICE_CASE(Device::MPS, SINGLE_ARG(STMTS))         \
    UNSUPPORTED_DEVICE_CASE(Device::CPU)                \
  }
#elif defined(CT2_WITH_MPS)
#  define DEVICE_DISPATCH(DEVICE, STMTS)                \
  switch (DEVICE) {                                     \
    METAL_DEVICE_CASE(SINGLE_ARG(STMTS))                \
    UNSUPPORTED_DEVICE_CASE(Device::CUDA)               \
    DEVICE_CASE(Device::MPS, SINGLE_ARG(STMTS))         \
    DEVICE_CASE(Device::CPU, SINGLE_ARG(STMTS))         \
  }
#  define GPU_DEVICE_DISPATCH(DEVICE, STMTS)            \
  switch (DEVICE) {                                     \
    UNSUPPORTED_DEVICE_CASE(Device::METAL)                \
    UNSUPPORTED_DEVICE_CASE(Device::CUDA)               \
    DEVICE_CASE(Device::MPS, SINGLE_ARG(STMTS))         \
    UNSUPPORTED_DEVICE_CASE(Device::CPU)                \
  }
#elif defined(CT2_WITH_CUDA)
#  define DEVICE_DISPATCH(DEVICE, STMTS)                \
  switch (DEVICE) {                                     \
    METAL_DEVICE_CASE(SINGLE_ARG(STMTS))                \
    DEVICE_CASE(Device::CUDA, SINGLE_ARG(STMTS))        \
    UNSUPPORTED_DEVICE_CASE(Device::MPS)                \
    DEVICE_CASE(Device::CPU, SINGLE_ARG(STMTS))         \
  }
#  define GPU_DEVICE_DISPATCH(DEVICE, STMTS)            \
  switch (DEVICE) {                                     \
    UNSUPPORTED_DEVICE_CASE(Device::METAL)                \
    DEVICE_CASE(Device::CUDA, SINGLE_ARG(STMTS))        \
    UNSUPPORTED_DEVICE_CASE(Device::MPS)                \
    UNSUPPORTED_DEVICE_CASE(Device::CPU)                \
  }
#else
#  define DEVICE_DISPATCH(DEVICE, STMTS)                \
  switch (DEVICE) {                                     \
    METAL_DEVICE_CASE(SINGLE_ARG(STMTS))                \
    UNSUPPORTED_DEVICE_CASE(Device::CUDA)               \
    UNSUPPORTED_DEVICE_CASE(Device::MPS)                \
    DEVICE_CASE(Device::CPU, SINGLE_ARG(STMTS))         \
  }
#endif

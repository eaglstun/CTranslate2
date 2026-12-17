#include "ctranslate2/ops/bias_add.h"

#include "dispatch.h"

#ifdef CT2_WITH_METAL
#  include "metal/primitives.h"
#endif

namespace ctranslate2 {
  namespace ops {

    BiasAdd::BiasAdd(const ActivationType* activation_type, const dim_t axis)
      : _activation_type(activation_type)
      , _axis(axis)
    {
    }

    void BiasAdd::operator()(const StorageView& value,
                             const StorageView& bias,
                             StorageView& output,
                             const StorageView* residual) const {
      PROFILE("BiasAdd");
      output.resize_as(value);

#ifdef CT2_WITH_METAL
      // Fused GPU bias-add + activation along any axis: the bias index is
      // (i / inner) % depth, inner being the product of the dims after the axis (1 for
      // the last axis). E.g. Conv1D adds a per-channel bias to [batch, C, L] (axis -2).
      const dim_t axis = _axis < 0 ? value.rank() + _axis : _axis;
      if (value.device() == Device::METAL
          && (value.dtype() == DataType::FLOAT32 || value.dtype() == DataType::FLOAT16)
          && axis >= 0 && axis < value.rank()
          && bias.size() == value.dim(axis)) {
        const dim_t depth = bias.size();
        dim_t inner = 1;
        for (dim_t d = axis + 1; d < value.rank(); ++d)
          inner *= value.dim(d);
        const int activation = _activation_type ? static_cast<int>(*_activation_type) : -1;
        if (value.dtype() == DataType::FLOAT32)
          metal::bias_add(value.data<float>(), bias.data<float>(),
                          residual ? residual->data<float>() : nullptr,
                          output.data<float>(), value.size(), depth, activation, inner);
        else
          metal::bias_add(value.data<float16_t>(), bias.data<float16_t>(),
                          residual ? residual->data<float16_t>() : nullptr,
                          output.data<float16_t>(), value.size(), depth, activation, inner);
        return;
      }
#endif

      DEVICE_AND_FLOAT_DISPATCH("BiasAdd", value.device(), value.dtype(),
                                (compute<D, T>(value, bias, output, residual)));
    }

  }
}

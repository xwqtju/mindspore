/**
 * Copyright 2023-2025 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef MINDSPORE_CORE_OPS_VIEW_VIEWSTRIDESCALCULATOR_H_
#define MINDSPORE_CORE_OPS_VIEW_VIEWSTRIDESCALCULATOR_H_

#include <string>
#include <memory>
#include <vector>
#include <optional>
#include <utility>
#include <functional>
#include <tuple>
#include <unordered_map>
#include <any>

#include "ir/tensor.h"
#include "utils/hash_map.h"
#include "mindspore/ops/op_def/op_name.h"
#include "ir/primitive.h"

namespace mindspore {
namespace ops {
using TensorStorageInfoPtrList = std::vector<TensorStorageInfoPtr>;
// unsupported will return {}
using StridesCalcFunc = std::function<TensorStorageInfoPtrList(const PrimitivePtr &, const std::vector<ValuePtr> &)>;
using StridesVecotr = std::vector<int64_t>;

OPS_API std::vector<int64_t> GetOriStrides(const std::vector<int64_t> &shape);
OPS_API bool IsContiguous(const ShapeVector &shape, const std::vector<int64_t> &strides);
OPS_API int64_t DynamicDimWrap(int64_t dim, int64_t dim_post_expr, bool wrap_scalar = false);
OPS_API bool IsDynamic(const std::vector<int64_t> &shape);
OPS_API bool HasZero(const std::vector<int64_t> &value);
OPS_API bool CheckInputsNull(const std::vector<ValuePtr> &inputs, const size_t &input_num);

inline OPS_API std::tuple<std::vector<int64_t>, std::vector<int64_t>, size_t> GetOriShapeStridesAndOffset(
  const std::vector<int64_t> &cur_shape, const std::vector<int64_t> &cur_strides,
  const TensorStorageInfoPtr &cur_storage_info) {
  if (cur_storage_info) {
    return std::make_tuple(cur_storage_info->ori_shape, cur_storage_info->ori_strides,
                           cur_storage_info->storage_offset);
  }
  return std::make_tuple(cur_shape, cur_strides, size_t(0));
}

struct OldTensorInfo {
  OldTensorInfo(std::vector<int64_t> old_shape, std::vector<int64_t> old_strides, std::vector<int64_t> ori_shape,
                std::vector<int64_t> ori_strides, size_t old_offset)
      : old_shape(std::move(old_shape)),
        old_strides(std::move(old_strides)),
        ori_shape(std::move(ori_shape)),
        ori_strides(std::move(ori_strides)),
        old_offset(old_offset) {}
  std::vector<int64_t> old_shape;
  std::vector<int64_t> old_strides;
  std::vector<int64_t> ori_shape;
  std::vector<int64_t> ori_strides;
  size_t old_offset;
};
using OldTensorInfoPtr = std::shared_ptr<OldTensorInfo>;

OldTensorInfoPtr GetOldTensorInfo(const tensor::TensorPtr &tensor);

class OPS_API ViewStridesCalcFactory {
 public:
  static ViewStridesCalcFactory &GetInstance();
  ViewStridesCalcFactory() = default;
  ~ViewStridesCalcFactory() = default;
  void AddStridesCalcFunc(const std::string &op_name, const StridesCalcFunc &func) {
    strides_calc_map_[op_name] = func;
  }

  void AddTupleOutStridesCalcFunc(const std::string &op_name, const StridesCalcFunc &func) {
    tuple_out_strides_calc_map_[op_name] = func;
  }

  std::pair<std::optional<StridesCalcFunc>, bool> GetStridesCalcFunc(const std::string &op_name) {
    const auto &iter = strides_calc_map_.find(op_name);
    if (iter != strides_calc_map_.end()) {
      return std::make_pair(iter->second, false);
    }

    const auto &tuple_iter = tuple_out_strides_calc_map_.find(op_name);
    if (tuple_iter != tuple_out_strides_calc_map_.end()) {
      return std::make_pair(tuple_iter->second, true);
    }

    return std::make_pair(std::nullopt, false);
  }

 private:
  mindspore::HashMap<std::string, StridesCalcFunc> strides_calc_map_;
  mindspore::HashMap<std::string, StridesCalcFunc> tuple_out_strides_calc_map_;
};

class ViewStridesCalcRegistrar {
 public:
  ViewStridesCalcRegistrar(const std::string &op_name, const StridesCalcFunc &func, bool is_tuple = false) {
    if (is_tuple) {
      ViewStridesCalcFactory::GetInstance().AddTupleOutStridesCalcFunc(op_name, func);
    } else {
      ViewStridesCalcFactory::GetInstance().AddStridesCalcFunc(op_name, func);
    }
  }

  ~ViewStridesCalcRegistrar() = default;
};

#define REG_VIEW_STRIDES_CALC_FUN(op_name, func) \
  static ViewStridesCalcRegistrar g_##op_name##StridesCalcReg(#op_name, func);

#define REG_TUPLE_OUT_VIEW_STRIDES_CALC_FUN(op_name, func) \
  static ViewStridesCalcRegistrar g_##op_name##StridesCalcReg(#op_name, func, true);

constexpr size_t CompileHashString(std::string_view str) noexcept {
  size_t h = 0;
  for (char c : str) {
    h = (h * 31) + static_cast<unsigned char>(c);
  }
  return h;
}

class OPS_API MultiOutViewInferFactory {
 private:
  using AdapterInputArgs = std::vector<std::any>;
  using AdapterReturnType = std::optional<size_t>;
  using Adapter = std::function<AdapterReturnType(const AdapterInputArgs &)>;
  using AdapterCache = std::unordered_map<size_t, Adapter>;

  static AdapterCache &GetAdapterCache();
  static void RegisterImpl(const size_t key, Adapter &&f);
  static std::optional<size_t> CallImpl(const size_t key, const AdapterInputArgs &args);

  template <typename... Args, std::size_t... Is>
  static AdapterReturnType InvokeHelper(size_t (*f)(Args...), const AdapterInputArgs &args,
                                        std::index_sequence<Is...>) {
    try {
      return f(std::any_cast<const std::decay_t<Args> &>(args[Is])...);
    } catch (const std::bad_any_cast &) {
      return std::nullopt;
    }
  }

 public:
  template <typename... Args>
  static void Register(const size_t key, size_t (*f)(Args...)) {
    auto adapter = [f](const AdapterInputArgs &args) -> AdapterReturnType {
      if (args.size() != sizeof...(Args)) {
        return std::nullopt;
      }
      return InvokeHelper(f, args, std::index_sequence_for<Args...>{});
    };
    RegisterImpl(key, std::move(adapter));
  }

  template <typename... CallArgs>
  static std::optional<size_t> Call(const size_t key, CallArgs &&...args) {
    std::vector<std::any> any_args;
    any_args.reserve(sizeof...(CallArgs));
    (any_args.emplace_back(std::forward<CallArgs>(args)), ...);
    return CallImpl(key, any_args);
  }
};

#define REG_MULTI_OUT_VIEW_FUNCTION(key, func)                         \
  namespace {                                                          \
  static const bool reg##key##Helper = []() {                          \
    MultiOutViewInferFactory::Register(CompileHashString(#key), func); \
    return true;                                                       \
  }();                                                                 \
  }

#define CALL_MULTI_OUT_VIEW_FUNCTION(key, ...) \
  ops::MultiOutViewInferFactory::Call(ops::CompileHashString(#key), ##__VA_ARGS__)
}  // namespace ops
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_PIPELINE_PYNATIVE_VIEWSTRIDESCALCULATOR_H_

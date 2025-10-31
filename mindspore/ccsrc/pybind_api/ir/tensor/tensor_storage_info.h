/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_MINDSPORE_CCSRC_PYBIND_API_IR_TENSOR_STORAGE_INFO_H_
#define MINDSPORE_MINDSPORE_CCSRC_PYBIND_API_IR_TENSOR_STORAGE_INFO_H_

#include <memory>
#include <string>
#include <vector>

#include "pybind11/numpy.h"

#include "ir/tensor.h"
#include "include/utils/tensor_py.h"
#include "pynative/forward/pyboost/converter.h"

namespace mindspore {
namespace tensor {
class ModifyStorageInfo {
 public:
  static TensorPtr TensorSet_(TensorPy &tensor, pynative::ParserArgs &parse_args);
};
}  // namespace tensor
}  // namespace mindspore
#endif
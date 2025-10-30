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

#ifndef MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_APPLY_SAVED_TENSORS_HOOKS_H_
#define MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_APPLY_SAVED_TENSORS_HOOKS_H_

#include <set>
#include <stack>
#include <string>
#include <utility>
#include <vector>

#include "ir/anf.h"
#include "ir/graph_utils.h"

namespace mindspore {
namespace opt {
namespace irpass {

constexpr size_t kReturnValueIndex = 1;
constexpr size_t kFProp_OutputIndex = 1;
constexpr size_t kFProp_BPropEnvInputIndex = 2;
constexpr size_t kCNodeInputOpOffset = 0;
constexpr size_t kCNodeFirstDataInput = 1;

class SavedTensorsHooksStack {
 public:
  static SavedTensorsHooksStack &GetInstance() {
    static SavedTensorsHooksStack instance;
    return instance;
  }

  void Enter(const FuncGraphPtr &pack_fn, const FuncGraphPtr &unpack_fn) {
    MS_LOG(DEBUG) << "Entering saved tensors hooks: pack=" << pack_fn->ToString()
                  << ", unpack=" << unpack_fn->ToString();
    stk_.push({pack_fn, unpack_fn});
  }

  void Exit() {
    if (stk_.empty()) {
      MS_LOG(INTERNAL_EXCEPTION) << "Unbalanced push/pop for saved tensors hooks";
    }

    MS_LOG(DEBUG) << "Exiting saved tensors hooks: pack=" << (stk_.top().first)->ToString()
                  << ", unpack=" << (stk_.top().second)->ToString();

    stk_.pop();
  }

  const FuncGraphPtr pack_fn() const { return stk_.empty() ? nullptr : stk_.top().first; }
  const FuncGraphPtr unpack_fn() const { return stk_.empty() ? nullptr : stk_.top().second; }

 private:
  SavedTensorsHooksStack() = default;
  ~SavedTensorsHooksStack() = default;

  std::stack<std::pair<FuncGraphPtr, FuncGraphPtr>> stk_;
};

/**
 * @brief Provides static-graph (graph-mode) equivalent of the dynamic-graph Python context manager:
 *        `with mindspore.saved_tensors_hooks(pack_fn, unpack_fn): ...`.
 */
class WithSavedTensorsHooks {
 public:
  explicit WithSavedTensorsHooks(const FuncGraphPtr &func_graph) {
    auto python_obj = func_graph->python_obj();
    if (python_obj == nullptr) {
      MS_LOG(DEBUG) << "FuncGraph " << func_graph->ToString() << " does not have python_obj";
      return;
    }

    auto py_obj_wrapper = python_obj->cast<parse::PyObjectWrapperPtr>();
    if (py_obj_wrapper == nullptr) {
      return;
    }
    auto obj = py_obj_wrapper->obj();
    auto pack_fn = parse::ResolveSaveTensorHook(obj, FUNC_GRAPH_FLAG_PACK_FN);
    auto unpack_fn = parse::ResolveSaveTensorHook(obj, FUNC_GRAPH_FLAG_UNPACK_FN);

    if (pack_fn == nullptr && unpack_fn == nullptr) {
      MS_LOG(DEBUG) << "No saved tensors hooks found for " << func_graph->ToString();
      return;
    }

    auto make_id_func_graph = [](const std::string &name) {
      auto fn = std::make_shared<FuncGraph>();
      fn->debug_info()->set_name(name);
      fn->set_output(fn->add_parameter());
      return fn;
    };

    // Make sure pack_fn and unpack_fn are in pair.
    pack_fn = (pack_fn == nullptr) ? make_id_func_graph("identity_pack_fn") : pack_fn;
    unpack_fn = (unpack_fn == nullptr) ? make_id_func_graph("identity_unpack_fn") : unpack_fn;

    auto set_flags_and_manager = [&func_graph](const FuncGraphPtr &fg) {
      fg->set_manager(func_graph->manager());
      fg->set_flag(mindspore::kFuncGraphFlagBackPropEntry, true);
      fg->set_flag(mindspore::kFuncGraphFlagReAutoMonad, true);
    };

    set_flags_and_manager(pack_fn);
    set_flags_and_manager(unpack_fn);

    has_saved_tensors_hooks_ = true;
    SavedTensorsHooksStack::GetInstance().Enter(pack_fn, unpack_fn);
  }

  ~WithSavedTensorsHooks() {
    if (has_saved_tensors_hooks_) {
      SavedTensorsHooksStack::GetInstance().Exit();
    }
  }

 private:
  bool has_saved_tensors_hooks_{false};
};

/**
 * @brief Gets the fprop MakeTuple cnode from a K graph's return.
 *
 * The K graph's return must be Return(MakeTuple(output, bprop_env)), where bprop_env is a ValueNode<FuncGraph> that
 * contains bprop function.
 * Returns nullptr if the structure is invalid.
 */
CNodePtr GetFpropCNode(const FuncGraphPtr &k) {
  const auto &return_node = k->get_return();
  if (return_node == nullptr) {
    return nullptr;
  }
  const auto &return_input = return_node->input(kReturnValueIndex);
  if (return_input == nullptr || !return_input->isa<CNode>()) {
    return nullptr;
  }
  auto fprop_cnode = return_input->cast<CNodePtr>();
  if (!IsPrimitiveCNode(return_input, prim::kPrimMakeTuple)) {
    return nullptr;
  }
  auto bprop_env_node = fprop_cnode->input(kFProp_BPropEnvInputIndex);
  if (!IsValueNode<FuncGraph>(bprop_env_node)) {
    return nullptr;
  }
  return fprop_cnode;
}

std::map<AnfNodePtr, std::set<std::pair<CNodePtr, size_t>>> UsersOfNeedSavedTensors(const FuncGraphPtr &bprop_env_fg,
                                                                                    const FuncGraphPtr &k) {
  MS_EXCEPTION_IF_NULL(bprop_env_fg);
  MS_EXCEPTION_IF_NULL(k);

  std::map<AnfNodePtr, std::set<std::pair<CNodePtr, size_t>>> users_of_need_saved_tensors;

  (void)TopoSort(bprop_env_fg->get_return(), SuccDeeperSimple, [&users_of_need_saved_tensors, &k](const AnfNodePtr &n) {
    if (n->func_graph() == k) {
      return mindspore::IncludeType::EXCLUDE;
    }

    auto cnode = n->cast<CNodePtr>();
    if (cnode == nullptr) {
      return mindspore::IncludeType::FOLLOW;
    }

    for (auto i = kCNodeFirstDataInput; i < cnode->size(); ++i) {
      auto &input = cnode->input(i);
      if (input->func_graph() == k && !mindspore::IsMonad(input)) {
        users_of_need_saved_tensors[input].emplace(cnode, i);
      }
    }

    return mindspore::IncludeType::FOLLOW;
  });

  return users_of_need_saved_tensors;
}

/**
 * @brief Applies user-defined pack/unpack hooks to saved tensors in a K (forward-backward combined) graph.
 *
 * This pass processes a K graph that has been generated during automatic differentiation (AD).
 * It identifies the saved tensors used in the backward (bprop) computation and wraps them with
 * optional user-provided `pack` and `unpack` functions, as managed by the global
 * `SavedTensorsHooksStack`.
 *
 * - The `pack` function is applied in the forward part of the K graph (during tensor saving).
 * - The `unpack` function is applied in the backward closure (bprop environment) before the
 *   saved tensor is consumed.
 *
 * If no hooks are active (i.e., the hook stacks are empty), this function is a no-op.
 * Additionally, if the bprop function does not reference any saved tensors (e.g., for element-wise ops
 * like `Add`), the function returns early without modification.
 *
 * @param k        The K graph to process. Must have the FUNC_GRAPH_FLAG_K flag.
 * @param manager  The graph manager used to safely update edges in the IR.
 * @return true    If hooks were successfully applied (i.e., hooks were active and saved tensors existed).
 * @return false   If the graph is not a K graph, no hooks are active, or no saved tensors are used in bprop.
 *
 * @note This function assumes the K graph structure follows the standard AD convention:
 *       out, bprop_env = K(inputs)
 */
bool ApplySavedTensorsHooksOnK(const FuncGraphPtr &k, const FuncGraphManagerPtr &manager) {
  MS_EXCEPTION_IF_NULL(k);
  if (!k->has_flag(FUNC_GRAPH_FLAG_K)) {
    return false;
  }

  auto fprop_cnode = GetFpropCNode(k);
  if (fprop_cnode == nullptr) {
    MS_LOG(DEBUG) << "No expected fprop cnode found for node, skipping: " << k->ToString();  // eg: UpdateState
    return false;
  }

  auto out = fprop_cnode->input(kFProp_OutputIndex);
  auto bprop_env = fprop_cnode->input(kFProp_BPropEnvInputIndex);
  auto bprop_env_fg = GetValueNode<FuncGraphPtr>(bprop_env);
  MS_EXCEPTION_IF_NULL(bprop_env_fg);

  const auto &saved_tensors_hooks_stk = SavedTensorsHooksStack::GetInstance();
  FuncGraphPtr pack_fn = saved_tensors_hooks_stk.pack_fn();
  FuncGraphPtr unpack_fn = saved_tensors_hooks_stk.unpack_fn();
  if (pack_fn == nullptr && unpack_fn == nullptr) {
    MS_LOG(DEBUG) << "No packed/unpacked hooks are active.";
    return false;
  }

  MS_LOG(DEBUG) << "Applying saved tensors pack hook, pack_fn: " << (pack_fn ? pack_fn->ToString() : "null")
                << ", unpack_fn: " << (unpack_fn ? unpack_fn->ToString() : "null");

  auto pack_tensor = [&k, &pack_fn](const AnfNodePtr &tensor) {
    return (pack_fn == nullptr ? tensor : k->NewCNodeInOrder({NewValueNode(pack_fn), tensor}));
  };

  auto unpack_tensor = [&bprop_env_fg, &unpack_fn](const AnfNodePtr &packed_tensor) {
    return (unpack_fn == nullptr ? packed_tensor
                                 : bprop_env_fg->NewCNodeInFront({NewValueNode(unpack_fn), packed_tensor}));
  };

  auto useers_of_need_saved_tensors = UsersOfNeedSavedTensors(bprop_env_fg, k);
  if (useers_of_need_saved_tensors.empty()) {  // Some bprop may not use any saved tensors, eg: bprop of `add`.
    return false;
  }

  for (const auto &[saved_tensor, user_idxs] : useers_of_need_saved_tensors) {
    MS_LOG(DEBUG) << "Packing saved tensor: " << saved_tensor->ToString();
    auto packed_tensor = pack_tensor(saved_tensor);
    auto unpacked_tensor = unpack_tensor(packed_tensor);
    for (auto &[cnode, idx] : user_idxs) {
      MS_LOG(DEBUG) << "  Replacing input " << idx << " of user " << cnode->ToString() << " with unpacked tensor";
      manager->SetEdge(cnode, idx, unpacked_tensor);
    }
  }

  return true;
}

bool ApplySavedTensorsHooksImpl(const AnfNodePtr &node, const FuncGraphManagerPtr &manager,
                                std::unordered_set<AnfNodePtr> &visited) {
  if (node == nullptr || !visited.insert(node).second) {
    return false;
  }

  MS_EXCEPTION_IF_NULL(manager);

  bool changed = false;
  if (auto graph = GetValueNode<FuncGraphPtr>(node); graph != nullptr) {
    WithSavedTensorsHooks with_scope(graph);
    if (graph->has_flag(FUNC_GRAPH_FLAG_K)) {
      changed |= ApplySavedTensorsHooksOnK(graph, manager);
      graph->erase_flag(FUNC_GRAPH_FLAG_K);
    } else {
      changed |= ApplySavedTensorsHooksImpl(graph->get_return(), manager, visited);
    }
  } else if (node->isa<CNode>()) {
    auto cnode = node->cast<CNodePtr>();
    for (const auto &input : cnode->inputs()) {
      changed |= ApplySavedTensorsHooksImpl(input, manager, visited);
    }
  }

  return changed;
}

// This function scans all function graphs managed by the given FuncGraphManager and removes
// any pack/unpack hook functions that were automatically injected by Python decorators.
// Such hooks are marked with special attributes (e.g., _saved_tensors_pack_fn_hook_from_deco),
// which are set during decoration in `SetSavedTensorsHooks`. Here, we reset the hook attributes
// to `None` and delete the marker attributes to avoid unintended persistence or interference
// in subsequent compilation or execution phases.
void ClearSavedTensorsHooksFromDeco(const FuncGraphManagerPtr &manager) {
  MS_EXCEPTION_IF_NULL(manager);
  auto all_nodes = manager->all_nodes();
  for (const auto &node : all_nodes) {
    auto fg = GetValueNode<FuncGraphPtr>(node);
    if (fg == nullptr) {
      continue;
    }

    auto python_obj = fg->python_obj();
    if (python_obj == nullptr) {
      continue;
    }

    auto py_obj_wrapper = python_obj->cast<parse::PyObjectWrapperPtr>();
    if (py_obj_wrapper == nullptr) {
      continue;
    }
    auto obj = py_obj_wrapper->obj();

    auto pack_from_deco =
      std::string(FUNC_GRAPH_FLAG_PACK_FN) + std::string(parse::CELL_SAVED_TENSORS_HOOKS_FN_FROM_DECO);
    if (py::hasattr(obj, pack_from_deco.c_str())) {
      py::setattr(obj, FUNC_GRAPH_FLAG_PACK_FN, py::none());
      py::delattr(obj, pack_from_deco.c_str());
    }
    auto unpack_from_deco =
      std::string(FUNC_GRAPH_FLAG_UNPACK_FN) + std::string(parse::CELL_SAVED_TENSORS_HOOKS_FN_FROM_DECO);
    if (py::hasattr(obj, unpack_from_deco.c_str())) {
      py::setattr(obj, FUNC_GRAPH_FLAG_UNPACK_FN, py::none());
      py::delattr(obj, unpack_from_deco.c_str());
    }
  }
}

/**
 * @brief Apply saved tensors hooks to the whole graph.
 *
 * This function traverses the graph and applies saved tensors hooks to all sub K graphs.
 */
bool ApplySavedTensorsHooks(const FuncGraphPtr &root, const opt::OptimizerPtr &opt) {
  MS_EXCEPTION_IF_NULL(root);
  MS_EXCEPTION_IF_NULL(opt);

  auto manager = opt->manager();
  MS_EXCEPTION_IF_NULL(manager);

  std::unordered_set<AnfNodePtr> visited;
  auto changed = ApplySavedTensorsHooksImpl(NewValueNode(root), manager, visited);
  ClearSavedTensorsHooksFromDeco(manager);
  return changed;
}
}  // namespace irpass
}  // namespace opt
}  // namespace mindspore
#endif  // MINDSPORE_CCSRC_FRONTEND_OPTIMIZER_IRPASS_APPLY_SAVED_TENSORS_HOOKS_H_

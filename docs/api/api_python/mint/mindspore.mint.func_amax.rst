mindspore.mint.amax
========================

.. py:function:: mindspore.mint.amax(input, dim=(), keepdim=False)

    计算输入 `input` 中指定 `dim` 维度上所有元素的最大值，并根据 `keepdim` 参数决定是否保留该维度。

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **dim** (Union[int, tuple(int), list(int)], 可选) - 指定计算维度。取值范围为 `[-len(input.shape), len(input.shape) - 1]` 。
          当 `dim` 为 `()` 时，计算 `input` 中的所有元素。默认 ``()``。
        - **keepdim** (bool, 可选) - 输出tensor是否保留维度。默认 ``False``。

    返回：
        Tensor，数据类型与 `input` 一致，shape 根据 `dim` 和 `keepdim` 的取值变化。

        - 当 `dim` 为 `()` 且 `keepdim` 为 `False` 时，输出为零维tensor，表示 `input` 中所有元素的最大值。
        - 当 `dim` 为 `1` 且 `keepdim` 为 `False` 时，输出shape为 :math:`(input.shape[0], input.shape[2], ..., input.shape[n])`。
        - 当 `dim` 为 `(1, 2)` 且 `keepdim` 为 `False` 时，输出shape为 :math:`(input.shape[0], input.shape[3], ..., input.shape[n])`。

    异常：
        - **ValueError** - `dim` 中任意元素的数值不在 `[-len(input.shape), len(input.shape) - 1]` 之间。
        - **RuntimeError** - `dim` 中任意元素重复。

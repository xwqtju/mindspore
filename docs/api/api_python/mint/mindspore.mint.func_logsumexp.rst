mindspore.mint.logsumexp
========================

.. py:function:: mindspore.mint.logsumexp(input, dim, keepdim=False)

    计算输入tensor中指定 `dim` 维度上所有元素指数和的对数（计算过程经过数值稳定处理）， 并根据 `keepdim` 参数决定是否保留该维度。

    .. math::

        logsumexp(input) = \log(\sum(e^{input-input_{max}})) + input_{max}

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **dim** (Union[int, tuple(int), list(int)]) - 指定计算维度；当 `dim` 为 `()` 时，规约所有维度。数值在 `[0, len(input.shape) - 1]` 之间。
        - **keepdim** (bool，可选) - 输出tensor是否保留维度 `dim`，默认 ``False``。

    返回：
        Tensor，数据类型根据 `input.dtype` 变化，shape 根据 `dim` 与 `keepdim` 变化。

        - 如果 `input.dtype` 为 [mindspore.float16, mindspore.float32, mindspore.bfloat16]，输出数据类型与 `input.dtype` 相同。
        - 如果 `input.dtype` 为整数或布尔类型，输出数据类型为 `mindspore.float32`。
        - 如果 `dim` 为 `()`，并且 `keepdim` 为 `False`，则输出为一个零维tensor，表示输入 `input` 中所有元素指数和的对数。
        - 如果 `dim` 为 `1`，并且 `keepdim` 为 `False`，则输出shape为 :math:`(input.shape[0], input.shape[2], ..., input.shape[n])`。
        - 如果 `dim` 为 `(1, 2)`，并且 `keepdim` 为 `False`， 则输出shape为 :math:`(input.shape[0], input.shape[3], ..., input.shape[n])`。

    异常：
        - **ValueError** - `dim` 中任意元素的数值不在 `[0, len(input.shape) - 1]` 之间。
        - **RuntimeError** - `dim` 中任意元素重复。

mindspore.mint.argsort
======================

.. py:function:: mindspore.mint.argsort(input, dim=-1, descending=False, stable=False)

    按指定顺序对输入tensor沿给定维度进行排序，并返回排序后的索引。

    .. warning::
        这是一个实验性API，后续可能修改或删除

    参数：
        - **input** (Tensor) - 待排序的输入tensor。
        - **dim** (int，可选) - 指定排序的维度。默认 ``-1`` ，表示最后一维。当前 Ascend 后端仅支持对最后一维进行排序。
        - **descending** (bool，可选) - 输出顺序。如果 `descending` 为 ``True`` ，按照元素值降序排序，否则升序排序。默认 ``False``。
        - **stable** (bool，可选) - 是否使用稳定排序算法。默认 ``False``。

    返回：
        Tensor，排序后输入tensor的索引。数据类型为mindspore.int64。

    异常：
        - **ValueError** - 如果 `dim` 的设定值超出了范围。

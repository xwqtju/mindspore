mindspore.mint.median
======================

.. py:function:: mindspore.mint.median(input, dim=None, keepdim=False)

    输出指定维度 ``dim`` 上的中值与其对应的索引。如果 ``dim`` 为 ``None`` ，则计算tensor中所有元素的中值。

    参数：
        - **input** (Tensor) - 任意维度的tensor，支持的数据类型为：mindspore.uint8、mindspore.int16、mindspore.int32、mindspore.int64、mindspore.float16或mindspore.float32。
        - **dim** (int, 可选) - 指定计算维度。默认 ``None`` 。
        - **keepdim** (bool, 可选) - 输出tensor是否保留维度。默认 ``False`` 。

    返回：
        - **y** (Tensor) - 输出中值，数据类型与 ``input`` 相同。

          - 如果 ``dim`` 为 ``None`` ， ``y`` 只有一个元素。
          - 如果 ``keepdim`` 为 ``True`` ， ``y`` 的shape除了在 ``dim`` 维度上为1外与 ``input`` 一致。
          - 其他情况下， ``y`` 比 ``input`` 缺少 ``dim`` 指定的维度。

        - **indices** (Tensor) - 中值的索引。shape与 ``y`` 一致，数据类型为mindspore.int64。

    异常：
        - **ValueError** - ``dim`` 不在 [-input.dim, input.dim-1] 范围内。


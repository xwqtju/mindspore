mindspore.mint.nn.Hardsigmoid
==============================

.. py:class:: mindspore.mint.nn.Hardsigmoid

    逐元素计算Hard Sigmoid激活函数。

    Hard Sigmoid定义为：

    .. math::
        \text{HardSigmoid}(input) =
        \begin{cases}
        0, & \text{ if } input \leq -3, \\
        1, & \text{ if } input \geq +3, \\
        input/6 + 1/2, & \text{ otherwise }
        \end{cases}

    HardSigmoid函数图：

    .. image:: ../images/Hardsigmoid.png
        :align: center

    输入：
        - **input** (Tensor) - Hard Sigmoid的输入。

    输出：
        - **output** (Tensor) - 数据类型和shape与 `input` 的相同。

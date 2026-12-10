# 复合计算

| 名称 | 说明 |
| --- | --- |
| [vabs_sub](./vabs-sub.md) | 根据`mask`对源操作数`lhs`、`rhs`按元素相减后取绝对值，得到计算结果 |
| [vaxpy](./vaxpy.md) | 将矢量乘以标量后，逐元素加到累加器 |
| [vcast_exp_sub](./vcast-exp-sub.md) | 根据`mask`将`lhs`与`rhs`按元素相减，并计算以差值为指数的自然指数函数 |
| [vexp_sub](./vexp-sub.md) | 根据`mask`将`lhs`与`rhs`按元素相减，并计算以差值为指数的自然指数函数 |
| [vleakyrelu](./vleakyrelu.md) | 根据掩码对源矢量数据寄存器中的元素执行Leaky ReLU操作，并将结果作为返回值返回 |
| [vmadd](./vmadd.md) | 对两个矢量逐元素相乘，再加上第三个矢量 |
| [vmula](./vmula.md) | 根据`mask`对源操作数`lhs`、`rhs`按元素相乘后，与输入累加器`acc`中的对应元素相加 |
| [vprelu](./vprelu.md) | 对矢量应用PReLU，逐元素指定负半轴斜率 |
| [vrelu](./vrelu.md) | 根据`mask`对源操作数`src`按元素执行ReLU操作，得到计算结果 |

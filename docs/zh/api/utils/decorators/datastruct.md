# @datastruct

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`@datastruct`用于声明与C结构体兼容的数据类型。通过字段名称和类型组织参数，可将结构体对象传递给CANNBot-DSL程序。

## 函数原型

```python
datastruct(cls: type | None = None, *, c_name: str | None = None, schema: StructSchema | None = None) -> type | Callable
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `cls` | 输入 | 带有字段类型注解的Python类，默认值为`None`。 |
| `c_name` | 输入 | 可选的C结构体名称。默认值为`None`。 |
| `schema` | 输入 | 可选的[字段规格](../compilation/specs/struct_schema.md)，默认值为`None`。 |

## 返回值说明

传入类时返回可按字段创建实例的结构体类型；省略`cls`时返回接收目标类的装饰器。

## 约束说明

结构体至少包含一个字段；不支持继承和字段默认值。`c_name`和`schema`不能同时指定。

## 调用示例

### 定义与创建结构体

在类定义前添加`@cbd.datastruct`，并为每个字段声明类型。被装饰的类至少包含一个字段，不能继承其他类，字段不能设置默认值。

以下示例定义并创建包含两个字段的结构体。

```python
import cannbotdsl as cbd


@cbd.datastruct
class TileConfig:
    rows: cbd.dtypes.int32
    columns: cbd.dtypes.int32


def main():
    config = TileConfig(rows=64, columns=128)
    assert config.rows == 64
    assert config.columns == 128
    print("datastruct example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
datastruct example passed
```

### 指定结构体名称或字段规格

- 使用`@cbd.datastruct(c_name="TileConfig")`指定对应C结构体的名称。
- 使用`@cbd.datastruct(schema=...)`指定[字段规格](../compilation/specs/struct_schema.md)。

`c_name`和`schema`不能同时指定。

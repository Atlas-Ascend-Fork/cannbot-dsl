# clear_compile_cache

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

清除当前进程内的编译缓存和设备函数导出缓存。默认保留磁盘编译缓存。

## 函数原型

```python
cbd.clear_compile_cache(
    *,
    clear_disk: bool = False,
    reap_orphans: bool = False,
    orphan_min_age_seconds: float = 3600.0,
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `clear_disk` | 输入 | 设为`True`时，同时删除已配置的磁盘编译缓存。默认为`False`。 |
| `reap_orphans` | 输入 | 设为`True`时，清理已无进程使用的编译临时目录。默认为`False`。 |
| `orphan_min_age_seconds` | 输入 | 仅在启用临时目录清理时生效。保留创建时间距今不足该秒数的目录，默认值为3600秒。 |

## 返回值说明

无返回值。

## 约束说明

该接口不会清除[@cbd.aot.compile_cache](../../decorators/cache.md)保存的程序对象。清理某个被装饰函数的缓存时，调用该函数的`cache_clear()`。

> [!CAUTION]注意
> `clear_disk=True`会删除指定缓存目录中的持久化编译缓存。其他进程也可能使用该目录。

## 调用示例

需要在同一进程中重新测试编译缓存时，按默认配置清理。

```python
import cannbotdsl as cbd

# 保留磁盘缓存，后续编译仍可能命中磁盘缓存。
cbd.clear_compile_cache()
```

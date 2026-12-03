# 短向量数据类型

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 简介

短向量由同一数据类型的多个分量组成，可用于SIMT接口。可通过[make_short_vector](./conversion/make-short-vector.md)构造短向量。

## 定义

| 数据类型 | 说明 |
| --- | --- |
| `cannbotdsl.dtypes.int8x2` | 由2个int8元素组成的短向量，总位宽为16位。 |
| `cannbotdsl.dtypes.int8x3` | 由3个int8元素组成的短向量，总位宽为24位。 |
| `cannbotdsl.dtypes.int8x4` | 由4个int8元素组成的短向量，总位宽为32位。 |
| `cannbotdsl.dtypes.uint8x2` | 由2个uint8元素组成的短向量，总位宽为16位。 |
| `cannbotdsl.dtypes.uint8x3` | 由3个uint8元素组成的短向量，总位宽为24位。 |
| `cannbotdsl.dtypes.uint8x4` | 由4个uint8元素组成的短向量，总位宽为32位。 |
| `cannbotdsl.dtypes.int16x2` | 由2个int16元素组成的短向量，总位宽为32位。 |
| `cannbotdsl.dtypes.int16x3` | 由3个int16元素组成的短向量，总位宽为48位。 |
| `cannbotdsl.dtypes.int16x4` | 由4个int16元素组成的短向量，总位宽为64位。 |
| `cannbotdsl.dtypes.uint16x2` | 由2个uint16元素组成的短向量，总位宽为32位。 |
| `cannbotdsl.dtypes.uint16x3` | 由3个uint16元素组成的短向量，总位宽为48位。 |
| `cannbotdsl.dtypes.uint16x4` | 由4个uint16元素组成的短向量，总位宽为64位。 |
| `cannbotdsl.dtypes.int32x2` | 由2个int32元素组成的短向量，总位宽为64位。 |
| `cannbotdsl.dtypes.int32x3` | 由3个int32元素组成的短向量，总位宽为96位。 |
| `cannbotdsl.dtypes.int32x4` | 由4个int32元素组成的短向量，总位宽为128位。 |
| `cannbotdsl.dtypes.uint32x2` | 由2个uint32元素组成的短向量，总位宽为64位。 |
| `cannbotdsl.dtypes.uint32x3` | 由3个uint32元素组成的短向量，总位宽为96位。 |
| `cannbotdsl.dtypes.uint32x4` | 由4个uint32元素组成的短向量，总位宽为128位。 |
| `cannbotdsl.dtypes.int64x2` | 由2个int64元素组成的短向量，总位宽为128位。 |
| `cannbotdsl.dtypes.int64x3` | 由3个int64元素组成的短向量，总位宽为192位。 |
| `cannbotdsl.dtypes.int64x4` | 由4个int64元素组成的短向量，总位宽为256位。 |
| `cannbotdsl.dtypes.uint64x2` | 由2个uint64元素组成的短向量，总位宽为128位。 |
| `cannbotdsl.dtypes.uint64x3` | 由3个uint64元素组成的短向量，总位宽为192位。 |
| `cannbotdsl.dtypes.uint64x4` | 由4个uint64元素组成的短向量，总位宽为256位。 |
| `cannbotdsl.dtypes.float32x2` | 由2个float32元素组成的短向量，总位宽为64位。 |
| `cannbotdsl.dtypes.float32x3` | 由3个float32元素组成的短向量，总位宽为96位。 |
| `cannbotdsl.dtypes.float32x4` | 由4个float32元素组成的短向量，总位宽为128位。 |
| `cannbotdsl.dtypes.float16x2` | 由2个float16元素组成的短向量，总位宽为32位。 |
| `cannbotdsl.dtypes.bfloat16x2` | 由2个bfloat16元素组成的短向量，总位宽为32位。 |
| `cannbotdsl.dtypes.fp8x2_e4m3fn` | 由2个float8_e4m3fn元素组成的短向量，总位宽为16位。 |
| `cannbotdsl.dtypes.fp8x2_e5m2` | 由2个float8_e5m2元素组成的短向量，总位宽为16位。 |
| `cannbotdsl.dtypes.hifloat8x2` | 由2个hifloat8元素组成的短向量，总位宽为16位。 |

/*
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
  */
import { defineConfig } from 'vitepress'
import path from 'node:path'
import { mkdir, writeFile } from 'node:fs/promises'
import { readdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { guideComputeFragments } from './guide-compute-fragments'

const projectRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')

const docsVersion = process.env.DOCS_VERSION || 'next'

// Keep directory entry URLs while using README files as the source entry points.
const rewriteReadmes = (id: string) => {
  if (id === 'project/home.md') return 'index.md'
  if (id === 'project/home-en.md') return 'en/index.md'
  if (id === 'zh/guide/overview.md') return 'zh/guide/index.md'
  if (id === 'zh/guide/programming/model/data-organization/README.md') return 'zh/guide/data-organization/index.md'
  if (id.startsWith('zh/guide/') && id.endsWith('/README.md')) return id.replace(/README\.md$/, 'index.md')
  if (/^zh\/guide\/(?:getting-started|programming\/(?:model|compilation|debugging|advanced)|practice|appendix)\/[^/]+\.md$/.test(id)) {
    return `zh/guide/${path.posix.basename(id)}`
  }
  if (/^zh\/guide\/programming\/model\/(?:vector|matrix)\/[^/]+\.md$/.test(id)) {
    return `zh/guide/${path.posix.basename(id)}`
  }
  if (id.startsWith('zh/guide/programming/model/data-organization/')) {
    return id.replace('zh/guide/programming/model/', 'zh/guide/')
  }
  if (id === 'README.md') return 'index.md'
  if (id.endsWith('/README.md')) return `${id.slice(0, -'README.md'.length)}index.md`
  return id
}

const dataOrganizationFragments: Record<string, string> = {
  "": "/zh/guide/data-organization/tensor-and-buffers.html",
  "data-and-layout-s0": "/zh/guide/data-organization/tensor-and-buffers.html#tensor与存储位置",
  "data-and-layout-s2": "/zh/guide/data-organization/tensor-and-buffers.html#tensor与存储位置",
  "tensor与布局": "/zh/guide/data-organization/tensor-and-buffers.html#tensor与存储位置",
  "data-and-layout-s1": "/zh/guide/data-organization/tensor-and-buffers.html#形状、步长与坐标",
  "形状、跨度与坐标": "/zh/guide/data-organization/tensor-and-buffers.html#形状、步长与坐标",
  "buffer": "/zh/guide/data-organization/tensor-and-buffers.html#分配片上缓冲区",
  "数据组织与存储管理": "/zh/guide/data-organization/tensor-and-buffers.html#tensor与缓冲区",
  "tensor与存储位置": "/zh/guide/data-organization/tensor-and-buffers.html#tensor与存储位置",
  "形状、步长与坐标": "/zh/guide/data-organization/tensor-and-buffers.html#形状、步长与坐标",
  "存储位置": "/zh/guide/data-organization/tensor-and-buffers.html#存储位置",
  "分配片上缓冲区": "/zh/guide/data-organization/tensor-and-buffers.html#分配片上缓冲区",
  "data-and-layout-s4": "/zh/guide/data-organization/tile-and-copy.html#tensor切片与数据搬运",
  "选取数据块": "/zh/guide/data-organization/tile-and-copy.html#tensor切片与数据搬运",
  "tile-slice-切块的主力接口": "/zh/guide/data-organization/tile-and-copy.html#按块创建tensor切片",
  "data-and-layout-s7": "/zh/guide/staging.html#python语法与内置函数",
  "选取与搬运数据": "/zh/guide/data-organization/tile-and-copy.html#tensor切片与数据搬运",
  "按块序号选取数据": "/zh/guide/data-organization/tile-and-copy.html#按块创建tensor切片",
  "索引与元素级读写": "/zh/guide/staging.html#python语法与内置函数",
  "搬运数据": "/zh/guide/data-organization/tile-and-copy.html#tensor切片与数据搬运",
  "将有效元素搬入ub": "/zh/guide/data-organization/tile-and-copy.html#将输入搬入ub",
  "将结果写回输出": "/zh/guide/data-organization/tile-and-copy.html#将结果写回gm",
  "循环复用缓冲区": "/zh/guide/data-organization/ring-buffer.html#使用ringbuffer复用缓冲区",
  "torch-interop-s7": "/zh/guide/data-organization/ring-buffer.html#处理ringbuffer尾块",
  "非整除长度-显式绑定实际view": "/zh/guide/data-organization/ring-buffer.html#处理ringbuffer尾块",
  "使用ringbuffer复用缓冲区": "/zh/guide/data-organization/ring-buffer.html#使用ringbuffer复用缓冲区",
  "选取读写缓冲区": "/zh/guide/data-organization/ring-buffer.html#读写缓冲区",
  "处理ringbuffer尾块": "/zh/guide/data-organization/ring-buffer.html#处理ringbuffer尾块",
  "data-and-layout-s3": "/zh/api/data-structures/tensor/overview.html#tensor视图",
  "view-换形状或换dtype": "/zh/api/data-structures/tensor/view.html",
  "from-tensor-改类型、布局、物理步长、起点": "/zh/api/data-structures/tensor/from_tensor.html",
  "permute-重排轴顺序": "/zh/api/data-structures/tensor/permute.html",
  "创建tensor视图": "/zh/api/data-structures/tensor/overview.html#tensor视图",
  "使用view调整形状": "/zh/api/data-structures/tensor/view.html",
  "使用from-tensor创建视图": "/zh/api/data-structures/tensor/from_tensor.html",
  "使用permute交换维度": "/zh/api/data-structures/tensor/permute.html",
  "选择视图操作": "/zh/api/data-structures/tensor/overview.html#tensor视图",
  "多维tensor的布局": "/zh/guide/data-organization/multidimensional-layout.html#多维数据分块与搬运",
  "多维数据分块": "/zh/guide/data-organization/multidimensional-layout.html#确定二维数据块",
  "data-and-layout-s12": "/zh/guide/dynamic-shape-buffers.html#使用动态大小的数据块",
  "多维分块与存储容量": "/zh/guide/data-organization/multidimensional-layout.html#多维数据分块与搬运",
  "二维切片与尾块": "/zh/guide/data-organization/multidimensional-layout.html#处理二维尾块",
  "块大小与对齐": "/zh/guide/dynamic-shape-buffers.html#使用动态大小的数据块",
  "逻辑布局与物理布局": "/zh/guide/matrix-memory.html#片上存储与分形布局",
  "动态分块与对齐": "/zh/guide/dynamic-shape-buffers.html#使用动态大小的数据块",
  "data-and-layout-s8": "/zh/guide/dynamic-shape-buffers.html#为动态形状预留容量",
  "动态行数与缓冲区容量": "/zh/guide/dynamic-shape-buffers.html#为动态形状预留容量",
  "data-and-layout-s10": "/zh/guide/tiling-capacity.html#按存储层级组织矩阵分块",
  "动态形状与物理容量": "/zh/guide/dynamic-shape-buffers.html#为动态形状预留容量",
  "存储容量与复用": "/zh/guide/tiling-capacity.html#以矢量加法核算ub占用",
  "data-and-layout-s6": "/zh/guide/data-organization/tile-and-copy.html",
  "辅助接口": "/zh/guide/data-organization/multidimensional-layout.html#复制完整矩阵",
  "data-and-layout-s9": "/zh/api/data-structures/tensor/overview.html#tensor视图",
  "数据访问方式速查": "/zh/api/data-structures/tensor/overview.html#tensor视图"
}

const guideSidebar = [
  {
    "text": "入门教程",
    "collapsed": true,
    "items": [
      {
        "text": "CANNBot-DSL概述与学习路径",
        "link": "/zh/guide/"
      },
      {
        "text": "环境准备",
        "link": "/zh/guide/environment"
      },
      {
        "text": "快速入门",
        "collapsed": true,
        "items": [
          {
            "text": "异构系统与编程模型",
            "link": "/zh/guide/heterogeneous-system-and-programming-model"
          },
          {
            "text": "矢量加法快速入门（SIMD）",
            "link": "/zh/guide/add-simd"
          },
          {
            "text": "Gather算子快速入门（SIMT）",
            "link": "/zh/guide/gather-simt"
          }
        ],
        "link": "/zh/guide/getting-started/quick-start/"
      }
    ],
    "link": "/zh/guide/getting-started/"
  },
  {
    "text": "编程指南",
    "collapsed": true,
    "items": [
      {
        "text": "编程模型",
        "collapsed": true,
        "items": [
          {
            "text": "异构系统",
            "link": "/zh/guide/hardware-model"
          },
          {
            "text": "程序组织与执行",
            "link": "/zh/guide/model-overview"
          },
          {
            "text": "控制流",
            "link": "/zh/guide/staging"
          },
          {
            "text": "数据组织与存储管理",
            "collapsed": true,
            "items": [
              {
                "text": "Tensor与缓冲区",
                "link": "/zh/guide/data-organization/tensor-and-buffers"
              },
              {
                "text": "Tensor切片与数据搬运",
                "link": "/zh/guide/data-organization/tile-and-copy"
              },
              {
                "text": "多维数据分块与搬运",
                "link": "/zh/guide/data-organization/multidimensional-layout"
              },
              {
                "text": "使用RingBuffer复用缓冲区",
                "link": "/zh/guide/data-organization/ring-buffer"
              },
              {
                "text": "动态形状与片上缓冲区",
                "link": "/zh/guide/dynamic-shape-buffers"
              }
            ],
            "link": "/zh/guide/data-organization/"
          },
          {
            "text": "缓冲区自动同步",
            "link": "/zh/guide/memory-model"
          },
          {
            "text": "AI Core SIMD编程",
            "collapsed": true,
            "items": [
              {
                "text": "抽象硬件架构",
                "link": "/zh/guide/abstract-hardware-architecture"
              },
              {
                "text": "多核并行与数据分块",
                "collapsed": true,
                "items": [
                  {
                    "text": "核间任务分配",
                    "link": "/zh/guide/tiling"
                  },
                  {
                    "text": "核内分块与存储容量",
                    "link": "/zh/guide/tiling-capacity"
                  },
                  {
                    "text": "Tiling参数计算与传递",
                    "link": "/zh/guide/tiling-parameters"
                  }
                ],
                "link": "/zh/guide/programming/model/simd/tiling/"
              },
              {
                "text": "矢量计算",
                "collapsed": true,
                "items": [
                  {
                    "text": "寄存器矢量计算编程",
                    "link": "/zh/guide/compute"
                  },
                  {
                    "text": "UB与寄存器之间的数据访问",
                    "link": "/zh/guide/vector-memory"
                  },
                  {
                    "text": "掩码与条件选择",
                    "link": "/zh/guide/vector-predication"
                  },
                  {
                    "text": "逐元素计算、归约与广播",
                    "link": "/zh/guide/vector-arithmetic"
                  },
                  {
                    "text": "数据类型转换",
                    "link": "/zh/guide/vector-conversion"
                  },
                  {
                    "text": "数据重排",
                    "link": "/zh/guide/vector-reorder"
                  },
                  {
                    "text": "矢量计算优化",
                    "link": "/zh/guide/vector-performance"
                  }
                ],
                "link": "/zh/guide/programming/model/vector/"
              },
              {
                "text": "矩阵计算",
                "collapsed": true,
                "items": [
                  {
                    "text": "Cube矩阵计算编程",
                    "link": "/zh/guide/matrix-compute"
                  },
                  {
                    "text": "片上存储与分形布局",
                    "link": "/zh/guide/matrix-memory"
                  },
                  {
                    "text": "矩阵数据搬运",
                    "link": "/zh/guide/matrix-data-movement"
                  },
                  {
                    "text": "矩阵乘加",
                    "link": "/zh/guide/matrix-multiply"
                  },
                  {
                    "text": "矩阵计算进阶：分块与累加",
                    "link": "/zh/guide/matrix-accumulation"
                  }
                ],
                "link": "/zh/guide/programming/model/matrix/"
              }
            ],
            "link": "/zh/guide/programming/model/simd/"
          },
          {
            "text": "AI Core SIMT编程",
            "collapsed": true,
            "items": [
              {
                "text": "概述",
                "link": "/zh/guide/simt-overview"
              },
              {
                "text": "抽象硬件架构",
                "link": "/zh/guide/simt-architecture"
              },
              {
                "text": "线程架构与核函数",
                "link": "/zh/guide/simt-programming"
              },
              {
                "text": "内存层级与数据访问",
                "link": "/zh/guide/simt-memory"
              },
              {
                "text": "线程协作与同步",
                "link": "/zh/guide/simt-cooperation"
              }
            ],
            "link": "/zh/guide/programming/model/simt/"
          },
          {
            "text": "AI CPU编程",
            "collapsed": true,
            "items": [
              {
                "text": "AI CPU编程基础",
                "link": "/zh/guide/aicpu"
              },
              {
                "text": "编译与调用",
                "link": "/zh/guide/aicpu-runtime"
              }
            ],
            "link": "/zh/guide/programming/model/aicpu/"
          }
        ],
        "link": "/zh/guide/programming/model/"
      },
      {
        "text": "编译与运行",
        "collapsed": true,
        "items": [
          {
            "text": "概述",
            "link": "/zh/guide/compilation-model"
          },
          {
            "text": "参数规格与形状",
            "link": "/zh/guide/jit-arguments"
          },
          {
            "text": "在线编译与调用",
            "link": "/zh/guide/jit-compilation"
          },
          {
            "text": "算子调用与异步执行",
            "link": "/zh/guide/torch-interop"
          },
          {
            "text": "离线编译与部署",
            "link": "/zh/guide/aot-packaging"
          },
          {
            "text": "编译结果复用",
            "link": "/zh/guide/compilation-cache"
          },
          {
            "text": "编译期与运行时",
            "link": "/zh/guide/type-system"
          },
          {
            "text": "编译过程",
            "link": "/zh/guide/code-generation"
          }
        ],
        "link": "/zh/guide/programming/compilation/"
      },
      {
        "text": "调试与性能优化",
        "collapsed": true,
        "items": [
          {
            "text": "调试与性能优化概述",
            "link": "/zh/guide/debugging-overview"
          },
          {
            "text": "编译诊断与设备异常定位",
            "link": "/zh/guide/ascendc-dump"
          },
          {
            "text": "功能调试与精度验证",
            "link": "/zh/guide/debugging"
          },
          {
            "text": "性能测量与分析",
            "link": "/zh/guide/performance-measurement"
          },
          {
            "text": "性能调优",
            "link": "/zh/guide/performance"
          }
        ],
        "link": "/zh/guide/programming/debugging/"
      },
      {
        "text": "高级编程",
        "collapsed": true,
        "items": [
          {
            "text": "片上存储复用与流水",
            "link": "/zh/guide/onchip-memory"
          },
          {
            "text": "避免 UB 的 bank 冲突",
            "link": "/zh/guide/ub-bank-conflict"
          },
          {
            "text": "核间同步与数据共享",
            "link": "/zh/guide/synchronization"
          },
          {
            "text": "Cube与Vector混合计算",
            "link": "/zh/guide/cube-and-mix"
          },
          {
            "text": "SIMD与SIMT混合编程",
            "link": "/zh/guide/simd-simt-mixing"
          },
          {
            "text": "融合算子设计",
            "link": "/zh/guide/fusion-design"
          },
          {
            "text": "算子入图",
            "link": "/zh/guide/graph-integration"
          },
          {
            "text": "SuperKernel与EarlyStart",
            "link": "/zh/guide/superkernel"
          }
        ],
        "link": "/zh/guide/programming/advanced/"
      }
    ],
    "link": "/zh/guide/programming/"
  },
  {
    "text": "算子实践参考",
    "collapsed": true,
    "items": [
      {
        "text": "Attention输出投影融合算子",
        "link": "/zh/guide/attention-output-projection"
      }
    ],
    "link": "/zh/guide/practice/"
  },
  {
    "text": "技术附录",
    "collapsed": true,
    "items": [
      {
        "text": "术语表",
        "link": "/zh/guide/glossary"
      },
      {
        "text": "浮点数据类型",
        "link": "/zh/guide/data-types"
      },
      {
        "text": "设备规格",
        "link": "/zh/guide/hardware-specifications"
      },
      {
        "text": "编译配置参考",
        "link": "/zh/guide/compiler-options"
      },
      {
        "text": "使用限制与常见问题",
        "link": "/zh/guide/limitations"
      },
      {
        "text": "Ascend C概念对照",
        "link": "/zh/guide/appendix"
      }
    ],
    "link": "/zh/guide/appendix/"
  }
]

const simtSidebar = {
  "text": "SIMT 接口",
  "collapsed": true,
  "items": [
    {
      "text": "Kernel启动配置",
      "link": "/zh/api/simt/launch"
    },
    {
      "text": "短向量数据类型",
      "link": "/zh/api/simt/data-types"
    },
    {
      "text": "线程信息",
      "collapsed": true,
      "items": [
        {
          "text": "thread_idx",
          "link": "/zh/api/simt/thread/thread-idx"
        },
        {
          "text": "thread_dim",
          "link": "/zh/api/simt/thread/thread-dim"
        },
        {
          "text": "block_idx",
          "link": "/zh/api/simt/thread/block-idx"
        },
        {
          "text": "grid_dim",
          "link": "/zh/api/simt/thread/grid-dim"
        }
      ]
    },
    {
      "text": "同步与内存栅栏",
      "collapsed": true,
      "items": [
        {
          "text": "syncthreads",
          "link": "/zh/api/simt/synchronization/syncthreads"
        },
        {
          "text": "threadfence",
          "link": "/zh/api/simt/synchronization/threadfence"
        },
        {
          "text": "threadfence_block",
          "link": "/zh/api/simt/synchronization/threadfence-block"
        }
      ]
    },
    {
      "text": "原子操作",
      "collapsed": true,
      "items": [
        {
          "text": "atomic_add",
          "link": "/zh/api/simt/atomic/atomic-add"
        },
        {
          "text": "vatomic_add",
          "link": "/zh/api/simt/atomic/vatomic-add"
        },
        {
          "text": "atomic_sub",
          "link": "/zh/api/simt/atomic/atomic-sub"
        },
        {
          "text": "vatomic_sub",
          "link": "/zh/api/simt/atomic/vatomic-sub"
        },
        {
          "text": "atomic_exch",
          "link": "/zh/api/simt/atomic/atomic-exch"
        },
        {
          "text": "vatomic_exch",
          "link": "/zh/api/simt/atomic/vatomic-exch"
        },
        {
          "text": "atomic_max",
          "link": "/zh/api/simt/atomic/atomic-max"
        },
        {
          "text": "vatomic_max",
          "link": "/zh/api/simt/atomic/vatomic-max"
        },
        {
          "text": "atomic_min",
          "link": "/zh/api/simt/atomic/atomic-min"
        },
        {
          "text": "vatomic_min",
          "link": "/zh/api/simt/atomic/vatomic-min"
        },
        {
          "text": "atomic_cas",
          "link": "/zh/api/simt/atomic/atomic-cas"
        },
        {
          "text": "vatomic_cas",
          "link": "/zh/api/simt/atomic/vatomic-cas"
        },
        {
          "text": "atomic_and",
          "link": "/zh/api/simt/atomic/atomic-and"
        },
        {
          "text": "atomic_or",
          "link": "/zh/api/simt/atomic/atomic-or"
        },
        {
          "text": "atomic_xor",
          "link": "/zh/api/simt/atomic/atomic-xor"
        },
        {
          "text": "atomic_inc",
          "link": "/zh/api/simt/atomic/atomic-inc"
        },
        {
          "text": "atomic_dec",
          "link": "/zh/api/simt/atomic/atomic-dec"
        }
      ]
    },
    {
      "text": "Warp 函数",
      "collapsed": true,
      "items": [
        {
          "text": "Warp Vote类函数",
          "collapsed": true,
          "items": [
            {
              "text": "all",
              "link": "/zh/api/simt/warp/vote/all"
            },
            {
              "text": "any",
              "link": "/zh/api/simt/warp/vote/any"
            },
            {
              "text": "ballot",
              "link": "/zh/api/simt/warp/vote/ballot"
            },
            {
              "text": "activemask",
              "link": "/zh/api/simt/warp/vote/activemask"
            }
          ]
        },
        {
          "text": "Warp Shfl类函数",
          "collapsed": true,
          "items": [
            {
              "text": "shfl",
              "link": "/zh/api/simt/warp/shuffle/shfl"
            },
            {
              "text": "shfl_up",
              "link": "/zh/api/simt/warp/shuffle/shfl-up"
            },
            {
              "text": "shfl_down",
              "link": "/zh/api/simt/warp/shuffle/shfl-down"
            },
            {
              "text": "shfl_xor",
              "link": "/zh/api/simt/warp/shuffle/shfl-xor"
            }
          ]
        },
        {
          "text": "Warp Reduce类函数",
          "collapsed": true,
          "items": [
            {
              "text": "reduce_add",
              "link": "/zh/api/simt/warp/reduce/reduce-add"
            },
            {
              "text": "reduce_max",
              "link": "/zh/api/simt/warp/reduce/reduce-max"
            },
            {
              "text": "reduce_min",
              "link": "/zh/api/simt/warp/reduce/reduce-min"
            }
          ]
        },
        {
          "text": "Lane ID类函数",
          "collapsed": true,
          "items": [
            {
              "text": "lane_idx",
              "link": "/zh/api/simt/warp/lane-id/lane-idx"
            },
            {
              "text": "lanemask_eq",
              "link": "/zh/api/simt/warp/lane-id/lanemask-eq"
            },
            {
              "text": "lanemask_le",
              "link": "/zh/api/simt/warp/lane-id/lanemask-le"
            },
            {
              "text": "lanemask_lt",
              "link": "/zh/api/simt/warp/lane-id/lanemask-lt"
            },
            {
              "text": "lanemask_ge",
              "link": "/zh/api/simt/warp/lane-id/lanemask-ge"
            },
            {
              "text": "lanemask_gt",
              "link": "/zh/api/simt/warp/lane-id/lanemask-gt"
            }
          ]
        },
        {
          "text": "warp_size",
          "link": "/zh/api/simt/warp/warp-size"
        }
      ]
    },
    {
      "text": "数学函数",
      "collapsed": true,
      "items": [
        {
          "text": "基础算术",
          "collapsed": true,
          "items": [
            {
              "text": "add",
              "link": "/zh/api/simt/math/arithmetic/add"
            },
            {
              "text": "vadd",
              "link": "/zh/api/simt/math/arithmetic/vadd"
            },
            {
              "text": "sub",
              "link": "/zh/api/simt/math/arithmetic/sub"
            },
            {
              "text": "vsub",
              "link": "/zh/api/simt/math/arithmetic/vsub"
            },
            {
              "text": "mul",
              "link": "/zh/api/simt/math/arithmetic/mul"
            },
            {
              "text": "vmul",
              "link": "/zh/api/simt/math/arithmetic/vmul"
            },
            {
              "text": "div",
              "link": "/zh/api/simt/math/arithmetic/div"
            },
            {
              "text": "vdiv",
              "link": "/zh/api/simt/math/arithmetic/vdiv"
            },
            {
              "text": "neg",
              "link": "/zh/api/simt/math/arithmetic/neg"
            },
            {
              "text": "vneg",
              "link": "/zh/api/simt/math/arithmetic/vneg"
            },
            {
              "text": "abs",
              "link": "/zh/api/simt/math/arithmetic/abs"
            },
            {
              "text": "vabs",
              "link": "/zh/api/simt/math/arithmetic/vabs"
            },
            {
              "text": "fma",
              "link": "/zh/api/simt/math/arithmetic/fma"
            },
            {
              "text": "vfma",
              "link": "/zh/api/simt/math/arithmetic/vfma"
            },
            {
              "text": "fma_relu",
              "link": "/zh/api/simt/math/arithmetic/fma-relu"
            },
            {
              "text": "vfma_relu",
              "link": "/zh/api/simt/math/arithmetic/vfma-relu"
            },
            {
              "text": "fdivide",
              "link": "/zh/api/simt/math/arithmetic/fdivide"
            },
            {
              "text": "min",
              "link": "/zh/api/simt/math/arithmetic/min"
            },
            {
              "text": "max",
              "link": "/zh/api/simt/math/arithmetic/max"
            },
            {
              "text": "vmax",
              "link": "/zh/api/simt/math/arithmetic/vmax"
            },
            {
              "text": "fmin",
              "link": "/zh/api/simt/math/arithmetic/fmin"
            },
            {
              "text": "vfmin",
              "link": "/zh/api/simt/math/arithmetic/vfmin"
            },
            {
              "text": "fmax",
              "link": "/zh/api/simt/math/arithmetic/fmax"
            },
            {
              "text": "vmax_nan",
              "link": "/zh/api/simt/math/arithmetic/vmax-nan"
            },
            {
              "text": "vmin_nan",
              "link": "/zh/api/simt/math/arithmetic/vmin-nan"
            },
            {
              "text": "vcmadd",
              "link": "/zh/api/simt/math/arithmetic/vcmadd"
            },
            {
              "text": "fdim",
              "link": "/zh/api/simt/math/arithmetic/fdim"
            }
          ]
        },
        {
          "text": "比较与判断",
          "collapsed": true,
          "items": [
            {
              "text": "eq",
              "link": "/zh/api/simt/math/comparison/eq"
            },
            {
              "text": "veq",
              "link": "/zh/api/simt/math/comparison/veq"
            },
            {
              "text": "veq_mask",
              "link": "/zh/api/simt/math/comparison/veq-mask"
            },
            {
              "text": "vequ",
              "link": "/zh/api/simt/math/comparison/vequ"
            },
            {
              "text": "vequ_mask",
              "link": "/zh/api/simt/math/comparison/vequ-mask"
            },
            {
              "text": "vbeq",
              "link": "/zh/api/simt/math/comparison/vbeq"
            },
            {
              "text": "ne",
              "link": "/zh/api/simt/math/comparison/ne"
            },
            {
              "text": "vne",
              "link": "/zh/api/simt/math/comparison/vne"
            },
            {
              "text": "vne_mask",
              "link": "/zh/api/simt/math/comparison/vne-mask"
            },
            {
              "text": "vneu",
              "link": "/zh/api/simt/math/comparison/vneu"
            },
            {
              "text": "vneu_mask",
              "link": "/zh/api/simt/math/comparison/vneu-mask"
            },
            {
              "text": "vbne",
              "link": "/zh/api/simt/math/comparison/vbne"
            },
            {
              "text": "le",
              "link": "/zh/api/simt/math/comparison/le"
            },
            {
              "text": "vle",
              "link": "/zh/api/simt/math/comparison/vle"
            },
            {
              "text": "vle_mask",
              "link": "/zh/api/simt/math/comparison/vle-mask"
            },
            {
              "text": "vleu",
              "link": "/zh/api/simt/math/comparison/vleu"
            },
            {
              "text": "vleu_mask",
              "link": "/zh/api/simt/math/comparison/vleu-mask"
            },
            {
              "text": "vble",
              "link": "/zh/api/simt/math/comparison/vble"
            },
            {
              "text": "ge",
              "link": "/zh/api/simt/math/comparison/ge"
            },
            {
              "text": "vge",
              "link": "/zh/api/simt/math/comparison/vge"
            },
            {
              "text": "vge_mask",
              "link": "/zh/api/simt/math/comparison/vge-mask"
            },
            {
              "text": "vgeu",
              "link": "/zh/api/simt/math/comparison/vgeu"
            },
            {
              "text": "vgeu_mask",
              "link": "/zh/api/simt/math/comparison/vgeu-mask"
            },
            {
              "text": "vbge",
              "link": "/zh/api/simt/math/comparison/vbge"
            },
            {
              "text": "lt",
              "link": "/zh/api/simt/math/comparison/lt"
            },
            {
              "text": "vlt",
              "link": "/zh/api/simt/math/comparison/vlt"
            },
            {
              "text": "vlt_mask",
              "link": "/zh/api/simt/math/comparison/vlt-mask"
            },
            {
              "text": "vltu",
              "link": "/zh/api/simt/math/comparison/vltu"
            },
            {
              "text": "vltu_mask",
              "link": "/zh/api/simt/math/comparison/vltu-mask"
            },
            {
              "text": "vblt",
              "link": "/zh/api/simt/math/comparison/vblt"
            },
            {
              "text": "gt",
              "link": "/zh/api/simt/math/comparison/gt"
            },
            {
              "text": "vgt",
              "link": "/zh/api/simt/math/comparison/vgt"
            },
            {
              "text": "vgt_mask",
              "link": "/zh/api/simt/math/comparison/vgt-mask"
            },
            {
              "text": "vgtu",
              "link": "/zh/api/simt/math/comparison/vgtu"
            },
            {
              "text": "vgtu_mask",
              "link": "/zh/api/simt/math/comparison/vgtu-mask"
            },
            {
              "text": "vbgt",
              "link": "/zh/api/simt/math/comparison/vbgt"
            },
            {
              "text": "isfinite",
              "link": "/zh/api/simt/math/comparison/isfinite"
            },
            {
              "text": "isnan",
              "link": "/zh/api/simt/math/comparison/isnan"
            },
            {
              "text": "visnan",
              "link": "/zh/api/simt/math/comparison/visnan"
            },
            {
              "text": "isinf",
              "link": "/zh/api/simt/math/comparison/isinf"
            }
          ]
        },
        {
          "text": "指数、对数与幂",
          "collapsed": true,
          "items": [
            {
              "text": "sqrt",
              "link": "/zh/api/simt/math/exponential/sqrt"
            },
            {
              "text": "vsqrt",
              "link": "/zh/api/simt/math/exponential/vsqrt"
            },
            {
              "text": "rsqrt",
              "link": "/zh/api/simt/math/exponential/rsqrt"
            },
            {
              "text": "vrsqrt",
              "link": "/zh/api/simt/math/exponential/vrsqrt"
            },
            {
              "text": "cbrt",
              "link": "/zh/api/simt/math/exponential/cbrt"
            },
            {
              "text": "rcbrt",
              "link": "/zh/api/simt/math/exponential/rcbrt"
            },
            {
              "text": "rcp",
              "link": "/zh/api/simt/math/exponential/rcp"
            },
            {
              "text": "vrcp",
              "link": "/zh/api/simt/math/exponential/vrcp"
            },
            {
              "text": "exp",
              "link": "/zh/api/simt/math/exponential/exp"
            },
            {
              "text": "vexp",
              "link": "/zh/api/simt/math/exponential/vexp"
            },
            {
              "text": "exp2",
              "link": "/zh/api/simt/math/exponential/exp2"
            },
            {
              "text": "vexp2",
              "link": "/zh/api/simt/math/exponential/vexp2"
            },
            {
              "text": "exp10",
              "link": "/zh/api/simt/math/exponential/exp10"
            },
            {
              "text": "vexp10",
              "link": "/zh/api/simt/math/exponential/vexp10"
            },
            {
              "text": "expm1",
              "link": "/zh/api/simt/math/exponential/expm1"
            },
            {
              "text": "log",
              "link": "/zh/api/simt/math/exponential/log"
            },
            {
              "text": "vlog",
              "link": "/zh/api/simt/math/exponential/vlog"
            },
            {
              "text": "log2",
              "link": "/zh/api/simt/math/exponential/log2"
            },
            {
              "text": "vlog2",
              "link": "/zh/api/simt/math/exponential/vlog2"
            },
            {
              "text": "log10",
              "link": "/zh/api/simt/math/exponential/log10"
            },
            {
              "text": "vlog10",
              "link": "/zh/api/simt/math/exponential/vlog10"
            },
            {
              "text": "log1p",
              "link": "/zh/api/simt/math/exponential/log1p"
            },
            {
              "text": "pow",
              "link": "/zh/api/simt/math/exponential/pow"
            }
          ]
        },
        {
          "text": "三角与双曲函数",
          "collapsed": true,
          "items": [
            {
              "text": "sin",
              "link": "/zh/api/simt/math/trigonometric/sin"
            },
            {
              "text": "vsin",
              "link": "/zh/api/simt/math/trigonometric/vsin"
            },
            {
              "text": "cos",
              "link": "/zh/api/simt/math/trigonometric/cos"
            },
            {
              "text": "vcos",
              "link": "/zh/api/simt/math/trigonometric/vcos"
            },
            {
              "text": "tan",
              "link": "/zh/api/simt/math/trigonometric/tan"
            },
            {
              "text": "asin",
              "link": "/zh/api/simt/math/trigonometric/asin"
            },
            {
              "text": "acos",
              "link": "/zh/api/simt/math/trigonometric/acos"
            },
            {
              "text": "atan",
              "link": "/zh/api/simt/math/trigonometric/atan"
            },
            {
              "text": "atan2",
              "link": "/zh/api/simt/math/trigonometric/atan2"
            },
            {
              "text": "sinh",
              "link": "/zh/api/simt/math/trigonometric/sinh"
            },
            {
              "text": "cosh",
              "link": "/zh/api/simt/math/trigonometric/cosh"
            },
            {
              "text": "tanh",
              "link": "/zh/api/simt/math/trigonometric/tanh"
            },
            {
              "text": "vtanh",
              "link": "/zh/api/simt/math/trigonometric/vtanh"
            },
            {
              "text": "asinh",
              "link": "/zh/api/simt/math/trigonometric/asinh"
            },
            {
              "text": "acosh",
              "link": "/zh/api/simt/math/trigonometric/acosh"
            },
            {
              "text": "atanh",
              "link": "/zh/api/simt/math/trigonometric/atanh"
            },
            {
              "text": "sinpi",
              "link": "/zh/api/simt/math/trigonometric/sinpi"
            },
            {
              "text": "cospi",
              "link": "/zh/api/simt/math/trigonometric/cospi"
            },
            {
              "text": "tanpi",
              "link": "/zh/api/simt/math/trigonometric/tanpi"
            },
            {
              "text": "sincos",
              "link": "/zh/api/simt/math/trigonometric/sincos"
            },
            {
              "text": "sincospi",
              "link": "/zh/api/simt/math/trigonometric/sincospi"
            }
          ]
        },
        {
          "text": "取整函数",
          "collapsed": true,
          "items": [
            {
              "text": "floor",
              "link": "/zh/api/simt/math/rounding/floor"
            },
            {
              "text": "vfloor",
              "link": "/zh/api/simt/math/rounding/vfloor"
            },
            {
              "text": "ceil",
              "link": "/zh/api/simt/math/rounding/ceil"
            },
            {
              "text": "vceil",
              "link": "/zh/api/simt/math/rounding/vceil"
            },
            {
              "text": "trunc",
              "link": "/zh/api/simt/math/rounding/trunc"
            },
            {
              "text": "vtrunc",
              "link": "/zh/api/simt/math/rounding/vtrunc"
            },
            {
              "text": "round",
              "link": "/zh/api/simt/math/rounding/round"
            },
            {
              "text": "rint",
              "link": "/zh/api/simt/math/rounding/rint"
            },
            {
              "text": "vrint",
              "link": "/zh/api/simt/math/rounding/vrint"
            },
            {
              "text": "nearbyint",
              "link": "/zh/api/simt/math/rounding/nearbyint"
            },
            {
              "text": "lround",
              "link": "/zh/api/simt/math/rounding/lround"
            },
            {
              "text": "llround",
              "link": "/zh/api/simt/math/rounding/llround"
            },
            {
              "text": "lrint",
              "link": "/zh/api/simt/math/rounding/lrint"
            },
            {
              "text": "llrint",
              "link": "/zh/api/simt/math/rounding/llrint"
            }
          ]
        },
        {
          "text": "浮点数操作",
          "collapsed": true,
          "items": [
            {
              "text": "modf",
              "link": "/zh/api/simt/math/decomposition/modf"
            },
            {
              "text": "frexp",
              "link": "/zh/api/simt/math/decomposition/frexp"
            },
            {
              "text": "ldexp",
              "link": "/zh/api/simt/math/decomposition/ldexp"
            },
            {
              "text": "logb",
              "link": "/zh/api/simt/math/decomposition/logb"
            },
            {
              "text": "ilogb",
              "link": "/zh/api/simt/math/decomposition/ilogb"
            },
            {
              "text": "scalbn",
              "link": "/zh/api/simt/math/decomposition/scalbn"
            },
            {
              "text": "scalbln",
              "link": "/zh/api/simt/math/decomposition/scalbln"
            },
            {
              "text": "nan",
              "link": "/zh/api/simt/math/decomposition/nan"
            },
            {
              "text": "copysign",
              "link": "/zh/api/simt/math/decomposition/copysign"
            },
            {
              "text": "nextafter",
              "link": "/zh/api/simt/math/decomposition/nextafter"
            }
          ]
        },
        {
          "text": "余数计算",
          "collapsed": true,
          "items": [
            {
              "text": "fmod",
              "link": "/zh/api/simt/math/remainder/fmod"
            },
            {
              "text": "remainder",
              "link": "/zh/api/simt/math/remainder/remainder"
            },
            {
              "text": "remquo",
              "link": "/zh/api/simt/math/remainder/remquo"
            }
          ]
        },
        {
          "text": "特殊数学函数",
          "collapsed": true,
          "items": [
            {
              "text": "hypot",
              "link": "/zh/api/simt/math/special/hypot"
            },
            {
              "text": "rhypot",
              "link": "/zh/api/simt/math/special/rhypot"
            },
            {
              "text": "norm",
              "link": "/zh/api/simt/math/special/norm"
            },
            {
              "text": "rnorm",
              "link": "/zh/api/simt/math/special/rnorm"
            },
            {
              "text": "norm3",
              "link": "/zh/api/simt/math/special/norm3"
            },
            {
              "text": "rnorm3",
              "link": "/zh/api/simt/math/special/rnorm3"
            },
            {
              "text": "norm4",
              "link": "/zh/api/simt/math/special/norm4"
            },
            {
              "text": "rnorm4",
              "link": "/zh/api/simt/math/special/rnorm4"
            },
            {
              "text": "erf",
              "link": "/zh/api/simt/math/special/erf"
            },
            {
              "text": "erfc",
              "link": "/zh/api/simt/math/special/erfc"
            },
            {
              "text": "erfinv",
              "link": "/zh/api/simt/math/special/erfinv"
            },
            {
              "text": "erfcinv",
              "link": "/zh/api/simt/math/special/erfcinv"
            },
            {
              "text": "erfcx",
              "link": "/zh/api/simt/math/special/erfcx"
            },
            {
              "text": "tgamma",
              "link": "/zh/api/simt/math/special/tgamma"
            },
            {
              "text": "lgamma",
              "link": "/zh/api/simt/math/special/lgamma"
            },
            {
              "text": "normcdf",
              "link": "/zh/api/simt/math/special/normcdf"
            },
            {
              "text": "normcdfinv",
              "link": "/zh/api/simt/math/special/normcdfinv"
            },
            {
              "text": "cyl_bessel_i0",
              "link": "/zh/api/simt/math/special/cyl-bessel-i0"
            },
            {
              "text": "cyl_bessel_i1",
              "link": "/zh/api/simt/math/special/cyl-bessel-i1"
            },
            {
              "text": "j0",
              "link": "/zh/api/simt/math/special/j0"
            },
            {
              "text": "j1",
              "link": "/zh/api/simt/math/special/j1"
            },
            {
              "text": "jn",
              "link": "/zh/api/simt/math/special/jn"
            },
            {
              "text": "y0",
              "link": "/zh/api/simt/math/special/y0"
            },
            {
              "text": "y1",
              "link": "/zh/api/simt/math/special/y1"
            },
            {
              "text": "yn",
              "link": "/zh/api/simt/math/special/yn"
            }
          ]
        },
        {
          "text": "整数与位操作",
          "collapsed": true,
          "items": [
            {
              "text": "hadd",
              "link": "/zh/api/simt/math/integer/hadd"
            },
            {
              "text": "hradd",
              "link": "/zh/api/simt/math/integer/hradd"
            },
            {
              "text": "mulhi",
              "link": "/zh/api/simt/math/integer/mulhi"
            },
            {
              "text": "mul24",
              "link": "/zh/api/simt/math/integer/mul24"
            },
            {
              "text": "mul_cast",
              "link": "/zh/api/simt/math/integer/mul-cast"
            },
            {
              "text": "brev",
              "link": "/zh/api/simt/math/integer/brev"
            },
            {
              "text": "clz",
              "link": "/zh/api/simt/math/integer/clz"
            },
            {
              "text": "ffs",
              "link": "/zh/api/simt/math/integer/ffs"
            },
            {
              "text": "popc",
              "link": "/zh/api/simt/math/integer/popc"
            },
            {
              "text": "byte_perm",
              "link": "/zh/api/simt/math/integer/byte-perm"
            },
            {
              "text": "sad",
              "link": "/zh/api/simt/math/integer/sad"
            }
          ]
        }
      ]
    },
    {
      "text": "类型转换",
      "collapsed": true,
      "items": [
        {
          "text": "cast",
          "link": "/zh/api/simt/conversion/cast"
        },
        {
          "text": "vcast",
          "link": "/zh/api/simt/conversion/vcast"
        },
        {
          "text": "bitcast",
          "link": "/zh/api/simt/conversion/bitcast"
        },
        {
          "text": "vbitcast",
          "link": "/zh/api/simt/conversion/vbitcast"
        },
        {
          "text": "make_short_vector",
          "link": "/zh/api/simt/conversion/make-short-vector"
        },
        {
          "text": "vpack_high",
          "link": "/zh/api/simt/conversion/vpack-high"
        },
        {
          "text": "vpack_low",
          "link": "/zh/api/simt/conversion/vpack-low"
        }
      ]
    },
    {
      "text": "访存与缓存控制",
      "collapsed": true,
      "items": [
        {
          "text": "l2cache_load",
          "link": "/zh/api/simt/memory/l2cache-load"
        },
        {
          "text": "l2cache_store",
          "link": "/zh/api/simt/memory/l2cache-store"
        },
        {
          "text": "l2cache_vload",
          "link": "/zh/api/simt/memory/l2cache-vload"
        },
        {
          "text": "l2cache_vstore",
          "link": "/zh/api/simt/memory/l2cache-vstore"
        },
        {
          "text": "dcci_single",
          "link": "/zh/api/simt/memory/dcci-single"
        },
        {
          "text": "dcci_entire_out",
          "link": "/zh/api/simt/memory/dcci-entire-out"
        },
        {
          "text": "nop",
          "link": "/zh/api/simt/memory/nop"
        }
      ]
    }
  ]
}

const apiSidebar = [
  {
    "text": "API 文档",
    "collapsed": false,
    "items": [
      {
        "text": "语言",
        "link": "/zh/api/language",
        "items": [
          {
            "text": "控制流",
            "link": "/zh/api/language/control-flow",
            "items": [
              {
                "text": "编译期控制",
                "link": "/zh/api/language/control-flow/compile-time-control",
                "items": [
                  {
                    "text": "const_expr",
                    "link": "/zh/api/language/control-flow/compile-time-control/const-expr"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "条件判断",
                "items": [
                  {
                    "text": "all",
                    "link": "/zh/api/language/control-flow/predicate-expressions/all"
                  },
                  {
                    "text": "and",
                    "link": "/zh/api/language/control-flow/predicate-expressions/and"
                  },
                  {
                    "text": "any",
                    "link": "/zh/api/language/control-flow/predicate-expressions/any"
                  },
                  {
                    "text": "链式比较",
                    "link": "/zh/api/language/control-flow/predicate-expressions/chained-comparisons"
                  },
                  {
                    "text": "not",
                    "link": "/zh/api/language/control-flow/predicate-expressions/not"
                  },
                  {
                    "text": "or",
                    "link": "/zh/api/language/control-flow/predicate-expressions/or"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "值选择",
                "link": "/zh/api/language/control-flow/value-selection",
                "items": [
                  {
                    "text": "条件表达式",
                    "link": "/zh/api/language/control-flow/value-selection/conditional-expression"
                  },
                  {
                    "text": "max",
                    "link": "/zh/api/language/control-flow/value-selection/max"
                  },
                  {
                    "text": "min",
                    "link": "/zh/api/language/control-flow/value-selection/min"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "编译期控制",
                "link": "/zh/api/language/control-flow/compile-time-control"
              },
              {
                "text": "控制流",
                "link": "/zh/api/language/control-flow/control-flow"
              },
              {
                "text": "for",
                "link": "/zh/api/language/control-flow/for"
              },
              {
                "text": "if / elif / else",
                "link": "/zh/api/language/control-flow/if"
              },
              {
                "text": "值选择",
                "link": "/zh/api/language/control-flow/value-selection"
              },
              {
                "text": "while",
                "link": "/zh/api/language/control-flow/while"
              }
            ],
            "collapsed": true
          },
          {
            "text": "Kernel 启动配置",
            "link": "/zh/api/language/launch"
          }
        ],
        "collapsed": true
      },
      {
        "text": "数据结构",
        "link": "/zh/api/data-structures",
        "items": [
          {
            "text": "Array 接口",
            "link": "/zh/api/data-structures/array",
            "items": [
              {
                "text": "Array 构造函数",
                "link": "/zh/api/data-structures/array/Array"
              },
              {
                "text": "Array 简介",
                "link": "/zh/api/data-structures/array/overview"
              }
            ],
            "collapsed": true
          },
          {
            "text": "数据类型",
            "link": "/zh/api/data-structures/data-types",
            "items": [
              {
                "text": "数据类型",
                "link": "/zh/api/data-structures/data-types"
              }
            ],
            "collapsed": true
          },
          {
            "text": "Tiler 接口",
            "link": "/zh/api/data-structures/tiler",
            "items": [
              { "text": "make_tiler", "link": "/zh/api/data-structures/tiler/make_tiler" },
              { "text": "Tile / Tiler 简介", "link": "/zh/api/data-structures/tiler/overview" }
            ],
            "collapsed": true
          },
          {
            "text": "片上存储与缓冲区",
            "link": "/zh/api/data-structures/storage",
            "items": [
              {
                "text": "Buffer 接口",
                "link": "/zh/api/data-structures/storage/buffer",
                "items": [
                  {
                    "text": "Buffer 构造函数",
                    "link": "/zh/api/data-structures/storage/buffer/Buffer"
                  },
                  {
                    "text": "make_buffer",
                    "link": "/zh/api/data-structures/storage/buffer/make_buffer"
                  },
                  {
                    "text": "Buffer 简介",
                    "link": "/zh/api/data-structures/storage/buffer/overview"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "RingBuffer 接口",
                "link": "/zh/api/data-structures/storage/ring-buffer",
                "items": [
                  {
                    "text": "make_ring_buffer",
                    "link": "/zh/api/data-structures/storage/ring-buffer/make_ring_buffer"
                  },
                  {
                    "text": "RingBuffer.next_read",
                    "link": "/zh/api/data-structures/storage/ring-buffer/next_read"
                  },
                  {
                    "text": "RingBuffer.next_write",
                    "link": "/zh/api/data-structures/storage/ring-buffer/next_write"
                  },
                  {
                    "text": "RingBuffer 简介",
                    "link": "/zh/api/data-structures/storage/ring-buffer/overview"
                  },
                  {
                    "text": "RingBuffer 构造函数",
                    "link": "/zh/api/data-structures/storage/ring-buffer/RingBuffer"
                  }
                ],
                "collapsed": true
              }
            ],
            "collapsed": true
          },
          {
            "text": "Tensor 接口",
            "link": "/zh/api/data-structures/tensor",
            "items": [
              {
                "text": "Tensor 简介",
                "collapsed": true,
                "items": [
                  { "text": "Overview", "link": "/zh/api/data-structures/tensor/overview" },
                  { "text": "shape / rank", "link": "/zh/api/data-structures/tensor/properties/shape-and-rank" },
                  { "text": "stride", "link": "/zh/api/data-structures/tensor/properties/stride" },
                  { "text": "dtype", "link": "/zh/api/data-structures/tensor/properties/dtype" },
                  { "text": "memloc", "link": "/zh/api/data-structures/tensor/properties/memloc" },
                  { "text": "layout / physical_layout", "link": "/zh/api/data-structures/tensor/properties/layouts" },
                  { "text": "data_format", "link": "/zh/api/data-structures/tensor/properties/data-format" },
                  { "text": "Indexing", "link": "/zh/api/data-structures/tensor/indexing" }
                ]
              },
              {
                "text": "make_layout",
                "link": "/zh/api/data-structures/tensor/make_layout"
              },
              {
                "text": "Tensor.expand",
                "link": "/zh/api/data-structures/tensor/expand"
              },
              {
                "text": "Tensor.flatten",
                "link": "/zh/api/data-structures/tensor/flatten"
              },
              {
                "text": "Tensor.pad",
                "link": "/zh/api/data-structures/tensor/pad"
              },
              {
                "text": "Tensor.relu",
                "link": "/zh/api/data-structures/tensor/relu"
              },
              {
                "text": "Tensor.convert",
                "link": "/zh/api/data-structures/tensor/convert"
              },
              {
                "text": "Tensor.ptr",
                "link": "/zh/api/data-structures/tensor/ptr"
              },
              {
                "text": "Tensor.partition",
                "link": "/zh/api/data-structures/tensor/partition"
              },
              {
                "text": "Tensor.permute",
                "link": "/zh/api/data-structures/tensor/permute"
              },
              {
                "text": "from_tensor",
                "link": "/zh/api/data-structures/tensor/from_tensor"
              },
              {
                "text": "Tensor.reshape",
                "link": "/zh/api/data-structures/tensor/reshape"
              },
              {
                "text": "Tensor.unflatten",
                "link": "/zh/api/data-structures/tensor/unflatten"
              },
              {
                "text": "Tensor.view",
                "link": "/zh/api/data-structures/tensor/view"
              },
            ],
            "collapsed": true
          }
        ],
        "collapsed": true
      },
      {
        "text": "计算",
        "link": "/zh/api/compute",
        "items": [
          {
            "text": "舍入模式与饱和模式",
            "link": "/zh/api/compute/roundingmode"
          },
          {
            "text": "原子计算",
            "section": "/compute/atomic",
            "items": [
              {
                "text": "标量原子操作",
                "items": [
                  {
                    "text": "atomic_add",
                    "link": "/zh/api/compute/atomic/scalar_atomic/atomic-add"
                  },
                  {
                    "text": "atomic_and",
                    "link": "/zh/api/compute/atomic/scalar_atomic/atomic-and"
                  },
                  {
                    "text": "atomic_cas",
                    "link": "/zh/api/compute/atomic/scalar_atomic/atomic-cas"
                  },
                  {
                    "text": "atomic_dec",
                    "link": "/zh/api/compute/atomic/scalar_atomic/atomic-dec"
                  },
                  {
                    "text": "atomic_exch",
                    "link": "/zh/api/compute/atomic/scalar_atomic/atomic-exch"
                  },
                  {
                    "text": "atomic_inc",
                    "link": "/zh/api/compute/atomic/scalar_atomic/atomic-inc"
                  },
                  {
                    "text": "atomic_max",
                    "link": "/zh/api/compute/atomic/scalar_atomic/atomic-max"
                  },
                  {
                    "text": "atomic_min",
                    "link": "/zh/api/compute/atomic/scalar_atomic/atomic-min"
                  },
                  {
                    "text": "atomic_or",
                    "link": "/zh/api/compute/atomic/scalar_atomic/atomic-or"
                  },
                  {
                    "text": "atomic_sub",
                    "link": "/zh/api/compute/atomic/scalar_atomic/atomic-sub"
                  },
                  {
                    "text": "atomic_xor",
                    "link": "/zh/api/compute/atomic/scalar_atomic/atomic-xor"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "关键特性说明",
                "link": "/zh/api/compute/atomic/key-features"
              },
              {
                "text": "原子计算",
                "link": "/zh/api/compute/atomic/overview"
              }
            ],
            "collapsed": true
          },
          {
            "text": "矩阵计算",
            "section": "/compute/matrix",
            "items": [
              {
                "text": "概述",
                "items": [
                  {
                    "text": "矩阵计算单元",
                    "link": "/zh/api/compute/matrix/unit"
                  },
                  {
                    "text": "普通矩阵计算流程",
                    "link": "/zh/api/compute/matrix/flow"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "矩阵计算分形介绍",
                "items": [
                  {
                    "text": "背景与核心概念",
                    "link": "/zh/api/compute/matrix/fractal-intro"
                  },
                  {
                    "text": "关键分形格式详解",
                    "link": "/zh/api/compute/matrix/fractal-formats"
                  },
                  {
                    "text": "辅助矩阵分形格式详解",
                    "link": "/zh/api/compute/matrix/aux-fractal-formats"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "Mmad计算",
                "items": [
                  {
                    "text": "matmul（普通模式）",
                    "link": "/zh/api/compute/matrix/matmul"
                  },
                  {
                    "text": "matmul（MX模式）",
                    "link": "/zh/api/compute/matrix/matmul-mx"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "Mmad计算关键特性说明",
                "items": [
                  {
                    "text": "GEMV",
                    "link": "/zh/api/compute/matrix/key-features-gemv"
                  },
                  {
                    "text": "HF32",
                    "link": "/zh/api/compute/matrix/key-features-hf32"
                  },
                  {
                    "text": "UnitFlag",
                    "link": "/zh/api/compute/matrix/key-features-unit-flag"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "Mmad计算辅助配置接口",
                "items": [
                  {
                    "text": "set_fp32_mode",
                    "link": "/zh/api/compute/matrix/set-fp32-mode"
                  },
                  {
                    "text": "enable_fp8",
                    "link": "/zh/api/compute/matrix/enable-fp8"
                  },
                  {
                    "text": "enable_hf32",
                    "link": "/zh/api/compute/matrix/enable-hf32"
                  },
                  {
                    "text": "enable_hif8",
                    "link": "/zh/api/compute/matrix/enable-hif8"
                  },
                  {
                    "text": "set_hf32_round_mode",
                    "link": "/zh/api/compute/matrix/set-hf32-round-mode"
                  },
                  {
                    "text": "set_mmad_direction",
                    "link": "/zh/api/compute/matrix/set-mmad-direction"
                  }
                ],
                "collapsed": true
              }
            ],
            "collapsed": true
          },
          {
            "text": "数据搬运",
            "link": "/zh/api/data-movement",
            "items": [
              {
                "text": "copy_options",
                "link": "/zh/api/data-movement/copy-options"
              },
              {
                "text": "mem_copy",
                "link": "/zh/api/data-movement/mem-copy"
              }
            ],
            "collapsed": true
          },
          {
            "text": "标量计算",
            "section": "/compute/scalar",
            "items": [
              {
                "text": "位运算",
                "items": [
                  {
                    "text": "clear_nthbit",
                    "link": "/zh/api/compute/scalar/scalar_bit/clear-nthbit"
                  },
                  {
                    "text": "clz",
                    "link": "/zh/api/compute/scalar/scalar_bit/clz"
                  },
                  {
                    "text": "ffs",
                    "link": "/zh/api/compute/scalar/scalar_bit/ffs"
                  },
                  {
                    "text": "ffz",
                    "link": "/zh/api/compute/scalar/scalar_bit/ffz"
                  },
                  {
                    "text": "scalar.popc",
                    "link": "/zh/api/compute/scalar/scalar_bit/scalar-popc"
                  },
                  {
                    "text": "set_nthbit",
                    "link": "/zh/api/compute/scalar/scalar_bit/set-nthbit"
                  },
                  {
                    "text": "sflbits",
                    "link": "/zh/api/compute/scalar/scalar_bit/sflbits"
                  },
                  {
                    "text": "zero_bits_cnt",
                    "link": "/zh/api/compute/scalar/scalar_bit/zero-bits-cnt"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "类型转换",
                "items": [
                  {
                    "text": "cast",
                    "link": "/zh/api/compute/scalar/scalar_convert/cast"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "数据搬入",
                "items": [
                  {
                    "text": "load_bypass",
                    "link": "/zh/api/compute/scalar/scalar_load/load-bypass"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "数据搬出",
                "items": [
                  {
                    "text": "cube_store_bypass",
                    "link": "/zh/api/compute/scalar/scalar_store/cube-store-bypass"
                  },
                  {
                    "text": "vec_store_bypass",
                    "link": "/zh/api/compute/scalar/scalar_store/vec-store-bypass"
                  }
                ],
                "collapsed": true
              }
            ],
            "collapsed": true
          },
          {
            "text": "张量计算",
            "section": "/compute/tensor",
            "items": [
              {
                "text": "ceil_div",
                "link": "/zh/api/compute/tensor/ceil_div"
              },
              {
                "text": "idx2crd",
                "link": "/zh/api/compute/tensor/idx2crd"
              },
              {
                "text": "tile_slice",
                "link": "/zh/api/compute/tensor/tile-slice"
              },
              {
                "text": "tile_slice_multi",
                "link": "/zh/api/compute/tensor/tile-slice-multi"
              },
              {
                "text": "cv_valid_extent",
                "link": "/zh/api/compute/tensor/cv-valid-extent"
              }
            ],
            "collapsed": true
          },
          {
            "text": "Reg矢量计算",
            "section": "/compute/vector",
            "items": [
              {
                "text": "矢量计算（概览）",
                "link": "/zh/api/compute/vector/overview"
              },
              {
                "text": "关键特性说明",
                "link": "/zh/api/compute/vector/key-features"
              },
              {
                "text": "Reg数据搬入",
                "section": "/compute/vector/load",
                "items": [
                  {
                    "text": "概述",
                    "link": "/zh/api/compute/vector/load/overview"
                  },
                  {
                    "text": "vload_broadcast",
                    "link": "/zh/api/compute/vector/load/vload-broadcast"
                  },
                  {
                    "text": "vload_deinterleave",
                    "link": "/zh/api/compute/vector/load/vload-deinterleave"
                  },
                  {
                    "text": "vload_downsample",
                    "link": "/zh/api/compute/vector/load/vload-downsample"
                  },
                  {
                    "text": "vload_strided",
                    "link": "/zh/api/compute/vector/load/vload-strided"
                  },
                  {
                    "text": "vload_unalign_init",
                    "link": "/zh/api/compute/vector/load/vload-unalign-init"
                  },
                  {
                    "text": "vload_unalign",
                    "link": "/zh/api/compute/vector/load/vload-unalign"
                  },
                  {
                    "text": "vload_unpack",
                    "link": "/zh/api/compute/vector/load/vload-unpack"
                  },
                  {
                    "text": "vload_upsample",
                    "link": "/zh/api/compute/vector/load/vload-upsample"
                  },
                  {
                    "text": "vload",
                    "link": "/zh/api/compute/vector/load/vload"
                  },
                  {
                    "text": "vmask_load",
                    "link": "/zh/api/compute/vector/load/vmask-load"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "基础算术",
                "section": "/compute/vector/reg_arith",
                "items": [
                  {
                    "text": "vabs",
                    "link": "/zh/api/compute/vector/reg_arith/vabs"
                  },
                  {
                    "text": "vadd",
                    "link": "/zh/api/compute/vector/reg_arith/vadd"
                  },
                  {
                    "text": "vaddc",
                    "link": "/zh/api/compute/vector/reg_arith/vaddc"
                  },
                  {
                    "text": "vaddco",
                    "link": "/zh/api/compute/vector/reg_arith/vaddco"
                  },
                  {
                    "text": "vadds",
                    "link": "/zh/api/compute/vector/reg_arith/vadds"
                  },
                  {
                    "text": "vdiv",
                    "link": "/zh/api/compute/vector/reg_arith/vdiv"
                  },
                  {
                    "text": "vexp",
                    "link": "/zh/api/compute/vector/reg_arith/vexp"
                  },
                  {
                    "text": "vlog",
                    "link": "/zh/api/compute/vector/reg_arith/vlog"
                  },
                  {
                    "text": "vmax",
                    "link": "/zh/api/compute/vector/reg_arith/vmax"
                  },
                  {
                    "text": "vmaxs",
                    "link": "/zh/api/compute/vector/reg_arith/vmaxs"
                  },
                  {
                    "text": "vmin",
                    "link": "/zh/api/compute/vector/reg_arith/vmin"
                  },
                  {
                    "text": "vmins",
                    "link": "/zh/api/compute/vector/reg_arith/vmins"
                  },
                  {
                    "text": "vmul",
                    "link": "/zh/api/compute/vector/reg_arith/vmul"
                  },
                  {
                    "text": "vmull",
                    "link": "/zh/api/compute/vector/reg_arith/vmull"
                  },
                  {
                    "text": "vmuls",
                    "link": "/zh/api/compute/vector/reg_arith/vmuls"
                  },
                  {
                    "text": "vneg",
                    "link": "/zh/api/compute/vector/reg_arith/vneg"
                  },
                  {
                    "text": "vsqrt",
                    "link": "/zh/api/compute/vector/reg_arith/vsqrt"
                  },
                  {
                    "text": "vsub",
                    "link": "/zh/api/compute/vector/reg_arith/vsub"
                  },
                  {
                    "text": "vsubbo",
                    "link": "/zh/api/compute/vector/reg_arith/vsubbo"
                  },
                  {
                    "text": "vsubc",
                    "link": "/zh/api/compute/vector/reg_arith/vsubc"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "广播操作",
                "section": "/compute/vector/reg_broadcast",
                "items": [
                  {
                    "text": "vdup",
                    "link": "/zh/api/compute/vector/reg_broadcast/vdup"
                  },
                  {
                    "text": "vdups",
                    "link": "/zh/api/compute/vector/reg_broadcast/vdups"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "比较计算",
                "section": "/compute/vector/reg_compare",
                "items": [
                  {
                    "text": "veq",
                    "link": "/zh/api/compute/vector/reg_compare/veq"
                  },
                  {
                    "text": "veqs",
                    "link": "/zh/api/compute/vector/reg_compare/veqs"
                  },
                  {
                    "text": "vge",
                    "link": "/zh/api/compute/vector/reg_compare/vge"
                  },
                  {
                    "text": "vges",
                    "link": "/zh/api/compute/vector/reg_compare/vges"
                  },
                  {
                    "text": "vgt",
                    "link": "/zh/api/compute/vector/reg_compare/vgt"
                  },
                  {
                    "text": "vgts",
                    "link": "/zh/api/compute/vector/reg_compare/vgts"
                  },
                  {
                    "text": "vle",
                    "link": "/zh/api/compute/vector/reg_compare/vle"
                  },
                  {
                    "text": "vles",
                    "link": "/zh/api/compute/vector/reg_compare/vles"
                  },
                  {
                    "text": "vlt",
                    "link": "/zh/api/compute/vector/reg_compare/vlt"
                  },
                  {
                    "text": "vlts",
                    "link": "/zh/api/compute/vector/reg_compare/vlts"
                  },
                  {
                    "text": "vne",
                    "link": "/zh/api/compute/vector/reg_compare/vne"
                  },
                  {
                    "text": "vnes",
                    "link": "/zh/api/compute/vector/reg_compare/vnes"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "类型转换",
                "section": "/compute/vector/reg_convert",
                "items": [
                  {
                    "text": "vcast",
                    "link": "/zh/api/compute/vector/reg_convert/vcast"
                  },
                  {
                    "text": "vceil",
                    "link": "/zh/api/compute/vector/reg_convert/vceil"
                  },
                  {
                    "text": "vfloor",
                    "link": "/zh/api/compute/vector/reg_convert/vfloor"
                  },
                  {
                    "text": "vreinterpret_lanes",
                    "link": "/zh/api/compute/vector/reg_convert/vreinterpret-lanes"
                  },
                  {
                    "text": "vreinterpret",
                    "link": "/zh/api/compute/vector/reg_convert/vreinterpret"
                  },
                  {
                    "text": "vrint",
                    "link": "/zh/api/compute/vector/reg_convert/vrint"
                  },
                  {
                    "text": "vround",
                    "link": "/zh/api/compute/vector/reg_convert/vround"
                  },
                  {
                    "text": "vtrunc",
                    "link": "/zh/api/compute/vector/reg_convert/vtrunc"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "复合计算",
                "section": "/compute/vector/reg_fused",
                "items": [
                  {
                    "text": "vabs_sub",
                    "link": "/zh/api/compute/vector/reg_fused/vabs-sub"
                  },
                  {
                    "text": "vaxpy",
                    "link": "/zh/api/compute/vector/reg_fused/vaxpy"
                  },
                  {
                    "text": "vcast_exp_sub",
                    "link": "/zh/api/compute/vector/reg_fused/vcast-exp-sub"
                  },
                  {
                    "text": "vexp_sub",
                    "link": "/zh/api/compute/vector/reg_fused/vexp-sub"
                  },
                  {
                    "text": "vleakyrelu",
                    "link": "/zh/api/compute/vector/reg_fused/vleakyrelu"
                  },
                  {
                    "text": "vmadd",
                    "link": "/zh/api/compute/vector/reg_fused/vmadd"
                  },
                  {
                    "text": "vmula",
                    "link": "/zh/api/compute/vector/reg_fused/vmula"
                  },
                  {
                    "text": "vprelu",
                    "link": "/zh/api/compute/vector/reg_fused/vprelu"
                  },
                  {
                    "text": "vrelu",
                    "link": "/zh/api/compute/vector/reg_fused/vrelu"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "聚合操作",
                "section": "/compute/vector/reg_gather",
                "items": [
                  {
                    "text": "vgather_reg",
                    "link": "/zh/api/compute/vector/reg_gather/vgather-reg"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "直方图",
                "section": "/compute/vector/reg_histogram",
                "items": [
                  {
                    "text": "vhistogram_accumulate",
                    "link": "/zh/api/compute/vector/reg_histogram/vhistogram-accumulate"
                  },
                  {
                    "text": "vhistogram_frequency",
                    "link": "/zh/api/compute/vector/reg_histogram/vhistogram-frequency"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "索引操作",
                "section": "/compute/vector/reg_index",
                "items": [
                  {
                    "text": "varange",
                    "link": "/zh/api/compute/vector/reg_index/varange"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "逻辑计算",
                "section": "/compute/vector/reg_logic",
                "items": [
                  {
                    "text": "mask_and",
                    "link": "/zh/api/compute/vector/reg_logic/mask-and"
                  },
                  {
                    "text": "mask_not",
                    "link": "/zh/api/compute/vector/reg_logic/mask-not"
                  },
                  {
                    "text": "mask_or",
                    "link": "/zh/api/compute/vector/reg_logic/mask-or"
                  },
                  {
                    "text": "mask_xor",
                    "link": "/zh/api/compute/vector/reg_logic/mask-xor"
                  },
                  {
                    "text": "vbitwise_and",
                    "link": "/zh/api/compute/vector/reg_logic/vbitwise-and"
                  },
                  {
                    "text": "vbitwise_or",
                    "link": "/zh/api/compute/vector/reg_logic/vbitwise-or"
                  },
                  {
                    "text": "vbitwise_xor",
                    "link": "/zh/api/compute/vector/reg_logic/vbitwise-xor"
                  },
                  {
                    "text": "vmask",
                    "link": "/zh/api/compute/vector/reg_logic/vmask"
                  },
                  {
                    "text": "vnot",
                    "link": "/zh/api/compute/vector/reg_logic/vnot"
                  },
                  {
                    "text": "vshl",
                    "link": "/zh/api/compute/vector/reg_logic/vshl"
                  },
                  {
                    "text": "vshr",
                    "link": "/zh/api/compute/vector/reg_logic/vshr"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "掩码操作",
                "section": "/compute/vector/reg_mask",
                "items": [
                  {
                    "text": "create_mask",
                    "link": "/zh/api/compute/vector/reg_mask/create-mask"
                  },
                  {
                    "text": "full_mask",
                    "link": "/zh/api/compute/vector/reg_mask/full-mask"
                  },
                  {
                    "text": "mask_counter",
                    "link": "/zh/api/compute/vector/reg_mask/mask-counter"
                  },
                  {
                    "text": "update_mask",
                    "link": "/zh/api/compute/vector/reg_mask/update-mask"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "排布变换",
                "section": "/compute/vector/reg_permute_sel",
                "items": [
                  {
                    "text": "vsqueeze",
                    "link": "/zh/api/compute/vector/reg_permute_sel/vsqueeze"
                  },
                  {
                    "text": "vdeinterleave",
                    "link": "/zh/api/compute/vector/reg_permute_sel/vdeinterleave"
                  },
                  {
                    "text": "vinterleave",
                    "link": "/zh/api/compute/vector/reg_permute_sel/vinterleave"
                  },
                  {
                    "text": "vpack",
                    "link": "/zh/api/compute/vector/reg_permute_sel/vpack"
                  },
                  {
                    "text": "vselect",
                    "link": "/zh/api/compute/vector/reg_permute_sel/vselect"
                  },
                  {
                    "text": "vsqueeze_and_storeunalign_finalize",
                    "link": "/zh/api/compute/vector/reg_permute_sel/vsqueeze-and-storeunalign-finalize"
                  },
                  {
                    "text": "vsqueeze_and_storeunalign_init",
                    "link": "/zh/api/compute/vector/reg_permute_sel/vsqueeze-and-storeunalign-init"
                  },
                  {
                    "text": "vsqueeze_and_storeunalign",
                    "link": "/zh/api/compute/vector/reg_permute_sel/vsqueeze-and-storeunalign"
                  },
                  {
                    "text": "vunsqueeze",
                    "link": "/zh/api/compute/vector/reg_permute_sel/vunsqueeze"
                  },
                  {
                    "text": "vstore_unalign_begin",
                    "link": "/zh/api/compute/vector/reg_permute_sel/vstore-unalign-begin"
                  },
                  {
                    "text": "vstore_unalign",
                    "link": "/zh/api/compute/vector/reg_permute_sel/vstore-unalign"
                  },
                  {
                    "text": "vunpack",
                    "link": "/zh/api/compute/vector/reg_permute_sel/vunpack"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "归约计算",
                "section": "/compute/vector/reg_reduce",
                "items": [
                  {
                    "text": "vpair_reduce_sum",
                    "link": "/zh/api/compute/vector/reg_reduce/vpair-reduce-sum"
                  },
                  {
                    "text": "vreduce_max_datablock",
                    "link": "/zh/api/compute/vector/reg_reduce/vreduce-max-datablock"
                  },
                  {
                    "text": "vreduce_max",
                    "link": "/zh/api/compute/vector/reg_reduce/vreduce-max"
                  },
                  {
                    "text": "vreduce_min_datablock",
                    "link": "/zh/api/compute/vector/reg_reduce/vreduce-min-datablock"
                  },
                  {
                    "text": "vreduce_min",
                    "link": "/zh/api/compute/vector/reg_reduce/vreduce-min"
                  },
                  {
                    "text": "vreduce_sum_datablock",
                    "link": "/zh/api/compute/vector/reg_reduce/vreduce-sum-datablock"
                  },
                  {
                    "text": "vreduce_sum",
                    "link": "/zh/api/compute/vector/reg_reduce/vreduce-sum"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "同步控制",
                "section": "/compute/vector/reg_sync",
                "items": [
                  {
                    "text": "vmem_bar",
                    "link": "/zh/api/compute/vector/reg_sync/vmem-bar"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "Reg离散搬出",
                "section": "/compute/vector/scatter",
                "items": [
                  {
                    "text": "vscatter",
                    "link": "/zh/api/compute/vector/scatter/vscatter"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "Reg数据搬出",
                "section": "/compute/vector/store",
                "items": [
                  {
                    "text": "概述",
                    "link": "/zh/api/compute/vector/store/overview"
                  },
                  {
                    "text": "vmask_store",
                    "link": "/zh/api/compute/vector/store/vmask-store"
                  },
                  {
                    "text": "vstore_first",
                    "link": "/zh/api/compute/vector/store/vstore-first"
                  },
                  {
                    "text": "vstore_interleave",
                    "link": "/zh/api/compute/vector/store/vstore-interleave"
                  },
                  {
                    "text": "vstore_mask",
                    "link": "/zh/api/compute/vector/store/vstore-mask"
                  },
                  {
                    "text": "vstore_pack",
                    "link": "/zh/api/compute/vector/store/vstore-pack"
                  },
                  {
                    "text": "vstore_strided",
                    "link": "/zh/api/compute/vector/store/vstore-strided"
                  },
                  {
                    "text": "vstore_unalign_post",
                    "link": "/zh/api/compute/vector/store/vstore-unalign-post"
                  },
                  {
                    "text": "vstore",
                    "link": "/zh/api/compute/vector/store/vstore"
                  },
                  {
                    "text": "vstorealign_squeeze_status",
                    "link": "/zh/api/compute/vector/store/vstorealign-squeeze-status"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "Reg聚合搬入",
                "section": "/compute/vector/ub_gather",
                "items": [
                  {
                    "text": "vgather_datablock",
                    "link": "/zh/api/compute/vector/ub_gather/vgather-datablock"
                  },
                  {
                    "text": "vgather",
                    "link": "/zh/api/compute/vector/ub_gather/vgather"
                  }
                ],
                "collapsed": true
              }
            ],
            "collapsed": true
          }
        ],
        "collapsed": true
      },
      {
        "text": "设备执行",
        "link": "/zh/api/execution",
        "items": [
          {
            "text": "调试",
            "link": "/zh/api/diag",
            "items": [
              {
                "text": "dump_tensor",
                "link": "/zh/api/diag/dump_tensor"
              },
              {
                "text": "dump_reg",
                "link": "/zh/api/diag/dump_reg"
              },
              { "text": "异常 Tensor 落盘", "link": "/zh/api/diag/exception_dump" },
              { "text": "log", "link": "/zh/api/diag/log" },
              { "text": "统一错误模板", "link": "/zh/api/diag/error_message" },
              {
                "text": "print",
                "link": "/zh/api/diag/print"
              },
              {
                "text": "print_time_stamp",
                "link": "/zh/api/diag/print_time_stamp"
              }
            ],
            "collapsed": true
          },
          {
            "text": "系统变量",
            "link": "/zh/api/execution/device",
            "items": [
              {
                "text": "特殊寄存器",
                "items": [
                  {
                    "text": "get_ctrl",
                    "link": "/zh/api/execution/device/spr/get-ctrl"
                  },
                  {
                    "text": "set_ctrl",
                    "link": "/zh/api/execution/device/spr/set-ctrl"
                  },
                  {
                    "text": "get_saturation_flag",
                    "link": "/zh/api/execution/device/spr/get-saturation-flag"
                  },
                  {
                    "text": "get_saturation_strategy",
                    "link": "/zh/api/execution/device/spr/get-saturation-strategy"
                  },
                  {
                    "text": "set_saturation_flag",
                    "link": "/zh/api/execution/device/spr/set-saturation-flag"
                  },
                  {
                    "text": "set_saturation_strategy",
                    "link": "/zh/api/execution/device/spr/set-saturation-strategy"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "get_block_idx",
                "link": "/zh/api/execution/device/get-block-idx"
              },
              {
                "text": "get_block_num",
                "link": "/zh/api/execution/device/get-block-num"
              },
              {
                "text": "get_core_id",
                "link": "/zh/api/execution/device/get-core-id"
              },
              {
                "text": "get_squeeze_status",
                "link": "/zh/api/execution/device/get-squeeze-status"
              },
              {
                "text": "get_status",
                "link": "/zh/api/execution/device/get-status"
              },
              {
                "text": "get_subblock_dim",
                "link": "/zh/api/execution/device/get-subblock-dim"
              },
              {
                "text": "get_subblock_id",
                "link": "/zh/api/execution/device/get-subblock-id"
              },
              {
                "text": "get_system_cycle",
                "link": "/zh/api/execution/device/get-system-cycle"
              },
              {
                "text": "get_vf_len",
                "link": "/zh/api/execution/device/get-vf-len"
              },
              {
                "text": "is_aic",
                "link": "/zh/api/execution/device/is-aic"
              },
              {
                "text": "is_aiv",
                "link": "/zh/api/execution/device/is-aiv"
              }
            ],
            "collapsed": true
          },
          {
            "text": "同步控制",
            "link": "/zh/api/execution/synchronization",
            "items": [
              {
                "text": "缓存控制",
                "link": "/zh/api/execution/synchronization/cache",
                "items": [
                  {
                    "text": "dcci_entire_atomic",
                    "link": "/zh/api/execution/synchronization/cache/dcci-entire-atomic"
                  },
                  {
                    "text": "dcci_entire_out",
                    "link": "/zh/api/execution/synchronization/cache/dcci-entire-out"
                  },
                  {
                    "text": "dcci_single",
                    "link": "/zh/api/execution/synchronization/cache/dcci-single"
                  },
                  {
                    "text": "dci",
                    "link": "/zh/api/execution/synchronization/cache/dci"
                  },
                  {
                    "text": "缓存控制概览",
                    "link": "/zh/api/execution/synchronization/cache/overview"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "核间同步",
                "link": "/zh/api/execution/synchronization/resource-management",
                "items": [
                  {
                    "text": "GroupSync",
                    "collapsed": true,
                    "items": [
                      { "text": "GroupSync 简介", "link": "/zh/api/execution/synchronization/resource-management/group-sync" },
                      { "text": "GroupSync.acquire", "link": "/zh/api/execution/synchronization/resource-management/group-sync/acquire" },
                      { "text": "GroupSync.commit", "link": "/zh/api/execution/synchronization/resource-management/group-sync/commit" },
                      { "text": "GroupSync.wait", "link": "/zh/api/execution/synchronization/resource-management/group-sync/wait" },
                      { "text": "GroupSync.release", "link": "/zh/api/execution/synchronization/resource-management/group-sync/release" }
                    ]
                  },
                  {
                    "text": "cube_sync_block_arrive",
                    "link": "/zh/api/execution/synchronization/resource-management/cube-sync-block-arrive"
                  },
                  {
                    "text": "cube_sync_block_wait",
                    "link": "/zh/api/execution/synchronization/resource-management/cube-sync-block-wait"
                  },
                  {
                    "text": "cube_sync_intra_arrive",
                    "link": "/zh/api/execution/synchronization/resource-management/cube-sync-intra-arrive"
                  },
                  {
                    "text": "cube_sync_intra_wait",
                    "link": "/zh/api/execution/synchronization/resource-management/cube-sync-intra-wait"
                  },
                  {
                    "text": "global_sync_all",
                    "link": "/zh/api/execution/synchronization/resource-management/global-sync-all"
                  },
                  {
                    "text": "核间同步能力概述",
                    "link": "/zh/api/execution/synchronization/resource-management/inter-core-sync-overview"
                  },
                  {
                    "text": "关键特性说明",
                    "link": "/zh/api/execution/synchronization/resource-management/key-features"
                  },
                  {
                    "text": "系统同步能力概述",
                    "link": "/zh/api/execution/synchronization/resource-management/system-sync-overview"
                  },
                  {
                    "text": "vec_sync_block_arrive",
                    "link": "/zh/api/execution/synchronization/resource-management/vec-sync-block-arrive"
                  },
                  {
                    "text": "vec_sync_block_wait",
                    "link": "/zh/api/execution/synchronization/resource-management/vec-sync-block-wait"
                  },
                  {
                    "text": "vec_sync_intra_arrive",
                    "link": "/zh/api/execution/synchronization/resource-management/vec-sync-intra-arrive"
                  },
                  {
                    "text": "vec_sync_intra_wait",
                    "link": "/zh/api/execution/synchronization/resource-management/vec-sync-intra-wait"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "onchip_rewind",
                "link": "/zh/api/execution/synchronization/onchip_rewind"
              }
            ],
            "collapsed": true
          },
          {
            "text": "PIPE",
            "link": "/zh/api/execution/pipeline"
          }
        ],
        "collapsed": true
      },
      {
        "text": "编译与发布",
        "link": "/zh/api/compilation",
        "items": [
          {
            "text": "AOT 编译与 Native 发布",
            "link": "/zh/api/compilation/aot",
            "items": [
              {
                "text": "AOT 编译缓存",
                "link": "/zh/api/compilation/aot/cache"
              },
              {
                "text": "aot.compile",
                "link": "/zh/api/compilation/aot/compile"
              },
              {
                "text": "@export 与 Native 构建",
                "link": "/zh/api/compilation/aot/publication"
              },
              {
                "text": "aot.register_directory",
                "link": "/zh/api/compilation/aot/runtime-registration"
              },
              {
                "text": "AOT 参数规格",
                "link": "/zh/api/compilation/aot/specs"
              },
              {
                "text": "Constexpr",
                "link": "/zh/api/compilation/aot/constexpr"
              }
            ],
            "collapsed": true
          },
          {
            "text": "Host 编译支持",
            "link": "/zh/api/compilation/host",
            "items": [
              {
                "text": "Host 平台信息",
                "link": "/zh/api/compilation/host/platform",
                "items": [
                  {
                    "text": "get_mem_size",
                    "link": "/zh/api/compilation/host/platform/get-mem-size"
                  },
                  {
                    "text": "get_platform_info",
                    "link": "/zh/api/compilation/host/platform/get-platform-info"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "Host 参数规格",
                "link": "/zh/api/compilation/host/specs",
                "items": [
                  {
                    "text": "Dim",
                    "link": "/zh/api/compilation/host/specs/dim"
                  },
                  {
                    "text": "StructSchema",
                    "link": "/zh/api/compilation/host/specs/struct_schema"
                  },
                  {
                    "text": "StructSpec",
                    "link": "/zh/api/compilation/host/specs/struct_spec"
                  },
                  {
                    "text": "TensorListSpec",
                    "link": "/zh/api/compilation/host/specs/tensor_list_spec"
                  },
                  {
                    "text": "TensorSpec",
                    "link": "/zh/api/compilation/host/specs/tensor_spec"
                  }
                ],
                "collapsed": true
              }
            ],
            "collapsed": true
          },
          {
            "text": "OpKit / ACLNN 发布",
            "link": "/zh/api/compilation/opkit",
            "items": [
              {
                "text": "ACLNN 构建",
                "link": "/zh/api/compilation/opkit/aclnn-build"
              },
              {
                "text": "Native 与 ACLNN 的选择",
                "link": "/zh/api/compilation/opkit/native-or-aclnn"
              }
            ],
            "collapsed": true
          }
        ],
        "collapsed": true
      },
      {
        "text": "AI CPU",
        "link": "/zh/api/aicpu",
        "items": [
          {
            "text": "compile_aicpu_kernel",
            "link": "/zh/api/aicpu/build/compile"
          },
          {
            "text": "AI CPU 编程",
            "link": "/zh/api/aicpu/programming",
            "items": [
              {
                "text": "AI CPU 参数类型",
                "link": "/zh/api/aicpu/programming/types",
                "items": [
                  {
                    "text": "GM输入字段",
                    "link": "/zh/api/aicpu/programming/types/gm-in"
                  },
                  {
                    "text": "GM输出字段",
                    "link": "/zh/api/aicpu/programming/types/gm-out"
                  },
                  {
                    "text": "参数声明",
                    "link": "/zh/api/aicpu/programming/types/parameters"
                  },
                  {
                    "text": "标量类型",
                    "link": "/zh/api/aicpu/programming/types/scalars"
                  }
                ],
                "collapsed": true
              },
              {
                "text": "@aicpu_kernel",
                "link": "/zh/api/aicpu/programming/aicpu-kernel"
              }
            ],
            "collapsed": true
          },
          {
            "text": "AI CPU 运行时",
            "link": "/zh/api/aicpu/runtime",
            "items": [
              {
                "text": "current_raw_stream",
                "link": "/zh/api/aicpu/runtime/current-raw-stream"
              },
              {
                "text": "CompiledAicpuKernel.launch",
                "link": "/zh/api/aicpu/runtime/launch"
              }
            ],
            "collapsed": true
          },
          {
            "text": "Kernel.run_host",
            "link": "/zh/api/aicpu/validation/run-host"
          }
        ],
        "collapsed": true
      },
      {
        "text": "通用接口文档模板",
        "link": "/zh/api/api-template"
      },
      {
        "text": "CANNBot-DSL API 参考",
        "link": "/zh/api/"
      }
    ]
  }
];

// Sidebar directories are navigation groups. Their entries are deliberately
// not clickable; only leaf pages navigate. Remove the duplicate flat page
// when a directory already exposes the same route as a group.
const cleanSidebar = (items: any[]): any[] => items.map((item) => {
  if (!Array.isArray(item.items) || item.items.length === 0) return item
    if (item.link === "/zh/api/data-structures/convolution/make-conv2d-spec") {
      return { ...item, items: item.items.map(removeParentLinks) }
    }

  const rawChildren = item.items
  const directoryLinks = new Set(
    rawChildren
      .filter((child: any) => Array.isArray(child.items) && child.items.length > 0)
      .map((child: any) => child.link?.replace(/\/$/, ''))
      .filter(Boolean),
  )
  const parentLink = item.link?.replace(/\/$/, '')
  const children = rawChildren.flatMap((rawChild: any) => {
    const wasDirectory = Array.isArray(rawChild.items) && rawChild.items.length > 0
    const child = cleanSidebar([rawChild])[0]
    const childLink = child.link?.replace(/\/$/, '')
    // Remove only duplicate leaf entries from the original sidebar. A directory
    // with one page is intentionally collapsed to that page and must be kept.
    if (!wasDirectory && (childLink === parentLink || directoryLinks.has(childLink))) return []
    return [child]
  })

  if (children.length === 0 && item.link) return { text: item.text, link: item.link }

  return { ...item, items: children }
})

const cleanedApiSidebar = cleanSidebar(apiSidebar)

const normalizeApiSidebar = (sidebar: any[]) => {
  const root = sidebar[0]
  const items = root.items ?? []
  const find = (list: any[], suffix: string) => list.find((item: any) => (item.link ?? item.section)?.endsWith(suffix))
  const remove = (list: any[], item: any) => list.filter((candidate: any) => candidate !== item)
  const withCleanLabels = (item: any): any => {
    const cleaned = typeof item.text === 'string' && item.text !== 'SIMT 接口'
      ? item.text.replace(/ 接口$/, '').replace(/^操作$/, '计算').replace(/^张量操作$/, '张量计算').replace(/^原子操作$/, '原子计算')
      : item.text
    const isRegOverview = item.link?.startsWith('/zh/api/compute/vector/') && cleaned === '概述'
    const overviewLabel = typeof item.link === 'string' && /\/overview\/?$/.test(item.link) && typeof cleaned === 'string' && !/简介|概览|^Overview$/i.test(cleaned) && !isRegOverview
      ? `${cleaned}（概览）`
      : cleaned
    const conceptLabel = item.link?.endsWith('/control-flow/control-flow') && overviewLabel === '控制流'
      ? '控制流（概览）'
      : overviewLabel
    return {
      ...item,
      text: conceptLabel,
      ...(Array.isArray(item.items) ? { items: item.items.map(withCleanLabels) } : {}),
    }
  }
  const introRank = (text: any) => {
    if (typeof text !== 'string') return 1
    if (/简介|概览/.test(text)) return 0
    if (/背景与核心概念|概述/.test(text)) return 1
    if (/关键特性/.test(text)) return 2
    return 3
  }
  const orderForReading = (item: any): any => {
    if (!Array.isArray(item.items)) return item
    const children = item.items.map(orderForReading)
    // Matrix pages follow ASC's concepts, computation, features, then configuration order.
    if (item.section === '/compute/matrix') return { ...item, items: children }
    return {
      ...item,
      items: children
        .map((child: any, index: number) => ({ child, index }))
        .sort((a: any, b: any) => introRank(a.child.text) - introRank(b.child.text) || a.index - b.index)
        .map((entry: any) => entry.child),
    }
  }
  const removeParentLinks = (item: any): any => {
    if (!Array.isArray(item.items) || item.items.length === 0) return item
    if (item.link === "/zh/api/data-structures/convolution/make-conv2d-spec") {
      return { ...item, items: item.items.map(removeParentLinks) }
    }
    const { link: _link, section: _section, ...group } = item
    return { ...group, items: item.items.map(removeParentLinks) }
  }

  const dataStructures = find(items, '/data-structures')
  if (dataStructures) {
    const dataItems = dataStructures.items ?? []
    const dataTypes = find(dataItems, '/data-types')
    const tensor = find(dataItems, '/tensor')
    const tiler = find(dataItems, '/tiler')
    const storage = find(dataItems, '/storage')
    const array = find(dataItems, '/array')
    const storageItems = storage?.items ?? []
    const buffer = find(storageItems, '/storage/buffer')
    const ringBuffer = find(storageItems, '/storage/ring-buffer')
    const datastruct = { text: 'datastruct', link: '/zh/api/data-structures/datastruct' }
    const tensorList = { text: 'TensorList', link: '/zh/api/data-structures/tensor-list' }
    dataStructures.items = [dataTypes, tensor, tensorList, array, buffer, ringBuffer, datastruct, tiler].filter(Boolean)
  }

  const language = find(items, '/language')
  if (language) {
    const languageItems = language.items ?? []
    const controlFlow = find(languageItems, '/language/control-flow')
    if (controlFlow) {
      const controlItems = controlFlow.items ?? []
      controlFlow.items = [
        find(controlItems, '/language/control-flow/compile-time-control'),
        controlItems.find((item: any) => item.text === '条件判断'),
        find(controlItems, '/language/control-flow/value-selection'),
        find(controlItems, '/language/control-flow/control-flow'),
        { text: 'for 循环', collapsed: true, items: [
          find(controlItems, '/language/control-flow/for'),
          { text: 'range', link: '/zh/api/language/control-flow/for/range' },
          { text: 'cannbotdsl.range', link: '/zh/api/language/control-flow/for/dsl-range' },
          { text: 'range_constexpr', link: '/zh/api/language/control-flow/for/range-constexpr' },
          { text: '遍历元组和列表', link: '/zh/api/language/control-flow/for/sequences' },
        ].filter(Boolean) },
        find(controlItems, '/language/control-flow/if'),
        find(controlItems, '/language/control-flow/while'),
      ].filter(Boolean)
    }
    language.items = [
      { text: '装饰器', collapsed: true, items: [
        { text: '@kernel', link: '/zh/api/language/kernel' },
        { text: '@jit', link: '/zh/api/language/jit' },
        { text: '@host', link: '/zh/api/language/host' },
      ] },
      controlFlow,
      find(languageItems, '/language/launch'),
    ].filter(Boolean)
  }

  const compute = find(items, '/compute')
  let dataMovement: any
  if (compute) {
    dataMovement = find(compute.items ?? [], '/data-movement')
    if (dataMovement) compute.items = remove(compute.items, dataMovement)
    const computeItems = compute.items ?? []
    compute.items = [
      find(computeItems, '/compute/roundingmode'),
      find(computeItems, '/compute/tensor'),
      find(computeItems, '/compute/scalar'),
      find(computeItems, '/compute/vector'),
      find(computeItems, '/compute/matrix'),
      find(computeItems, '/compute/atomic'),
    ].filter(Boolean)
    const vector = find(computeItems, '/compute/vector')
    if (vector) {
      // Follow ASC C API's category order, retaining any unlisted future groups.
      const categoryOrder = [
        'overview', 'key-features',
        'load', 'ub_gather', 'store', 'scatter',
        'reg_arith', 'reg_logic', 'reg_reduce', 'reg_gather',
        'reg_broadcast', 'reg_fused', 'reg_compare', 'reg_permute_sel',
        'reg_index', 'reg_histogram', 'reg_mask', 'reg_convert', 'reg_sync',
      ]
      const rank = (item: any) => {
        const index = categoryOrder.indexOf((item.link ?? item.section)?.split('/').pop())
        return index < 0 ? categoryOrder.length : index
      }
      vector.items = [...(vector.items ?? [])].sort((a, b) => rank(a) - rank(b))
    }
  }

  const execution = find(items, '/execution')
  let debug: any
  if (execution) {
    debug = find(execution.items ?? [], '/diag')
    if (debug) execution.items = remove(execution.items, debug)
    execution.items = [
      find(execution.items ?? [], '/execution/device'),
      find(execution.items ?? [], '/execution/pipeline'),
      find(execution.items ?? [], '/execution/synchronization'),
    ].filter(Boolean)
  }

  if (debug) {
    debug.text = '调试与性能分析'
    debug.items = [...(debug.items ?? []), { text: 'debug（流水消融）', link: '/zh/api/diag/debug' }, { text: 'Profiling 名称与类型', link: '/zh/api/diag/profiling' }]
  }

  const compilation = find(items, '/compilation')
  if (compilation) {
    const compilationItems = compilation.items ?? []
    const host = find(compilationItems, '/compilation/host')
    const aot = find(compilationItems, '/compilation/aot')
    const opkit = find(compilationItems, '/compilation/opkit')
    if (host) {
      const hostItems = host.items ?? []
      host.items = [
        find(hostItems, '/compilation/host/specs'),
        find(hostItems, '/compilation/host/platform'),
      ].filter(Boolean)
    }
    if (aot) {
      const aotItems = aot.items ?? []
      aot.items = [
        find(aotItems, '/compilation/aot/specs'),
        find(aotItems, '/compilation/aot/constexpr'),
        find(aotItems, '/compilation/aot/compile'),
        find(aotItems, '/compilation/aot/cache'),
        find(aotItems, '/compilation/aot/publication'),
        find(aotItems, '/compilation/aot/runtime-registration'),
      ].filter(Boolean)
    }
    compilation.items = [host, aot, opkit].filter(Boolean)
  }

  const aicpu = find(items, '/aicpu')
  if (aicpu) {
    const aicpuItems = aicpu.items ?? []
    aicpu.items = [
      find(aicpuItems, '/aicpu/programming'),
      find(aicpuItems, '/aicpu/build/compile'),
      find(aicpuItems, '/aicpu/validation/run-host'),
      find(aicpuItems, '/aicpu/runtime'),
    ].filter(Boolean)
  }

  if (dataMovement) {
    const items = dataMovement.items ?? []
    const generalLinks = new Set(['/zh/api/data-movement/mem-copy', '/zh/api/data-movement/copy-options'])
    dataMovement.items = [
      { text: '一般数据搬运', collapsed: true, items: items.filter((item: any) => generalLinks.has(item.link)) },
      {
        text: '卷积数据搬运',
        collapsed: true,
        items: [
          {"text": "make_conv2d_spec", "link": "/zh/api/data-structures/convolution/make-conv2d-spec", "collapsed": true, "items": [{"text": "Conv2dSpec.tile_count", "link": "/zh/api/data-structures/convolution/make-conv2d-spec/tile-count"}, {"text": "Conv2dSpec.fmap_l1_shape", "link": "/zh/api/data-structures/convolution/make-conv2d-spec/fmap-l1-shape"}, {"text": "Conv2dSpec.tile", "link": "/zh/api/data-structures/convolution/make-conv2d-spec/tile"}]},
          {"text": "Conv2dTile", "link": "/zh/api/data-structures/convolution/conv2d-tile"},
          {"text": "Load3DDestination", "link": "/zh/api/data-structures/convolution/load3d-destination"},
          {"text": "Load3DFeatureMap", "link": "/zh/api/data-structures/convolution/load3d-feature-map"},
          {"text": "Load3DPadding", "link": "/zh/api/data-structures/convolution/load3d-padding"},
          {"text": "Load3DRepeat", "link": "/zh/api/data-structures/convolution/load3d-repeat"},
          {"text": "Load3DWindow", "link": "/zh/api/data-structures/convolution/load3d-window"},
          {"text": "conv2d_load_fmap", "link": "/zh/api/data-movement/convolution/conv2d-load-fmap"},
          {"text": "conv2d_load_filter", "link": "/zh/api/data-movement/convolution/conv2d-load-filter"},
          {"text": "conv2d_load_im2col", "link": "/zh/api/data-movement/convolution/conv2d-load-im2col"},
          {"text": "conv2d_store_output", "link": "/zh/api/data-movement/convolution/conv2d-store-output"},
          {"text": "load3d", "link": "/zh/api/data-movement/convolution/load3d"},
        ],
      },
      ...items.filter((item: any) => !generalLinks.has(item.link)),
    ]
  }
  if (dataStructures) {
    const tensorGroup = find(dataStructures.items ?? [], '/tensor')
    const bufferGroup = find(dataStructures.items ?? [], '/storage/buffer')
    if (tensorGroup) {
      tensorGroup.items = [...(tensorGroup.items ?? []), { text: 'storage_bits', link: '/zh/api/data-structures/tensor/storage-bits' }]
    }
    if (bufferGroup) {
      bufferGroup.items = [{ text: '片上存储空间', link: '/zh/api/data-structures/storage/buffer/memory-spaces' }, ...(bufferGroup.items ?? []), { text: 'make_conv2d_fmap_l1', link: '/zh/api/data-structures/storage/buffer/make-conv2d-fmap-l1' }]
    }
    dataStructures.items.push({ text: 'FBUF_ACT.view', link: '/zh/api/data-structures/storage/fbuf-act-view' })
  }
  if (compute) {
    const tensorGroup = find(compute.items ?? [], '/compute/tensor')
    if (tensorGroup) tensorGroup.items = [...(tensorGroup.items ?? []), { text: 'vnchwconv', link: '/zh/api/compute/tensor/vnchwconv' }]
  }


  const ordered = [
    find(items, '/language'),
    dataStructures,
    dataMovement,
    compute,
    execution,
    debug,
    find(items, '/compilation'),
    find(items, '/aicpu'),
    simtSidebar,
  ].filter(Boolean).map(withCleanLabels).map(orderForReading)
  return [{ ...removeParentLinks(root), items: ordered.map(removeParentLinks) }]
}

const normalizedApiSidebar = normalizeApiSidebar(cleanedApiSidebar)

const releaseVersions = readdirSync(path.resolve(projectRoot, '../zh/release-notes'))
  .filter(name => /^\d+\.\d+\.\d+\.md$/.test(name))
  .map(name => name.slice(0, -3))
  .sort((a, b) => b.localeCompare(a, 'en', { numeric: true }))


export default defineConfig({
  srcDir: '..',
  // Repository and API README files serve as repository indexes.
  srcExclude: ['README.md', 'zh/README.md', 'en/README.md', 'zh/api/README.md', 'zh/guide/README.md'],
  lang: 'zh-CN',
  title: 'CANNBot-DSL',
  description: '使用 CANNBot-DSL 在昇腾 NPU 上开发算子。查阅编程指南、API 和算子样例。',
  appearance: 'dark',
  base: process.env.DOCS_BASE || '/',
  rewrites: rewriteReadmes,
  cleanUrls: false,
  transformPageData(pageData) {
    if (pageData.filePath.startsWith('zh/guide/')) {
      pageData.frontmatter.pageClass = [pageData.frontmatter.pageClass, 'guide-page'].filter(Boolean).join(' ')
    }
    if (pageData.filePath === 'zh/guide/overview.md') {
      pageData.frontmatter.aside = false
    }
    if (/^(?:zh|en)\/release-notes\.md$/.test(pageData.filePath)) {
      Object.assign(pageData.frontmatter, { pageClass: 'release-index-page', outline: false })
    }
    const releasePage = /^(zh|en)\/release-notes\/(\d+\.\d+\.\d+)\.md$/.exec(pageData.filePath)
    const index = releasePage ? releaseVersions.indexOf(releasePage[2]) : -1
    if (releasePage && index >= 0) {
      const [, lang] = releasePage
      const releasePath = `/${lang}/release-notes`
      const versionLink = (value: string) => ({ text: `CANNBot-DSL ${value}`, link: `${releasePath}/${value}` })
      Object.assign(pageData.frontmatter, {
        pageClass: 'release-detail-page',
        prev: index === 0 ? { text: lang === 'en' ? 'All versions' : '全部版本', link: releasePath } : versionLink(releaseVersions[index - 1]),
        next: index === releaseVersions.length - 1 ? false : versionLink(releaseVersions[index + 1]),
      })
    }
  },
  async buildEnd(config) {
    const guideRedirects: Record<string, string> = {
      "compute-model": "staging",
      'vector-mask': 'vector-predication',
      'vector-operations': 'vector-arithmetic',
      'matrix-tiling': 'matrix-accumulation',
      'aicpu-output': 'aicpu',
      'matrix-options': 'matrix-compute',

      'data-organization/storage-capacity': 'dynamic-shape-buffers',
      'data-organization/tensor-views': 'data-organization/multidimensional-layout',
      'data-and-layout': 'data-organization/tensor-and-buffers',
      'data-model': 'data-organization/tensor-and-buffers',
      'vector-registers': 'compute',
      'add-ring-buffer': 'data-organization/ring-buffer',
      'tiled-add': 'onchip-memory',
      'first-operator': 'tiling',
      'ring-buffer-add': 'onchip-memory',
      'matmul-quickstart': 'matrix-compute',
      'gather-v2-simt': 'gather-simt',
      'add-simt': 'gather-simt',
      'dependency-model': 'memory-model',
      'simt-launch': 'simt-programming',
      'introduction': 'index',
      'overview': 'index',
      'control-flow': 'staging',
      'language-model': 'staging',
      'program-structure': 'model-overview',
    }
    const guideFragments: Record<string, Record<string, string>> = {
      "compute-model": {
        "": "/zh/guide/staging.html#python语法与内置函数",
        "标量计算": "/zh/guide/staging.html#python语法与内置函数",
        "compute-s4": "/zh/guide/staging.html#python语法与内置函数",
        "多核更新同一结果": "/zh/guide/synchronization.html#合并多个block的结果",
        "原子操作": "/zh/guide/synchronization.html#合并多个block的结果",
        "compute-s5": "/zh/guide/synchronization.html#合并多个block的结果"
      },
      ...guideComputeFragments,
      "data-organization/storage-capacity": {
        "": "/zh/guide/dynamic-shape-buffers.html",
        "核算缓冲区容量": "/zh/guide/tiling-capacity.html#以矢量加法核算ub占用",
        "data-and-layout-s10": "/zh/guide/tiling-capacity.html#按存储层级组织矩阵分块",
        "存储容量与复用": "/zh/guide/tiling-capacity.html#按存储层级组织矩阵分块",
        "data-and-layout-s8": "/zh/guide/dynamic-shape-buffers.html#为动态形状预留容量",
        "动态行数与缓冲区容量": "/zh/guide/dynamic-shape-buffers.html#为动态形状预留容量",
        "为动态形状预留容量": "/zh/guide/dynamic-shape-buffers.html#为动态形状预留容量",
        "data-and-layout-s12": "/zh/guide/dynamic-shape-buffers.html#使用动态大小的数据块",
        "动态分块与对齐": "/zh/guide/dynamic-shape-buffers.html#使用动态大小的数据块"
      },
      "data-organization/tensor-views": {
        "": "/zh/guide/data-organization/multidimensional-layout.html",
        "创建tensor视图": "/zh/api/data-structures/tensor/overview.html#tensor视图",
        "data-and-layout-s3": "/zh/api/data-structures/tensor/overview.html#tensor视图",
        "调整形状": "/zh/api/data-structures/tensor/reshape.html",
        "合并与拆分维度": "/zh/api/data-structures/tensor/overview.html#tensor视图",
        "交换维度顺序": "/zh/api/data-structures/tensor/permute.html",
        "使用permute交换维度": "/zh/api/data-structures/tensor/permute.html",
        "permute-重排轴顺序": "/zh/api/data-structures/tensor/permute.html"
      },
      "data-model": dataOrganizationFragments,
      "data-and-layout": dataOrganizationFragments,
  "vector-registers": {
    "寄存器宽度与元素数量": "/zh/guide/compute.html#寄存器矢量计算编程",
    "vector-registers-s1": "/zh/guide/compute.html#寄存器矢量计算编程",
    "lane模型": "/zh/guide/compute.html#寄存器矢量计算编程",
    "vector-registers-s2": "/zh/guide/vector-predication.html#尾块处理",
    "寄存器预算": "/zh/guide/vector-performance.html#矢量计算优化",
    "vector-registers-s3": "/zh/guide/vector-performance.html#矢量计算优化",
    "对齐": "/zh/guide/vector-memory.html#ub与寄存器之间的数据访问",
    "vector-registers-s4": "/zh/guide/vector-memory.html#ub与寄存器之间的数据访问",
    "reglayout": "/zh/guide/vector-conversion.html#数据类型转换",
    "vector-registers-s5": "/zh/guide/vector-conversion.html#数据类型转换",
    "循环优化与寄存器占用": "/zh/guide/vector-performance.html#矢量计算优化",
    "vector-registers-s6": "/zh/guide/vector-performance.html#矢量计算优化",
    "速查": "/zh/guide/vector-arithmetic.html#逐元素计算、归约与广播",
    "vector-registers-s7": "/zh/guide/vector-arithmetic.html#逐元素计算、归约与广播",
    "下一步": "/zh/guide/vector-reorder.html#数据重排",
    "vector-registers-s8": "/zh/guide/vector-reorder.html#数据重排",
    "矢量寄存器与掩码": "/zh/guide/compute.html#寄存器矢量计算编程",
    "": "/zh/guide/compute.html#寄存器矢量计算编程"
  },
  "dependency-model": {
    "执行流中的任务顺序": "/zh/guide/synchronization.html",
    "谁跟谁同步": "/zh/guide/memory-model.html#复制示例中的读写顺序",
    "场景-2核内跨流水与-vf-内的-ub-重叠": "/zh/guide/synchronization.html#通过gm工作空间交接数据",
    "synchronization-s3": "/zh/guide/synchronization.html",
    "五类场景按复杂度递增": "/zh/guide/memory-model.html#复制示例中的读写顺序",
    "synchronization-s2": "/zh/guide/memory-model.html#ringbuffer轮转时的同步",
    "synchronization-s1": "/zh/guide/memory-model.html#搬运与计算的依赖",
    "场景-1核内搬运与计算框架自动": "/zh/guide/memory-model.html#复制示例中的读写顺序",
    "核间同步与缓存控制": "/zh/guide/synchronization.html#核间同步与数据共享",
    "矩阵乘的两个免同步特例": "/zh/guide/synchronization.html#矩阵乘的两个免同步特例",
    "hardware-model-s4": "/zh/guide/memory-model.html#搬运与计算的依赖",
    "数据依赖": "/zh/guide/memory-model.html#复制示例中的读写顺序",
    "比-_sync_pipe-更细的一档跨-pipe-notify-wait": "/zh/guide/synchronization.html#通过gm工作空间交接数据",
    "自动同步与存储复用": "/zh/guide/memory-model.html#复制示例中的读写顺序",
    "": "/zh/guide/memory-model.html"
  },
  "simt-launch": {
    "compute-s22": "/zh/guide/simt-programming.html#混合核函数中的线程配置",
    "启动方式": "/zh/guide/simt-programming.html#定义与启动纯simt核函数",
    "vf-的参数不是循环参数": "/zh/guide/simt-programming.html#混合核函数中的线程配置",
    "compute-s21": "/zh/guide/simt-programming.html#定义与启动纯simt核函数",
    "host启动规则": "/zh/guide/simt-programming.html#定义与启动纯simt核函数",
    "纯simt编程": "/zh/guide/simt-programming.html#定义与启动纯simt核函数",
    "两种-simt-编程模型": "/zh/guide/simt-programming.html#混合核函数中的线程配置",
    "simd-simt混合编程": "/zh/guide/simd-simt-mixing.html#在同一核函数中组合计算区域",
    "compute-s20": "/zh/guide/simd-simt-mixing.html#在同一核函数中组合计算区域",
    "compute-s19": "/zh/guide/simt-programming.html#混合核函数中的线程配置",
    "type-system-s8": "/zh/guide/simt-programming.html#混合核函数中的线程配置",
    "": "/zh/guide/simt-programming.html"
  }
}
    for (const [previous, current] of Object.entries(guideRedirects)) {
      const target = `${config.site.base}zh/guide/${current === 'index' ? '' : `${current}.html`}`
      const redirect = current === 'index'
        ? `location.replace(${JSON.stringify(target)}+location.search+location.hash)`
        : `const links=${JSON.stringify(guideFragments[previous] || {})};const key=decodeURIComponent(location.hash.slice(1));const dest=links[key] || links[''];if(dest)location.replace(${JSON.stringify(config.site.base)}+dest.slice(1));`
      await writeFile(path.join(config.outDir, 'zh/guide', `${previous}.html`),
        `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=${target}"><title>CANNBot-DSL</title><script>${redirect}</script></head><body><a href="${target}">打开文档</a></body></html>`, 'utf8')
    }
    const homeUrl = config.site.base
    const legacyDir = path.join(config.outDir, 'zh')
    await mkdir(legacyDir, { recursive: true })
    await writeFile(path.join(legacyDir, 'index.html'),
      `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=${homeUrl}"><title>CANNBot-DSL</title></head><body><a href="${homeUrl}">打开中文首页</a></body></html>`,
      'utf8')
  },
  // Repository samples and contribution guides live outside the VitePress source tree.
  ignoreDeadLinks: [/CONTRIBUTION_DOC_en/],
  lastUpdated: true,
  markdown: {
    math: true,
    config(md) {
      md.core.ruler.push('guide_learning_path', (state) => {
        const sourceFile = state.env.realPath || state.env.path
        if (!sourceFile || !sourceFile.replace(/\\/g, '/').endsWith('/zh/guide/overview.md')) return
        const stages = state.tokens.flatMap((token, index) =>
          token.type === 'heading_open' && token.tag === 'h3' && token.level === 0 ? [index] : []
        )
        if (!stages.length) return

        const wrap = (content: string) => {
          const token = new state.Token('html_block', '', 0)
          token.content = content
          return token
        }
        state.tokens.push(wrap('</section></div>'))
        for (const index of stages.slice(1).reverse()) {
          state.tokens.splice(index, 0, wrap('</section><section>'))
        }
        state.tokens.splice(stages[0], 0, wrap('<div class="learning-path"><section>'))
      })

      const renderLink = md.renderer.rules.link_open!
      md.renderer.rules.link_open = (tokens, index, options, env, renderer) => {
        const sourceFile = env.realPath || env.path
        if (!sourceFile) return renderLink(tokens, index, options, env, renderer)
        const source = path.relative(path.resolve(projectRoot, '..'), sourceFile).replace(/\\/g, '/')
        const href = tokens[index].attrGet('href')
        // Homepage templates move to different routes; resolve their links from the source file first.
        if ((source === 'project/home.md' || source === 'project/home-en.md') && href?.startsWith('.')) {
          const [, file, suffix = ''] = href.match(/^([^?#]+)([?#].*)?$/)!
          const target = path.relative(path.resolve(projectRoot, '..'), path.resolve(path.dirname(sourceFile), file))
            .replace(/\\/g, '/')
          tokens[index].attrSet('href', `/${rewriteReadmes(target)}${suffix}`)
        }
        // Guide sources move into topic folders while their public URLs remain stable.
        if (href?.startsWith('.') && /\.md(?:[?#]|$)/.test(href)) {
          const [, file, suffix = ''] = href.match(/^([^?#]+)([?#].*)?$/)!
          const target = path.relative(path.resolve(projectRoot, '..'), path.resolve(path.dirname(sourceFile), decodeURI(file)))
            .replace(/\\/g, '/')
          if (!target.startsWith('../') && (source.startsWith('zh/guide/') || target.startsWith('zh/guide/'))) {
            tokens[index].attrSet('href', `/${rewriteReadmes(target)}${suffix}`)
          }
        }
        // Repository examples remain source-relative in Markdown, and open the repository on the site.
        if ((source.startsWith('zh/guide/') || (source === 'zh/install/source-build.md' || source === 'en/install/source-build.md')) && href?.startsWith('.')) {
          const [, file, suffix = ''] = href.match(/^([^?#]+)([?#].*)?$/)!
          const target = path.relative(path.resolve(projectRoot, '../..'), path.resolve(path.dirname(sourceFile), file))
            .replace(/\\/g, '/')
          if (target.startsWith('samples/') || target.startsWith('packaging/')) {
            tokens[index].attrSet('href', `https://gitcode.com/cann/cannbot-dsl/blob/master/${encodeURI(target)}${suffix}`)
          }
        }
        return renderLink(tokens, index, options, env, renderer)
      }
    }
  },
  vite: {
    publicDir: path.join(projectRoot, 'public'),
    resolve: {
      alias: [
        { find: 'vue/server-renderer', replacement: path.join(projectRoot, 'node_modules/@vue/server-renderer') },
        { find: 'vue', replacement: path.join(projectRoot, 'node_modules/vue') }
      ]
    }
  },
  head: [
    ['meta', { name: 'theme-color', content: '#2f5bea' }],
    ['link', { rel: 'icon', href: '/logo.svg', type: 'image/svg+xml' }]
  ],
  themeConfig: {
    logo: '/logo.svg',
    siteTitle: 'CANNBot-DSL',
    nav: [
      { text: '首页', link: '/' },
      { text: '源码构建', link: '/zh/install/source-build' },
      { text: 'CANNBot-DSL算子开发', link: '/zh/guide/', activeMatch: '^/zh/guide/' },
      { text: '样例导航', link: 'https://gitcode.com/cann/cannbot-dsl/tree/master/samples' },
      { text: 'API', link: '/zh/api/', activeMatch: '^/zh/api/' },
      { text: '语言 / Language', items: [
        { text: '简体中文', link: '/' },
        { text: 'English', link: '/en/' }
      ] }
    ],
    sidebar: {
      '/zh/guide/': guideSidebar,
      '/zh/api/': normalizedApiSidebar,
    },
    search: {
      provider: 'local',
      options: {
        translations: {
          button: { buttonText: '搜索文档', buttonAriaLabel: '搜索文档' },
          modal: {
            noResultsText: '没有找到相关内容',
            resetButtonTitle: '清空搜索',
            footer: { selectText: '选择', navigateText: '切换', closeText: '关闭' }
          }
        }
      }
    },
    outline: { label: '本页目录', level: [2, 3] },
    docFooter: { prev: '上一页', next: '下一页' },
    sidebarMenuLabel: '目录',
    returnToTopLabel: '返回顶部',
    darkModeSwitchLabel: '切换主题',
    lightModeSwitchTitle: '切换到浅色模式',
    darkModeSwitchTitle: '切换到深色模式',
    socialLinks: [
      { icon: { svg: '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" d="m8 6-6 6 6 6m8-12 6 6-6 6m-2-15-4 18"/></svg>' }, link: 'https://gitcode.com/cann/cannbot-dsl', ariaLabel: 'GitCode 源码仓库' }
    ],
    footer: {
      message: `CANNBot-DSL 开源项目文档 · ${docsVersion}`,
      copyright: '<a href="https://gitcode.com/cann/cannbot-dsl/blob/master/LICENSE">CANN Open Software License Agreement Version 2.0</a>'
    }
  },
  sitemap: {
    hostname: 'https://cannbot-dsl.gitcode.com'
  }
})

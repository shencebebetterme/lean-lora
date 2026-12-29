# 混合批次与多个适配器同时生效

[中文 README](../README.zh-CN.md) · [English](mixed.md) · [Lean 库](../Lora/Mixed.lean) · [CPU 采集](../scripts/capture_mixed.py) · [离线核验器](../scripts/verify_mixed.py)

## 同一组适配器的两种用法

PEFT 可以让每一行单独选用某个适配器或基础层，也可以给整个批次同时启用多个适配器。后一种模式下，每对低秩因子分别作用于原始输入，基础偏置只加一次。

```text
基础层(x)     = W x + b
分支ₖ(x)      = (αₖ / rₖ) Bₖ (Aₖ x)
单行请求(x)   = 基础层(x)                  选择 __base__ 时
              = 基础层(x) + 分支ₖ(x)       选择适配器 k 时
同时启用(S,x) = 基础层(x) + Σₖ∈S 分支ₖ(x)
```

实测用带偏置的 CPU Linear 层，输入维度 3，输出维度 2。`amber` 的秩为 1，缩放为 2。`blue` 的秩为 2，缩放为 3/2。采集程序读取层中实际安装的因子、缩放值和 `get_delta_weight` 结果。每份记录包含五个六行输出矩阵。

| 字段 | 采集方式 |
| --- | --- |
| `isolated` | 按原始请求逐行调用 `set_adapter` 或 `disable_adapter`。 |
| `mixed` | 传入 `adapter_names`。PEFT 层的钩子记录实际到达的名称，A 和 B 的钩子记录分组行、隐藏激活和缩放前的响应。 |
| `stacked` | 调用 `model.base_model.set_adapter(active)`，运行整批数据，不再逐行覆盖。 |
| `disabled` | 在 `model.disable_adapter()` 内运行同一批数据。 |
| `merged` | 执行 `model.base_model.merge_adapter(..., safe_merge=True)` 后运行模型，并读取合并列表、实存权重和偏置。 |

## CPU 实测

| 记录 | 结果 | 变化 |
| --- | --- | --- |
| [完整合并](../examples/mixed.json) | 118 项检查通过 | 两行只用基础层，另外两个适配器各分到两行。启用列表为 amber、blue，合并顺序为 blue、amber。 |
| [反向合并](../examples/mixed-reversed.json) | 118 项检查通过 | 同时反转两个列表，并更换第 3、4 行的请求，行号从 0 开始。第 3 行首个分量从 −7/2 变成 11/2。多个分支同时生效时的权重与输出均不变。 |
| [错换请求](../examples/mixed-bad.json) | 2 个路由错误，输出错误为 0 | 调用方有意错发第 0、1 行的名称，只有 JSON 的 `dispatched` 字段发生变化。 |
| [部分合并](../examples/mixed-partial.json) | 1 处合并列表不完整，12 个输出不同 | 两个适配器仍列为启用，但只合并了 blue，PEFT 0.22.0 在本次调用中只使用合并后的权重。 |

[PEFT 混批路径](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/layer.py#L955-L994)按名称分组。输入 `[7,4,0]` 重复两次，两个适配器都产生增量 `[6,12]`。错换名称后，连各个钩子读到的数值也相同。请求身份却已经不同。证书证明在 `[1,0,0]` 上第一个输出分量应为 7/2，错选后为 3/2。CPU 实验也单独验证了这两个值。

[PEFT 允许部分合并](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/tuners_utils.py#L1385-L1418)。本路径要求保留**全部已启用分支**的效果，因此拒绝这条记录。如果调用方只希望保留 blue，则应使用相应的启用列表和对照运行。

## 证明与复验

1. [Labels](../Lora/Mixed.lean#L52) 检查字符串到有限索引的映射。核验器逐个比较适配器分到的有序行号。[分组证明](../Lora/Mixed.lean#L75)恢复每行的选择，包括基础层。遍历时只要覆盖所有被选中的适配器且无重复，就允许任意次序。
2. [系数检查](../Lora/Mixed.lean#L143)逐项核对每个实测增量与该适配器自身的 B、A 乘积。[组合证明](../Lora/Mixed.lean#L152)使用矩阵作用于向量的结合律和精确加法。若先分别求 B 之和与 A 之和再相乘，会引入交叉项。回归测试让两个错误分支的输出也互相一致，仍可检出这种错误。
3. [Matches](../Lora/Mixed.lean#L192) 核对钩子数组、有序分组、启用和合并的身份、系数、固定偏置以及五个实测矩阵。[可靠性定理](../Lora/Mixed.lean#L236)由此推出两种投影对所有有理输入的性质，包含启用列表的任意排列。它还将五项实测分别关联到记录输入上的参考值。

在仓库根目录运行以下命令，需要 Lean 4.35.0 和 Python 3.10 以上版本。

```bash
lake build
work=$(mktemp -d)
python3 -S scripts/verify_mixed.py examples/mixed.json --write "$work/Mixed.lean"
python3 -S scripts/verify_mixed.py examples/mixed.json --verify "$work/Mixed.lean"
# 以下两条命令都核验拒绝结论，退出码均为 1
python3 -S scripts/verify_mixed.py examples/mixed-bad.json --write "$work/Swap.lean"
python3 -S scripts/verify_mixed.py examples/mixed-bad.json --verify "$work/Swap.lean"
```

所有模式都输出 JSON 报告。通过返回 0，格式正确但未通过语义检查返回 1，格式、文件读写、复验错误或 `certificate mismatch` 返回 2。`--write` 需要新的文件路径。不带这两个选项时，直接复验证明而不保存。

证书包含完整原始 JSON 的 SHA-256 摘要和带类型的数据。移动文件路径不影响复验。即使只追加一个换行，原证书也会失效。核验器先逐字节比对传入的证书，随后只用 `--trust=0` 编译本地重新生成的源码。Lean 检查带类型的命题，Python 负责摘要和 JSON 转译。拒绝证书证明 `¬ Matches`。找到可区分输入时，还会证明具体输出值以及 `¬ Spec`。

## 输入范围

可从 [mixed.json](../examples/mixed.json) 开始。版本、设备、层类型、数据类型和格式字段与锁定的 CPU 样例一致。解析器接受最多 64 KiB 的 UTF-8 JSON，字段必须完整且无多余字段或重复键。张量值和 `scale` 用绝对值不超过 2²⁰ 的整数分子表示，分母为 `units`，取 1 到 256 之间的 2 的幂。秩和整数 `alpha` 不除以分母。`alpha` 的绝对值也不超过 2²⁰。

| 字段 | 形状或限制 |
| --- | --- |
| `inputs`、`base`、`merged_weight` | 输入 1 到 8 行，输入与输出维度均为 1 到 4。权重矩阵按输出 × 输入存储。 |
| `bias`、`merged_bias` | 每个输出分量对应一个标量。 |
| `adapters` | 1 到 4 个适配器，名称互异且匹配 `[A-Za-z][A-Za-z0-9_-]{0,31}`。每项的秩为 1 到 4。`a` 为秩 × 输入，`b` 为输出 × 秩，`delta` 为输出 × 输入。 |
| `gather`、`hidden`、`response` | 在各适配器内按原始批次顺序记录分到的每一行。宽度分别为输入维度、秩和输出维度。未使用的适配器对应三个空列表。 |
| `requested`、`dispatched` | 每行对应一个适配器名称或 `__base__`。 |
| `active`、`merge_order` | 均为非空的已知名称列表，长度至多等于适配器总数。通过检查要求启用列表无重复，且合并列表为其排列。 |
| 以上五个输出字段 | 输入每一行对应一行，每个输出分量对应一个值。 |

## 重新采集与边界

以下命令在 Linux x86-64、CPython 3.13 下重现四组记录。运行时无需下载模型或数据集。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.16.0+cpu'
.venv/bin/python -m pip install -r requirements-peft.txt
work=$(mktemp -d)
.venv/bin/python scripts/capture_mixed.py --out "$work/cpu"
for file in "$work"/cpu/*.json; do cmp "$file" "examples/$(basename "$file")"; done
```

不指定 `--out` 时，采集脚本直接逐字节比较四份文件。每次重采还会通过 PEFT 遍历全部 3⁶ 种分配，包括只用基础层或只用同一个适配器的批次。729 种结果全部与逐行计算相符，但只出现 324 种不同的输出矩阵。遍历用于测试 PEFT。四份 JSON 实测记录分别接受 Lean 核验。

[离线测试](../tests/mixed.py)还在宿主端对照了 64 组独立构造的整数输入，并在成功样例中逐个扰动 151 个标量。典型维度、源码变更和语义错误均经 CLI 复验。若要让 Lean 内核检查这 215 项生成的命题，可在 `lake build` 后运行以下命令。

```bash
LORA_FULL_KERNEL=1 python3 -S tests/mixed.py Mixed.test_arbitrary_inputs_and_mutations
```

本路径信任原始请求列表、层身份、采集钩子、定点导出、解析器和证书生成器。导出时拒绝不在指定网格上的数据。精确有理数模型只针对这个推理投影，采用标准缩放，无 dropout 和适配器偏置。其他 F32 输入、GPU 内核、量化或完整模型的舍入行为均未证明。其他存储布局和单个适配器的舍入例子见[六文件说明](profile.md)。

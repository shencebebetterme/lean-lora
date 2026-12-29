# Projection records · 投影输入记录

[English overview](../README.md) · [中文说明](../README.zh-CN.md) · [Normalized example](../examples/conv1d/case.json)

## PEFT bundle · PEFT 输入文件

[The exporter](../scripts/export.py) works on one explicit target `M`. Each file is limited to 1 MiB. The PEFT adapter files follow the [checkpoint guide](https://huggingface.co/docs/peft/developer_guides/checkpoint). The base, input and candidate are local test conventions.

导出器每次处理一个明确指定的目标模块 `M`。每个文件最多 1 MiB。适配器文件沿用 PEFT 格式。基础投影、输入和候选投影采用本仓库的测试约定。

| File | Contract | 要求 |
| --- | --- | --- |
| `adapter_config.json` | PEFT 0.22.0 LoRA, one explicit target, inference, dropout 0, integer alpha, fixed rank and flags. See [accepted settings](../scripts/export.py). | 单目标 LoRA、推理模式、禁用 dropout、整数 alpha、固定秩和配置。 |
| `adapter_model.safetensors` | Exactly `base_model.model.M.lora_A.weight` and `base_model.model.M.lora_B.weight`. | 保存后键名不带 `.default`。文件只含这两个张量。 |
| `base.safetensors` | `M.weight` and optional `M.bias`, defaulting to zero. | 包含基础权重，未给偏置时按零处理。 |
| `input.json` | One flat integer array. Each element and alpha have magnitude less than 2³¹. | 一维整数向量，各分量和 alpha 的绝对值均小于 2³¹。 |
| `--candidate FILE` | Optional merged projection in the same physical layout, with equal bias. | 可选的实际合并权重，存储方向与基础权重相同，偏置不变。 |

The loader handles dense, finite F16, BF16 and F32 arrays of rank one or two. It checks tensor shapes, byte ranges, full contiguous coverage and duplicate keys. It lifts stored binary values to exact fractions. It never imports the class named in the config. It does not authenticate a base model, resolve patterns or check all provisions of the Safetensors format.

读取器处理一维或二维的有限稠密 F16、BF16、F32 数组，检查形状、偏移范围、字节连续覆盖与重复键，并把二进制存储值提升为精确分数。不会导入配置中指定的类。它不鉴定基础模型身份，不解析模式匹配配置，也不覆盖完整 Safetensors 规范。

## lean-lora/v1

The Lean CLI consumes a single JSON object per file or one per nonempty stdin line. Literal keys and scalar strings use no escapes. Extra or duplicate members, numeric exponents, nesting deeper than three levels and records larger than 1 MiB are rejected.

Lean 命令行每个文件读取一个 JSON 对象，无文件参数时按标准输入的非空行读取。键名和标量字符串直接书写。多余字段、重复字段、转义、数字指数、超过三层的嵌套和大于 1 MiB 的记录会被拒绝。

| Key | Type and meaning | 含义 |
| --- | --- | --- |
| `schema` | Literal `"lean-lora/v1"` | 固定版本标识 |
| `in_features`, `out_features`, `r` | JSON integers, each 1 to 64 | 输入维度、输出维度和秩 |
| `use_rslora`, `fan_in_fan_out` | JSON booleans. rsLoRA requires a square rank. | 稳定缩放和转置存储标志。rsLoRA 要求平方秩。 |
| `lora_alpha`, `claimed_scale` | Exact rationals | 缩放参数与待核对的系数 |
| `lora_A`, `lora_B` | Rational matrices `[r,in]`, `[out,r]` | 两个因子不随存储标志转置 |
| `base`, `claimed_merged` | Rational matrices `[out,in]` or `[in,out]` if the layout flag is true | 基础权重和候选权重使用物理存储方向 |
| `input`, `bias`, `claimed_output` | Rational vectors of length `in`, `out`, `out` | 输入、固定偏置、样例输出 |

Every rational is a canonical string of at most 160 bytes. Examples include `"0"`, `"-2"` and `"3/7"`. Values such as `"2/4"`, `"1/1"` and JSON numeric literals are invalid for these fields. The normalized format permits nonintegral alpha and samples.

有理数统一使用最简字符串形式，最多 160 字节。如 `"0"`、`"-2"` 和 `"3/7"`。不接受 `"2/4"`、`"1/1"` 或 JSON 数字。规范化格式允许非整数的 alpha 和样例输入。

## Verdict and replay · 判定与重放

| Exit | Meaning | 含义 |
| --- | --- | --- |
| 0 | Verified, or replay source emitted successfully. | 检查通过，或成功生成证明文件。 |
| 1 | False scale, candidate weight or output. Coordinates are zero-based logical `(out,in)`. | 缩放、候选权重或样例输出错误。坐标按逻辑方向从零开始。 |
| 2 | Malformed input, unsupported profile, usage or I/O error. | 输入错误、配置超出范围、参数或文件错误。 |

Batch mode reports one JSON verdict per nonempty line and returns the largest exit code. The exporter computes the output claim by evaluating the separate branch in exact arithmetic, even when the candidate is rounded. The measured floating outputs are recorded separately in [peft.json](../examples/peft.json).

批量模式对每个非空行输出一份 JSON 判定，退出码取最大值。导出器总是使用分开执行的精确结果作为样例输出声明，即使候选权重已有舍入误差。浮点实测值另存于 [peft.json](../examples/peft.json)。

`--emit-lean` supports well-formed inputs with `out × in × rank ≤ 128`. The generated proof concerns the displayed normalized numbers. The kernel does not prove that the bytes were decoded faithfully. Large rational reductions may need more resources than the replay defaults.

`--emit-lean` 要求输入格式合法且 `out × in × rank ≤ 128`。生成的证明针对文件里展示的规范化数值，内核没有证明原始文件解码的正确性。大有理数规约可能超过默认重放资源。

## Byte-bound CPU replay · 绑定原始字节的 CPU 回放

`python3 scripts/verify_peft.py DIRECTORY` requires the four standard files above, `peft_merged.safetensors` and `run.json`. All six are mandatory. The verifier ignores derived files such as `case.json`, `observed.json` and the aggregate `peft.json`. The baseline `scripts/export.py` and `lora` commands retain their original contracts.

`python3 scripts/verify_peft.py DIRECTORY` 要求上述四个标准输入文件，外加 `peft_merged.safetensors` 和 `run.json`，共六项，缺一不可。验证器忽略 `case.json`、`observed.json` 等派生文件和汇总用的 `peft.json`。原来的 `scripts/export.py` 和 `lora` 命令接口不变。

| Required run field | Meaning | 含义 |
| --- | --- | --- |
| `schema` | `lean-lora/peft-cpu-v1` | 格式版本。 |
| `layer` | `transformers.Conv1D` for transposed storage or `torch.nn.Linear` for ordinary storage | 根据实际模块和存储方向核对。 |
| `dtype` | One of `F16`, `BF16`, `F32` shared by all tensor files and both outputs | 各文件的张量及输出使用同一数据类型。 |
| `input_le` | Actual model input, length `in` | 模型实际接收的输入，精确值必须与整数输入文件一致。 |
| `scale_f64_le` | PEFT layer multiplier, one binary64 scalar | 框架记录的单个双精度缩放系数。 |
| `separate_le`, `merged_le` | Observed outputs before and after `merge_and_unload`, each of length `out` | 合并前后的实测向量，各有 `out` 个元素。 |

All `_le` fields are lowercase hexadecimal strings of little-endian bytes. Values must be finite. The input, decoded multiplier and outputs use the same rational limits as the normalized format. The proof limit is `out × in × rank ≤ 128`. Measured mode requires exact agreement of the stored candidate applied to the actual input with the measured merged sample. Even representable inputs can produce an inexact output during evaluation.

所有 `_le` 字段都是小端字节的小写十六进制字符串，元素必须有限。输入、解码后的缩放系数和输出满足规范化格式的有理数长度限制。证明规模上限是 `out × in × rank ≤ 128`。实测模式要求按存储的候选权重精确计算的结果与实测合并输出完全相等。即使输入可精确表示，求值时也可能产生舍入。

The positive theorem checks every coefficient and derives equality for every rational input. With `--counterexample`, success means a weight mismatch has been proved at the reported basis input. The captured sample may still be insensitive to that weight. When the measured outputs actually differ, the proof includes `distinctOutputs`. Only explicit counterexample mode can succeed on a bad weight.

正定理逐系数核对并推出对任意有理数输入的等价性。指定 `--counterexample` 时，成功表示已证明所报告基向量上的权重差异。采集时使用的样例仍可能对该权重不敏感。实测输出确有差异时会额外证明 `distinctOutputs`。只有显式反例模式才允许错误权重作为成功结果。

```sh
python3 scripts/verify_peft.py --counterexample --emit-lean examples/half > /tmp/Half.lean
python3 scripts/verify_peft.py --counterexample --certificate /tmp/Half.lean examples/half
```

The raw snapshots appear as hex comments in deterministic order. The kernel interprets the extracted byte words independently in the proof body. The local verifier binds both sections to the current files by regeneration. The kernel does not authenticate the comments, parse the Safetensors headers or prove that a framework produced the files.

原始快照按固定顺序写入十六进制注释。内核在证明正文中独立解释提取出的字节。验证器通过重新生成，将正文和注释共同绑定到当前文件。内核不鉴定注释、不解析 Safetensors 头部，也不证明文件确实来自某一框架。

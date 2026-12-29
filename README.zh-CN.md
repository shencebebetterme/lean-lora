# Lean LoRA · LoRA 权重合并

[English](README.md) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory/blob/main/README.zh-CN.md) · [合并证明](Lora/Merge.lean#L112) · [PEFT 实测](examples/peft.json) · [舍入反例](examples/half/observed.json)

根据基础权重和适配器核验合并后实际保存的 LoRA 投影。在精确有理数模型下，Lean 证明逐项系数相等是所有输入输出一致的充要条件。PEFT 复验另行核对 CPU 实测输出。

使用多个适配器时，还可以[逐行核对选中的名称](#peft-混合批次与多个适配器同时生效)，并检查合并权重是否包含全部已启用的增量。

[复验命令与证明](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-lora)

## 证明了什么

考虑推理模式下的单个投影，基础偏置固定。令 `W : out × in`、`A : r × in`、`B : out × r`，按列向量约定有

```text
分开计算(x) = W x + bias + s B (A x)
合并后计算(x) = (W + s B A) x + bias
```

[PEFT 的 LoRA 文档](https://huggingface.co/docs/peft/en/package_reference/lora)描述了权重方向和两种缩放方式。实测对应 PEFT 0.22.0 的[缩放选择](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/layer.py#L282-L285)和[权重更新、前向求值](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/layer.py#L1146-L1205)。

| 结论 | Lean 入口 |
| --- | --- |
| 对任意相容维度，`(BA)x` 与 `B(Ax)` 的有限求和相等。 | [apply_mul](Lora/Algebra.lean) |
| 普通 LoRA 的正秩 `r` 对应 `s = alpha / r`。有理数版 rsLoRA 要求 `r = k²`、`k > 0`，使用 `s = alpha / k`。 | [Rule.standard_spec 和 Rule.stabilized_spec](Lora/Merge.lean#L33-L44) |
| `fan_in_fan_out=true` 时，基础权重和合并权重按 `[in,out]` 存储，增量为 `s Aᵀ Bᵀ`。A 和 B 自身的形状保持不变。 | [stored_delta_transposed](Lora/Merge.lean#L76) |
| 精确算术下，合并保持输出，减去增量能还原原矩阵，两个独立增量的合并次序可以交换。 | [unmerge_merge、merge_commute 和 merge_equivalent](Lora/Merge.lean#L93-L116) |
| 逐项检查合并权重通过，当且仅当**所有有理数输入**的输出都与分开计算相同。一个错误系数即可构造反例输入。 | [accepts_iff_all_inputs 和 entry_mismatch_witness](Lora/Merge.lean#L136-L158) |
| 对带维度类型的输入记录，最终判定还核对声明的缩放系数和样例输出。 | [Case.valid_iff](Lora/Check.lean#L31) 和 [report_iff](Lora/Wire.lean#L132) |

## 先跑一个例子

安装 Lean 4.35.0 和 Python 3.10 以上版本后，默认测试可以离线运行。无需额外的 Lean 包、模型下载或 GPU。

```bash
./scripts/check.sh
lake exe lora examples/conv1d/case.json
lake exe lora --rounding
```

转置存储样例返回缩放系数 `3/2` 和输出 `["-11/2","29/2"]`。再试一下单个样例输入无法发现的错误。

```bash
lake exe lora examples/bad/hidden-weight.json
```

检查器退出码为 1。原始输入 `[2,-1,0]` 的最后一个分量为零，改动最后一列不影响这个样例。检查器定位到逻辑坐标 `(out=0, in=2)`，给出能暴露错误的新输入 `[0,0,1]`。[Lean 示例](tests/Examples.lean)也直接验证了这个现象。

## 半精度舍入

在 CPU 半精度实测中，同一输入在合并前得到 **6148**，合并后得到 **6144**，精确值为 **6147**。


## 核验真实 PEFT 记录

```bash
lake build
python3 scripts/verify_peft.py examples/conv1d
python3 scripts/verify_peft.py --emit-lean examples/conv1d > /tmp/Conv1D.lean
python3 scripts/verify_peft.py --certificate /tmp/Conv1D.lean examples/conv1d
# 精确值为 2049，实际只存储了 2048，预期退出码 1
python3 scripts/verify_peft.py examples/half
# 明确要求证明合并失败，并给出能区分两者的输入
python3 scripts/verify_peft.py --counterexample examples/half
```

[验证脚本](scripts/verify_peft.py)直接读取目录中的六份原始文件，包括 PEFT 配置和适配器权重、基础和实际合并后的 Safetensors 投影、`input.json` 及 [`run.json`](examples/conv1d/run.json)。运行记录用小端字节保存真实模型输入、PEFT 缩放系数及 CPU 合并前后的输出。缺少实际合并文件或观测值时，理想导出结果不能代替它们。

[Lean](Lora/Peft.lean) 自行解码张量元素及缩放系数，处理带符号的零和次正规数，核对两种权重布局。[`certified`](Lora/Peft.lean) 证明所有有理数输入下的输出等价，并证明两次实测输出在样例输入上都等于精确分开计算的结果。[`rejected`](Lora/Peft.lean) 为错误系数给出能区分两者的基向量。对[半精度记录](examples/half/run.json)还会证明两次实测输出确实不同。两种模式都支持证书生成和验证。

脚本给文件做快照，重新生成完整证书。使用 `--certificate` 时先逐字节比对证书，随后只让 Lean 运行本地重新生成的内容，绝不执行外部提供的证明文件。即使只给 `input.json` 追加一个换行，或仅改变 Safetensors 头部填充，旧证书也会以退出码 1 和 `certificate_mismatch` 被拒绝。退出码 0 表示所要求的命题通过，1 表示语义错误或证书不匹配，2 表示输入不受支持、读写、构建或内核回放错误。

### 导出有理数案例

每组样例包含由 `save_pretrained` 生成的 [PEFT 适配器文件](https://huggingface.co/docs/peft/developer_guides/checkpoint)、合成基础权重、输入和 `merge_and_unload(safe_merge=True)` 导出的合并权重。[scripts/export.py](scripts/export.py) 用 Python 标准库解析有限的 [Safetensors](https://github.com/safetensors/safetensors#format) 子集。传入 `--candidate` 可以检查指定文件中的合并权重。省略该选项时会计算理想的精确合并结果。

```bash
work=$(mktemp -d)
python3 scripts/export.py examples/conv1d \
    --candidate examples/conv1d/peft_merged.safetensors > "$work/case.json"
lake exe lora "$work/case.json"
lake exe lora --emit-lean "$work/case.json" > "$work/LoraReplay.lean"
lake env lean "$work/LoraReplay.lean"
```

[输入说明](docs/profile.md)给出了文件名、张量键名、大小限制、退出码和证书边界。`lora --emit-lean` 通过内核规约证明规范化记录的断言成立或其否定成立。这里的导出器会自行计算精确样例输出与缩放系数。如需核对实测输出并绑定原始字节，请使用上面的六文件验证程序。

| CPU 实测 | 物理布局 | 秩与缩放系数 | 分开计算 | 合并后 |
| --- | --- | --- | --- | --- |
| [Linear，F32](examples/linear) | out × in | 2，3/2 | −5.5，14.5 | −5.5，14.5 |
| [Conv1D，F32](examples/conv1d) | in × out | 2，3/2 | −5.5，14.5 | −5.5，14.5 |
| [rsLoRA，BF16](examples/rslora) | out × in | 4，3/2 | −10，14.5 | −10，14.5 |
| [Linear，F16](examples/half) | out × in | 1，1 | 6148 | 6144 |

最后一行使用 `W=2048`、`A=B=s=1`、`x=3` 和零偏置。先合并时，2049 正好落在两个 binary16 可表示数的中点，按偶数舍入得到 2048，再乘 3 得到 6144。分开计算时，适配器贡献 3，最后的 6147 舍入为 6148。[Half.peft_trace](Lora/Rounding.lean#L71) 在有限非负整数的 binary16 间距和就近偶数舍入模型中证明了这一差异。证明没有覆盖完整 IEEE 运算、设备内核、编译器或所有数据类型转换。精确检查器接受[理想合并](examples/half/case.json)，拒绝[实际存储的半精度权重](examples/half/observed.json)。

## PEFT 混合批次与多个适配器同时生效

错换两个适配器名称，**全部实测输出仍可能完全相同**。在[六行 PEFT 实测](examples/mixed-bad.json)中，秩为 1 的 `amber` 和秩为 2 的 `blue` 对输入 `[7,4,0]` 都会给输出加上 `[6,12]`。两条请求使用了这一输入。互换名称后，各组的输入张量、适配器计数和五次前向计算的 60 个输出值均保持不变。改用 `[1,0,0]`，第一个输出分量分别为 **7/2** 和 **3/2**。

```bash
lake build
work=$(mktemp -d)
python3 -S scripts/verify_mixed.py examples/mixed.json --write "$work/Mixed.lean"
python3 -S scripts/verify_mixed.py examples/mixed.json --verify "$work/Mixed.lean"
python3 -S scripts/verify_mixed.py examples/mixed-reversed.json
# 以下两条命令均返回 1，写出 Lean 内核核验过的反例
python3 -S scripts/verify_mixed.py examples/mixed-bad.json --write "$work/Swap.lean"
python3 -S scripts/verify_mixed.py examples/mixed-partial.json --write "$work/Partial.lean"
```

[Lean](Lora/Mixed.lean#L236) 从各适配器对应的行号分组恢复原始请求顺序，包括仅使用基础层的 `__base__` 行。它证明对任意有理输入，按组选取的投影等于对应低秩因子的逐行计算。多个适配器同时启用时，实存权重实现所有启用分支的增量之和，**允许任意合并顺序**。另一次[部分合并实测](examples/mixed-partial.json)同时启用两个适配器，只合并 `blue`，合并后的 12 个输出值全部改变。

这条[有界 L5 路径](docs/mixed.zh-CN.md)限定推理模式下单个 F32 Linear 层、可精确表示的定点记录、标准缩放和固定基础偏置。通过返回 0，已核验的失败返回 1，格式异常、复验错误或证书不匹配返回 2。核验器绑定原始 JSON 字节，只编译本地重新生成的证明。可选 CPU 实验把 729 种分配方案与逐行 PEFT 调用逐一对照，只得到 324 种不同的输出矩阵。

## 复现与审计

`./scripts/check.sh` 将警告视为错误，检查定理依赖，执行 `leanchecker`，核对样例文件，用独立的 Python Fraction 实现对照 160 组案例和 480 个错误变体，重放七份规范化证书，并验证四组原始文件。[反例测试](tests/bundles.py)覆盖两次输出同时被改错、样例不可见的权重损坏以及在外部证明中追加命令的情况。[解码差分](tests/words.py)遍历全部 F16 与 BF16 位模式，并检查 1,084 个 F32/F64 字。可选的 CPU 回放会在本地重新生成全部 PEFT 记录。已验证环境为 Linux x86-64 和 CPython 3.13。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu 'torch==2.16.0+cpu'
.venv/bin/python -m pip install -r requirements-peft.txt
PYTHON=.venv/bin/python ./scripts/check.sh --peft
```

内核核对带类型的张量字节片段以及精确算术。文件配对、头部解析、张量选择、配置解释、采集来源和 PEFT 执行仍然受信任。实测模式要求张量类型一致，且样例上的实测值与精确计算完全相等。通常的浮点舍入就可能使该要求不成立。模型假设推理模式、基础偏置不变、无适配器偏置、无量化。训练期 dropout、非平方秩 rsLoRA、DoRA、逐层覆盖配置、模型加载与整个模型的等价性均超出本项目范围。上游填错布局或模型身份时，仍可能得到另一组内部自洽的投影数据。

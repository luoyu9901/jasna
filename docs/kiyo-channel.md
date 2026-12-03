# kiyo-ltx 渠道

jasna 的第六个 LTX 模型选项，指向 kukkiri 发布的 kiyo-ltx-v1 权重（LTX-2.5 + IC-LoRA，
由 kukkiri 作者微调用于去马赛克）。权重不随 jasna 分发，需自行准备。

## 为什么需要额外的兼容层

jasna 自带的 LTX VAE 是 `CausalDiffusionVAE`（编码器沿用 LTX 卷积结构、解码器换成
`NADiffusionDecoder`）。kiyo-ltx 发布的 VAE 是原版 `CausalVideoAutoencoder`。

两者编码器逐张量完全一致（84/84，形状全同），只有解码器是两套网络。`conv_vae_compat.py`
让 jasna 用 Lightricks 官方的 `ConvVideoDecoder` 解卷积解码器，其余路径（NA 扩散）完全不动。

## 准备权重

需要一个装了 `ltx-core` 的环境（解码器要用），以及 jasna 本体在 `sys.path` 上：

```bash
uv pip install "ltx-core @ https://github.com/Lightricks/LTX-2/archive/f0f2f8607189c78a72420b2b63cb1975b5eca179.zip#subdirectory=packages/ltx-core"
```

然后转换：

```bash
python tools/convert_kiyo_to_nvfp4.py \
    --transformer kiyo-ltx-v1-transformer.safetensors \
    --lora        kiyo-ltx-v1-lora.safetensors \
    --prompt      kiyo-ltx-v1-prompt.safetensors \
    --out         model_weights/ltx-restore/ltx-restore-kiyo-nvfp4.safetensors
```

VAE 直接放进去即可（文件名按 jasna 的约定）：

```
model_weights/ltx-restore/
  ├─ ltx-restore-kiyo-nvfp4.safetensors   ← 上一步产出（--ltx-fast 用这档）
  ├─ ltx-restore-kiyo-int8.safetensors    ← 可选，--quant int8 产出（不加 --ltx-fast）
  ├─ vae.safetensors                      ← kiyo-ltx-v1-vae.safetensors
  └─ vae-decoder-full.safetensors         ← 占位文件即可，卷积路径不读它
```

运行：

```bash
jasna --input in.mp4 --output out.mp4 \
      --restoration-model-name ltx-kiyo --ltx-fast
```

## 三个必须知道的坑

**① `kiyo-ltx-v1-transformer.safetensors` 已经是「微调 + 合并」的成品**

官方 `ltx-v1/NOTICE.md` 写得很清楚：

> `kiyo-ltx-v1-transformer.safetensors` — LTX-2.5 transformer, fine-tuned by the kukkiri
> authors to restore mosaics; quantized to INT8
>
> `kiyo-ltx-v1-lora.safetensors` — the restore LoRA itself (**optional: kukkiri uses the
> merged transformer above**)

所以转换工具**默认不合并 LoRA**。合并要显式加 `--merge-lora`，那是给「想在别的底座上
自己施加」的场景用的。默认再合一次属于重复施加：实测全帧拉普拉斯锐度从 407 掉到 385（约 5%）。

**② 原始 transformer 是 per-row INT8，必须先反量化**

1938 个张量里有 576 个 `*.weight` 是 int8 量化码，配 576 个 `*.weight_scale`（F32，每输出行
一个）。反量化公式取自 kukkiri 的 `Int8Linear`：

```python
W = weight.int8.float() * weight_scale[:, None]
```

把 int8 当浮点直接量化会得到纯噪声。工具已处理，但改造时容易漏。

**③ 块张量的前缀是 `blocks.N.`，不是 `transformer_blocks.N.`**

jasna 的 `TransformerSource` 只把**不以 `blocks.` 开头**的张量读进 host 内存，块张量按
`f"blocks.{index}.{name}"` 取。直接剥掉 kiyo 的 `model.diffusion_model.` 前缀会留下
`transformer_blocks.`，加载时块权重全部读不到。

另外文件 metadata 必须带 `sigmas` 与 `stg_scale`（`sampler_settings` 直接读），
kiyo-ltx-v1 的 2 步蒸馏表是 `[1.0, 0.725, 0.0]`，`stg_scale` 为 `0.0`。

## 实测对照

固定输入 `assets/test_clip1_1080p.mp4`、默认种子、同一 VAE 与检测模型 `lada-yolo-v4`：

| 变体 | 大小 | 用时 | 峰值显存净增 | 全帧锐度 | 帧间抖动 |
|---|---|---|---|---|---|
| int8（ConvRot W8A8） | 12.45 GB | 51.9 s | 12375 MiB | 407.2 | 5.142 |
| **NVFP4（不合并 LoRA）** | **7.20 GB** | **49.3 s** | **8478 MiB** | 405.5 | 5.089 |
| NVFP4（重复合并 LoRA） | 7.20 GB | 49.8 s | — | 385.5 | 5.048 |

- NVFP4 相对 int8 速度持平（-5% 用时），**显存省 3.9 GB（31%）**
- 重复合并 LoRA 损失约 5% 锐度，目视可辨（细节被抹开）
- 帧间稳定性三者差异在 1% 以内

两种变体都是**二次量化**（官方只发布 int8，转任何格式都要先反量化），8bit→4bit 额外损失
实测只有 0.4%，在噪声范围内。

## 授权

kiyo-ltx 的权重是 **LTX-2.x Community License**（不是 GPL），含使用限制；
用它生成的内容对外发布时需声明为机器生成。

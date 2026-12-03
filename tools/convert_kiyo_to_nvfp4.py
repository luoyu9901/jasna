#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 kukkiri 的 kiyo-ltx-v1 转换成 jasna 的 LTX transformer 格式。

为什么需要它
------------
kiyo-ltx-v1 是 LTX-2.5 的一个 IC-LoRA 微调，以 kukkiri 的布局发布：

    transformer.safetensors   1938 张量 {BF16 689, F32 673, I8 576}
                              —— 576 个 *.weight 是 **per-row int8 量化码**，
                                 配 576 个 *.weight_scale (F32, 每输出行一个)
    lora.safetensors          960 张量，rank/alpha 见其 metadata
    prompt.safetensors        一个 video_encoding [1,1024,4096]

jasna 要的是自己的打包布局，且三处不同：

  1. 块前缀       transformer_blocks.N.*  ->  blocks.N.*
  2. 权重格式     int8 + scale            ->  BF16 或 NVFP4（反量化后重建）
  3. 文件元数据   需要 sigmas / stg_scale（sampler_settings 直接读）

关键一步是**先反量化**。反量化公式取自 kukkiri 自己的 Int8Linear：

    W = weight.int8.float() * weight_scale[:, None]

直接把 int8 当浮点用会得到纯噪声——这是最容易踩的坑。

用法
----
    # NVFP4（RTX 50 系加速档；jasna 的 fast=True 槽位）
    python tools/convert_kiyo_to_nvfp4.py \
        --transformer kiyo-ltx-v1-transformer.safetensors \
        --lora        kiyo-ltx-v1-lora.safetensors \
        --prompt      kiyo-ltx-v1-prompt.safetensors \
        --out         model_weights/ltx-restore/ltx-restore-kiyo-nvfp4.safetensors

    # BF16（不量化，用于排查量化损失；文件很大）
    ... --bf16 --out .../ltx-restore-kiyo-bf16.safetensors

    # 冒烟测试：只处理前 2 个 block，几秒就能验证逻辑
    ... --max-blocks 2 --out /tmp/smoke.safetensors

产出的文件放进 jasna 的 LTX 模型目录（默认 ``model_weights/ltx-restore/``），
再用 ``--restoration-model-name ltx-kiyo``（``--ltx-fast`` 选 NVFP4）即可。

授权提醒：kiyo-ltx 的权重是 Lightricks LTX-2.x Community License，不是 GPL；
用它生成的内容对外发布时需声明为机器生成。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# 每块里需要量化成 NVFP4 的 Linear（与 jasna 的 trial_shapes 一致）
QUANT_LINEARS = (
    "attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0",
    "attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0",
    "ff.net.0.proj", "ff.net.2",
)
# int8 的规格里 gate_logits 也量化（NVFP4 的规格里它保持 BF16）
INT8_EXTRA_LINEARS = ("attn1.to_gate_logits", "attn2.to_gate_logits")

KIYO_PREFIX = "model.diffusion_model."
KIYO_BLOCK = "transformer_blocks."
JASNA_BLOCK = "blocks."


def parse_floats(text: str) -> list[float]:
    return [float(x) for x in text.replace(" ", "").split(",") if x]


def jasna_root() -> Path:
    """本脚本位于 <jasna>/tools/，据此定位 jasna 包。"""
    return Path(__file__).resolve().parent.parent


def normalise(name: str) -> str:
    """kiyo 张量名 -> jasna 张量名。"""
    n = name[len(KIYO_PREFIX):] if name.startswith(KIYO_PREFIX) else name
    if n.startswith(KIYO_BLOCK):
        n = JASNA_BLOCK + n[len(KIYO_BLOCK):]
    return n


def load_lora(path: Path, scale: float) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """{模块名: (A, B)}，模块名已按 jasna 规范化。

    只保留两个秩-128 的因子（各约 1 MB），**不预计算 B@A**——
    480 个 B@A 是 480 × 4096×4096 float32 ≈ 32 GB，会把内存打爆。
    """
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for key in f.keys():
            name = key[len("diffusion_model."):] if key.startswith("diffusion_model.") else key
            for tag in (".lora_A.weight", ".lora_B.weight"):
                if name.endswith(tag):
                    pairs.setdefault(normalise(name[: -len(tag)]), {})[tag] = f.get_tensor(key)
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for mod, pair in pairs.items():
        if ".lora_A.weight" in pair and ".lora_B.weight" in pair:
            factors[mod] = (pair[".lora_A.weight"], pair[".lora_B.weight"])
    return factors


def quantile_block_index(name: str) -> int | None:
    """``blocks.N.<rest>`` 里的 N；不是块内张量则返回 None。"""
    if not name.startswith(JASNA_BLOCK):
        return None
    rest = name[len(JASNA_BLOCK):]
    idx, _, _ = rest.partition(".")
    return int(idx) if idx.isdigit() else None


def convert(args: argparse.Namespace) -> int:
    root = jasna_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    transform = None
    if args.quant == "nvfp4":
        try:
            from jasna.ltx.transformer import fp4_tensor_scale, quantize_fp4
        except Exception as exc:  # pragma: no cover - 依赖缺失时给出可读信息
            print("无法导入 jasna 的 FP4 量化函数（需要 torch 与 jasna 包在路径上）:", exc, file=sys.stderr)
            return 2
        transform = ("nvfp4", fp4_tensor_scale, quantize_fp4)
    elif args.quant == "int8":
        try:
            from jasna.ltx.transformer import quantize_rows, rotate
        except Exception as exc:  # pragma: no cover
            print("无法导入 jasna 的 int8 量化函数:", exc, file=sys.stderr)
            return 2
        transform = ("int8", rotate, quantize_rows)

    torch_path = Path(args.transformer)
    lora_path = Path(args.lora)
    prompt_path = Path(args.prompt)
    out_path = Path(args.out)

    print("[1/5] 读 LoRA ...", flush=True)
    scale = args.alpha / args.rank
    if not args.merge_lora:
        factors = {}
        print("      跳过（默认：kiyo-ltx-v1-transformer 本身已是合并后的成品，见官方 NOTICE.md）", flush=True)
    else:
        factors = load_lora(lora_path, scale)
        print("      %d 个模块（scale=alpha/rank=%.4f）" % (len(factors), scale), flush=True)

    print("[2/5] 扫描原始张量 ...", flush=True)
    with safe_open(str(torch_path), framework="pt", device="cpu") as f:
        all_keys = list(f.keys())
        specs = {k: f.get_slice(k).get_shape() for k in all_keys}
    # 规范化模块名 -> 原始 weight_scale 键（原文件里 scale 用的是未规范化的名字）
    scales_for = {
        normalise(k[: -len(".weight_scale")]): k
        for k in all_keys if k.endswith(".weight_scale")
    }
    int8_count = 0
    print("[3/5] 逐张量处理（反量化 -> 合并 LoRA -> %s）..."
          % args.quant.upper(), flush=True)

    W: dict[str, torch.Tensor] = {}
    dequantised = merged = quantised = 0
    with safe_open(str(torch_path), framework="pt", device="cpu") as f:
        for src in all_keys:
            name = normalise(src)

            # 配对 scale 不单独保留
            if name.endswith(".weight_scale"):
                continue

            block = quantile_block_index(name)
            if args.max_blocks and block is not None and block >= args.max_blocks:
                continue

            t = f.get_tensor(src)

            # int8 量化权重：先反量化
            if t.dtype == torch.int8 and name.endswith(".weight"):
                mod_name = name[: -len(".weight")]
                skey = scales_for.get(mod_name)
                if skey is None:
                    print("      ⚠ %s 缺 weight_scale，跳过" % src, file=sys.stderr)
                    continue
                t = t.float() * f.get_tensor(skey).float().reshape(-1, 1)
                dequantised += 1
                int8_count += 1
            else:
                t = t.to(torch.bfloat16) if t.dtype == torch.float32 else t

            # 合并 LoRA（必须在反量化后的真实权重上做）
            mod_name = name[: -len(".weight")] if name.endswith(".weight") else None
            if mod_name and mod_name in factors:
                a, b = factors.pop(mod_name)          # 用完即释放
                t = t.float() + (b.float() @ a.float()) * scale
                merged += 1

            # 块内 Linear 量化
            suffixes = QUANT_LINEARS + (INT8_EXTRA_LINEARS if args.quant == "int8" else ())
            quantise = (
                transform is not None
                and mod_name is not None
                and any(mod_name.endswith("." + suffix) for suffix in suffixes)
            )
            if quantise:
                weight = t.float()
                if transform[0] == "nvfp4":
                    _, fp4_tensor_scale, quantize_fp4 = transform
                    tensor_scale = fp4_tensor_scale(weight)
                    packed, block_scales = quantize_fp4(weight, tensor_scale)
                    W[mod_name + ".weight"] = packed
                    W[mod_name + ".weight_scale"] = block_scales
                    W[mod_name + ".weight_scale_2"] = tensor_scale.reshape(())
                else:
                    _, rotate, quantize_rows = transform
                    qdata, scales = quantize_rows(rotate(weight))
                    W[mod_name + ".qdata"] = qdata
                    W[mod_name + ".scales"] = scales
                quantised += 1
            else:
                W[name] = t.to(torch.bfloat16) if t.dtype != torch.bfloat16 else t

    print("      反量化 %d，合并 %d，量化 %d" % (dequantised, merged, quantised), flush=True)
    if int8_count == 0 and args.quant == "bf16":
        print("      注意：没发现 int8 权重，源文件可能已经是浮点版", file=sys.stderr)

    print("[4/5] prompt_context ...", flush=True)
    with safe_open(str(prompt_path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        if not keys:
            print("prompt 文件是空的", file=sys.stderr)
            return 2
        W["prompt_context"] = f.get_tensor(keys[0]).to(torch.bfloat16)
    print("      %s -> prompt_context %s" % (keys[0], tuple(W["prompt_context"].shape)), flush=True)

    from collections import Counter
    counts = Counter(str(v.dtype).replace("torch.", "") for v in W.values())
    total = sum(v.numel() * v.element_size() for v in W.values())
    print("      %d 张量  %s  约 %.2f GB" % (len(W), dict(counts), total / 1024 ** 3), flush=True)

    meta = {
        "format": "pt",
        "sigmas": json.dumps(args.sigmas),
        "stg_scale": json.dumps(args.stg_scale),
        "source": "kiyo-ltx-v1 (LTX-2.5 + IC-LoRA): int8 dequantized, LoRA merged%s"
                  % ("" if args.quant == "bf16" else ", %s quantized" % args.quant.upper()),
    }

    print("[5/5] 写 %s ..." % out_path, flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in W.items()}, str(out_path), metadata=meta)
    print("✔ %.2f GB" % (os.path.getsize(out_path) / 1024 ** 3), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--transformer", required=True, help="kiyo-ltx-v1-transformer.safetensors")
    p.add_argument("--lora", required=True, help="kiyo-ltx-v1-lora.safetensors")
    p.add_argument("--prompt", required=True, help="kiyo-ltx-v1-prompt.safetensors")
    p.add_argument("--out", required=True, help="输出路径（放到 jasna 的 ltx-restore 目录）")
    p.add_argument("--quant", choices=("nvfp4", "int8", "bf16"), default="nvfp4",
                   help="nvfp4（RTX 50 系加速档）、int8（ConvRot W8A8）或 bf16（不量化，体积最大）")
    p.add_argument("--merge-lora", action="store_true",
                   help="把 kiyo-ltx-v1-lora 合并进 transformer。**默认不做**："
                        "kiyo-ltx-v1-transformer 已经是微调并合并好的成品（官方 NOTICE.md），"
                        "默认再合一次等于重复施加——实测全帧锐度会掉约 5%%")
    p.add_argument("--sigmas", type=parse_floats, default=[1.0, 0.725, 0.0],
                   help="采样 sigma 表，逗号分隔；默认取 kiyo-ltx-v1 的 2 步蒸馏值")
    p.add_argument("--stg-scale", type=float, default=0.0, help="STG 强度；蒸馏学生用 0")
    p.add_argument("--alpha", type=float, default=128.0, help="LoRA alpha（默认读 kiyo 的 128）")
    p.add_argument("--rank", type=float, default=128.0, help="LoRA rank（默认 128）")
    p.add_argument("--max-blocks", type=int, default=0, help="只处理前 N 个 block，冒烟测试用")
    return p


def main(argv: list[str] | None = None) -> int:
    return convert(build_parser().parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())

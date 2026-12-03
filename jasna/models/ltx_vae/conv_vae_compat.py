# -*- coding: utf-8 -*-
"""兼容层：让 jasna 支持标准 LTX 卷积 VAE（`CausalVideoAutoencoder`）检查点。

背景
----
jasna 自带的 VAE 是 `CausalDiffusionVAE`：编码器沿用 LTX 的卷积结构，**解码器被替换**
成 NADiffusionDecoder（NA 注意力 + 一步扩散）。

而 kukkiri 等工具用的 `kiyo-ltx-v1-vae.safetensors` 是**原版 LTX 卷积 VAE**：

    编码器  84 个张量  ← 和 jasna 的编码器逐张量完全一致，可直接复用
    解码器  84 个张量  ← 标准 CausalConv3d + ResBlock 上采样，jasna 没有对应实现

本模块补上后者：解码走 Lightricks 官方 `ltx_core` 的 `ConvVideoDecoder`，
编码继续用 jasna 自己的 `VideoEncoder`。**不改动任何 NA 扩散相关逻辑。**

自动识别
--------
按 checkpoint 的 `__metadata__["config"]["vae"]["_class_name"]` 判定：
    "CausalVideoAutoencoder"  -> 本兼容层
    其他（含 CausalDiffusionVAE） -> 原路径，行为完全不变
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

logger = logging.getLogger(__name__)

# kukkiri / LTX 原版 VAE 的类名
CONV_VAE_CLASS_NAME = "CausalVideoAutoencoder"

# jasna 的编码器要求这两个值
_ENCODER_LATENT_LOG_VAR = "constant"
_ENCODER_LATENT_LOG_VAR_VALUE = -7.824046010856292


def read_checkpoint_config(path: Path) -> dict | None:
    """返回 checkpoint 里的 `config["vae"]` 段，没有就返回 None。"""
    try:
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
    except Exception as exc:  # 不是 safetensors / 读不了
        logger.debug("读取 VAE metadata 失败: %s", exc)
        return None
    raw = meta.get("config")
    if not raw:
        return None
    try:
        return json.loads(raw).get("vae")
    except Exception:
        return None


def is_conv_vae(path: Path) -> bool:
    """这个 checkpoint 是不是标准卷积 VAE。"""
    cfg = read_checkpoint_config(path)
    return bool(cfg) and cfg.get("_class_name") == CONV_VAE_CLASS_NAME


def encoder_config(vae_cfg: dict) -> dict:
    """把原版 VAE 的扁平配置翻成 jasna `VideoEncoder` 要的形状。

    原版把编码器参数平铺在 vae 段：in_channels(3) / latent_channels(128) / encoder_blocks。
    jasna 要的是 vae["encoder"] 子段：in_channels(3) / out_channels(128) / blocks。
    """
    return {
        "_class_name": "Encoder",
        "dims": vae_cfg.get("dims", 3),
        "in_channels": vae_cfg.get("in_channels", 3),
        # 原版的 out_channels 指 RGB；latent 通道数在 latent_channels
        "out_channels": vae_cfg.get("latent_channels", 128),
        "blocks": vae_cfg.get("encoder_blocks", []),
        "patch_size": vae_cfg.get("patch_size", 4),
        "base_channels": vae_cfg.get("encoder_base_channels", 128),
        "norm_layer": vae_cfg.get("norm_layer", "pixel_norm"),
        "latent_log_var": _ENCODER_LATENT_LOG_VAR,
        "latent_log_var_value": _ENCODER_LATENT_LOG_VAR_VALUE,
        "spatial_padding_mode": vae_cfg.get("spatial_padding_mode", "zeros"),
    }


def _import_ltx_decoder():
    """延迟导入，避免没装 ltx_core 时影响 jasna 原有功能。"""
    try:
        from ltx_core.model.video_vae import VideoDecoderConfigurator
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "这个 VAE 是标准卷积 VAE（CausalVideoAutoencoder），需要 ltx-core 才能解码。\n"
            "安装：uv pip install 'ltx-core @ "
            "https://github.com/Lightricks/LTX-2/archive/"
            "f0f2f8607189c78a72420b2b63cb1975b5eca179.zip#subdirectory=packages/ltx-core'"
        ) from exc
    return VideoDecoderConfigurator


class ConvVaeDecoder:
    """标准 LTX 卷积解码器的 jasna 侧包装。

    对 `decode_latent` 暴露两个东西：
        video_downscale_factors  —— 与 jasna 的解码器同名属性
        decode(latent)           —— 返回 (B, 3, F, H, W)、值域 ~[-1, 1]
    """

    def __init__(self, vae_path: Path, device: torch.device, dtype: torch.dtype) -> None:
        cfg = read_checkpoint_config(Path(vae_path))
        if not cfg:
            raise ValueError(f"{vae_path} 没有 vae 配置，无法建解码器")

        VideoDecoderConfigurator = _import_ltx_decoder()
        decoder = VideoDecoderConfigurator.from_metadata({"config": {"vae": cfg}})

        # 检查点里的张量是 decoder.* / per_channel_statistics.*（扁平）。
        # decoder.* 去掉前缀给模块用；per_channel_statistics.* 原样保留（模块同名属性）。
        state: dict[str, torch.Tensor] = {}
        with safe_open(str(vae_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith("decoder."):
                    state[key[len("decoder."):]] = f.get_tensor(key)
                elif key.startswith("per_channel_statistics."):
                    state[key] = f.get_tensor(key)

        missing, unexpected = decoder.load_state_dict(state, strict=False)
        if missing:
            logger.warning("卷积解码器缺 %d 个张量（前几个：%s）", len(missing), missing[:5])
        if unexpected:
            logger.warning("卷积解码器多 %d 个张量（前几个：%s）", len(unexpected), unexpected[:5])

        self._decoder = decoder.to(device=device, dtype=dtype).eval().requires_grad_(False)
        self.video_downscale_factors = decoder.video_downscale_factors
        logger.info("已用 ltx_core ConvVideoDecoder 加载标准卷积 VAE")

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """(B, C, T, h, w) latent -> (B, 3, F, H, W) 像素，值域 [-1, 1]。"""
        chunks = list(self._decoder.decode_video(latent))
        # decode_video 产出 [f, h, w, c] in [0, 1]
        frames = torch.cat([c.to(torch.float32) for c in chunks], dim=0)
        video = frames.permute(3, 0, 1, 2).unsqueeze(0)          # (1, 3, F, H, W)
        if video.shape[0] != latent.shape[0] and latent.shape[0] == 1:
            pass
        return video.mul_(2.0).sub_(1.0).to(latent.dtype)

    def __call__(self, latent: torch.Tensor) -> torch.Tensor:
        return self.decode(latent)


def build_encoder(vae_path: Path, device: torch.device):
    """用 jasna 的 ``VideoEncoder`` 加载标准卷积 VAE 的编码器。

    和 ``loader.load_video_encoder`` 的区别：这里不做 comfy-kitchen / triton 的 fp16 加速
    后处理（那是 jasna 自带 VAE 的可选优化，缺包会直接抛 ImportError），只用纯 torch 卷积。
    对标准卷积 VAE 来说精度一致，只是慢一点。
    """
    from jasna.models.ltx_vae.loader import (
        _build,
        _read_tensors,
        _with_res_layers,
        encoder_kwargs,
        encoder_state_dict,
        open_tensors,
        read_vae_config,
    )
    from jasna.models.ltx_vae.video_encoder import VideoEncoder
    from jasna.tensor_utils import half_dtype

    with open_tensors(vae_path) as reader:
        kwargs = encoder_kwargs(read_vae_config(reader))
        checkpoint = _read_tensors(reader, ("encoder.", "per_channel_statistics."))

    state = encoder_state_dict(checkpoint)
    kwargs["encoder_blocks"] = _with_res_layers(kwargs["encoder_blocks"], state)
    encoder = _build(lambda: VideoEncoder(**kwargs), state, device, torch.bfloat16)

    dtype = half_dtype(device)
    if dtype != torch.bfloat16:
        encoder = encoder.to(dtype)
    logger.info("已用 jasna VideoEncoder 加载标准卷积 VAE 编码器（pyTorch 后端）")
    return encoder

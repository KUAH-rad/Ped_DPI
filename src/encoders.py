"""Encoders loaded from the local cache, all returning 5 feature maps at strides 2, 4, 8, 16, 32.

effb0   EfficientNet-B0 (timm ImageNet)
r50     ResNet50 (smp-hub ImageNet weights)
dino    DINOv3 ViT-S/16 (timm, lvd1689m)      + small CNN stem for strides 2/4/8
raddino RAD-DINO ViT-B/14 (chest X-ray DINOv2, converted from HF format) + CNN stem
"""
import glob
import os

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

HF = os.path.expanduser("~/.cache/huggingface/hub")


def _sum_rgb(w):
    return w.sum(1, keepdim=True)


class CNNEnc(nn.Module):
    def __init__(self, name):
        super().__init__()
        if name == "effb0":
            self.m = timm.create_model("efficientnet_b0", pretrained=True, features_only=True, in_chans=1)
        else:  # r50
            self.m = timm.create_model("resnet50", pretrained=False, features_only=True, in_chans=1)
            sd = load_file(glob.glob(f"{HF}/models--smp-hub--resnet50.imagenet/snapshots/*/model.safetensors")[0])
            sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
            sd["conv1.weight"] = _sum_rgb(sd["conv1.weight"])
            missing, unexpected = self.m.load_state_dict(sd, strict=False)
            assert not missing and not unexpected, (missing, unexpected)
        self.channels = self.m.feature_info.channels()
        self.backbone = self.m

    def forward(self, x):
        return self.m(x)


def _raddino():
    m = timm.create_model("vit_base_patch14_dinov2", pretrained=False, img_size=518, dynamic_img_size=True)
    hf = load_file(glob.glob(f"{HF}/models--microsoft--rad-dino/snapshots/*/model.safetensors")[0])
    sd = {"cls_token": hf["embeddings.cls_token"], "pos_embed": hf["embeddings.position_embeddings"],
          "patch_embed.proj.weight": hf["embeddings.patch_embeddings.projection.weight"],
          "patch_embed.proj.bias": hf["embeddings.patch_embeddings.projection.bias"],
          "norm.weight": hf["layernorm.weight"], "norm.bias": hf["layernorm.bias"]}
    for i in range(12):
        p = f"encoder.layer.{i}."
        a = p + "attention.attention."
        sd |= {f"blocks.{i}.norm1.weight": hf[p + "norm1.weight"], f"blocks.{i}.norm1.bias": hf[p + "norm1.bias"],
               f"blocks.{i}.attn.qkv.weight": torch.cat([hf[a + t + ".weight"] for t in ("query", "key", "value")]),
               f"blocks.{i}.attn.qkv.bias": torch.cat([hf[a + t + ".bias"] for t in ("query", "key", "value")]),
               f"blocks.{i}.attn.proj.weight": hf[p + "attention.output.dense.weight"],
               f"blocks.{i}.attn.proj.bias": hf[p + "attention.output.dense.bias"],
               f"blocks.{i}.ls1.gamma": hf[p + "layer_scale1.lambda1"], f"blocks.{i}.ls2.gamma": hf[p + "layer_scale2.lambda1"],
               f"blocks.{i}.norm2.weight": hf[p + "norm2.weight"], f"blocks.{i}.norm2.bias": hf[p + "norm2.bias"],
               f"blocks.{i}.mlp.fc1.weight": hf[p + "mlp.fc1.weight"], f"blocks.{i}.mlp.fc1.bias": hf[p + "mlp.fc1.bias"],
               f"blocks.{i}.mlp.fc2.weight": hf[p + "mlp.fc2.weight"], f"blocks.{i}.mlp.fc2.bias": hf[p + "mlp.fc2.bias"]}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and set(missing) <= {"reg_token"}, (missing, unexpected)
    return m, 14, (0.5307,) * 3, (0.2583,) * 3


def conv_bn(i, o, s):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class ViTEnc(nn.Module):
    """ViT tokens -> stride-16 map (+ pooled stride 32); a light CNN stem supplies strides 2/4/8 (always trained)."""

    def __init__(self, name):
        super().__init__()
        if name == "dino":
            self.vit = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=True, img_size=256)
            self.patch, mean, std = 16, self.vit.pretrained_cfg["mean"], self.vit.pretrained_cfg["std"]
        else:
            self.vit, self.patch, mean, std = _raddino()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        d = self.vit.embed_dim
        self.stem = nn.ModuleList([conv_bn(1, 32, 2), conv_bn(32, 64, 2), conv_bn(64, 128, 2)])
        self.channels = [32, 64, 128, d, d]
        self.backbone = self.vit

    def forward(self, x):
        feats, h = [], x
        for s in self.stem:
            h = s(h); feats.append(h)
        H, W = x.shape[-2:]
        # ViT input: 3-channel, its own normalisation; patch-14 models get a size divisible by 14
        z = x.clamp(0, 1).repeat(1, 3, 1, 1)
        if self.patch != 16:
            n = round(H / 16) * self.patch
            z = F.interpolate(z, size=(n, n), mode="bilinear", align_corners=False)
        z = (z - self.mean) / self.std
        t = self.vit.forward_features(z)[:, self.vit.num_prefix_tokens:]
        g = int(round(t.shape[1] ** 0.5))
        f16 = t.transpose(1, 2).reshape(t.shape[0], -1, g, g)
        if g != H // 16:
            f16 = F.interpolate(f16, size=(H // 16, W // 16), mode="bilinear", align_corners=False)
        feats += [f16, F.avg_pool2d(f16, 2)]
        return feats


def make_encoder(name):
    return CNNEnc(name) if name in ("effb0", "r50") else ViTEnc(name)

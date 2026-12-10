# This is the model presented in the work: S. Palazzo, C. Spampinato, I. Kavasidis, D. Giordano, J. Schmidt, M. Shah, Decoding Brain Representations by
# Multimodal Learning of Neural Activity and Visual Features,  IEEE TRANSACTIONS ON PATTERN ANALYSIS AND MACHINE INTELLIGENCE, 2020, doi: 10.1109/TPAMI.2020.2995909
import torch
import torch.nn as nn
from .config import EEGModelConfig
from transformers import PreTrainedModel

from .layers import *

class TokenAttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, tokens):
        # tokens: [B, K, D]
        attn = torch.softmax(self.score(tokens), dim=1)   # [B, K, 1]
        pooled = (attn * tokens).sum(dim=1)               # [B, D]
        return pooled
    
class FeaturesExtractor(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.temporal_block = TemporalBlock(
            config.in_channels,
            config.temp_channels,
            config.num_temp_layers,
            config.temporal_kernel,
            config.temporal_stride,
            config.temporal_dilation_list,
            config.input_width,
        )
        # self.temporal_block = HybridTemporalBlock(
        #     config.in_channels,
        #     config.temp_channels,
        #     config.num_temp_layers,
        #     config.temporal_kernel,
        #     config.temporal_stride,
        #     config.temporal_dilation_list,
        #     config.input_width,
        #     mamba_d_state=config.mamba_d_state,
        #     mamba_d_conv=config.mamba_d_conv,
        #     mamba_expand=config.mamba_expand,
        #     mamba_dropout=config.mamba_dropout,
        # )
        self.spatial_block = SpatialBlock(
            config.temp_channels * config.num_temp_layers,
            config.out_channels,
            config.num_spatial_layers,
            config.spatial_stride,
            config.input_height,
        )

        self.res_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    ResidualBlock(
                        config.out_channels * config.num_spatial_layers,
                        config.out_channels * config.num_spatial_layers,
                    ),
                    ConvLayer2D(
                        config.out_channels * config.num_spatial_layers,
                        config.out_channels * config.num_spatial_layers,
                        config.down_kernel,
                        config.down_stride,
                        0,
                        1,
                    ),
                )
                for i in range(config.num_residual_blocks)
            ]
        )

        self.final_conv = ConvLayer2D(
            config.out_channels * config.num_spatial_layers,
            config.out_channels,
            config.down_kernel,
            1,
            0,
            1,
        )

    def forward(self, x):
        out = self.temporal_block(x)

        out = self.spatial_block(out)

        if len(self.res_blocks) > 0:
            for res_block in self.res_blocks:
                out = res_block(out)

        out = self.final_conv(out)

        return out


class ChannelNetModel(PreTrainedModel):
    """The model for EEG classification.
    The imput is a tensor where each row is a channel the recorded signal and each colums is a time sample.
    The model performs different 2D to extract temporal e spatial information.
    The output is a vector of classes where the maximum value is the predicted class.
    Args:
        in_channels: number of input channels
        temp_channels: number of features of temporal block
        out_channels: number of features before classification
        num_classes: number possible classes
        embedding_size: size of the embedding vector
        input_width: width of the input tensor (necessary to compute classifier input size)
        input_height: height of the input tensor (necessary to compute classifier input size)
        temporal_dilation_list: list of dilations for temporal convolutions, second term must be even
        temporal_kernel: size of the temporal kernel, second term must be even (default: (1, 32))
        temporal_stride: size of the temporal stride, control temporal output size (default: (1, 2))
        num_temp_layers: number of temporal block layers
        num_spatial_layers: number of spatial layers
        spatial_stride: size of the spatial stride
        num_residual_blocks: the number of residual blocks
        down_kernel: size of the bottleneck kernel
        down_stride: size of the bottleneck stride
    """

    def __init__(self, config: EEGModelConfig):
        super().__init__(config=config)

        self.encoder = FeaturesExtractor(config=config)

        encoding_size = (
            self.encoder(
                torch.zeros(
                    1, config.in_channels, config.input_height, config.input_width
                )
            )
            .contiguous()
            .view(-1)
            .size()[0]
        )
        self.projector = nn.Linear(encoding_size, config.embedding_size)
        self.classifier = nn.Linear(config.embedding_size, config.num_classes)

    def forward(self, x):
        out = self.encoder(x)

        out = out.view(x.size(0), -1)
        emb = self.projector(out)

        cls = self.classifier(emb)

        return emb, cls
# class ChannelNetModel(PreTrainedModel):
#     def __init__(self, config: EEGModelConfig):
#         super().__init__(config=config)

#         self.encoder = FeaturesExtractor(config=config)

#         # encoder 输出 shape
#         dummy = self.encoder(
#             torch.zeros(1, config.in_channels, config.input_height, config.input_width)
#         )
#         _, enc_c, enc_h, enc_w = dummy.shape

#         self.num_tokens = config.num_tokens
#         self.embedding_size = config.embedding_size

#         # 把 encoder feature map 压成 K 个 token
#         self.token_pool = nn.AdaptiveAvgPool2d((1, self.num_tokens))   # [B,C,H,W] -> [B,C,1,K]
#         self.token_proj = nn.Linear(enc_c, self.embedding_size)

#         # token attention pooling -> global embedding
#         self.token_attn_pool = TokenAttentionPool(self.embedding_size)

#         # global embedding 做分类
#         self.classifier = nn.Linear(self.embedding_size, config.num_classes)

#     def forward(self, x):
#         feat = self.encoder(x)   # [B, C, H, W]

#         # 压成 token 序列
#         token_feat = self.token_pool(feat).squeeze(2)     # [B, C, K]
#         token_feat = token_feat.transpose(1, 2)           # [B, K, C]
#         token_seq = self.token_proj(token_feat)           # [B, K, D]

#         # global pooled embedding
#         global_emb = self.token_attn_pool(token_seq)      # [B, D]

#         cls = self.classifier(global_emb)                 # [B, num_classes]

#         return global_emb, cls, token_seq

class ChannelMultiNetModel(PreTrainedModel):
    """
    升级版 Stage 1:
    - 输出一串 token_seq: [B, K, D]
    - 再通过 attention pooling 得到 global_emb: [B, D]
    - global_emb 用于图像对齐和分类
    - token_seq 留给 Stage 2/3 文本生成用
    """

    def __init__(self, config: EEGModelConfig):
        super().__init__(config=config)

        self.encoder = FeaturesExtractor(config=config)

        # ===== 新增配置 =====
        self.num_tokens = getattr(config, "num_tokens", 8)
        self.embedding_size = config.embedding_size

        # 通过 dummy forward 推断 encoder 输出 shape
        dummy_feat = self.encoder(
            torch.zeros(
                1, config.in_channels, config.input_height, config.input_width
            )
        )
        _, feat_c, feat_h, feat_w = dummy_feat.shape

        # 把 encoder feature map 压成 K 个 token
        # 这里保留时间/宽度方向的顺序，把 H 压成 1，把 W 压成 K
        self.token_pool = nn.AdaptiveAvgPool2d((1, self.num_tokens))  # [B,C,H,W] -> [B,C,1,K]

        # 每个 token 从 C 维映射到 embedding_size(=512)
        self.token_proj = nn.Linear(feat_c, self.embedding_size)
        self.token_ln = nn.LayerNorm(self.embedding_size)

        # 可学习的位置编码，让不同 token slot 不至于完全对称
        self.token_pos = nn.Parameter(torch.zeros(1, self.num_tokens, self.embedding_size))
        nn.init.trunc_normal_(self.token_pos, std=0.02)

        # token -> global embedding
        self.global_pool = TokenAttentionPool(self.embedding_size)

        # global embedding 做分类
        self.classifier = nn.Linear(self.embedding_size, config.num_classes)

    def forward(self, x):
        """
        x: [B, C_in, H, W]
        return:
            global_emb: [B, D]
            cls:        [B, num_classes]
            token_seq:  [B, K, D]
        """
        feat = self.encoder(x)                       # [B, C, H, W]

        # 压成 K 个 token，沿 W 方向分段保留顺序
        token_feat = self.token_pool(feat)          # [B, C, 1, K]
        token_feat = token_feat.squeeze(2)          # [B, C, K]
        token_feat = token_feat.transpose(1, 2)     # [B, K, C]

        token_seq = self.token_proj(token_feat)     # [B, K, D]
        token_seq = self.token_ln(token_seq + self.token_pos)

        # attention pooling 得到全局 embedding
        global_emb = self.global_pool(token_seq)    # [B, D]

        # 分类头还是只用 global_emb
        cls = self.classifier(global_emb)           # [B, num_classes]

        return global_emb, cls, token_seq
    
class ChannelDualViewNetModel(PreTrainedModel):
    """
    Stage 1 双视图版:
    - token 前半负责 sketch
    - token 后半负责 raw
    - 两个分支各自池化、各自对齐
    - fused global summary 负责分类
    """

    def __init__(self, config: EEGModelConfig):
        super().__init__(config=config)

        self.encoder = FeaturesExtractor(config=config)

        self.num_tokens = getattr(config, "num_tokens", 8)
        assert self.num_tokens % 2 == 0, "num_tokens must be even for sketch/raw split"

        self.embedding_size = config.embedding_size
        self.half_tokens = self.num_tokens // 2

        # dummy_feat = self.encoder(
        #     torch.zeros(1, config.in_channels, config.input_height, config.input_width)
        # )
        # _, feat_c, _, _ = dummy_feat.shape

        # self.token_pool = nn.AdaptiveAvgPool2d((1, self.num_tokens))
        # self.token_proj = nn.Linear(feat_c, self.embedding_size)
        self.embedding_size = config.embedding_size
        self.half_tokens = self.num_tokens // 2

        # ============================================================
        # Do NOT run dummy forward here.
        # In newer transformers/torch, from_pretrained may initialize
        # parameters on meta device. A real dummy forward will then fail
        # with: Tensor on device meta is not on the expected device cpu.
        #
        # FeaturesExtractor.final_conv outputs config.out_channels,
        # so the feature channel dimension is known statically.
        # ============================================================
        feat_c = int(config.out_channels)

        self.token_pool = nn.AdaptiveAvgPool2d((1, self.num_tokens))
        self.token_proj = nn.Linear(feat_c, self.embedding_size)
        self.token_ln = nn.LayerNorm(self.embedding_size)

        self.token_pos = nn.Parameter(
            torch.zeros(1, self.num_tokens, self.embedding_size)
        )
        nn.init.trunc_normal_(self.token_pos, std=0.02)

        # sketch 分支
        self.sketch_pool = TokenAttentionPool(self.embedding_size)
        self.sketch_proj = nn.Sequential(
            nn.Linear(self.embedding_size, self.embedding_size),
            # nn.GELU(),
            # nn.LayerNorm(self.embedding_size),
        )

        # raw 分支
        self.raw_pool = TokenAttentionPool(self.embedding_size)
        self.raw_proj = nn.Sequential(
            nn.Linear(self.embedding_size, self.embedding_size),
            # nn.GELU(),
            # nn.LayerNorm(self.embedding_size),
        )

        # fuse summary
        self.fuse_proj = nn.Sequential(
            nn.Linear(self.embedding_size * 2, self.embedding_size),
            # nn.GELU(),
            # nn.LayerNorm(self.embedding_size),
        )

        self.classifier = nn.Linear(self.embedding_size, config.num_classes)

    def forward(self, x):
        feat = self.encoder(x)                           # [B, C, H, W]

        token_feat = self.token_pool(feat)              # [B, C, 1, K]
        token_feat = token_feat.squeeze(2)              # [B, C, K]
        token_feat = token_feat.transpose(1, 2)         # [B, K, C]

        token_seq = self.token_proj(token_feat)         # [B, K, D]
        token_seq = self.token_ln(token_seq + self.token_pos)

        token_sketch = token_seq[:, :self.half_tokens, :]   # [B, K/2, D]
        token_raw = token_seq[:, self.half_tokens:, :]      # [B, K/2, D]

        g_sketch = self.sketch_pool(token_sketch)       # [B, D]
        g_raw = self.raw_pool(token_raw)                # [B, D]

        z_sketch = self.sketch_proj(g_sketch)           # [B, D]
        z_raw = self.raw_proj(g_raw)                    # [B, D]

        # g_fuse = self.fuse_proj(torch.cat([g_sketch, g_raw], dim=-1))  # [B, D]
        g_fuse = g_raw + g_sketch
        cls = self.classifier(g_fuse)

        return {
            "global_emb": g_fuse,
            "cls_logits": cls,
            "token_seq": token_seq,
            "token_sketch": token_sketch,
            "token_raw": token_raw,
            "z_sketch": z_sketch,
            "z_raw": z_raw,
        }
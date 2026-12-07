import torch
import torch.nn as nn


class FiLM(nn.Module):
    def __init__(self, cond_dim, feature_dim):
        super(FiLM, self).__init__()
        self.fc_gamma = nn.Linear(cond_dim, feature_dim)
        self.fc_beta = nn.Linear(cond_dim, feature_dim)
        # 初始化：gamma 接近 1，beta 接近 0，使初始 FiLM 接近恒等映射
        nn.init.constant_(self.fc_gamma.weight, 0)
        nn.init.constant_(self.fc_gamma.bias, 1)
        nn.init.constant_(self.fc_beta.weight, 0)
        nn.init.constant_(self.fc_beta.bias, 0)

    def forward(self, x, cond):
        gamma = self.fc_gamma(cond).unsqueeze(-1).unsqueeze(-1)
        beta = self.fc_beta(cond).unsqueeze(-1).unsqueeze(-1)
        return gamma * x + beta


class DenseLayer_Encoder(nn.Module):
    def __init__(self, input_channels, growth_rate, cond_dim):
        super(DenseLayer_Encoder, self).__init__()
        self.conv = nn.Conv2d(input_channels, growth_rate, kernel_size=3, stride=1, padding=1)
        self.film = FiLM(cond_dim, growth_rate)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.norm = nn.InstanceNorm2d(num_features=growth_rate, eps=1e-8, affine=True)

    def forward(self, x, x_add, x_cat, cond):
        out = self.conv(x)
        out = self.film(out, cond)
        out = self.lrelu(out)
        out = self.norm(out)
        return out, torch.add(x_add, out), torch.cat([x_cat, torch.add(x_add, out)], dim=1)


class DenseBlock_Encoder(nn.Module):
    def __init__(self, input_channels, num_layers, growth_rate, cond_dim):
        super(DenseBlock_Encoder, self).__init__()
        self.layers = nn.ModuleList()
        self.conv_res = nn.Conv2d(input_channels, growth_rate, kernel_size=1)
        for i in range(num_layers):
            layer = DenseLayer_Encoder(input_channels + i * growth_rate, growth_rate, cond_dim)
            self.layers.append(layer)

    def forward(self, x, cond):
        new_feature_cat = None
        x_add = self.conv_res(x)
        x_cat = x
        features_add = [x]
        features_cat = [x]
        for layer in self.layers:
            new_feature_out, new_feature_add, new_feature_cat = layer(x, x_add, x_cat, cond)
            x = new_feature_cat
            features_add.append(new_feature_out)
            for i in range(len(features_add) - 1):
                x_add = x_add + features_add[i + 1]
            features_cat.append(new_feature_add)
            x_cat = torch.cat(features_cat, dim=1)

        return new_feature_cat


class DenseLayer_Decoder(nn.Module):
    def __init__(self, input_channels, growth_rate, cond_dim):
        super(DenseLayer_Decoder, self).__init__()
        self.conv = nn.ConvTranspose2d(input_channels, growth_rate, kernel_size=3, stride=1, padding=1)
        self.film = FiLM(cond_dim, growth_rate)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.norm = nn.InstanceNorm2d(num_features=growth_rate, eps=1e-8, affine=True)

    def forward(self, x, x_add, x_cat, cond):
        out = self.conv(x)
        out = self.film(out, cond)
        out = self.lrelu(out)
        out = self.norm(out)
        return out, torch.add(x_add, out), torch.cat([x_cat, torch.add(x_add, out)], dim=1)


class DenseBlock_Decoder(nn.Module):
    def __init__(self, input_channels, num_layers, growth_rate, cond_dim):
        super(DenseBlock_Decoder, self).__init__()
        self.layers = nn.ModuleList()
        self.conv_res = nn.Conv2d(input_channels, growth_rate, kernel_size=1)
        for i in range(num_layers):
            layer = DenseLayer_Decoder(input_channels + i * growth_rate, growth_rate, cond_dim)
            self.layers.append(layer)

    def forward(self, x, cond):
        new_feature_cat = None
        x_add = self.conv_res(x)
        x_cat = x
        features_add = [x]
        features_cat = [x]
        for layer in self.layers:
            new_feature_out, new_feature_add, new_feature_cat = layer(x, x_add, x_cat, cond)
            x = new_feature_cat
            features_add.append(new_feature_out)
            for i in range(len(features_add) - 1):
                x_add = x_add + features_add[i + 1]
            features_cat.append(new_feature_add)
            x_cat = torch.cat(features_cat, dim=1)

        return new_feature_cat


class EncoderBlock(nn.Module):
    """把 DenseBlock_Encoder(x, cond) + 1x1 Conv 打包成一个 (x, cond) -> feat 的模块。"""

    def __init__(self, input_channels, num_layers, growth_rate, cond_dim):
        super(EncoderBlock, self).__init__()
        self.dense = DenseBlock_Encoder(input_channels, num_layers, growth_rate, cond_dim)
        # DenseBlock_Encoder 输出通道 = input_channels + num_layers * growth_rate
        self.proj = nn.Conv2d(input_channels + num_layers * growth_rate,
                              growth_rate, kernel_size=1)

    def forward(self, x, cond):
        return self.proj(self.dense(x, cond))


class DecoderBlock(nn.Module):
    """把 DenseBlock_Decoder(x, cond) + 1x1 Conv 打包成一个 (x, cond) -> feat 的模块。"""

    def __init__(self, input_channels, num_layers, growth_rate, cond_dim):
        super(DecoderBlock, self).__init__()
        self.dense = DenseBlock_Decoder(input_channels, num_layers, growth_rate, cond_dim)
        # DenseBlock_Decoder 输出通道 = input_channels + num_layers * growth_rate
        self.proj = nn.Conv2d(input_channels + num_layers * growth_rate,
                              growth_rate, kernel_size=1)

    def forward(self, x, cond):
        return self.proj(self.dense(x, cond))


class ReparameterizeLayer(nn.Module):
    def __init__(self, input_size, pool_size, hidden_size):
        super(ReparameterizeLayer, self).__init__()
        self.input_size = input_size
        self.pool_size = pool_size
        self.GAP = nn.AdaptiveAvgPool2d((pool_size, pool_size))
        self.GMP = nn.AdaptiveMaxPool2d((pool_size, pool_size))
        self.w1 = nn.Linear(in_features=pool_size * pool_size, out_features=1)
        self.w2 = nn.Conv2d(in_channels=input_size, out_channels=hidden_size, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        att = self.sigmoid(
            self.w1(torch.add(self.GMP(x), self.GAP(x)).reshape(x.shape[0], x.shape[1], -1)).unsqueeze(dim=3))
        return self.w2(torch.add(x * att, x))


class DRDB_C_W(nn.Module):
    def __init__(self, input_size, hidden_size, cond_dim, AE_num_layers, AE_num_blocks, pool_size, num_weights=6):
        super(DRDB_C_W, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.cond_dim = cond_dim
        self.AE_num_layers = AE_num_layers
        self.AE_num_blocks = AE_num_blocks
        self.pool_size = pool_size
        self.num_weights = num_weights

        # 第一个 encoder block：输入通道 input_size，输出 hidden_size
        self.encoder_A_1 = EncoderBlock(input_size, AE_num_layers, hidden_size, cond_dim)
        self.encoder_B_1 = EncoderBlock(input_size, AE_num_layers, hidden_size, cond_dim)

        # 后续 encoder blocks：输入输出均为 hidden_size
        self.encoder_A = nn.ModuleList([
            EncoderBlock(hidden_size, AE_num_layers, hidden_size, cond_dim)
            for _ in range(AE_num_blocks - 1)
        ])
        self.encoder_B = nn.ModuleList([
            EncoderBlock(hidden_size, AE_num_layers, hidden_size, cond_dim)
            for _ in range(AE_num_blocks - 1)
        ])

        self.Reparameterize = ReparameterizeLayer(
            input_size=hidden_size * 2,
            pool_size=pool_size,
            hidden_size=hidden_size
        )

        # 多块 decoder：每块输出 hidden_size
        self.decoder = nn.ModuleList([
            DecoderBlock(hidden_size, AE_num_layers, hidden_size, cond_dim)
            for _ in range(AE_num_blocks)
        ])

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(hidden_size, num_weights)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x_A, x_B, cond):
        enc_A = self.encoder_A_1(x_A, cond)
        enc_B = self.encoder_B_1(x_B, cond)

        for encoder_A_block, encoder_B_block in zip(self.encoder_A, self.encoder_B):
            enc_A = encoder_A_block(enc_A, cond)
            enc_B = encoder_B_block(enc_B, cond)

        simi = self.Reparameterize(torch.cat((enc_A, enc_B), dim=1))

        dec = simi
        for decoder_block in self.decoder:
            dec = decoder_block(dec, cond)

        feat = self.global_pool(dec).flatten(1)
        logits = self.fc(feat)
        weights = self.softmax(logits)
        return weights

# def count_parameters(model):
#     total = sum(p.numel() for p in model.parameters())
#     trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
#     return total, trainable
#
#
# if __name__ == '__main__':
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     torch.manual_seed(0)
#
#     # 测试用的小尺寸配置（正式训练可换成 424x624、pool_size=32/64 等）
#     B, C, H, W = 2, 3, 256, 256
#     input_size = C
#     hidden_size = 128
#     cond_dim = 2048
#     AE_num_layers = 3
#     pool_size = 128  # 建议 <= H/W；原 128 会被 AdaptivePool 放大，内存开销更大
#     num_weights = 6
#
#     x_A = torch.randn(B, C, H, W, device=device)
#     x_B = torch.randn(B, C, H, W, device=device)
#     cond = torch.randn(B, cond_dim, device=device)
#
#     print(f"Device: {device}")
#     print(f"Input: x_A={tuple(x_A.shape)}, x_B={tuple(x_B.shape)}, cond={tuple(cond.shape)}")
#
#     # 1) 不同块数下前向是否通畅 + 参数量
#     for blocks in [1, 2, 3]:
#         model = DRDB_C_W(
#             input_size=input_size,
#             hidden_size=hidden_size,
#             cond_dim=cond_dim,
#             AE_num_layers=AE_num_layers,
#             pool_size=pool_size,
#             num_weights=num_weights,
#             AE_num_blocks=blocks
#         ).to(device)
#         model.eval()
#
#         with torch.no_grad():
#             out = model(x_A, x_B, cond)
#
#         total, trainable = count_parameters(model)
#         print(f"\n[AE_num_blocks={blocks}]")
#         print(f"  output shape : {tuple(out.shape)}")
#         print(f"  output sum≈1 : {torch.allclose(out.sum(dim=-1), torch.ones(B, device=device), atol=1e-5)}")
#         print(f"  total params : {total:,} ({total / 1e6:.4f} M)")
#         print(f"  trainable    : {trainable:,} ({trainable / 1e6:.4f} M)")
#
#         assert out.shape == (B, num_weights), f"输出形状错误: {out.shape}"
#         assert torch.allclose(out.sum(dim=-1), torch.ones(B, device=device), atol=1e-5), "softmax 输出和不为 1"
#
#     # 2) 反向传播 / 梯度是否通畅
#     model = DRDB_C_W(
#         input_size=input_size,
#         hidden_size=hidden_size,
#         cond_dim=cond_dim,
#         AE_num_layers=AE_num_layers,
#         pool_size=pool_size,
#         num_weights=num_weights,
#         AE_num_blocks=2
#     ).to(device)
#     model.train()
#
#     out = model(x_A, x_B, cond)
#     # 注意：out 是 softmax 输出，sum(out) 恒为 1，对 logits 梯度为 0。
#     # 这里改用平方和，保证反向传播有非零梯度。
#     loss = out.pow(2).sum()
#     loss.backward()
#
#     no_grad_params = [name for name, p in model.named_parameters()
#                       if p.requires_grad and p.grad is None]
#     zero_grad_params = [name for name, p in model.named_parameters()
#                         if p.requires_grad and p.grad is not None and torch.count_nonzero(p.grad) == 0]
#
#     print("\n[Backward check]")
#     print(f"  loss             : {loss.item():.6f}")
#     print(f"  params without grad: {len(no_grad_params)}")
#     print(f"  params with all-zero grad: {len(zero_grad_params)}")
#     if no_grad_params:
#         print("  no grad params:", no_grad_params[:5])
#     if zero_grad_params:
#         print("  zero grad params (前5个):", zero_grad_params[:5])
#
#     assert len(no_grad_params) == 0, "存在未获得梯度的参数，反向传播不通畅"
#     assert len(zero_grad_params) == 0, "存在梯度全为 0 的参数（检查初始化/FiLM 条件输入）"
#
#     print("\nAll checks passed.")

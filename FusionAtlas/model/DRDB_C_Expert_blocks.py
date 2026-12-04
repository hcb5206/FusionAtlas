import torch
import torch.nn as nn


class DenseLayer_Encoder(nn.Module):
    def __init__(self, input_channels, growth_rate):
        super(DenseLayer_Encoder, self).__init__()
        self.DenseLayer = nn.Sequential(
            nn.Conv2d(input_channels, growth_rate, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.InstanceNorm2d(num_features=growth_rate, eps=1e-8, affine=True),
        )

    def forward(self, x, x_add, x_cat):
        out = self.DenseLayer(x)
        return out, torch.add(x_add, out), torch.cat([x_cat, torch.add(x_add, out)], dim=1)


class DenseBlock_Encoder(nn.Module):
    def __init__(self, input_channels, num_layers, growth_rate):
        super(DenseBlock_Encoder, self).__init__()
        self.layers = nn.ModuleList()
        self.conv_res = nn.Conv2d(input_channels, growth_rate, kernel_size=1)
        for i in range(num_layers):
            layer = DenseLayer_Encoder(input_channels + i * growth_rate, growth_rate)
            self.layers.append(layer)

    def forward(self, x):
        new_feature_cat = None
        x_add = self.conv_res(x)
        x_cat = x
        features_add = [x]
        features_cat = [x]

        for layer in self.layers:
            new_feature_out, new_feature_add, new_feature_cat = layer(x, x_add, x_cat)
            x = new_feature_cat
            features_add.append(new_feature_out)
            for i in range(len(features_add) - 1):
                x_add = x_add + features_add[i + 1]
            features_cat.append(new_feature_add)
            x_cat = torch.cat(features_cat, dim=1)

        return new_feature_cat


class FiLM(nn.Module):
    def __init__(self, cond_dim, feature_dim):
        super(FiLM, self).__init__()
        self.fc_gamma = nn.Linear(cond_dim, feature_dim)
        self.fc_beta = nn.Linear(cond_dim, feature_dim)

        nn.init.normal_(self.fc_gamma.weight, mean=0, std=0.01)
        nn.init.constant_(self.fc_gamma.bias, 1)
        nn.init.constant_(self.fc_beta.weight, 0)
        nn.init.constant_(self.fc_beta.bias, 0)

    def forward(self, x, cond):
        gamma = self.fc_gamma(cond).unsqueeze(-1).unsqueeze(-1)
        beta = self.fc_beta(cond).unsqueeze(-1).unsqueeze(-1)
        return gamma * x + beta


class DenseLayer_Decoder(nn.Module):
    def __init__(self, input_channels, growth_rate, cond_dim):
        super(DenseLayer_Decoder, self).__init__()
        self.conv = nn.ConvTranspose2d(input_channels, growth_rate, kernel_size=3, stride=1, padding=1)
        self.film = FiLM(cond_dim=cond_dim, feature_dim=growth_rate)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.norm = nn.InstanceNorm2d(num_features=growth_rate, eps=1e-8, affine=True)

    def forward(self, x, x_add, x_cat, cond):
        out = self.conv(x)
        out = self.film(out, cond)
        out = self.lrelu(out)
        out = self.norm(out)
        return (out, torch.add(x_add, out), torch.cat([x_cat, torch.add(x_add, out)], dim=1))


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
            self.w1(
                torch.add(self.GMP(x), self.GAP(x)).reshape(x.shape[0], x.shape[1], -1)
            ).unsqueeze(dim=3)
        )
        return self.w2(torch.add(x * att, x))


class FrozenTeacherExpert(nn.Module):
    def __init__(self, input_size, hidden_size, AE_num_layers, pool_size):
        super(FrozenTeacherExpert, self).__init__()
        self.encoder_A = DenseBlock_Encoder(
            input_channels=input_size,
            num_layers=AE_num_layers,
            growth_rate=hidden_size
        )
        self.encoder_B = DenseBlock_Encoder(
            input_channels=input_size,
            num_layers=AE_num_layers,
            growth_rate=hidden_size
        )
        self.Reparameterize = ReparameterizeLayer(
            input_size=(input_size + AE_num_layers * hidden_size) * 2,
            pool_size=pool_size,
            hidden_size=hidden_size
        )

    def forward(self, x_A, x_B):
        feat_A = self.encoder_A(x_A)
        feat_B = self.encoder_B(x_B)
        feat = self.Reparameterize(torch.cat((feat_A, feat_B), dim=1))
        return feat


class GCFN(nn.Module):
    def __init__(
            self,
            input_size,
            hidden_size,
            AE_num_layers,
            pool_size,
            num_tasks=6,
            decoder_num_blocks=1,
            train_teachers=False,
    ):
        super(GCFN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.AE_num_layers = AE_num_layers
        self.pool_size = pool_size
        self.num_tasks = num_tasks
        self.decoder_num_blocks = decoder_num_blocks
        self.train_teachers = train_teachers

        assert decoder_num_blocks >= 1, "decoder_num_blocks 必须 >= 1"

        self.experts = nn.ModuleList([
            FrozenTeacherExpert(
                input_size=3,
                hidden_size=64,
                AE_num_layers=4,
                pool_size=64
            )
            for _ in range(num_tasks)
        ])
        decoder_input_channels = 64 * num_tasks

        self.decoder = nn.ModuleList()

        self.decoder.append(
            nn.ModuleList([
                DenseBlock_Decoder(
                    input_channels=decoder_input_channels,
                    num_layers=AE_num_layers,
                    growth_rate=hidden_size,
                    cond_dim=num_tasks
                ),
                nn.Conv2d(
                    in_channels=decoder_input_channels + AE_num_layers * hidden_size,
                    out_channels=hidden_size,
                    kernel_size=1
                )
            ])
        )

        for _ in range(decoder_num_blocks - 1):
            self.decoder.append(
                nn.ModuleList([
                    DenseBlock_Decoder(
                        input_channels=hidden_size,
                        num_layers=AE_num_layers,
                        growth_rate=hidden_size,
                        cond_dim=num_tasks
                    ),
                    nn.Conv2d(
                        in_channels=hidden_size + AE_num_layers * hidden_size,
                        out_channels=hidden_size,
                        kernel_size=1
                    )
                ])
            )

        self.output = nn.Conv2d(
            in_channels=hidden_size,
            out_channels=input_size,
            kernel_size=1
        )

    def forward(self, x_A, x_B, cond):
        weighted_features = []
        for k, expert in enumerate(self.experts):
            if self.train_teachers:
                feat_k = expert(x_A, x_B)
            else:
                with torch.no_grad():
                    feat_k = expert(x_A, x_B)
            weight_k = cond[:, k].view(-1, 1, 1, 1)
            feat_k = feat_k * weight_k
            weighted_features.append(feat_k)

        fusion_feature = torch.cat(weighted_features, dim=1)

        out = fusion_feature
        for decoder_block in self.decoder:
            dense = decoder_block[0]
            proj = decoder_block[1]
            out = dense(out, cond)
            out = proj(out)

        out = self.output(out)
        return out

# if __name__ == '__main__':
#     device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
#     print(f"Using device: {device}")
#
#     input_size = 3
#     hidden_size = 128
#     AE_num_layers = 3
#     decoder_num_blocks = 2
#     pool_size = 128
#     num_tasks = 6
#
#     # 实例化模型
#     model = GCFN(
#         input_size=input_size,
#         hidden_size=hidden_size,
#         AE_num_layers=AE_num_layers,
#         decoder_num_blocks=decoder_num_blocks,
#         pool_size=pool_size,
#         num_tasks=num_tasks
#     ).to(device)
#
#     # 打印模型结构
#     print(model)
#
#     # 统计参数量
#     total_params = sum(p.numel() for p in model.parameters())
#     trainable_params = sum(
#         p.numel()
#         for p in model.parameters()
#         if p.requires_grad
#     )
#     print(f"Total parameters: {total_params:,}")
#     print(f"Trainable parameters: {trainable_params:,}")
#
#     # 构造输入
#     B, C, H, W = 2, 3, 256, 256
#     x_A = torch.randn(B, C, H, W).to(device)
#     x_B = torch.randn(B, C, H, W).to(device)
#
#     # 随机构造控制权重
#     cond = torch.rand(B, num_tasks).to(device)
#     # 如果实际训练中的 cond 保证和为 1，
#     # 测试时也可以进行归一化：
#     # cond = cond / cond.sum(dim=1, keepdim=True)
#
#     # 前向传播
#     with torch.no_grad():
#         out = model(x_A, x_B, cond)
#
#     # 打印输入输出维度
#     print(f"x_A shape: {x_A.shape}")
#     print(f"x_B shape: {x_B.shape}")
#     print(f"cond shape: {cond.shape}")
#     print(f"out shape: {out.shape}")
#
#     # 验证输出维度是否与输入一致
#     assert out.shape == x_A.shape, f"Output shape {out.shape} != input shape {x_A.shape}"
#     print("Output shape matches input shape (x_A).")

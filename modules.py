import torch
import torch.nn as nn
import torch.nn.init as init
import e3nn.o3 as o3


class invencoder_in(nn.Module):
    def __init__(self, in_channels, out_channels, equ_inputchannel, equ_channels, L_in, L_out, shalldow=True, init_wigner=False, radius=0.1):
        super(invencoder_in, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.equ_channels = equ_channels
        self.basis = (L_out + 1) ** 2
        self.min_basis = (min(L_in, L_out) + 1) ** 2
        self.L_in = L_in
        self.L_out = L_out
        self.shalldow = shalldow
        self.init_wigner = init_wigner

        self.mid_channels = max(8, out_channels // 8)

        self.norm = nn.LayerNorm(self.mid_channels)
        self.act = nn.LeakyReLU(0.1)

        self.inv_fc1 = nn.Linear(in_channels, self.mid_channels)
        self.inv_fc2 = nn.Linear(in_channels, self.mid_channels)
        self.equ_fc1 = nn.Linear(equ_inputchannel, self.mid_channels, bias=False)
        self.equ_fc2 = nn.Linear(equ_inputchannel, self.mid_channels, bias=False)

        self.fc_vec = nn.Linear(1, self.mid_channels, bias=False)
        self.inv_fc_1 = nn.Linear(self.mid_channels, out_channels, bias=False)

        self.gate = Gate_3j(L_in, self.mid_channels)

    def forward(self, feats, equ, points, neighbors):

        feats1 = self.inv_fc1(feats)
        feats2 = self.inv_fc2(feats)
        equ_new1 = self.equ_fc1(equ)
        equ_new2 = self.equ_fc2(equ)

        t_equ = equ_new1[neighbors[0, :]]
        s_equ = equ_new2[neighbors[1, :]]
        t_feats = feats1[neighbors[0, :]]
        s_feats = feats2[neighbors[1, :]]

        ori_vec = points[neighbors[0, :]] - points[neighbors[1, :]]
        ori_vec = ori_vec.unsqueeze(-1)
        vec = self.fc_vec(ori_vec)
        equ_l1 = s_equ[:, 1:4, :] + vec
        tmp_equ_l0 = (equ_l1 * (t_equ[:, 1:4, :] + vec)).sum(1)
        equ_l0 = self.act(self.norm(tmp_equ_l0 + s_equ[:, 0, :] + t_equ[:, 0, :]))
        equ_message = torch.cat([equ_l0.unsqueeze(1), equ_l1], dim=1)
        # if self.L_out == 2:
        #     print(tmp_equ_l0.shape)
        #     print(s_equ.shape)
        #     assert(0)
        #     equ_l2 = s_equ[:, 4:, :] * tmp_equ_l0
        #     equ_message = torch.cat([equ_l0.unsqueeze(1), equ_l1, equ_l2], dim=1)
        equ_l0 = equ_message[:, 0, :]

        inv_message = self.inv_fc_1((s_feats + t_feats + equ_l0))
        inv_message = self.act(inv_message)

        equ_message = self.gate(equ_message)
        return inv_message, equ_message


class invencoder_out(nn.Module):
    def __init__(self, in_channels, out_channels, equ_inputchannel, equ_channels, L_in, L_out, shalldow=True, init_wigner=False, radius=0.1):
        super(invencoder_out, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.equ_channels = equ_channels
        self.basis = (L_out + 1) ** 2
        self.min_basis = (min(L_in, L_out) + 1) ** 2
        self.L_in = L_in
        self.L_out = L_out
        self.shalldow = shalldow
        self.init_wigner = init_wigner
        self.act = nn.LeakyReLU(0.1)

        self.mid_channels = max(8, out_channels // 8)

        self.inv_fc1 = nn.Linear(in_channels, self.mid_channels)
        self.inv_fc2 = nn.Linear(in_channels, self.mid_channels)
        self.equ_fc1 = nn.Linear(equ_inputchannel, self.mid_channels, bias=False)
        self.equ_fc2 = nn.Linear(equ_inputchannel, self.mid_channels, bias=False)
        self.fc_vec = nn.Linear(1, self.mid_channels, bias=False)

        self.cg1 = e3nn_tp(L_in, L_in, L_out)

        self.inv_fc_1 = nn.Linear(self.mid_channels, out_channels, bias=False)
        self.gate = Gate_3j(L_out, self.mid_channels)

    def forward(self, feats, equ, points, neighbors):

        feats1 = self.inv_fc1(feats)
        feats2 = self.inv_fc2(feats)
        equ_new1 = self.equ_fc1(equ)
        equ_new2 = self.equ_fc2(equ)

        t_equ = equ_new1[neighbors[0, :]]
        s_equ = equ_new2[neighbors[1, :]]
        t_feats = feats1[neighbors[0, :]]
        s_feats = feats2[neighbors[1, :]]

        ori_vec = points[neighbors[0, :]] - points[neighbors[1, :]]
        ori_vec = ori_vec.unsqueeze(-1)
        vec = self.fc_vec(ori_vec)
        s_equ[:, 1:4, :] += vec
        t_equ[:, 1:4, :] += vec
        equ_message = self.cg1(s_equ, t_equ)

        equ_l0 = equ_message[:, 0, :]
        inv_message = self.act(self.inv_fc_1(s_feats + t_feats + equ_l0))

        equ_message = self.gate(equ_message)
        return inv_message, equ_message


class e3nn_tp(nn.Module):
    def __init__(self, L_in1, L_in2=None, L_out=None):
        super(e3nn_tp, self).__init__()
        irreps_in1 = o3.Irreps.spherical_harmonics(L_in1, p=1)
        if L_in2 is not None:
            irreps_in2 = o3.Irreps.spherical_harmonics(L_in2, p=1)
        else:
            irreps_in2 = o3.Irreps("1e")
        if L_out is not None:
            irreps_out = o3.Irreps.spherical_harmonics(L_out, p=1)
        else:
            irreps_out = o3.Irreps.spherical_harmonics(L_in1, p=1)

        self.tp = o3.FullyConnectedTensorProduct(irreps_in1, irreps_in2, irreps_out)

    def forward(self, x1, x2):
        N, L, C = x1.shape
        # print(x1.shape)
        x1 = x1.transpose(1, 2).contiguous()
        x2 = x2.transpose(1, 2).contiguous()
        # print(x1.shape)
        x1 = x1.view(N * C, -1)
        x2 = x2.view(N * C, -1)
        out = self.tp(x1, x2)

        out = out.view(N, C, -1)
        out = out.transpose(1, 2).contiguous()
        return out


class Gate_3j(nn.Module):
    def __init__(self, lmax, channel):
        super(Gate_3j, self).__init__()
        self.lmax = lmax
        self.channel = channel
        self.line = nn.Linear(channel, channel * (lmax + 1), bias=False)
        self.silu = nn.SiLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):  # x[L, C]
        # L = (lmax+1)**2 and C = channel
        assert(x.shape[1] == (self.lmax + 1)**2)
        after_line = self.line(x[:, 0, :])
        type0 = after_line[:, :self.channel]
        mult = self.sigmoid(after_line[:, self.channel:]).unsqueeze(1)
        y = torch.zeros_like(x)
        y[:, 0, :] += self.silu(type0)
        for i in range(1, self.lmax + 1):
            y[:, i**2:(i + 1)**2, :] += x[:, i**2:(i + 1)**2, :] * mult[:, :, (i - 1) * self.channel: i * self.channel]
        return y


class invencoder(nn.Module):
    '''
    This class ignores self._cg_1 and employ e3nn to implement self.cg_2
    '''

    def __init__(self, in_channels, out_channels, equ_inputchannel, equ_channels, L_in, L_out, shalldow=False, init_wigner=False, radius=0.1):
        super(invencoder, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.equ_channels = equ_channels
        self.basis = (L_out + 1) ** 2
        self.min_basis = (min(L_in, L_out) + 1) ** 2
        self.L_in = L_in
        self.L_out = L_out
        self.shalldow = shalldow
        self.init_wigner = init_wigner

        self.inv_norm1 = nn.LayerNorm(in_channels)
        self.equ_norm1 = EquivariantLayerNormV2_channel(L_in, equ_inputchannel)

        self.mid_channels = max(8, out_channels // 8)

        # self.block1 = invencoder_in(in_channels, out_channels, equ_inputchannel, equ_channels, L_in, L_out)
        if shalldow:
            self.block2 = invencoder_in(in_channels, out_channels, equ_inputchannel, equ_channels, L_in, L_out)
        else:
            self.block2 = invencoder_out(in_channels, out_channels, equ_inputchannel, equ_channels, L_in, L_out)

        if L_out <= 1:
            if equ_inputchannel == equ_channels:
                self.shortcut2 = nn.Identity()
            else:
                self.shortcut2 = nn.Linear(equ_inputchannel, equ_channels, bias=False)
            self.equ_shortcut = True
        else:
            self.equ_shortcut = False

        self.ffn_equ = nn.Sequential(EquivariantLayerNormV2_channel(L_out, equ_channels),
                                     nn.Linear(equ_channels, equ_channels // 2, bias=False),
                                     Gate_3j(L_out, equ_channels // 2),
                                     nn.Linear(equ_channels // 2, equ_channels, bias=False))

        self.equ_fc_1 = nn.Linear(self.mid_channels, equ_channels, bias=False)

        self.sigmoid = nn.Sigmoid()

        self.act = nn.SiLU()

        if in_channels == out_channels:
            self.shortcut1 = nn.Identity()
        else:
            self.shortcut1 = nn.Linear(in_channels, out_channels, bias=False)

        self.ffn_inv = nn.Sequential(nn.LayerNorm(out_channels),
                                     # GroupNorm(32, out_channels),
                                     nn.Linear(out_channels, self.mid_channels // 2, bias=False),
                                     nn.ReLU(),
                                     nn.Linear(self.mid_channels // 2, out_channels, bias=False))

        self.initialize_parameters()

    def initialize_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # 初始化线性层的权重
                init.xavier_normal_(module.weight)
                if module.bias is not None:
                    init.constant_(module.bias, 0.0)
            elif isinstance(module, nn.LayerNorm):
                # 初始化 LayerNorm 的权重和偏置
                init.constant_(module.weight, 1.0)
                if module.bias is not None:
                    init.constant_(module.bias, 0.0)

    def forward(self, feats, equ, points, neighbors, cutoff=None, subsampling=None, print_time=False):
        N = feats.shape[0]

        feats = self.inv_norm1(feats)
        equ = self.equ_norm1(equ)

        neighbor_num = torch.ones(neighbors.size(-1), device=neighbors.device)
        neighbors_new = torch.ones(
            N,
            1,
            dtype=neighbor_num.dtype,
            device=neighbor_num.device,
        )
        neighbors_new.index_add_(0, neighbors[1, :], neighbor_num)
        inv_new = torch.zeros(
            N,
            self.out_channels,
            dtype=feats.dtype,
            device=feats.device,
        )

        equ_new = torch.zeros(
            N,
            self.basis,
            self.mid_channels,
            dtype=feats.dtype,
            device=feats.device,
        )

        # # for i in range(len(cutoff)):
        # inv_message, equ_message = self.block1(feats, equ, points, cutoff[0])
        # inv_new.index_add_(0, cutoff[0][1, :], inv_message.to(inv_new.dtype))
        # # if self.L_out > 1:
        # equ_new[:, 0: self.min_basis, :].index_add_(0, cutoff[0][1, :], equ_message.to(inv_new.dtype))

        # inv_message, equ_message = self.block2(feats, equ, points, cutoff[1])
        # inv_new.index_add_(0, cutoff[1][1, :], inv_message.to(inv_new.dtype))
        # equ_new.index_add_(0, cutoff[1][1, :], equ_message.to(inv_new.dtype))

        inv_message, equ_message = self.block2(feats, equ, points, neighbors)
        inv_new.index_add_(0, neighbors[1, :], inv_message.to(inv_new.dtype))
        equ_new.index_add_(0, neighbors[1, :], equ_message.to(inv_new.dtype))
        # print(equ_message.shape)

        inv_new = inv_new + self.shortcut1(feats)
        inv_new = inv_new / neighbors_new

        equ_new = self.equ_fc_1(equ_new)
        if self.equ_shortcut:
            # print(equ.shape)
            # print(equ_new.shape)
            equ_new += self.shortcut2(equ[:, :4, :])
        equ_new = equ_new / neighbors_new.unsqueeze(-1)

        if subsampling is not None:
            inv_new = inv_new[subsampling]
            equ_new = equ_new[subsampling]
        inv_new = self.ffn_inv(inv_new) + inv_new
        equ_new = self.ffn_equ(equ_new) + equ_new

        return inv_new, equ_new


class EquivariantLayerNormV2_channel(nn.Module):

    def __init__(self, lmax, channel, eps=1e-5, affine=True, normalization='component'):
        super().__init__()

        self.lmax = lmax
        # self.irreps = Irreps(irreps)
        self.eps = eps
        self.affine = affine
        self.channel = channel

        # num_scalar = sum(mul for mul, ir in self.irreps if ir.l == 0 and ir.p == 1)
        # num_features = self.irreps.num_irreps

        if affine:
            self.affine_weight = nn.Parameter(torch.ones(self.lmax + 1, self.channel))
            self.affine_bias = nn.Parameter(torch.zeros(self.channel))
        else:
            self.register_parameter('affine_weight', None)
            self.register_parameter('affine_bias', None)

        assert normalization in ['norm', 'component'], "normalization needs to be 'norm' or 'component'"
        self.normalization = normalization

    # def __repr__(self):
    #     return f"{self.__class__.__name__}({self.irreps}, eps={self.eps})"

    @torch.cuda.amp.autocast(enabled=False)
    def forward(self, node_input, **kwargs):
        # batch, *size, dim = node_input.shape  # TODO: deal with batch
        # node_input = node_input.reshape(batch, -1, dim)  # [batch, sample, stacked features]
        # node_input has shape [batch * nodes, dim], but with variable nr of nodes.
        # the node_input batch slices this into separate graphs

        fields = []

        for i in range(self.lmax + 1):
            field = node_input[:, i**2:i**2 + 2 * i + 1, :]
            d = 2 * i + 1
            if i == 0:
                field_mean = torch.mean(field, dim=2, keepdim=True)
                # Subtract the mean
                field = field - field_mean
            if self.normalization == 'norm':
                field_norm = field.pow(2).sum(1)  # [batch * sample, mul]
            elif self.normalization == 'component':
                field_norm = field.pow(2).mean(1)  # [batch * sample, mul]
            else:
                raise ValueError("Invalid normalization option {}".format(self.normalization))
            field_norm = torch.mean(field_norm, dim=1, keepdim=True)

            # Then apply the rescaling (divide by the sqrt of the squared_norm, i.e., divide by the norm
            field_norm = (field_norm + self.eps).pow(-0.5)  # [batch, mul]

            if self.affine:
                weight = self.affine_weight[None, i]  # [batch, mul]
                # iw += mul
                field_norm = field_norm * weight  # [batch, mul]

            field = field * field_norm.reshape(-1, 1, self.channel)  # [batch * sample, mul, repr]

            if self.affine and d == 1:  # scalars
                bias = self.affine_bias  # [batch, mul]
                # ib += mul
                field += bias.reshape(1, self.channel)  # [batch * sample, mul, repr]

            # Save the result, to be stacked later with the rest
            fields.append(field.reshape(-1, d, self.channel))  # [batch * sample, mul * repr]

        output = torch.cat(fields, dim=1)  # [batch * sample, stacked features]

        return output


if __name__ == '__main__':
    print("haha")

    e_c = 4
    init_dim = 16
    encoder1_1 = invencoder(1, init_dim, e_c, e_c, 1, 1)

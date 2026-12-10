import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


vgg_cfg = {
    "VGG5": [64, "A", 128, 128, "A"],
    "VGG16": [64, 64, "A", 128, 128, "A", 256, 256, 256, "A", 512, 512, 512, "A", 512, 512, 512],
}


class PoissonGenerator(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input):
        out = torch.mul(torch.le(torch.rand_like(input), torch.abs(input) * 1.0).float(), torch.sign(input))
        return out


class LinearSpike(torch.autograd.Function):
    gamma = 0.3

    @staticmethod
    def forward(ctx, input, last_spike):
        del last_spike
        ctx.save_for_backward(input)
        out = torch.zeros_like(input)
        out[input > 0] = 1.0
        return out

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad = LinearSpike.gamma * F.threshold(1.0 - torch.abs(input), 0, 0)
        return grad * grad_input, None


class ANN_VGG_EXT(nn.Module):
    def __init__(self, vgg_name="VGG16", labels=10, dataset="CIFAR10", kernel_size=3, dropout=0.2):
        super().__init__()
        self.type = "ANN"
        self.vgg_name = vgg_name
        self.dataset = dataset
        self.kernel_size = kernel_size
        self.dropout = dropout
        self.features = self._make_layers(vgg_cfg[vgg_name])
        if vgg_name == "VGG5":
            first_fc = 512 * 4 * 4
        else:
            first_fc = 512 * 2 * 2
        self.classifier = nn.Sequential(
            nn.Linear(first_fc, 4096, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, labels, bias=False),
        )
        self._init_weights()

    def _make_layers(self, cfg):
        layers = []
        in_channels = 3
        for x in cfg:
            if x == "A":
                layers.pop()
                layers += [nn.AvgPool2d(kernel_size=2, stride=2)]
            else:
                layers += [
                    nn.Conv2d(
                        in_channels,
                        x,
                        kernel_size=self.kernel_size,
                        padding=(self.kernel_size - 1) // 2,
                        stride=1,
                        bias=False,
                    ),
                    nn.ReLU(inplace=True),
                    nn.Dropout(self.dropout),
                ]
                in_channels = x
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.features(x)
        out = out.view(out.size(0), -1)
        out = self.classifier(out)
        return out


class SNN_VGG_EXT(nn.Module):
    def __init__(self, vgg_name="VGG16", labels=10, timesteps=100, leak=1.0, default_threshold=1.0, dropout=0.2):
        super().__init__()
        self.type = "SNN"
        self.vgg_name = vgg_name
        self.timesteps = timesteps
        self.leak = torch.tensor(leak)
        self.dropout = dropout
        self.act_func = LinearSpike.apply
        self.input_layer = PoissonGenerator()
        self.threshold = {}
        self.mem = {}
        self.mask = {}
        self.spike = {}
        self.layer_spike_sums = {}
        self.features, self.classifier = ANN_VGG_EXT(vgg_name=vgg_name, labels=labels, dropout=dropout).features, ANN_VGG_EXT(vgg_name=vgg_name, labels=labels, dropout=dropout).classifier
        for l in range(len(self.features)):
            if isinstance(self.features[l], nn.Conv2d):
                self.threshold[l] = torch.tensor(default_threshold)
        prev = len(self.features)
        for l in range(len(self.classifier) - 1):
            if isinstance(self.classifier[l], nn.Linear):
                self.threshold[prev + l] = torch.tensor(default_threshold)

    def threshold_update(self, scaling_factor=1.0, thresholds=[]):
        dev = next(self.parameters()).device
        for pos in range(len(self.features)):
            if isinstance(self.features[pos], nn.Conv2d) and thresholds:
                self.threshold[pos] = torch.tensor(float(thresholds.pop(0)) * scaling_factor, device=dev)
        prev = len(self.features)
        for pos in range(len(self.classifier) - 1):
            if isinstance(self.classifier[pos], nn.Linear) and thresholds:
                self.threshold[prev + pos] = torch.tensor(float(thresholds.pop(0)) * scaling_factor, device=dev)

    def neuron_init(self, x):
        device = x.device
        bsz = x.size(0)
        w, h = x.size(2), x.size(3)
        self.mem, self.mask, self.spike = {}, {}, {}
        self.layer_spike_sums = {}
        for l in range(len(self.features)):
            if isinstance(self.features[l], nn.Conv2d):
                self.mem[l] = torch.zeros(bsz, self.features[l].out_channels, w, h, device=device)
                self.layer_spike_sums["features_{}".format(l)] = 0.0
            elif isinstance(self.features[l], nn.Dropout):
                self.mask[l] = self.features[l](torch.ones(self.mem[l - 2].shape, device=device))
            elif isinstance(self.features[l], nn.AvgPool2d):
                w //= self.features[l].kernel_size
                h //= self.features[l].kernel_size
        prev = len(self.features)
        for l in range(len(self.classifier)):
            if isinstance(self.classifier[l], nn.Linear):
                self.mem[prev + l] = torch.zeros(bsz, self.classifier[l].out_features, device=device)
                if l != len(self.classifier) - 1:
                    self.layer_spike_sums["classifier_{}".format(prev + l)] = 0.0
            elif isinstance(self.classifier[l], nn.Dropout):
                self.mask[prev + l] = self.classifier[l](torch.ones(self.mem[prev + l - 2].shape, device=device))
        self.spike = copy.deepcopy(self.mem)
        for _, values in self.spike.items():
            values.fill_(-1000)

    def forward(self, x):
        self.neuron_init(x)
        leak = self.leak.to(x.device) if isinstance(self.leak, torch.Tensor) else torch.tensor(self.leak, device=x.device)
        for t in range(self.timesteps):
            out_prev = self.input_layer(x)
            for l in range(len(self.features)):
                if isinstance(self.features[l], nn.Conv2d):
                    mem_thr = (self.mem[l] / self.threshold[l].to(x.device)) - 1.0
                    out = self.act_func(mem_thr, (t - 1 - self.spike[l]))
                    rst = self.threshold[l].to(x.device) * (mem_thr > 0).float()
                    self.spike[l] = self.spike[l].masked_fill(out.bool(), t - 1)
                    self.mem[l] = leak * self.mem[l] + self.features[l](out_prev) - rst
                    out_prev = out.clone()
                    self.layer_spike_sums["features_{}".format(l)] += float(out.sum().item())
                elif isinstance(self.features[l], nn.AvgPool2d):
                    out_prev = self.features[l](out_prev)
                elif isinstance(self.features[l], nn.Dropout):
                    out_prev = out_prev * self.mask[l]
            out_prev = out_prev.reshape(out_prev.size(0), -1)
            prev = len(self.features)
            for l in range(len(self.classifier) - 1):
                if isinstance(self.classifier[l], nn.Linear):
                    mem_thr = (self.mem[prev + l] / self.threshold[prev + l].to(x.device)) - 1.0
                    out = self.act_func(mem_thr, (t - 1 - self.spike[prev + l]))
                    rst = self.threshold[prev + l].to(x.device) * (mem_thr > 0).float()
                    self.spike[prev + l] = self.spike[prev + l].masked_fill(out.bool(), t - 1)
                    self.mem[prev + l] = leak * self.mem[prev + l] + self.classifier[l](out_prev) - rst
                    out_prev = out.clone()
                    self.layer_spike_sums["classifier_{}".format(prev + l)] += float(out.sum().item())
                elif isinstance(self.classifier[l], nn.Dropout):
                    out_prev = out_prev * self.mask[prev + l]
            self.mem[prev + l + 1] = self.mem[prev + l + 1] + self.classifier[l + 1](out_prev)
        return self.mem[prev + l + 1]


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride, dropout):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False),
        )
        self.identity = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.identity = nn.Sequential(nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False))

    def forward(self, x):
        out = self.residual(x) + self.identity(x)
        out = F.relu(out)
        return out


class ANN_RESNET20(nn.Module):
    def __init__(self, labels=10, dropout=0.2):
        super().__init__()
        self.type = "ANN"
        self.in_planes = 64
        self.pre_process = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
        )
        self.layer1 = self._make_layer(BasicBlock, 64, 2, stride=1, dropout=dropout)
        self.layer2 = self._make_layer(BasicBlock, 128, 2, stride=2, dropout=dropout)
        self.layer3 = self._make_layer(BasicBlock, 256, 2, stride=2, dropout=dropout)
        self.layer4 = self._make_layer(BasicBlock, 512, 2, stride=2, dropout=dropout)
        self.classifier = nn.Linear(512 * 2 * 2, labels, bias=False)

    def _make_layer(self, block, planes, num_blocks, stride, dropout):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s, dropout))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.pre_process(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = out.view(x.size(0), -1)
        out = self.classifier(out)
        return out


class SNN_RESNET20_EXT(nn.Module):
    def __init__(self, labels=10, timesteps=100, leak=1.0, default_threshold=1.0, dropout=0.2):
        super().__init__()
        self.type = "SNN"
        self.timesteps = timesteps
        self.leak = torch.tensor(leak)
        self.act_func = LinearSpike.apply
        self.input_layer = PoissonGenerator()
        self.threshold = {}
        self.mem = {}
        self.mask = {}
        self.spike = {}
        self.layer_spike_sums = {}

        self.pre_process = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(),
            nn.AvgPool2d(2),
        )
        self.layer1 = self._make_layer(64, 64, 2, stride=1, dropout=dropout)
        self.layer2 = self._make_layer(64, 128, 2, stride=2, dropout=dropout)
        self.layer3 = self._make_layer(128, 256, 2, stride=2, dropout=dropout)
        self.layer4 = self._make_layer(256, 512, 2, stride=2, dropout=dropout)
        self.classifier = nn.Linear(512 * 2 * 2, labels, bias=False)
        self.blocks = [self.layer1, self.layer2, self.layer3, self.layer4]

        self._init_thresholds(default_threshold)

    def _make_layer(self, in_planes, planes, num_blocks, stride, dropout):
        blocks = []
        for i in range(num_blocks):
            s = stride if i == 0 else 1
            blocks.append(
                {
                    "conv1": nn.Conv2d(in_planes, planes, 3, s, 1, bias=False),
                    "drop1": nn.Dropout(dropout),
                    "conv2": nn.Conv2d(planes, planes, 3, 1, 1, bias=False),
                    "id": nn.Conv2d(in_planes, planes, 1, s, bias=False) if (s != 1 or in_planes != planes) else None,
                }
            )
            in_planes = planes
        wrapped = nn.ModuleList()
        for b in blocks:
            wrapped.append(nn.ModuleDict({"conv1": b["conv1"], "drop1": b["drop1"], "conv2": b["conv2"], "id": b["id"] if b["id"] else nn.Identity()}))
        return wrapped

    def _init_thresholds(self, default_threshold):
        pos = 0
        for l in range(len(self.pre_process)):
            if isinstance(self.pre_process[l], nn.Conv2d):
                self.threshold[pos] = torch.tensor(default_threshold)
                pos += 1
        for layer in self.blocks:
            for blk in layer:
                self.threshold[pos] = torch.tensor(default_threshold)
                pos += 1
                self.threshold[pos] = torch.tensor(default_threshold)
                pos += 1

    def threshold_update(self, scaling_factor=1.0, thresholds=[]):
        dev = next(self.parameters()).device
        for k in sorted(self.threshold.keys()):
            if thresholds:
                self.threshold[k] = torch.tensor(float(thresholds.pop(0)) * scaling_factor, device=dev)

    def neuron_init(self, x):
        device = x.device
        bsz = x.size(0)
        width = x.size(2)
        height = x.size(3)
        self.mem, self.spike = {}, {}
        self.layer_spike_sums = {}
        pos = 0
        for l in range(len(self.pre_process)):
            if isinstance(self.pre_process[l], nn.Conv2d):
                self.mem[pos] = torch.zeros(bsz, self.pre_process[l].out_channels, width, height, device=device)
                self.layer_spike_sums["pre_{}".format(pos)] = 0.0
                pos += 1
            elif isinstance(self.pre_process[l], nn.AvgPool2d):
                width //= 2
                height //= 2

        for li, layer in enumerate(self.blocks):
            for bi, blk in enumerate(layer):
                # First block of layer2/3/4 uses stride=2; conv outputs are spatially downsampled.
                if bi == 0 and blk["conv1"].stride[0] == 2:
                    width //= 2
                    height //= 2
                c1 = blk["conv1"].out_channels
                self.mem[pos] = torch.zeros(bsz, c1, width, height, device=device)
                self.layer_spike_sums["b{}_{}_c1".format(li + 1, bi)] = 0.0
                pos += 1
                c2 = blk["conv2"].out_channels
                self.mem[pos] = torch.zeros(bsz, c2, width, height, device=device)
                self.layer_spike_sums["b{}_{}_c2".format(li + 1, bi)] = 0.0
                pos += 1
        self.mem[pos] = torch.zeros(bsz, self.classifier.out_features, device=device)
        self.final_pos = pos
        self.spike = copy.deepcopy(self.mem)
        for k in self.spike:
            self.spike[k].fill_(-1000)

    def forward(self, x):
        self.neuron_init(x)
        dev = x.device
        leak = self.leak.to(dev) if isinstance(self.leak, torch.Tensor) else torch.tensor(self.leak, device=dev)
        for t in range(self.timesteps):
            out_prev = self.input_layer(x)
            pos = 0
            for l in range(len(self.pre_process)):
                if isinstance(self.pre_process[l], nn.Conv2d):
                    thr = self.threshold[pos].to(dev)
                    mem_thr = (self.mem[pos] / thr) - 1.0
                    out = self.act_func(mem_thr, (t - 1 - self.spike[pos]))
                    rst = thr * (mem_thr > 0).float()
                    self.spike[pos] = self.spike[pos].masked_fill(out.bool(), t - 1)
                    self.mem[pos] = leak * self.mem[pos] + self.pre_process[l](out_prev) - rst
                    out_prev = out.clone()
                    self.layer_spike_sums["pre_{}".format(pos)] += float(out.sum().item())
                    pos += 1
                elif isinstance(self.pre_process[l], nn.AvgPool2d):
                    out_prev = self.pre_process[l](out_prev)
                elif isinstance(self.pre_process[l], nn.Dropout):
                    out_prev = self.pre_process[l](out_prev)

            for li, layer in enumerate(self.blocks):
                for bi, blk in enumerate(layer):
                    inp = out_prev
                    thr = self.threshold[pos].to(dev)
                    mem_thr = (self.mem[pos] / thr) - 1.0
                    out = self.act_func(mem_thr, (t - 1 - self.spike[pos]))
                    rst = thr * (mem_thr > 0).float()
                    self.spike[pos] = self.spike[pos].masked_fill(out.bool(), t - 1)
                    self.mem[pos] = leak * self.mem[pos] + blk["conv1"](inp) - rst
                    out_prev = blk["drop1"](out.clone())
                    self.layer_spike_sums["b{}_{}_c1".format(li + 1, bi)] += float(out.sum().item())
                    pos += 1

                    thr = self.threshold[pos].to(dev)
                    mem_thr = (self.mem[pos] / thr) - 1.0
                    out = self.act_func(mem_thr, (t - 1 - self.spike[pos]))
                    rst = thr * (mem_thr > 0).float()
                    self.spike[pos] = self.spike[pos].masked_fill(out.bool(), t - 1)
                    identity = blk["id"](inp) if not isinstance(blk["id"], nn.Identity) else inp
                    self.mem[pos] = leak * self.mem[pos] + blk["conv2"](out_prev) + identity - rst
                    out_prev = out.clone()
                    self.layer_spike_sums["b{}_{}_c2".format(li + 1, bi)] += float(out.sum().item())
                    pos += 1

            out_flat = out_prev.view(out_prev.size(0), -1)
            self.mem[self.final_pos] = self.mem[self.final_pos] + self.classifier(out_flat)
        return self.mem[self.final_pos]


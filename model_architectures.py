import torch
import torch.nn as nn
import torch.nn.functional as F

# this was used by nano and mini family
class SignalCounterCNN4(nn.Module):
    def __init__(self, dropout, num_classes=5):
        # hardcoded io channels for brevity
        super(SignalCounterCNN4, self).__init__()

        # block 1
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 2))

        # block 2
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2))

        # block 3
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(kernel_size=(1, 2))

        # block 4
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        # standard pooling to compress both axes
        self.pool4 = nn.MaxPool2d(kernel_size=2)

        # global average pooling replace massive flatten operation
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # classification head, eliminating parameter bloat
        self.fc1 = nn.Linear(128, 64)
        # this dropout had to be pretty small else it was too much of a guessing game
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(64, num_classes)

    # convolution -> batchnorm -> activation (relu)
    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))

        # compress [batch, 128, h, w] to [batch, 128, 1, 1]
        x = self.global_pool(x)
        # flatten remaining 1x1 spatial dimensions
        x = x.view(x.size(0), -1)


        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# added one more layer and customizable parameters
# used for politehnicus
class SignalCounterCNN5(nn.Module):
    def __init__(self, num_classes=5, activation='relu', dropout1=0.33, dropout2=0.33, pool4_kernel=2):
        super(SignalCounterCNN5, self).__init__()
        # either relu or leaky_relu
        self.activation = activation

        # block 1
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 2))

        # block 2
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2))

        # block 3
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(kernel_size=(1, 2))

        # block 4
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.pool4 = nn.MaxPool2d(kernel_size=pool4_kernel)

        # block 5
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.pool5 = nn.MaxPool2d(kernel_size=2)

        # global average pooling replace massive flatten operation
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # classification head, eliminating parameter bloat
        self.fc1 = nn.Linear(256, 128)
        self.dropout1 = nn.Dropout(dropout1)
        self.fc2 = nn.Linear(128, 64)
        self.dropout2 = nn.Dropout(dropout2)
        self.fc3 = nn.Linear(64, num_classes)

    def _activate(self, x):
        if self.activation == 'relu':
            return F.relu(x)
        elif self.activation == 'leaky_relu':
            return F.leaky_relu(x)
        else: return None

    def forward(self, x):
        x = self.pool1(self._activate(self.bn1(self.conv1(x))))
        x = self.pool2(self._activate(self.bn2(self.conv2(x))))
        x = self.pool3(self._activate(self.bn3(self.conv3(x))))
        x = self.pool4(self._activate(self.bn4(self.conv4(x))))
        x = self.pool5(self._activate(self.bn5(self.conv5(x))))

        # compress [batch, 256, h, w] to [batch, 256, 1, 1]
        x = self.global_pool(x)
        # flatten remaining 1x1 spatial dimensions
        x = torch.flatten(x, start_dim=1)

        x = self._activate(self.fc1(x))
        x = self.dropout1(x)
        x = self._activate(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)
        return x


# helper squeeze and excite block for signal block
# https://arxiv.org/pdf/1709.01507
class SEBlock(nn.Module):
    def __init__(self, input):
        super(SEBlock, self).__init__()

        # for some reason adaptive avg pool is better than global avg pool
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc1 = nn.Linear(input, input // 8)
        self.relu = nn.ReLU()

        self.fc2 = nn.Linear(input // 8, input)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)

        y = self.relu(self.fc1(y))
        y = self.sigmoid(self.fc2(y)).view(b, c, 1, 1)
        return x * y # highlight pixels across y axis

# a better approach to dropout
# https://arxiv.org/pdf/1603.09382
class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        # when not training, do not interfere with the samples
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        # artificial boost for remaining images
        return x / keep_prob * random_tensor


class BlurPool2d(nn.Module):
    def __init__(self, channels, stride=2):
        super(BlurPool2d, self).__init__()
        self.stride = stride
        a = torch.tensor([1., 2., 1.])
        k = a[:, None] * a[None, :]
        k = k / k.sum()
        self.register_buffer('filter', k.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))
        self.pad = nn.ReflectionPad2d(1)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0)

    def forward(self, x):
        x = self.maxpool(F.pad(x, (0, 1, 0, 1), mode='reflect'))
        return F.conv2d(self.pad(x), self.filter, stride=self.stride, groups=x.shape[1])


class StripPooling(nn.Module):
    def __init__(self, in_channels):
        super(StripPooling, self).__init__()
        self.pool_w = nn.AdaptiveAvgPool2d((1, None)) # 1 x w window
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1)) # h x 1 window

        # 1D convolutions to capture relationships along the strip
        self.conv_w = nn.Conv2d(in_channels, in_channels, kernel_size=(1, 3), padding=(0, 1), bias=False)
        self.conv_h = nn.Conv2d(in_channels, in_channels, kernel_size=(3, 1), padding=(1, 0), bias=False)

        # attention
        self.attn = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()

        # Horizontal strip: [B, C, 1, W]
        x_w = self.pool_w(x)
        x_w = self.conv_w(x_w).expand(-1, -1, h, w)

        # Vertical strip: [B, C, H, 1]
        x_h = self.pool_h(x)
        x_h = self.conv_h(x_h).expand(-1, -1, h, w)

        # Combine and generate attention map
        out = self.attn(x_w + x_h)
        return x * out

class SignalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, identity_downsample=None, stride=1, block_mode='standard', cbam=False, drop_path=0.0):
        super(SignalBlock, self).__init__()
        self.block_mode = block_mode
        self.identity_downsample = identity_downsample
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        if self.block_mode == 'standard':
            # symmetric 3x3 conv config (filotehnicus)
            self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_channels)
            self.se = SEBlock(out_channels)

        elif self.block_mode == 'asymmetric':
            # factorized 5x1 & 1x5 asymmetric config (teotehnicus)
            self.conv1_v = nn.Conv2d(in_channels, out_channels, kernel_size=(5, 1), stride=1, padding=(2, 0), bias=False)
            self.bn1_v = nn.BatchNorm2d(out_channels)
            self.conv1_h = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 5), stride=1, padding=(0, 2), bias=False)
            self.bn1_h = nn.BatchNorm2d(out_channels)

            # only used in deeper blocks
            self.blur = BlurPool2d(out_channels, stride=stride) if (stride != 1 and stride != (1, 1)) else nn.Identity()

            self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_channels)
            self.spm = StripPooling(out_channels) if cbam else nn.Identity()

    def forward(self, x):
        identity = x

        if self.block_mode == 'standard':
            out = F.leaky_relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            out = self.se(out)
        elif self.block_mode == 'asymmetric':
            out_v = self.bn1_v(self.conv1_v(x))
            out_h = self.bn1_h(self.conv1_h(x))
            out = self.blur(F.leaky_relu(out_v + out_h))
            out = self.bn2(self.conv2(out))
            out = self.spm(out)

        if self.identity_downsample is not None:
            identity = self.identity_downsample(identity)

        # apply stochastic depth activation constraints with leaky relu smoothness
        return F.leaky_relu(identity + self.drop_path(out))

# first complex model (residual network)
# https://arxiv.org/pdf/1512.03385
class SignalResNet(nn.Module):
    def __init__(self, image_channels=3, num_classes=5, base_size=32, block_mode='standard', pooling_mode='avg', dropout_rate=0.5):
        super(SignalResNet, self).__init__()

        self.block_mode = block_mode
        self.pooling_mode = pooling_mode
        self.in_channels = base_size

        # neural stem
        self.conv1 = nn.Conv2d(image_channels, base_size, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(base_size)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

        # dynamic layer
        self.layer1 = self._make_layer(base_size, stride=1, cbam=False)
        self.layer2 = self._make_layer(2 * base_size, stride=(1, 2), cbam=False)

        # apply conditional attention gating on bottom deep stages for advanced variants
        use_cbam_deep = True if block_mode == 'asymmetric' else False
        self.layer3 = self._make_layer(4 * base_size, stride=(1, 2), cbam=use_cbam_deep)
        self.layer4 = self._make_layer(8 * base_size, stride=(1, 2), cbam=use_cbam_deep)

        # pooling infrastructure setup
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))

        # core classifier multi-stage definitions
        if pooling_mode == 'avg':
            self.dp1 = nn.Dropout(0.55)
            self.fc1 = nn.Linear(8 * base_size, 4 * base_size)
            self.dp2 = nn.Dropout(dropout_rate)
            self.fc2 = nn.Linear(4 * base_size, num_classes)

        elif pooling_mode == 'multiscale_cat':
            self.dp = nn.Dropout(dropout_rate)
            self.fc = nn.Linear(28 * base_size, num_classes)

        # kaiming structure initializer weights controller
        for name, m in self.named_modules():
            if 'cbam' in name:
                continue  # prevent sigmoid saturation
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='leaky_relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, out_channels, stride, cbam):
        identity_downsample = None
        if stride != 1 and stride != (1, 1) or self.in_channels != out_channels:
            identity_downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

        layers = []
        layers.append(SignalBlock( self.in_channels, out_channels, identity_downsample, stride, block_mode=self.block_mode, cbam=cbam))
        self.in_channels = out_channels

        layers.append(SignalBlock(self.in_channels, out_channels, identity_downsample=None, stride=1, block_mode=self.block_mode, cbam=cbam))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.leaky_relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.maxpool(x)

        # 4 blocks with 2 layers each
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        if self.pooling_mode == 'avg':
            x_out = self.avg_pool(x4)
            x_out = torch.flatten(x_out, start_dim=1)
            x_out = self.dp1(x_out)
            x_out = self.fc1(x_out)
            x_out = self.dp2(x_out)
            return self.fc2(x_out)

        elif self.pooling_mode == 'multiscale_cat':
            avg_2 = self.avg_pool(x2).view(x2.size(0), -1)
            max_2 = self.max_pool(x2).view(x2.size(0), -1)

            avg_3 = self.avg_pool(x3).view(x3.size(0), -1)
            max_3 = self.max_pool(x3).view(x3.size(0), -1)

            avg_4 = self.avg_pool(x4).view(x4.size(0), -1)
            max_4 = self.max_pool(x4).view(x4.size(0), -1)

            x_cat = torch.cat([avg_2, max_2, avg_3, max_3, avg_4, max_4], dim=1)
            x_cat = self.dp(x_cat)
            return self.fc(x_cat)

        # just to be here
        else: return None


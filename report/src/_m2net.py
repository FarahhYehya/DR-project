import torch, torch.nn as nn, segmentation_models_pytorch as smp

class M2Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = smp.Unet('efficientnet-b3', encoder_weights=None, in_channels=3, classes=4, activation=None)
        self.feat_ch = self.base.encoder._conv_head.out_channels
        self.drop = nn.Dropout(0.3); self.fc = nn.Linear(2 * self.feat_ch, 5)
        self.log_var = nn.Parameter(torch.zeros(2))
    def forward(self, x, grade=True, seg=True):
        feats = self.base.encoder(x); out = {}
        if grade:
            enc = self.base.encoder; f = enc._swish(enc._bn1(enc._conv_head(feats[-1])))
            z = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1).float()
            with torch.autocast('cuda', enabled=False): out['g'] = self.fc(self.drop(z))
        if seg:
            try: d = self.base.decoder(feats)
            except TypeError: d = self.base.decoder(*feats)
            out['s'] = self.base.segmentation_head(d)
        return out


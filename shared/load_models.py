"""Load the trained B1 / B2 / B2F weights (from the GitHub Release zips) without running the notebooks.

    from shared.load_models import load_b1, load_b2
    b1, cutpoints = load_b1(seed=42)          # B1 grading model (EfficientNet-B3, CE head), eval mode
    seg = load_b2("B2F", seed=0)              # B2F U-Net (efficientnet-b3 encoder, 4 lesion channels: MA HE EX SE)

Inputs must be preprocessed exactly as in training (see each notebook's preprocessing section):
B1 = 1024 px FOV crop + CLAHE + ImageNet normalisation; B2 = B2/ddr_preprocess.py, 1024 px.
Outputs are logits: softmax over 5 grades for B1, sigmoid per lesion channel for B2/B2F.
"""
import glob, json
from pathlib import Path
import torch, torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]


class GradeNet(nn.Module):
    """Same layers and parameter names as B1's GradeNet for the 'ce' head (GAP + GMP -> dropout -> linear)."""
    def __init__(self):
        super().__init__()
        import timm
        self.backbone = timm.create_model("efficientnet_b3", pretrained=False, num_classes=0, global_pool="")
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(2 * self.backbone.num_features, 5)

    def forward(self, x):
        f = self.backbone.forward_features(x).float()
        return self.fc(self.drop(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)))


def load_b1(seed=42, device="cpu"):
    """-> (model, QWK cut-points stored with the checkpoint). Final B1 = ensemble of seeds 42, 43, 44."""
    f = glob.glob(str(ROOT / "B1/DR_B1_out/experiments/DDR+FGADR_weights0.5_1024px*/runs" / f"ce_s{seed}" / "best.pt"))
    if not f:
        raise FileNotFoundError(f"B1 ce_s{seed}/best.pt not found: download B1_weights.zip from the Release and unzip it in the repo root")
    ck = torch.load(f[0], map_location="cpu", weights_only=False)
    m = GradeNet(); m.load_state_dict(ck["ema"])                  # strict: fails loudly if anything does not match
    return m.to(device).eval(), ck["thresholds"]


def load_b2(model="B2F", seed=0, device="cpu"):
    """model = 'B2' or 'B2F'. Thresholds chosen on validation are in the run folder's thresholds_val.json."""
    import segmentation_models_pytorch as smp
    run = ROOT / "B2/runs" / f"{model}_s{seed}_nogit"
    if not (run / "best.pt").exists():
        raise FileNotFoundError(f"{run / 'best.pt'} not found: download {model}_weights.zip from the Release and unzip it in the repo root")
    cfg = json.load(open(run / "config.json"))
    cfg = cfg.get("config", cfg)                                  # the run's training config is nested under "config"
    m = smp.Unet(encoder_name=cfg["encoder"], encoder_weights=None, in_channels=3, classes=4, activation=None)
    m.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=False)["model"])
    return m.to(device).eval()

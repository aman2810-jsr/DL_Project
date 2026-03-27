# paste into a quick test.py in the EMCAD root
import torch
from lib.networks import EMCADNet

# Test original CAB path
model_cab = EMCADNet(encoder='pvt_v2_b2', use_eca=False).cuda()
x = torch.randn(1, 3, 352, 352).cuda()
out = model_cab(x)
print("CAB outputs:", [o.shape for o in out])

# Test ECA path
model_eca = EMCADNet(encoder='pvt_v2_b2', use_eca=True).cuda()
out = model_eca(x)
print("ECA outputs:", [o.shape for o in out])

# Compare param counts
cab_params = sum(p.numel() for p in model_cab.decoder.parameters())
eca_params = sum(p.numel() for p in model_eca.decoder.parameters())
print(f"Decoder params — CAB: {cab_params:,} | ECA: {eca_params:,} | Δ: {cab_params - eca_params:,}")
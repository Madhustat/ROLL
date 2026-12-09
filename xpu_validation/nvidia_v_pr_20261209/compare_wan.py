"""usage: compare_wan.py <out dir>: compare every wan_pr_*.pt with wan_main_veomni-v0.1.12.pt (ROLL main on old VeOmni)."""
import glob, os, sys, torch
O = sys.argv[1]; ref = torch.load(os.path.join(O, "wan_main_veomni-v0.1.12.pt"))
for f in sorted(glob.glob(os.path.join(O, "wan_pr_*.pt"))):
    o = torch.load(f)
    print(os.path.basename(f), {k: "bit-identical" if torch.equal(o[k], ref[k]) else f"max diff {(o[k] - ref[k]).abs().max().item():.2e}" for k in ref})

import torch
from protect.losses import (disruption_loss, structural_loss, visibility_hinge,
                            stripe_visibility, color_cast_score, quality_report,
                            perceptual_score)
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lpips', action='store_true')
    args = parser.parse_args()
    d = torch.full((4,4), .01, requires_grad=True)
    s = torch.ones_like(d)
    torch.testing.assert_close(disruption_loss(d,s), torch.tensor(.0001))
    torch.testing.assert_close(structural_loss(d,d.detach(),s), torch.tensor(0.))
    disruption_loss(d,s).backward()
    assert torch.isfinite(d.grad).all()
    print('Energy, structure, gradient: PASS')
    assert visibility_hinge(torch.tensor(.005), .01).item() == 0
    torch.testing.assert_close(visibility_hinge(torch.tensor(.02), .01), torch.tensor(1.))
    print('Visibility hinge: PASS')
    x = torch.zeros(1,3,96,96); x[:,:,:,::2] = 1
    h,v = stripe_visibility(x)
    assert h.item() == 1 and v.item() == 0
    print('Stripe diagnostic: PASS')
    x = torch.full((1,3,96,96), .5); y=x.clone(); y[:,2] += .03
    torch.testing.assert_close(color_cast_score(x,y), torch.tensor(.01))
    assert color_cast_score(x,x).item() == 0
    print('Color cast: PASS')
    q = quality_report(x,y)
    assert all(torch.isfinite(v) for v in q.values())
    print('Quality report: PASS')
    if args.lpips:
        import lpips
        model = lpips.LPIPS(net='alex').eval()
        with torch.no_grad():
            same = perceptual_score(x,x,model)
            changed = perceptual_score(x,y,model)
        assert abs(same.item()) < 1e-6 and torch.isfinite(changed)
        print('LPIPS: PASS', changed.item())
    else:
        print('LPIPS: SKIPPED (use --lpips to test pretrained model)')

if __name__ == '__main__':
    main()

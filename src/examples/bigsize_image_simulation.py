from frois import StarList, Stamp, TelescopeOptics, CCDchip, Star
import torch

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--size", type=int, default=9000)
parser.add_argument("--stars", type=int, default=1000)
args = parser.parse_args()
stampsize = 16
starloc = torch.rand(args.stars, 2) * args.size
starloc_instamp = torch.frac(starloc) + stampsize//2
star_stamploc_inimg = (starloc - starloc_instamp).int()
starmag = torch.rand(args.stars)*8+18
starparam = torch.hstack([starloc_instamp, starmag.unsqueeze(1)])

gaussian_opts = torch.tensor((1,0,0,1,1))
full_exposure_mag = 18

stamp = Stamp((stampsize, stampsize))
star = StarList(starparam)
toptic = TelescopeOptics()

toptic.load_gopts(gaussian_opts, full_exposure_mag)

imgs = toptic.pixel_erf_integrator(star, stamp, output_value=True)

# no chip effect
fullstamp = Stamp((args.size, args.size))
for i in range(len(star)):
    fullstamp.add(Stamp(imgs[i], x=int(star_stamploc_inimg[i,0]), y=int(star_stamploc_inimg[i,1])), clip=True, replace=True)

# with chip effect
starlist = []
for i in range(len(star)):
    source = Star(star.loc[i], star.mag[i])
    source.load_stamp(Stamp(imgs[i], *star_stamploc_inimg[i].tolist()))
    starlist.append(source)

ccd = CCDchip(shape=(args.size, args.size))
img = ccd.run(starlist)

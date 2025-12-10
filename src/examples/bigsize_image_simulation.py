from frois import StarList, Stamp, TelescopeOptics, CCDchip, Star
import torch

stampsize = 16
starloc = torch.rand(1000,2)*9000
starloc_instamp = torch.frac(starloc) + stampsize//2
star_stamploc_inimg = (starloc - starloc_instamp).int()
starmag = torch.rand(1000)*8+18
starparam = torch.hstack([starloc_instamp, starmag.unsqueeze(1)])

gaussian_opts = torch.tensor((1,0,0,1,1))
full_exposure_mag = 18

stamp = Stamp((stampsize, stampsize))
star = StarList(starparam)
toptic = TelescopeOptics()

toptic.load_gopts(gaussian_opts, full_exposure_mag)

imgs = toptic.pixel_erf_integrator(star, stamp, output_value=True)

# no chip effect
fullstamp = Stamp((9000,9000))
for i in range(len(star)):
    fullstamp.add(Stamp(imgs[i], x=int(star_stamploc_inimg[i,0]), y=int(star_stamploc_inimg[i,1])), clip=True, replace=True)

# with chip effect
starlist = []
for i in range(len(star)):
    starlist.append(Star(star.loc[i], star.mag[i]).load_stamp(Stamp(imgs[i], x=int(star_stamploc_inimg[i,0]), y=int(star_stamploc_inimg[i,1]))))

ccd = CCDchip(shape=(9000,9000))
img = ccd.run(starlist)

import torch
from frois import Stamp, Star, TelescopeOptics, CCDchip, Image_Archiver, SimRandGenerator


# config
size = torch.Tensor([1000,1000])

starlist = SimRandGenerator(archiver=Image_Archiver()).rand_objs(num=torch.randint(1000))  # need archiver finished!!!
for i in starlist:
    i = Star(torch.rand(2)*size, i.mag)

toptic = TelescopeOptics()
toptic.initial_psf()
for i in starlist:
    toptic.pixel_integrator_trible(i, stamp=Stamp(size, 0, 0), method='taylor', replace=True)

ccd = CCDchip(shape=size)
img = ccd.run(starlist)

import torch

from frois import CCDchip, Image_Archiver, SimRandGenerator, Stamp, TelescopeOptics

size = (64, 64)
optics = TelescopeOptics()
optics.load_gopts([1, 0, 0, 1, 1], full_exposure_mag=18)
generator = SimRandGenerator(toptic=optics, archiver=Image_Archiver())
generator.loc0 = torch.tensor(size) / 2
stars = generator.rand_objs(num=16)
for star in stars:
    optics.pixel_erf_integrator(star, Stamp(size), obj_load_stamp=True)

img = CCDchip(shape=size).run(stars)

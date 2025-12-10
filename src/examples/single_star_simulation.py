from frois import Star, Stamp, TelescopeOptics
import torch

starloc = (10,10)
starmag = 20

gaussian_opts = torch.tensor((1,128.5,128.5,1,1))
full_exposure_mag = 18

stamp = Stamp((16,16))
star = Star(starloc, starmag)
toptic = TelescopeOptics()
toptic.load_gopts(gaussian_opts, full_exposure_mag)

# 1
img = toptic.pixel_taylor_integrator(star, stamp, output_value=True)

# 2
stamp = toptic.pixel_taylor_integrator(star, stamp)
img = stamp.value

# 3
toptic.pixel_taylor_integrator(star, stamp, obj_load_stamp=True)
img = star.stamp.value

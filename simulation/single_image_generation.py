import numpy as np
import pandas as pd
import torch
from simulation._utils import *
from simulation.object import Star, Galaxy
from simulation.config import *
from simulation.optics import TelescopeOptics
from simulation.chip import CCDchip
from simulation.main import Image_Archiver, SimRandGenerator
from astropy.io import fits
from os import path
import re
import time

def mag_p(self, mag):
    mag_num = 75 * 10 ** (6/16 * mag)
    totle_num = 1e3 * (1-10**(6/16*(params['bg_mag']-2))) / (1-10**(6/16))
    return  mag_num/totle_num

# config
size = torch.Tensor([1000,1000])

starlist = SimRandGenerator(archiver=Image_Archiver()).rand_objs(num=np.random.randint(1000))
for i in starlist:
    i = Star(torch.rand(2)*size, i.mag)

optic = TelescopeOptics()
optic.initial_psf()
for i in starlist:
    optic.pixel_integrator_trible(i, stamp=Stamp(np.empty(size), 0, 0), method='taylor', replace=True)

ccd = CCDchip(shape=size)
img = ccd.run(starlist)

fits.ImageHDU(data=img).writeto('./test.fits')
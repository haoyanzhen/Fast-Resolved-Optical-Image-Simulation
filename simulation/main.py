import numpy as np
import torch
from _utils import *
from object import Star, Galaxy
from config import *
from optics import TelescopeOptics
from chip import CCDchip
from astropy.io import fits
from os import path


number_setting = {
    "star-star": [2, 3, 4, 5, 6],
    # "star-galaxy": [[i,j] for i,j in range(5)],
}

distance_setting = [0.001, 0.002, 0.005, 0.0075, 0.01, 0.02, 0.05, 0.075, 0.1, 0.2, 0.5, 0.75, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

mag_setting = torch.linspace(18, 26, 10).sort(descending=True).values

# distance_setting = [0.1, 1, 3]
# mag_setting = torch.linspace(18,26,3).sort(descending=True).values

galaxyShape_setting = {
    "ellipse": {
        "e": [0, 0.1, 0.2, 0.5, 0.75],
        "hlr": [1, 2, 3, 4, 5],
        "sersic": {
            "disk": 1,
            "bulge": 4},
    },
    "spiral": {
        "arms_open": [0.5, 1, 2, 3],
        "bulge_ratio": [0.2, 0.4, 0.6, 0.8],
    }
}


class Simulation():
    def __init__(self, toptic, logger) -> None:
        self.toptic = toptic
        self.logger = logger
    
    def binary_painting(self, distance_setting, mag_setting, number_star_galaxy=None, galaxyShape_setting=None):
        """_summary_

        Args:
            distance_setting (_type_): _description_
            flux_setting (_type_): _description_
            number_star_galaxy (_type_, optional): _description_. Defaults to None.
            galaxyShape_setting (_type_, optional): _description_. Defaults to None.
            set_galaxy_type (str, optional): "ellipse" or "spiral". Defaults to None.
        """
        # if len(distance_setting) != len(mag_setting):
        #     raise CheckInputError('Input distance_setting and flux_setting have different length')
        loc0 = torch.tensor([4, 4])
        objid = 0
        chipid = 0
        objlist = list()
        infolist = list()
        if not number_star_galaxy:
            for d in distance_setting:
                for ma_idx, ma in enumerate(mag_setting):
                    for mb in mag_setting[:ma_idx+1]:
                        self.logger.t3("parameter determine")
                        star1 = Star(pixloc=loc0, mag=ma)
                        star1.id = objid
                        objid += 1
                        star2 = Star(loc0 + torch.tensor([0, d]), mb)
                        star2.id = objid
                        objid += 1

                        self.logger.t3("gaussian pixel integral")
                        self.toptic.gauss_pixint(star1)
                        self.toptic.gauss_pixint(star2)
                        chipid += 1

                        self.logger.t3("CCD chip effect adding")
                        chip = CCDchip([0,0])
                        stamp = chip.run([star1, star2])

                        self.logger.t3("save stamp")
                        filename = f'SINGLE_s2g0_d{number2title(d)}_ma{number2title(ma)}_mb{number2title(mb)}.fits'
                        filepath = path.join(FILE_DIR['output_root'], FILE_DIR['output_series'], filename)
                        checkdir(filepath)
                        save_stamp(stamp, filepath)
                        chipid += 1
        return objlist, infolist

def ternary_distribution():
    pass

def save_stamp(stamp, filepath):
    hdu0 = fits.PrimaryHDU()
    hdu1 = fits.ImageHDU(data=stamp.value)
    hdul = fits.HDUList([hdu0, hdu1])
    if os.path.exists(filepath):
        print(f"WARNING: fits save path already exists, a new file will overwrite: {filepath}")
    hdul.writeto(filepath,overwrite=True)
    print(f'save stamp to {filepath}')


if __name__ == "__main__":
    logger = Logger()
    logger.t1("Simulation v0.0")
    logger.t2("TelescopeOptics")
    toptic = TelescopeOptics()
    logger.t3("load psf")
    toptic.load_psf()
    logger.t3("fit gauss")
    toptic.fitting_gaussian()
    sim = Simulation(toptic, logger)
    for number in number_setting['star-star']:
        stamplist = list()
        if number == 2:
            logger.t2("MockObject")
            objlist, infolist = sim.binary_painting(toptic, distance_setting, mag_setting, logger=logger)

                
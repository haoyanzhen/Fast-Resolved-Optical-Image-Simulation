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

subchip_setting = 8

def binary_distribution(distance_setting, mag_setting, number_star_galaxy=None, galaxyShape_setting=None, set_galaxy_type=None):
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
    x0 = torch.linspace(0, params['chip_single_size'][0], subchip_setting+1).int()[:-1] + 4
    y0 = torch.linspace(0, params['chip_single_size'][1], subchip_setting+1).int()[:-1] + 4
    loc0 = torch.cat(torch.meshgrid([x0,y0])).reshape(2, subchip_setting*subchip_setting).T
    chipid,subid = 0,0
    objlist = list()
    if not number_star_galaxy:
        for d in distance_setting:
            for ma_idx, ma in enumerate(mag_setting):
                for mb in mag_setting[:ma_idx+1]:
                    if subid == subchip_setting**2:
                        chipid += 1
                        subid -= subchip_setting**2
                    star1 = Star(pixloc=loc0[subid], mag=ma)
                    star2 = Star(loc0[subid] + torch.tensor([d, 0]), mb)
                    print(f'star loc: {star1.location, star2.location}')
                    objlist.append([star1, star2])
                    subid += 1
    
    return objlist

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
    log_t1("Simulation v0.0")
    log_t2("TelescopeOptics")
    toptic = TelescopeOptics()
    log_t3("load psf")
    toptic.load_psf()
    log_t3("fit gauss")
    toptic.fitting_gaussian()
    for number in number_setting['star-star']:
        stamplist = list()
        if number == 2:
            log_t2("MockObject")
            objlist = binary_distribution(distance_setting, mag_setting)
            for idx, obj in enumerate(np.array(objlist).reshape(-1)):
                log_t3("gauss pixel integration")
                obj.id = idx
                print(obj.id, obj.location, obj.mag)
                toptic.gauss_pixint(obj)
                # print(obj.id, obj.stamp.value)
            chipid = 0
            for i in range(len(objlist)//subchip_setting**2+1):
                log_t2("CCDchip")
                chip = CCDchip([0,0])
                log_t3("run")
                objs = np.array(objlist[i*subchip_setting**2:(i+1)*subchip_setting**2]).reshape(-1)
                stamp = chip.run(objs)
                filepath = path.join(FILE_DIR['output_root'], FILE_DIR['output_series'], 's2g0' + '_%04d.fits'%chipid)
                checkdir(filepath)
                log_t2("save stamp")
                save_stamp(stamp, filepath)
                chipid += 1
                
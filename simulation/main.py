import numpy as np
import torch
from _utils import CheckInputError
from object import Star, Galaxy
from config import *
from optics import TelescopeOptics
from chip import CCDchip


number_setting = {
    "star-star": [2, 3, 4, 5, 6],
    # "star-galaxy": [[i,j] for i,j in range(5)],
}

distance_setting = [0.001, 0.002, 0.005, 0.0075, 0.01, 0.02, 0.05, 0.075, 0.1, 0.2, 0.5, 0.75, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

mag_setting = torch.linspace(18, 26, 10).sort(descending=True).values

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
    if len(distance_setting) != len(mag_setting):
        raise CheckInputError('Input distance_setting and flux_setting have different length')
    x0 = torch.linspace(0, params['chip_single_size'][0], subchip_setting+1).int()[:-1] + 4
    y0 = torch.linspace(0, params['chip_single_size'][1], subchip_setting+1).int()[:-1] + 4
    loc0 = torch.cat([x0.unsqueeze(1), y0.unsqueeze(1)], dim=1)
    subid = 0
    if not number_star_galaxy:
        for d in distance_setting:
            for ma_idx, ma in enumerate(mag_setting):
                for mb in mag_setting[ma_idx, :]:
                    subid += 1
                    star1 = Star(loc0[subid], ma)
                    star2 = Star(loc0[subid] + torch.tensor([d, 0]), mb)
                    objlist = [star1, star2]
    
    return objlist

def ternary_distribution():
    pass


if __name__ == "__main__":
    tloptic = TelescopeOptics()
    tloptic.load_psf()
    tloptic.fitting_gaussian()
    chipid = 0
    for combine_mode in number_setting.keys():
        for number in number_setting[combine_mode]:
            stamplist = list()
            if type(number) == list:
                _number = number
                number = sum(number)
            if number == 2:
                objlist = binary_distribution(distance_setting,mag_setting,_number,galaxyShape_setting)
                for obj in objlist:
                    tloptic.gauss_pixint(obj)
            stamp = CCDchip([0,0])
            stamp.run(objlist)
            chipid += 1
                
            
        
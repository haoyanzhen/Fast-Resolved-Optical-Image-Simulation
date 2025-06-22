import torch
from os import path
import sys
sys.path.append(path.dirname(path.dirname(path.abspath(__file__))))
from simulation._utils import *
from simulation.object import Star, StarList
from simulation.config import *
from simulation.optics import TelescopeOptics
from simulation.chip import CCDchip


def main():
    # get star params
    setnum = 10
    setdistancelist = torch.arange(setnum)+1
    for setid, _d in enumerate(setdistancelist):
        star_params = torch.rand([6]) * torch.tensor([16, 16, 6, 16, 16, 6]) + torch.tensor([0, 0, 18, 0, 0, 18])  # [x0, y0, m0, x1, y1, m1]
        star_params[3] = star_params[0] + torch.rand(1)*_d
        star_params[4] = star_params[1] + (_d**2 - (star_params[3]-star_params[0])**2)**0.5
        star_params[5] = star_params[2] + 2
        star_params = star_params.reshape(2, 3)
        sl = StarList(star_params)

        # sim
        imgset = torch.empty([100, 16, 16])
        for i in range(100):
            tele = TelescopeOptics(logger=None, device='cpu')
            tele.load_psf(psfinfo=CHIP_SIM['psf'])
            tele.shannon_rebuild_psf()
            tele.fitting_gaussian_trible()
            tele.pixel_integrator_trible(sl, Stamp((16,16)), obj_load_stamp=True)
            sl.stamp.self_add()
            chip = CCDchip(shape=(16,16))
            img = chip.run([sl]).value
            imgset[i] = img
        
        torch.save(imgset, f'D:\data\crowdedfield\DET16_V1x1_PSF081001_R100_id000\imgset{setid:03d}.pt')
        torch.save(star_params.flatten(), f'D:\data\crowdedfield\DET16_V1x1_PSF081001_R100_id000\cat{setid:03d}.pt')

if __name__ == '__main__':
    main()
        
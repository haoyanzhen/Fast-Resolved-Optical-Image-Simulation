import torch
import pandas as pd
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import curve_fit
from scipy.integrate import dblquad
from _utils import *
import os


os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
class TelescopeOptics:
    def __init__(self):
        # self.load_psf(self)
        pass

    def _calculate_psf(self, x, y):
        r = torch.sqrt(x**2 + y**2)
        k = 2 * torch.pi / self.wavelength
        psf = (2 * torch.jn(1, k * self.diameter * r / (2 * self.focal_length)
                            ) / (k * self.diameter * r / (2 * self.focal_length)))**2
        for shape in self.reflector_shapes:
            psf *= shape.calculate_impact(r)
        return psf

    def load_psf(self, psf_path='./psf8_1_1.csv'):
        self.psf = pd.read_csv(psf_path, index_col=0)
        self.psf = torch.tensor(self.psf.to_numpy())
        return self.psf

    def fitting_gaussian(self):
        x, y = np.meshgrid(np.arange(self.psf.shape[0]), np.arange(self.psf.shape[1]))
        x = x.reshape(-1)[np.newaxis, :]
        y = y.reshape(-1)[np.newaxis, :]
        loc = np.concatenate([x, y])
        psf = np.array(self.psf).reshape(-1)
        bounds = ([0, 120, 120, 0.5, 0.5], [1, 136, 136, 2, 2])
        p0 = (0.5, 128, 128, 1, 1)
        self.popts, self.pcov = curve_fit(
            gaussian2D_s2, loc, psf, bounds=bounds, p0=p0)
        return self.popts, self.pcov
    
    def gauss_pixint(self, obj):
        side = 16
        x0 = int(obj.x // 1 - side // 2)
        y0 = int(obj.y // 1 - side // 2)
        x, y = np.meshgrid(np.arange(x0, x0+side), np.arange(y0, y0+side))
        x = x.reshape(-1)[np.newaxis,:]
        y = y.reshape(-1)[np.newaxis,:]
        dx = obj.x - x
        dy = obj.y - y
        dx = dx.reshape(-1)
        dy = dy.reshape(-1)
        pix = []
        for idx in range(len(dx)):
            integral, error = dblquad(gaussian2D_s2p, dy[idx], dy[idx]+1, dx[idx], dx[idx]+1, args=self.popts)
            pix.append(integral)
        pix = np.array(pix).reshape(side, side)
        pix *= np.array(obj.flux)
        pix = pix.astype(np.int32)
        stamp = Stamp(pix, x0, y0)
        obj.load_stamp(stamp)
        return stamp
    
    def interp_psf(self):
        self.psf = RegularGridInterpolator((torch.linspace(-64,64,257),torch.linspace(-64,64,257)), self.psf, method='cubic')  # rescale
        pass

    def psf_pixint(self, obj):
        stamp_cx = obj.x // 1
        stamp_cy = obj.y // 1
        stamp_dx = obj.x % 1
        stamp_dy = obj.y % 1
        stamp = torch.zeros(64, 64)
        for i in torch.linspace(-32, 32, 65)[:-1]:
            for j in torch.linspace(-32, 32, 65)[:-1]:
                interpvalues = self.psf((torch.linspace(
                    i-stamp_dx, i+1-stamp_dx, 10), torch.linspace(j-stamp_dy, j+1-stamp_dy, 10)))
                stamp[i+32, j+32] = self.sum_up(interpvalues)
        self.stamp /= self.sum_up(stamp)

    def stamp_sampler(self, obj):
        sample = torch.random.choice(torch.arange(
            64*64), obj.flux, weight=self.stamp.view(-1))
        stamp = torch.unique(sample, return_counts=True).reshape(64, 64)
        return stamp




if __name__ == '__main__':
    telescope = TelescopeOptics()
    telescope.load_psf(
        psf_path=r'D:\work\new\crowdedfield\simulation\psf8_1_1.csv')
    popts, pcov = telescope.fitting_gaussian()
    print(popts)
    print(pcov)

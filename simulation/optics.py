import torch
import pandas as pd
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import curve_fit
from _utils import *
import os


class Stamp:
    def __init__(self, data, x, y) -> None:
        self.value = data
        self.x = x
        self.y = y
        self.loc = (x, y)
        w, h = data.shape
        self.w = w
        self.h = h
        self.shape = (w, h)
        self.cx = x + w/2
        self.cy = y + h/2
        self.center = (self.cx, self.cy)
        self.area = w * h

    def overlaparea(self, stamp):
        left = max(self.x, stamp.x)
        right = min(self.x+self.w, stamp.x+stamp.w)
        bottom = max(self.y, stamp.y)
        top = min(self.y+self.h, stamp.y+stamp.h)
        return (right-left) * (top-bottom)

    def add(self, stamp, clip=False):
        left = min(self.x, stamp.x)
        right = max(self.x+self.w, stamp.x+stamp.w)
        bottom = min(self.y, stamp.y)
        top = max(self.y+self.h, stamp.y+stamp.h)
        shape = (right-left, top-bottom)
        data = torch.zeros(shape)
        data[self.x-left:self.x-left+self.w, self.y -
             bottom:self.y-bottom+self.h] += self.value
        data[stamp.x-left:stamp.x-left+stamp.w, stamp.y -
             bottom:stamp.y-bottom+stamp.h] += stamp.value
        if clip:
            data = data[self.x-left:self.x-left+self.w, self.y -
                        bottom:self.y-bottom+self.h]
            left = self.x
            bottom = self.y
        return Stamp(data, left, bottom)

    def __add__(self, stamp):  #TODO
        return self.add(self, stamp)
    
    def __mul__(self, stamp):
        return self.overlaparea(self, stamp)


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
        self.psf_len = self.psf.shape
        # self.psf = RegularGridInterpolator((torch.linspace(-64,64,257),torch.linspace(-64,64,257)), self.psf, method='cubic')  # rescale

    def calculate_stamp_function(self, obj):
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

    def sum_up(self, data):
        return torch.sum(data)

    def stamp_sampler(self, obj):
        sample = torch.random.choice(torch.arange(
            64*64), obj.flux, weight=self.stamp.view(-1))
        stamp = torch.unique(sample, return_counts=True).reshape(64, 64)
        return stamp

    def calculate_stamp(self, obj):
        self.calculate_stamp_function(self, obj)
        return self.stamp_sampler(self, obj)

    def fitting_gaussian(self):
        x, y = np.meshgrid(
            np.arange(self.psf_len[0]), np.arange(self.psf_len[1]))
        x = x.reshape(-1)[np.newaxis, :]
        y = y.reshape(-1)[np.newaxis, :]
        loc = np.concatenate([x, y])
        # x = x.reshape(-1).unsqueeze(dim=0)
        # y = y.reshape(-1).unsqueeze(dim=0)
        # loc = torch.cat([x,y])
        psf = np.array(self.psf).reshape(-1)
        bounds = ([120, 120, -1, 0.5, 0.5], [136, 136, 1, 2, 2])
        p0 = (128, 128, 0, 1, 1)
        self.popts, self.pcov = curve_fit(
            gaussian2D, loc, psf, bounds=bounds, p0=p0)
        return self.popts, self.pcov


if __name__ == '__main__':
    telescope = TelescopeOptics()
    telescope.load_psf(
        psf_path=r'D:\work\new\crowdedfield\simulation\psf8_1_1.csv')
    popts, pcov = telescope.fitting_gaussian()
    print(popts)
    print(pcov)

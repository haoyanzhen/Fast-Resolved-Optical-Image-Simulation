import torch
from config import *
from _utils import Stamp


class CCDchip(object):
    def __init__(self, oloc):
        self.shape = params['chip_single_size']
        self.Stamp = Stamp(torch.zeros(self.shape), oloc[0], oloc[1])
        self.stamp = self.Stamp.value

    def to_one_chip(self, stamps):
        for _s in stamps:
            self.Stamp = self.Stamp.add(_s, clip=True)
        self.stamp = self.Stamp.value
        print(self.stamp)
    
    def background(self):
        x = torch.arange(self.shape[0])
        y = torch.arange(self.shape[1])
        xgrid, ygrid = torch.meshgrid(x, y)
        k1, k2, b1, b2 = torch.rand(4) * params['bg_slope_max']*2 - params['bg_slope_max']
        bg = (k1 * xgrid + b1) * (k2 * ygrid + b2)
        bg = bg - bg.min()
        bg = bg / bg.max() * params['bg_max']
        self.stamp += bg
        return bg

    def shot_noise(self):
        stamp = torch.poisson(self.stamp)
        noise = stamp - self.stamp
        self.stamp = stamp
        return noise
        
    def qe(self, objs):
        
        pass
    
    def flat(self):
        start, end = params['flat_range']
        flat = torch.rand(self.shape) * (end-start) + start
        self.stamp *= flat
        print(self.stamp)
        return flat
    
    def bias(self):
        bias = torch.full(self.shape, params['bias'])
        self.stamp += bias
        print(self.stamp)
        return bias
    
    def dark(self, time, temprature):
        dark_rate = params['dark_temp_A'] * 10 ** (params['dark_temp_slope'] * temprature)
        dark = time * dark_rate
        dark = torch.poisson(dark)
        self.stamp += dark
        print(self.stamp)
        return dark
    
    def cti(self):
        start, end = params['cti_range']
        cti_array = torch.rand(obs_options['chip_size']) * (end-start) + start
        y_indices, x_indices = torch.meshgrid(torch.arange(self.shape[0]), torch.arange(self.shape[1]), indexing='xy')
        y_indices = y_indices.reshape(-1)
        x_indices = x_indices.reshape(-1)
        cti = list()
        for idx in range(len(y_indices)):
            x, y = self.Stamp.x + x_indices[idx], self.Stamp.y + y_indices[idx]
            column_cti = cti_array[x, 0:y].prod()
            row_cti = cti_array[0:x, y].prod()
            cti.append(column_cti*row_cti)
        cti = torch.tensor(cti).reshape(self.shape)
        self.stamp *= cti
        return cti

    def cti_trail(self):
        pass
    
    def readout_noise(self):
        stamp = torch.poisson(self.stamp)
        noise = stamp - self.stamp
        self.stamp = stamp
        return noise
    
    def gain(self):
        gain = params['gain']
        self.stamp = self.stamp//gain
        return gain
    
    def _end(self):
        self.stamp.clamp(min=0, max=65535)
        self.Stamp.flush(self.stamp, x=self.Stamp.x, y=self.Stamp.y)
        self.Stamp.to(torch.int32)
        return

    def run(self, objs):
        stamps = list()
        for obj in objs:
            stamps.append(obj.stamp)
        if eff_options['background']:
            self.background()
        if eff_options['shot_noise']:
            self.shot_noise()
        if eff_options['qe']:
            self.qe()
        self.to_one_chip(stamps)
        if eff_options['flat']:
            self.flat()
        if eff_options['bias']:
            self.bias()
        if eff_options['dark']:
            self.dark(obs_options['exp_time'], obs_options['exp_T'])
        if eff_options['cti']:
            self.cti()
        if eff_options['cti_trail']:
            self.cti_trail()
        if eff_options['readout_noise']:
            self.readout()
        if eff_options['gain']:
            self.gain()
        self._end()
        return self.Stamp
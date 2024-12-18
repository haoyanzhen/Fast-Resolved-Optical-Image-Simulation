import torch
from config import *
from _utils import Stamp, Logger


class CCDchip(object):
    def __init__(self, oloc=[0,0], logger=None, shape=None):
        self.logger = logger if logger is not None else Logger()
        self._initial(oloc, shape)

        # seed
        random_seed = SIMOPTIONS['chip_random_seed']
        if random_seed is not None:
            torch.manual_seed(random_seed)
    
    def _initial(self, oloc=[0,0], shape=None):
        self.shape = (CHIP_SIM['chip_single_size'] if shape is None else shape)
        self.Stamp = Stamp(torch.zeros(self.shape), oloc[0], oloc[1])
        self.stamp = self.Stamp.value

    def to_one_chip(self, stamps):
        for _s in stamps:
            self.Stamp = self.Stamp.add(_s, clip=True)
        self.stamp = self.Stamp.value
        # print(self.stamp)
    
    def background(self, slope=params['bg_slope_max'], mag=params['bg_mag']):
        x = torch.arange(self.shape[0])
        y = torch.arange(self.shape[1])
        xgrid, ygrid = torch.meshgrid(x, y)
        k1, k2 = torch.randn(2) * slope
        b = (0.9 + 0.1 * torch.randn(1)) * 0.074 * params['standard_flux'] / (10 ** (mag/2.5))
        bg = (k1 * xgrid + k2 * ygrid + b) * (obs_options['exp_time']/150)
        if bg.min() < 0:
            self.logger.warning("bg lower than 0: %.03f" % bg.min())
            bg = bg.clamp(min=0)
        # print(k1, k2, b)
        self.stamp += torch.poisson(bg)
        return bg

    def shot_noise(self, stamp=None):
        if stamp is None:
            stamp = self.stamp
        stamp = torch.poisson(stamp)
        return stamp
        
    def qe(self, objs):
        
        pass
    
    def flat(self):
        start, end = params['flat_range']
        flat = torch.rand(self.shape) * (end-start) + start
        self.stamp *= flat
        # print(self.stamp)
        return flat
    
    def bias(self):
        bias = torch.full(self.shape, params['bias'])
        self.stamp += bias
        # print(self.stamp)
        return bias
    
    def dark(self, time=obs_options['exp_time'], temprature=obs_options['exp_T']):
        dark_rate = params['dark_temp_A'] * 10 ** (params['dark_temp_slope'] * temprature)
        dark = time * dark_rate
        dark = torch.ones_like(self.stamp) * dark
        dark = torch.poisson(dark)
        self.stamp += dark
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
        self.stamp *= torch.poisson(cti)
        return cti

    def cti_trail(self):
        pass
    
    def readout_noise(self):
        readout = torch.randn(self.shape) * params['readout_noise_sigma']
        self.stamp += readout
        return readout
    
    def gain(self):
        gain = params['gain']
        self.stamp = self.stamp//gain
        return gain
    
    def _end(self):
        self.stamp = self.stamp.clamp(min=0, max=params['pixelvalue_max'])
        self.Stamp.flush(self.stamp, x=self.Stamp.x, y=self.Stamp.y)
        self.Stamp.to(torch.int32)
        return

    def run(self, objs):
        stamps = list()
        # handle with objs
        for obj in objs:
            if eff_options['shot_noise']:
                obj.stamp.value = self.shot_noise(obj.stamp.value)
            if eff_options['qe']:
                self.qe()
            stamps.append(obj.stamp)
        # handle with bg
        if eff_options['background']:
            self.background()
        # combine all objs and bg to one chip
        self.to_one_chip(stamps)

        # other effects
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
            self.readout_noise()
        if eff_options['gain']:
            self.gain()
        self._end()
        return self.Stamp
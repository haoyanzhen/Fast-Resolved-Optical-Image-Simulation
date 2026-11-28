import torch
from .config import *
from .object import Mockobject, StarList
from ._utils import Stamp, Logger


class CCDchip(object):
    def __init__(self, oloc=[0,0], logger=None, shape=None, random=True, eff_options:dict=None, obs_options:dict=None, seed_dict:dict=None):
        self.logger = logger if logger is not None else Logger()
        self._initial(oloc, shape)
        # effect option
        self.eff_options = EFF_OPTIONS if eff_options is None else eff_options

        # observation option
        self.obs_options = OBS_OPTIONS if obs_options is None else obs_options

        # seed
        self.seed_dict = CHIP_SEED if seed_dict is None else seed_dict
        self.random_seed = CHIP_SEED['chip_random_seed'] if not random else torch.randint(2**32-1,size=(1,))
        # self.logger.info(f"random seed in chip is: {self.random_seed}")
        torch.manual_seed(self.random_seed)
        
    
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
        bg = (k1 * xgrid + k2 * ygrid + b) * (self.obs_options['exp_time']/150)
        if bg.min() < 0:
            self.logger.warning("bg lower than 0: %.03f" % bg.min())
            bg = bg.clamp(min=0)
        # print(k1, k2, b)
        self.stamp += bg  # no shot noise because it is done after add with objects' flux.
        return bg

    def shot_noise(self, stamp=None):
        if stamp is None:
            stamp = self.stamp
        try:
            self.stamp = torch.poisson(stamp)
        except RuntimeError as e:
            self.logger.error(f"RuntimeError in CCDchip.shot_noise: {e}\nstamp value: {stamp}")
            self.stamp = torch.poisson(stamp.clamp(min=0))
        return self.stamp
        
    def qe(self, objs=None):
        torch.manual_seed(CHIP_SEED['qe'])
        pass
        torch.manual_seed(self.random_seed)
    
    def badpixel(self):
        torch.manual_seed(CHIP_SEED['badpixel'])
        badpixels_num = torch.rand(torch.numel(self.stamp))
        badpixels_num = badpixels_num[badpixels_num<params['badpixel_ratio']]
        badpixels_x = torch.randint(0, self.shape[0], sizep=badpixels_num)
        badpixels_y = torch.randint(0, self.shape[1], sizep=badpixels_num)
        self.stamp[badpixels_x, badpixels_y] *= 0
        torch.manual_seed(self.random_seed)

    def flat(self):
        torch.manual_seed(CHIP_SEED['flat'])
        start, end = params['flat_range']
        flat = torch.rand(self.shape) * (end-start) + start
        self.stamp *= flat
        torch.manual_seed(self.random_seed)
        # print(self.stamp)
        return flat
    
    def bias(self, badline=False):
        bias = torch.full(self.shape, params['bias'])
        if badline:
            badlines = torch.randint(0, self.shape[1], size=(torch.poisson(torch.tensor(self.shape[1]*params['badline_ratio'])).int(),))
            bias[:, badlines] *= torch.randint(50, 30000, size=badlines.size())
        self.stamp += bias
        # print(self.stamp)
        return bias
    
    def dark(self, hotpixel=False, time=None, temprature=None):
        time = self.obs_options['exp_time'] if time is None else time
        temprature = self.obs_options['exp_T'] if temprature is None else temprature
        dc_min = params['dark_temp_A'] * 10 ** (params['dark_temp_slope'] * temprature)
        dc_max = params['dc_max']
        k = params['dc_slope']
        torch.manual_seed(CHIP_SEED['dark'])
        dark_sample = (torch.rand(self.shape) * (dc_max**(k+1)-dc_min**(k+1)) + dc_min**(k+1))**(1/(k+1))
        if hotpixel:
            torch.manual_seed(CHIP_SEED['hotpixel'])
            dark_sample[dark_sample>10] = dark_sample[dark_sample>10] * torch.rand(1) / (time/150)
            dark = time * dark_sample
        else:
            dark = time * dark_sample
        torch.manual_seed(self.random_seed)
        dark = torch.poisson(dark)
        self.stamp += dark
        return dark
    
    def cti(self):
        start, end = params['cti_range']
        cti_array = torch.rand(self.obs_options['chip_full_size']) * (end-start) + start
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

    def run(self, objs=None):
        if type(objs) == list:
            stamps = list()
            # handle with objs
            if objs is not None:
                for obj in objs:
                    # # shot_noise for each object. Be replaced to total shot_noise. Result is the same.
                    # if self.eff_options['shot_noise']:
                    #     obj.stamp.value = self.shot_noise(obj.stamp.value)
                    if self.eff_options['qe']:
                        self.qe()
                    stamps.append(obj.stamp)
                # combine all objs and bg to one chip
                self.to_one_chip(stamps)
        elif type(objs) == StarList:
            self.to_one_chip([Stamp(objs.cal_images(), objs.stamp.x, objs.stamp.y)])
        elif isinstance(objs, Mockobject) and not isinstance(objs, StarList):
            self.to_one_chip([objs.stamp])

        # handle with bg
        if self.eff_options['background']:
            self.background()

        # total shot_noise for performance save
        if self.eff_options['shot_noise']:
            self.shot_noise()

        # other effects
        if self.eff_options['flat']:
            self.flat()
        if self.eff_options['bias']:
            self.bias(badline=self.eff_options['badline'])
        if self.eff_options['dark']:
            self.dark(self.eff_options['hotpixel'], self.obs_options['exp_time'], self.obs_options['exp_T'])
        if self.eff_options['cti']:
            self.cti()
        if self.eff_options['cti_trail']:
            self.cti_trail()
        if self.eff_options['readout_noise']:
            self.readout_noise()
        if self.eff_options['gain']:
            self.gain()
        self._end()
        return self.Stamp
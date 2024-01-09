import torch
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

class TelescopeOptics:
    def __init__(self):
        self.load_psf(self)
        pass

    def calculate_psf(self, x, y):
        r = torch.sqrt(x**2 + y**2)
        k = 2 * torch.pi / self.wavelength
        psf = (2 * torch.jn(1, k * self.diameter * r / (2 * self.focal_length)) / (k * self.diameter * r / (2 * self.focal_length)))**2
        for shape in self.reflector_shapes:
            psf *= shape.calculate_impact(r)
        return psf
    
    def load_psf(self, psf_path='psf8_1_1.csv'):
        psf = torch.tensor(pd.read_csv(psf_path).to_numpy())
        self.psf = RegularGridInterpolator((torch.linspace(-64,64,257),torch.linspace(-64,64,257)), psf, method='cubic')  # rescale
    
    def calculate_stamp_function(self, obj):
        stamp_cx = obj.x // 1
        stamp_cy = obj.y // 1
        stamp_dx = obj.x % 1
        stamp_dy = obj.y % 1
        stamp = torch.zeros(64,64)
        for i in torch.linspace(-32,32,65)[:-1]:
            for j in torch.linspace(-32,32,65)[:-1]:
                interpvalues = self.psf((torch.linspace(i-stamp_dx, i+1-stamp_dx, 10), torch.linspace(j-stamp_dy, j+1-stamp_dy, 10)))
                stamp[i+32,j+32] = self.sum_up(interpvalues)
        self.stamp /= self.sum_up(stamp)
    
    def sum_up(self, data):
        return torch.sum(data)
    
    def stamp_sampler(self, obj):
        sample = torch.random.choice(torch.arange(64*64), obj.flux, weight=self.stamp.view(-1))
        stamp = torch.unique(sample,return_counts=True).reshape(64,64)
        return stamp
    
    def calculate_stamp(self, obj):
        self.calculate_stamp_function(self, obj)
        return self.stamp_sampler(self, obj)
        
    
telescope = TelescopeOptics()
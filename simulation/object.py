import torch
from config import *


class Mockobject():
    def __init__(self, pixloc, mag, d=0, theta=0) -> None:
        super().__init__()
        self.location = pixloc
        self.x = pixloc[0] + d*torch.cos(torch.deg2rad(torch.tensor(theta)))
        self.y = pixloc[1] + d*torch.sin(torch.deg2rad(torch.tensor(theta)))
        self.d = d
        self.theta = theta
        self.mag = mag
        self.flux = params['standard_flux'] / 10 ** (self.mag/2.5)
        self.id = 0
    
    def load_stamp(self, stamp):
        self.stamp = stamp

        
class Star(Mockobject):
    def __init__(self, pixloc, mag, d=None, theta=None, spec=None) -> None:
        super().__init__(pixloc, mag, d, theta)
        self.type = 'star'
        self.spec = self.load_spec
    def load_spec(self):
        pass


class Galaxy(Mockobject):
    def __init__(self, pixloc, mag, size, kind, hlr, d=None, theta=None, **args):
        super().__init__(pixloc, mag, d, theta)
        self.type = 'galaxy'
        self.size = size
        self.kind = kind
        self.hlr = hlr
        self.spec = self.load_spec
    def load_spec(self):
        pass
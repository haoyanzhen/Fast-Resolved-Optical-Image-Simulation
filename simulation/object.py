import torch
from simulation.config import *


class Mockobject():
    def __init__(self, pixloc, mag=18) -> None:
        super().__init__()
        self.location = pixloc
        self.x = pixloc[0]
        self.y = pixloc[1]
        self.loc = pixloc
        self.mag = mag
        self.flux = params['standard_flux'] / 10 ** (self.mag/2.5)
        self.id = 0
    
    def load_stamp(self, stamp):
        self.stamp = stamp

        
class Star(Mockobject):
    def __init__(self, pixloc, mag, spec=None) -> None:
        super().__init__(pixloc, mag)
        self.type = 'star'
        self.spec = self.load_spec
    def load_spec(self):
        pass


class Galaxy(Mockobject):
    def __init__(self, pixloc, mag, size, kind, hlr, **args):
        super().__init__(pixloc, mag)
        self.type = 'galaxy'
        self.size = size
        self.kind = kind
        self.hlr = hlr
        self.spec = self.load_spec
    def load_spec(self):
        pass


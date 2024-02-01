import torch
from config import *


class Mockobject(object):
    def __init__(self, pixloc, mag) -> None:
        super().__init__(Mockobject)
        self.location = pixloc
        self.x = pixloc[0]
        self.y = pixloc[1]
        self.mag = mag
        self.flux = params['standard_flux'] / 10 ** (self.mag/2.5)
    
    def load_stamp(self, stamp):
        self.stamp = stamp

        
class Star(Mockobject):
    def __init__(self, location, mag, spec=None) -> None:
        super().__init__(Star)
        self.spec = self.load_spec
    def load_spec(self):
        pass


class Galaxy(Mockobject):
    def __init__(self, pixloc, mag, size, kind, hlr, **args):
        super().__init__(Galaxy, pixloc, mag)
        self.size = size
        self.kind = kind
        self.hlr = hlr
        self.spec = self.load_spec
    def load_spec(self):
        pass
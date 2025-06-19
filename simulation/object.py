import torch
from simulation.config import *


class Mockobject():
    def __init__(self, pixloc, mag=18) -> None:
        super().__init__()
        if torch.is_tensor(pixloc):
            self.loc = pixloc
        else:
            self.loc = torch.Tensor(pixloc)
        self.x = self.loc[0]
        self.y = self.loc[1]
        if torch.is_tensor(mag):
            self.mag = mag
        else:
            self.mag = torch.tensor(mag)
        self.flux = params['standard_flux'] / 10 ** (self.mag/2.5)
        self.id = 0
        self.device = self.x.device
    
    def load_stamp(self, stamp):
        self.stamp = stamp

    def to(self, device):
        self.loc = self.loc.to(device)
        self.x = self.x.to(device)
        self.y = self.y.to(device)
        self.mag = self.mag.to(device)
        self.flux = self.flux.to(device)
        self.device = device
    
        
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

class StarList(Mockobject):
    def __init__(self, tensor, spec=None) -> None:
        if tensor.size(1) != 3 or tensor.ndim != 2:
            raise ValueError('In StarList, Input tensor should be 2D with 3 columns')
        self.params = tensor
        self.x = tensor[:,0].reshape(-1, 1)
        self.y = tensor[:,1].reshape(-1, 1)
        self.mag = tensor[:,2].reshape(-1, 1)
        self.loc = tensor[:, :2]
        self.device = tensor.device

    def load_stamp(self, stampset):
        self.stamp = stampset

    def to(self, device):
        self.params = self.params.to(device)

    def __len__(self):
        return len(self.params)
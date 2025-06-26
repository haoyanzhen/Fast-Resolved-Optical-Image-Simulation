import torch
from simulation.config import *
from simulation._utils import Stamp
from typing import overload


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
        self.reference_flux = params['standard_flux'] / 10 ** (self.mag/2.5)
        self.id = 0
        self.device = self.x.device
    
    def load_stamp(self, stamp):
        self.stamp = stamp

    def to(self, device):
        self.loc = self.loc.to(device)
        self.x = self.x.to(device)
        self.y = self.y.to(device)
        self.mag = self.mag.to(device)
        self.reference_flux = self.reference_flux.to(device)
        self.device = device
    
        
class Star(Mockobject):
    def __init__(self, pixloc, mag, spec=None) -> None:
        super().__init__(pixloc, mag)
        self.type = 'star'
        self.spec = self.load_spec
        self.nstar = 1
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
        """generate a star list in one image containing x, y, mag

        Parameters
        ----------
        tensor : torch.Tensor
            star loc and mag parameters, dim=2, as[[x1, y1, mag1], [x2, y2, mag2],...]
        spec : _type_, optional
            star spectrum, by default None
        """
        if tensor.size(1) != 3 or tensor.ndim != 2:
            raise ValueError('In StarList, Input tensor should be 2D with 3 columns')
        self.params = tensor
        self.x = tensor[:,0].reshape(-1, 1)
        self.y = tensor[:,1].reshape(-1, 1)
        self.mag = tensor[:,2].reshape(-1, 1)
        self.loc = tensor[:,:2]
        self.device = tensor.device
        self.nstar = tensor.shape[0]
        self.reference_flux = params['standard_flux'] / 10 ** (self.mag/2.5)

    def load_stamp(self, stampset):
        self.stamp = stampset

    def to(self, device):
        super().to(device)
        self.params = self.params.to(device)

    def cal_images(self, stampvalues:torch.Tensor=None):
        """calculate images from stampvalues or self.stamp

        Args:
            stampvalues (torch.Tensor, optional): listed stamp values, size as (starnum, stampsize0, stampsize1). Defaults to None.

        Returns:
            torch.Tensor: added imgs, size as (img_num, img_size0, img_size1)
        """
        if stampvalues is None:
            stampvalues = self.stamp.value
        assert stampvalues.ndim == 3, "stamp values in StarList is expected to be (nstars, h, w)"
        imgs = stampvalues.sum(dim=0)
        return imgs

    def __len__(self):
        return len(self.params)


class StarBatch(StarList):
    def __init__(self, tensor, spec=None) -> None:
        """generate a star batched data in batched-size images. All images should be fully overlapped.

        Parameters
        ----------
        tensor : torch.Tensor
            star loc and mag parameters, dim=3, size as (imges, star num for each img, [x,y,mag])
        spec : _type_, optional
            star spectrum, by default None
        """
        assert tensor.ndim == 3, 'In StarBatch, Input tensor should be 3D as [img, star, starparams]'
        assert tensor.size(2) == 3, "In StarBatch, Input tensor's last dim should be 3 as [x,y,mag]"
        self.params = tensor
        self.x = tensor[:, :, 0].unsqueeze(-1)
        self.y = tensor[:, :, 1].unsqueeze(-1)
        self.mag = tensor[:, :, 2].unsqueeze(-1)
        self.loc = tensor[:, :, :2]
        self.nimg = tensor.shape[0]
        self.nstar = tensor.shape[1]
        self.device = tensor.device
        self.reference_flux = params['standard_flux'] / 10 ** (self.mag/2.5)
    
    @overload
    def load_stamp(self, stampvalues: Stamp) -> None : ...

    def load_stamp(self, stampvalues: torch.Tensor):
        # print("load stamp")
        if isinstance(stampvalues, Stamp):
            assert stampvalues.value.ndim == 4, "stampvalues should be sized as [img_num, star_num, img_h, img_w]"
            self.stamp = stampvalues
            # print("self.stamp: ", self.stamp)
        elif isinstance(stampvalues, torch.Tensor):
            assert stampvalues.ndim == 4, "stampvalues should be sized as [img_num, star_num, img_h, img_w]"
            self.stamp = Stamp(stampvalues)
        else:
            raise "Unsupported input data. Need to be simulation._utils.Stamp or torch.Tensor."
    
    def cal_images(self, stampvalues:torch.Tensor=None):
        """calculate images from stampvalues or self.stampvalues

        Args:
            stampvalues (torch.Tensor, optional): batched stamp values, size as (img_num, starnum, stampsize0, stampsize1). Defaults to None.

        Returns:
            torch.Tensor: added imgs, size as (img_num, img_size0, img_size1)
        """
        if stampvalues is None:
            stampvalues = self.stamp.value
        imgs = stampvalues.sum(dim=1)
        return imgs
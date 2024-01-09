import torch


class CCDchip(object):
    def __init__(self, stamp):
        self.stamp = stamp
        
    def qe(self):
        return
    
    def flat(self):
        self.stamp *= torch.random()
        return
    
    def bias(self, bias=50):
        self.stamp += bias
        return
    
    def dark(self):
        self.stamp += torch.norm()
        return
    
    def cti(self):
        self.stamp
        return
    
    def readout(self):
        self.stamp += torch.random()
        return
    
    def gain(self, gain=4):
        self.stamp = self.stamp//gain
        return
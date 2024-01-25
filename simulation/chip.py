import torch


class CCDchip(object):
    def __init__(self, shape):
        self.shape = shape
        self.stamp = torch.zeros(shape)
        
    def qe(self):
        
        return
    
    def flat(self, start, end):
        self.stamp *= torch.rand(self.shape) * (end-start) + start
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
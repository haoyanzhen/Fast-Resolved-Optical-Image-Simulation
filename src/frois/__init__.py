from .object import Star, Galaxy, StarList, StarBatch
from .optics import TelescopeOptics
from .chip import CCDchip
from .config import *
from ._utils import *
from .main import Image_Archiver, SimIterator, SimRandGenerator, SimReference


__all__ = [Star, Galaxy, StarList, StarBatch, TelescopeOptics, CCDchip, Stamp, Logger, 
           Image_Archiver, SimIterator, SimRandGenerator, SimReference]

__version__ = "0.1.0"

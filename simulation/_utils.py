import numpy as np
import torch

def gaussian2D(loc, mu1, mu2, rou, sigma1, sigma2):
    return ((2 * np.pi * sigma1 * sigma2 * (1-rou**2)**0.5) * \
            np.exp(-1/(2*(1-rou**2)) * ((loc[0]-mu1)**2/sigma1**2 - \
                                            (2*rou*(loc[0]-mu1)*(loc[1]-mu2))/(sigma1*sigma2) + \
                                            (loc[1]-mu2)**2/sigma2**2)))
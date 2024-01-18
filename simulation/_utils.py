import numpy as np
import torch

def gaussian2D(loc, mu1, mu2, rou, sigma1, sigma2):
    return ((2 * np.pi * sigma1 * sigma2 * (1-rou**2)**0.5) * \
            np.exp(-1/(2*(1-rou**2)) * ((loc[0]-mu1)**2/sigma1**2 - \
                                            (2*rou*(loc[0]-mu1)*(loc[1]-mu2))/(sigma1*sigma2) + \
                                            (loc[1]-mu2)**2/sigma2**2)))

def gaussian2D_s1(loc, a, mu1, mu2, sigma):
    return a * np.exp(-((loc[0]-mu1)**2+(loc[1]-mu2)**2)/(2*sigma**2))

def gaussian2D_s2(loc, a, mu1, mu2, sigma1, sigma2):
    return a * np.exp(-(loc[0]-mu1)**2/(2*sigma1**2)-(loc[1]-mu2)**2/(2*sigma2**2))

def gaussian2D_s3(loc, a, mu1, mu2, sigma1, sigma2, rou):
    return (a * np.exp(-1/(2*(1-rou**2)) * ((loc[0]-mu1)**2/sigma1**2 - \
                                            (2*rou*(loc[0]-mu1)*(loc[1]-mu2))/(sigma1*sigma2) + \
                                            (loc[1]-mu2)**2/sigma2**2)))
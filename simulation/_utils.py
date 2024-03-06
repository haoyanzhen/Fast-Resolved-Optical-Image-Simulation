import numpy as np
import torch
import os
from config import *


#############################
# Stamp Class
#############################
class Stamp:
    def __init__(self, data, x, y) -> None:
        self.flush(data, x, y)

    def flush(self, data, x, y):
        if not type(data) is torch.Tensor:
            data = torch.tensor(data)
        self.value = data
        self.x = x
        self.y = y
        self.loc = (x, y)
        w, h = data.shape
        self.w = w
        self.h = h
        self.shape = (w, h)
        self.cx = x + w/2
        self.cy = y + h/2
        self.center = (self.cx, self.cy)
        self.area = w * h

    def overlaparea(self, stamp):
        left = max(self.x, stamp.x)
        right = min(self.x+self.w, stamp.x+stamp.w)
        bottom = max(self.y, stamp.y)
        top = min(self.y+self.h, stamp.y+stamp.h)
        return (right-left) * (top-bottom)

    def add(self, stamp, clip=False, replace=False):
        left = min(self.x, stamp.x)
        right = max(self.x+self.w, stamp.x+stamp.w)
        bottom = min(self.y, stamp.y)
        top = max(self.y+self.h, stamp.y+stamp.h)
        shape = (right-left, top-bottom)
        data = torch.zeros(shape)
        data[self.x-left:self.x-left+self.w, self.y -
             bottom:self.y-bottom+self.h] += self.value
        data[stamp.x-left:stamp.x-left+stamp.w, stamp.y -
             bottom:stamp.y-bottom+stamp.h] += stamp.value
        if clip:
            data = data[self.x-left:self.x-left+self.w, self.y -
                        bottom:self.y-bottom+self.h]
            left = self.x
            bottom = self.y
        if replace:
            self.flush(data, left, bottom)
        return Stamp(data, left, bottom)
    
    def to(self, dtype):
        self.value = self.value.to(dtype)
        return self.value

    def __add__(self, stamp):  #TODO
        return self.add(stamp)
    
    def __mul__(self, stamp):
        return self.overlaparea(self, stamp)

#############################
# gaussian function
#############################
def gaussian2D(loc, mu1, mu2, rou, sigma1, sigma2):
    return ((2 * np.pi * sigma1 * sigma2 * (1-rou**2)**0.5) * \
            np.exp(-1/(2*(1-rou**2)) * ((loc[0]-mu1)**2/sigma1**2 - \
                                            (2*rou*(loc[0]-mu1)*(loc[1]-mu2))/(sigma1*sigma2) + \
                                            (loc[1]-mu2)**2/sigma2**2)))

def gaussian2D_s1(loc, a, mu1, mu2, sigma):
    return a * np.exp(-((loc[0]-mu1)**2+(loc[1]-mu2)**2)/(2*sigma**2))

def gaussian2D_s2(loc, a, mu1, mu2, sigma1, sigma2):
    return a * np.exp(-(loc[0]-mu1)**2/(2*sigma1**2)-(loc[1]-mu2)**2/(2*sigma2**2))

def gaussian2D_s2x(x, y, a, mu1, mu2, sigma1, sigma2):
    return a * np.exp(-(x-mu1)**2/(2*sigma1**2)-(y-mu2)**2/(2*sigma2**2))

def gaussian2D_s2p(x, y, a, mu1, mu2, sigma1, sigma2):
    return a * np.exp(-x**2/(2*sigma1**2)-y**2/(2*sigma2**2))

def gaussian2D_s3(loc, a, mu1, mu2, sigma1, sigma2, rou):
    return (a * np.exp(-1/(2*(1-rou**2)) * ((loc[0]-mu1)**2/sigma1**2 - \
                                            (2*rou*(loc[0]-mu1)*(loc[1]-mu2))/(sigma1*sigma2) + \
                                            (loc[1]-mu2)**2/sigma2**2)))
    

#############################
# error class
#############################
class CheckInputError(BaseException):
    def __init__(self, message) -> None:
        self.message = message
        super().__init__(self.message)
    
    def __str__(self) -> str:
        return f'CheckInputError: {self.message}'
    

#############################
# useful function
#############################
# check dir exists and create new
def checkdir(path):
    dir, name = os.path.split(path)
    if not os.path.exists(dir):
        print(f"NO existing dir path: {dir}. A new directory will be made.")
        os.makedirs(dir)
    return

#############################
# logger
#############################
class Logger():
    def __init__(self) -> None:
        pass

    def t1(self, title):
        return print(LOG_TITLE['1'] + '\n' + title + '\n' + LOG_TITLE['1'])

    def t2(self, title):
        return print(LOG_TITLE['2'] + '\n' + title + '\n' + LOG_TITLE['2'])

    def t3(self, title):
        len_title = len(LOG_TITLE['3'])
        split_idx = len_title // 2
        return print(LOG_TITLE['3'][:split_idx] + title + LOG_TITLE['3'][split_idx:])

    def t4(self, title):
        len_title = len(LOG_TITLE['4'])
        split_idx = len_title // 2
        return print(LOG_TITLE['4'][:split_idx] + title + LOG_TITLE['4'][split_idx:])

    def error(self, msg):
        return print("ERROR:: " + msg)
    
    def warning(self, msg):
        return print("WARNING:: " + msg)
    
    def data(self, msg):
        return print("DATA:: " + msg)
    
    def info(self, msg):
        return print("INFO:: " + msg)
    

# useful small function
def number2title(number):
    number = float(number)
    digit = int(np.log10(number)//1)
    number = str(number)
    if number.startswith('0'):
        decimal_part = number.split('.')[1]
        numerical_value = decimal_part.strip('0')
    elif int(number.split('.')[1]) == 0:
        numerical_value = number.split('.')[0].rstrip('0')
    else:
        numerical_value = number.replace('.', '')
    numerical_value = int(numerical_value)
    return "%dP%d" % (numerical_value, digit)
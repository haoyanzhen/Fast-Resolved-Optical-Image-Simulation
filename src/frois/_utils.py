import numpy as np
import torch
import os
from .config import *


#############################
# Stamp Class
#############################
class Stamp:
    def __init__(self, data, x=0, y=0) -> None:
        if type(data) in [tuple, list] and len(data) == 2:
            # print(f"type of data in stamp: {type(data)}. Creating new stamp with zeros")
            data = torch.zeros(data)
        self.flush(data, x, y)

    def flush(self, data, x=0, y=0):
        if not type(data) is torch.Tensor:
            data = torch.tensor(data)
        self.value = data
        if type(x) is not int or type(y) is not int:
            raise StampOriginWarning('Stamp origin is not integal')
        self.x = x
        self.y = y
        self.loc = (x, y)
        if data.ndim == 3:
            self.len = data.shape[0]
        # Tensor axes are (y, x); geometric dimensions are (width, height).
        h, w = data.shape[-2:]
        self.w = w
        self.h = h
        self.shape = (w, h)
        self.cx = x + w/2
        self.cy = y + h/2
        self.center = (self.cx, self.cy)
        self.area = w * h

    def to(self, device):
        value = self.value.to(device)
        x = self.x.to(device)
        y = self.y.to(device)
        self.flush(value, x, y)

    def overlaparea(self, stamp):
        left = max(self.x, stamp.x)
        right = min(self.x+self.w, stamp.x+stamp.w)
        bottom = max(self.y, stamp.y)
        top = min(self.y+self.h, stamp.y+stamp.h)
        return (right-left) * (top-bottom)
    
    def self_add(self):
        if hasattr(self, 'len') and self.value.ndim == 3:
            self.value = self.value.sum(dim=0)
        return self

    def add(self, stamp, clip=False, replace=False):
        if hasattr(self, 'len') and self.value.ndim == 3:
            self.self_add()
        left = min(self.x, stamp.x)  # x对应左，则默认x为第二轴，因为第二轴表示左右
        right = max(self.x+self.w, stamp.x+stamp.w)
        bottom = min(self.y, stamp.y)
        top = max(self.y+self.h, stamp.y+stamp.h)
        shape = (top-bottom, right-left)
        data = torch.zeros(shape, device=self.value.device)
        data[self.y - bottom:self.y-bottom+self.h, self.x-left:self.x-left+self.w] += self.value  # 在2D数据里，第一轴是上下，第二轴才是左右，这里的索引反了
        data[stamp.y - bottom:stamp.y-bottom+stamp.h, stamp.x-left:stamp.x-left+stamp.w] += stamp.value
        if clip:
            data = data[self.y-bottom:self.y-bottom+self.h, self.x-left:self.x-left+self.w]
            left = self.x
            bottom = self.y
        if replace:
            self.flush(data, left, bottom)
        return Stamp(data, left, bottom)
    
    def to(self, dtype):
        self.value = self.value.to(dtype)
        return self.value
    
    def copy(self):
        return Stamp(self.value, self.x, self.y)

    def __add__(self, stamp):  #TODO
        return self.add(stamp)
    
    def __mul__(self, stamp):
        return self.overlaparea(self, stamp)
    
    def __len__(self):
        return len(self.value)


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
    if isinstance(a, torch.Tensor):
        return a * torch.exp(-(x-mu1)**2/(2*sigma1**2)-(y-mu2)**2/(2*sigma2**2)) 
    else:
        return a * np.exp(-(x-mu1)**2/(2*sigma1**2)-(y-mu2)**2/(2*sigma2**2))

def gaussian2D_s2xt(x, y, a, mu1, mu2, sigma1, sigma2):
    return a * torch.exp(-(x-mu1)**2/(2*sigma1**2)-(y-mu2)**2/(2*sigma2**2))

def gaussian2D_s2p(x, y, a, mu1, mu2, sigma1, sigma2):
    return a * np.exp(-x**2/(2*sigma1**2)-y**2/(2*sigma2**2))

def gaussian2D_s3(loc, a, mu1, mu2, sigma1, sigma2, rou):
    return (a * np.exp(-1/(2*(1-rou**2)) * ((loc[0]-mu1)**2/sigma1**2 - \
                                            (2*rou*(loc[0]-mu1)*(loc[1]-mu2))/(sigma1*sigma2) + \
                                            (loc[1]-mu2)**2/sigma2**2)))

def gaussian2D_trible(loc, a, mu1, mu2, sigma1, sigma2, 
                           ap, mu1p, mu2p, sigma1p, sigma2p,
                           app, mu1pp, mu2pp, sigma1pp, sigma2pp):
    return (gaussian2D_s2(loc, a, mu1, mu2, sigma1, sigma2) 
            + gaussian2D_s2(loc, ap, mu1p, mu2p, sigma1p, sigma2p)
            + gaussian2D_s2(loc, app, mu1pp, mu2pp, sigma1pp, sigma2pp))

def gaussian2D_tirblex(x, y, a, mu1, mu2, sigma1, sigma2, 
                           ap, mu1p, mu2p, sigma1p, sigma2p,
                           app, mu1pp, mu2pp, sigma1pp, sigma2pp):
    return (gaussian2D_s2x(x, y, a, mu1, mu2, sigma1, sigma2) 
            + gaussian2D_s2x(x, y, ap, mu1p, mu2p, sigma1p, sigma2p)
            + gaussian2D_s2x(x, y, app, mu1pp, mu2pp, sigma1pp, sigma2pp))

#############################
# error class
#############################
class CheckInputError(BaseException):
    def __init__(self, message) -> None:
        self.message = message
        super().__init__(self.message)
    
    def __str__(self) -> str:
        return f'CheckInputError: {self.message}'
    
class StampOriginWarning(UserWarning):
    def __init__(self, message):
        self.message = message
        super().__init__(self.message)
    
    def __str__(self):
        return f'StampOriginWarning: {self.message}'
    
class ObjectLocationWarning(UserWarning):
    def __init__(self, message) -> None:
        self.message = message
        super().__init__(self.message)
    
    def __str__(self) -> str:
        return f'ObjectLocationError: {self.message}'

class NormalizationWarning(UserWarning):
    def __init__(self, message) -> None:
        self.message = message
        super().__init__(self.message)
    
    def __str__(self) -> str:
        return f'NormalizationWarning: {self.message}'


#############################
# logger
#############################
class Logger():
    def __init__(self, output_method='default') -> None:
        self.output_method = output_method

    def t1(self, title, **kwargs):
        return self.output(LOG_TITLE['1'] + '\n' + title + '\n' + LOG_TITLE['1'], **kwargs)

    def t2(self, title, **kwargs):
        return self.output(LOG_TITLE['2'] + '\n' + title + '\n' + LOG_TITLE['2'], **kwargs)

    def t3(self, title, **kwargs):
        len_title = len(LOG_TITLE['3'])
        split_idx = len_title // 2
        return self.output(LOG_TITLE['3'][:split_idx] + title + LOG_TITLE['3'][split_idx:], **kwargs)

    def t4(self, title, **kwargs):
        len_title = len(LOG_TITLE['4'])
        split_idx = len_title // 2
        return self.output(LOG_TITLE['4'][:split_idx] + title + LOG_TITLE['4'][split_idx:], **kwargs)

    def error(self, msg, **kwargs):
        return self.output("ERROR:: " + msg, **kwargs)
    
    def warning(self, msg, **kwargs):
        return self.output("WARNING:: " + msg, **kwargs)
    
    def data(self, msg, **kwargs):
        return self.output("DATA:: " + msg, **kwargs)
    
    def info(self, msg, **kwargs):
        return self.output("INFO:: " + msg, **kwargs)
    
    def progressbar(self, msg, **kwargs):
        return self.output("\rprogressbar:: " + msg, **kwargs)
    
    def output(self, msg, **kwargs):
        if self.output_method == 'default':
            return print(msg, **kwargs)
        elif self.output_method == 'file':
            pass
        elif self.output_method in ['none', 'None', 'no']:
            pass
    

#############################
# useful function
#############################
# check dir exists and create new
def checkdir(path, makenew=False):
    if len(path.split('.')) > 1:
        dir, name = os.path.split(path)
    elif len(path.split('.')) == 1:
        dir = path
    else:
        print("dir path error in checkdir: ", dir)
    if os.path.exists(dir):
        return True
    else:
        print(f"NO existing dir path: {dir}.")
        if makenew:
            try:
                os.makedirs(dir)
                print("make dir: ", dir)
            except FileNotFoundError:
                checkdir(dir, makenew=makenew)
                os.makedirs(dir)
                print("make dir: ", dir)
        return False

# 将任意数字编为易读的str格式
"""
def number2title(number):
    number = float(number)
    number = round(number, 3)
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
"""
def number2title(number):
    number = float(number)
    number = '%.03f' % number
    number = number.rstrip('0')
    if len(number.split('.')[0]) == 1:
        number = '0' + number
    elif len(number.split('.')[0]) > 2:
        raise ValueError
    number = number.replace('.', '')
    return number

# 将秒数转化为时分秒的格式
def s2hms(second):
    h = second // 3600
    m = (second - h*3600) // 60
    s = second % 60
    return (h, m, s)

#############################
# calibration function
#############################
# standard flux
def standard_flux(opts, full_exposure_mag=18):
    if isinstance(opts, np.ndarray):
        opts = np.copy(opts)
    elif isinstance(opts, torch.Tensor):
        opts = opts.clone()
    else:
        opts = opts
    from scipy.integrate import dblquad
    center = 0.5
    if len(opts) == 5:
        opts[[1,2]] += center - 128.5
        flux, _ = dblquad(gaussian2D_s2x, 0, 1, 0, 1, opts)
    elif len(opts) == 15:
        opts[[1,2,6,7,11,12]] += center - 128.5
        flux, _ = dblquad(gaussian2D_tirblex, 0, 1, 0, 1, opts)

    # 将18等星位于像素中心时的像素值定为65535， 并将标准流量值定在0等星
    standard_flux_magnumber = (65535/flux) * 10 **(full_exposure_mag/2.5)
    return standard_flux_magnumber

# turn mag metrix to flux metrix
def mag2flux(mag, fracmetrix):
    try:
        if np.abs(fracmetrix.sum() - 1) > 0.2:
            raise NormalizationWarning(message="Sum of fracmetrix is far away from 1 at least 0.2. To keep the mag zero point, it's necessary to normalize the fracmatrix.")
    except ValueError:
        pass
    return params['standard_flux'] / (10 ** (mag/2.5)) * fracmetrix

# turn flux metrix to mag metrix
def flux2mag(totalflux):
    return 2.5 * np.log10(params['standard_flux']/totalflux)

# confirm range of HLR
def range_HLR():
    # unit in pc
    HLR_list = [100, 500, 1000, 2000, 4000, 8000, 15000, 30000]
    # unit in Mpc
    distance_list = [1, 10, 30, 60, 100, 150, 200, 260, 320, 380, 450, 520, 590, 670, 750, 830, 920, 1010, 1100, 1200, 1400, 1600, 1800, 2000, 2500, 3000, 4000, 5000, 6000, 7000, 8000]
    HLR_pixel_list = []
    for h in HLR_list:
        for d in distance_list:
            # unit in pixel
            HLR_pixel_list.append(h/(d*1000000) *(3600*180/74/0.001/np.pi))
    HLR_pixel_list = np.array(HLR_pixel_list)
    HLR_pixel_list.sort()
    return HLR_pixel_list


#############################
# time limit decorator for functions
#############################
'''
import threading
from functools import wraps
from queue import Queue, Empty
from scipy.optimize import curve_fit


class TimelongException(BaseException):
    def __init__(self, message=None) -> None:
        self.message = message
        super().__init__(self.message)
    
    def __str__(self) -> str:
        return f'TimelongException: Time out of setting in config: {CHIP_SIM["time_restrict"]}'

def time_limit(seconds):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            def worker(q, *args, **kwargs):
                try:
                    result = func(*args, **kwargs)
                    q.put((True, result))
                except Exception as e:
                    q.put((False, e))

            q = Queue()
            t = threading.Thread(target=worker, args=(q,) + args, kwargs=kwargs)
            t.start()
            t.join(seconds)
            # two judgement ways
            if t.is_alive():
                return "Function execution exceeded the time limit"
            try:
                success, result = q.get_nowait()
                if success:
                    return result
                else:
                    raise result
            except Empty:
                raise TimelongException()
        return wrapper
    return decorator

@time_limit(CHIP_SIM['time_restrict'])
def curve_fit_time_limited(*args, **kwargs):
    return curve_fit(*args, **kwargs)

import concurrent.futures


def time_limit_concurrent(seconds):
    def decorator(func):
        def wrapper(*args, **kwargs):
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(func, *args, **kwargs)
                try:
                    result = future.result(timeout=seconds)
                except concurrent.futures.TimeoutError:
                    raise TimelongException("Function execution exceeded the time limit")
                return result
        return wrapper
    return decorator

@time_limit_concurrent(CHIP_SIM['time_restrict'])
def curve_fit_time_limited2(*args, **kwargs):
    return curve_fit(*args, **kwargs)
'''

import torch
from torch import Tensor
import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
from scipy.integrate import quad, dblquad
from ._utils import *
from .config import CHIP_SIM, FILE_DIR
from .object import *
import os
import h5py
import re
from typing import overload
import warnings
from torch import erf
import math


os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
class TelescopeOptics:
    def __init__(self, logger=None, device='cpu'):
        # self.load_psf(self)
        if logger is None:
            self.logger = Logger()
        else:
            self.logger = logger
        self.logger.t2("Telescope Optic Class creation")
        self.device = device

    """
    def _calculate_psf(self, x, y):
        r = torch.sqrt(x**2 + y**2)
        k = 2 * torch.pi / self.wavelength
        psf = (2 * torch.jn(1, k * self.diameter * r / (2 * self.focal_length)
                            ) / (k * self.diameter * r / (2 * self.focal_length)))**2
        for shape in self.reflector_shapes:
            psf *= shape.calculate_impact(r)
        return psf
    """

    def load_psf(self, psfinfo='./psf8_1_1.csv'):
        if psfinfo == './psf8_1_1.csv':
            self.psf = pd.read_csv(psfinfo, index_col=0)
            self.psf = self.psf.to_numpy()
        elif type(psfinfo) == list:
            psf_file, *psf_keys = psfinfo
            psf_key = "/".join(psf_keys)
            with h5py.File(psf_file, 'r') as f:
                self.psf = f[psf_key][:]
        return self.psf

    def shannon_rebuild_psf(self):
        psf_size = max(self.psf.shape)
        shannon_interp = [[quad(np.sinc, i-0.5-n, i+0.5-n)[0] 
                           for i in range(psf_size)] 
                           for n in range(psf_size)]
        shannon_interp_inverse = np.linalg.inv(np.array(shannon_interp))
        self.psf = np.dot(np.dot(shannon_interp_inverse, self.psf), shannon_interp_inverse)
        self.logger.info(f"shannon_rebuild_psf:: psf_size: {psf_size}  > Shannon rebuild succ!")
        return self.psf

    def fitting_gaussian(self, sigma_scale=True):
        self.logger.t4('fitting gaussian single')
        x, y = np.meshgrid(np.arange(self.psf.shape[0]), np.arange(self.psf.shape[1]))
        loc = np.concatenate([x.reshape(1,-1),y.reshape(1,-1)], axis=0)
        psf = np.array(self.psf).reshape(-1)
        bounds = ([0, 120, 120, 0.5, 0.5], [1, 136, 136, 2, 2])
        p0 = (0.5, 128, 128, 1, 1)
        popts, pcov = curve_fit(gaussian2D_s2, loc, psf, bounds=bounds, p0=p0)
        _fit = gaussian2D_s2(loc, *popts).reshape(256,256)
        _mse = (self.psf-_fit) ** 2
        _mse = _mse[118:138,118:138]
        _mse = _mse.mean() ** 0.5
        # pixel center location correction
        popts[1], popts[2] = popts[1] + 0.5, popts[2] + 0.5
        # variance correction
        self.sigma_scale_coeff = 1/(2*np.log(2) * popts[3] * popts[4])**0.5
        self.logger.info(f"scale coefficient(new sigma / fit sigma): {self.sigma_scale_coeff}")
        if sigma_scale:
            popts[[3,4]] *= self.sigma_scale_coeff
            # integral normalization
            popts[[0]] /= self.sigma_scale_coeff**2
        # calculate standard flux
        if hasattr(self, "standard_flux"):
            self.logger.info(f"replace old standard flux: {self.standard_flux}")
        self.standard_flux = standard_flux(popts)
        self.logger.info(f"calculate new standard flux: {self.standard_flux}")

        self.logger.info(f'single gaussian fitting result: best opts: {popts}, mse: {_mse}')
        self.goptsS = torch.from_numpy(popts)  # gaussian opts Single
        return popts, _mse
    
    def fitting_gaussian_trible(self, sigma_scale=True):
        self.logger.t4('fitting gaussian trible')
        psf = self.psf
        opts, _ = self.fitting_gaussian(sigma_scale=False)

        x,y = np.meshgrid(np.arange(psf.shape[0]), np.arange(psf.shape[1]))
        loc = np.concatenate([x.reshape(1,-1),y.reshape(1,-1)], axis=0)
        bounds = ([-1, 120, 120, 0.5, 0.5, -1, 120, 120, 0.5, 0.5, -1, 120, 120, 0.5, 0.5],
                  [1, 135, 135, 10, 10, 1, 135, 135, 10, 10, 1, 135, 135, 10, 10])
        p0_A, _, _, p0_sigma, _ = opts
        p0_A *= np.linspace(-2,2,21)
        p0_sigma *= np.linspace(0,2,11)[1:]
        p0_list = []
        for _p0_A in p0_A:
            for _p0_sigma in p0_sigma:
                p0_list.append([_p0_A, 128,128, _p0_sigma, _p0_sigma])
        p0_list = np.array(p0_list)
        p0_list_index = np.arange(p0_list.shape[0])
        best_mse = 1
        best_opts = np.zeros(15)
        for i in range(100):
            _p0 = np.random.choice(p0_list_index, 3, replace=True)
            _p0 = p0_list[_p0]
            try:
                # _opts, cov = curve_fit_time_limited(gaussian2D_trible, loc, psf.reshape(-1), p0=_p0.reshape(-1))
                _opts, cov = curve_fit(gaussian2D_trible, loc, psf.reshape(-1), p0=_p0.reshape(-1), bounds=bounds)
                _fit = gaussian2D_trible(loc, *_opts).reshape(256,256)
                _mse = (psf-_fit) ** 2
                _mse = _mse[118:138,118:138]
                _mse = _mse.mean() ** 0.5
                if _mse < best_mse:
                    best_mse = _mse
                    best_opts = _opts
                    # best_fit = _fit
                    if best_mse < 1.5e-4:
                        break
                elif best_mse < 2e-4 and np.abs(best_mse - _mse) < 1e-5:
                    break
            except Exception or TimelongException:
                continue
        self.logger.info(f"fitting_gaussian_trible:: \n_p0: {_p0}\nmse: {best_mse}\nbest opts: {best_opts}")
        # pixel center location correction
        best_opts[[1,2,6,7,11,12]] += 0.5
        # variance correction
        if sigma_scale:
            best_opts[[3,4,8,9,13,14]] *= self.sigma_scale_coeff  # sigma_scale_coeff is generated while fitting single gaussian for p0
            # integral normalization
            best_opts[[0,5,10]] /= self.sigma_scale_coeff**2
        # calculate standard flux
        if hasattr(self, "standard_flux"):
            self.logger.info(f"replace old standard flux: {self.standard_flux}")
        self.standard_flux = standard_flux(best_opts)
        self.logger.info(f"calculate new standard flux: {self.standard_flux}")

        self.goptsT = torch.from_numpy(best_opts)  # gaussian opts Trible
        return best_opts, best_mse
    
    def initial_psf(self, psfinfo=CHIP_SIM['psf'], read_fit_file=True, opts_file=None, auto_save=False, shannon_rebuild=True, trible_gaussian=True, require_mse=False):
        self.logger.t3('initial psf')
        if opts_file is None:
            shannon_stat = ('s' if shannon_rebuild else '')
            gaussian_num = (3 if trible_gaussian else 1)
            psf_id = re.findall(r'\d+', '_'.join(psfinfo))
            psf_id.pop(1)
            opts_file = 'psf' + '_'.join(psf_id) + f'_fit_{shannon_stat}{gaussian_num}.npy'
            opts_file = os.path.join(FILE_DIR['psf_fit_dir'], opts_file)
            self.logger.info(f'check opt file path: {opts_file}')
        if os.path.exists(opts_file) and opts_file.endswith('npy') and read_fit_file:
            self.logger.info('load psf fitting params from old file...')
            opts = np.load(opts_file)
            if self.device is not None:
                opts = torch.from_numpy(opts).to(self.device)
                self.standard_flux = standard_flux(opts)
            if trible_gaussian:
                self.goptsT = opts
            else:
                self.goptsS = opts
            if require_mse:
                self.load_psf(psfinfo)
                self.shannon_rebuild_psf()
                x,y = np.meshgrid(np.arange(self.psf.shape[0]), np.arange(self.psf.shape[1]))
                loc = np.concatenate([x.reshape(1,-1),y.reshape(1,-1)], axis=0)
                opts_s = opts.clone().numpy()
                # scale back
                self.fitting_gaussian()  # calculate self.sigma_scale_coeff
                if len(opts) == 5:
                    # pixel center location anti-correction
                    opts_s[1], opts_s[2] = opts_s[1] - 0.5, opts_s[2] - 0.5
                    # variance anti-correction
                    opts_s[[3,4]] /= self.sigma_scale_coeff
                    opts_s[0] *= self.sigma_scale_coeff**2
                    # fit value
                    _fit = gaussian2D_s2(loc, *opts).reshape(256,256)
                elif len(opts) == 15:
                    # pixel center location anti-correction
                    opts_s[1], opts_s[2] = opts_s[1] - 0.5, opts_s[2] - 0.5
                    opts_s[6], opts_s[7] = opts_s[6] - 0.5, opts_s[7] - 0.5
                    opts_s[11], opts_s[12] = opts_s[11] - 0.5, opts_s[12] - 0.5
                    # variance anti-correction
                    opts_s[[3,4,8,9,13,14]] /= self.sigma_scale_coeff
                    opts_s[[0,5,10]] *= self.sigma_scale_coeff**2
                    # fit value
                    _fit = gaussian2D_trible(loc, *opts_s).reshape(256,256)
                _mse = (self.psf-_fit) ** 2
                _mse = _mse[118:138,118:138]
                _mse = _mse.mean() ** 0.5
                return opts, _mse
            else:
                return opts
        else:
            if opts_file is not None and read_fit_file and not os.path.exists(opts_file):
                warnings.warn(f'opts file not exists: {opts_file}')
            self.load_psf(psfinfo)
            if shannon_rebuild:
                self.shannon_rebuild_psf()
            _mse = 1
            while _mse > 2e-3:
                if trible_gaussian:
                    opts, _mse = self.fitting_gaussian_trible()
                else:
                    opts, _mse = self.fitting_gaussian()
            if auto_save and _mse < 7e-4:
                np.save(opts_file, opts)
            if self.device == 'cuda':
                opts = torch.from_numpy(opts).to(self.device)
            if require_mse:
                return opts, _mse
            else:
                return opts
    
    def load_gopts(self, gopts, full_exposure_mag):
        if len(gopts) == 5:
            self.goptsS = gopts.float() if torch.is_tensor(gopts) else torch.tensor(gopts).float()
            self.goptsS[1:3] = self.goptsS[1:3] + 128.5
            self.standard_flux = standard_flux(self.goptsS, full_exposure_mag)
        elif len(gopts) == 15:
            self.goptsT = gopts.float() if torch.is_tensor(gopts) else torch.tensor(gopts).float()
            self.goptsT[1::5] = self.goptsT[1::5] + 128.5
            self.goptsT[2::5] = self.goptsT[2::5] + 128.5
            self.standard_flux = standard_flux(self.goptsT, full_exposure_mag)
        else:
            raise ValueError("gopts should have length of 5 or 15, sperately meaning single & trible gaussian function. [A, mu_x, mu_y, sigma_x, sigma_y]")
        return print("load gaussian opts success.")

    def pixel_scipy_integrator(self, obj, stamp, opts=None, withmag=True, obj_load_stamp=False, output_value=False):
        if opts is None:
            opts = self.goptsS
        x, y = np.meshgrid(np.arange(stamp.x, stamp.x+stamp.w), np.arange(stamp.y, stamp.y+stamp.h))
        x = x.reshape(-1)
        y = y.reshape(-1)
        # psf center location correction
        a, mu1, mu2, sigma1, sigma2 = opts
        mu1 = obj.x - 128.5 + mu1
        mu2 = obj.y - 128.5 + mu2
        pix = []
        for idx in range(len(x)):
            integral, error = dblquad(gaussian2D_s2x, y[idx], y[idx]+1, x[idx], x[idx]+1, args=(a, mu1, mu2, sigma1, sigma2))
            pix.append(integral)
        pix = np.array(pix).reshape(stamp.h, stamp.w)

        if withmag:
            if obj.mag.device != self.device:
                obj.mag = obj.mag.to(self.device)
            pix = self.paint_with_mag(pix, obj.mag)
        newstamp = Stamp(pix, stamp.x, stamp.y)
        if obj_load_stamp:
            obj.load_stamp(newstamp)

        if output_value:
            return pix
        else:
            return newstamp
    
    def pixel_taylor_integrator(self, obj: Mockobject, stamp, opts=None, center_mask=6, nomask=True, integral_order=2, withmag=True, obj_load_stamp=False, output_value=False):
        if opts is None:
            opts = self.goptsS
        if opts.device != self.device:
            opts = opts.to(self.device)
        if obj.device != self.device:
            obj.to(self.device)
        if stamp.value.device != self.device:
            stamp.to(self.device)
        # Evaluate in local coordinates to avoid cancellation at large CCD origins.
        a, mu1, mu2, sigma1, sigma2 = opts
        mu1 = (obj.x - stamp.x) + (mu1 - 128.5)
        mu2 = (obj.y - stamp.y) + (mu2 - 128.5)
        x_array = (torch.arange(stamp.w * 5, device=self.device, dtype=opts.dtype) + .5) / 5
        y_array = (torch.arange(stamp.h * 5, device=self.device, dtype=opts.dtype) + .5) / 5
        x_array, y_array = torch.meshgrid(x_array, y_array, indexing='xy')
        x_array, y_array = x_array.flatten(), y_array.flatten()
        f = gaussian2D_s2xt(x_array, y_array, *(a, mu1, mu2, sigma1, sigma2))
        if integral_order not in (1, 2):
            raise ValueError("Expected integral_order 1 or 2")
        # On a symmetric subcell the first moments vanish.
        step = 1 / 5
        grid_integral = f * step**2
        if integral_order == 2:
            lap = ((x_array - mu1).square() / sigma1**4 - 1 / sigma1**2
                   + (y_array - mu2).square() / sigma2**4 - 1 / sigma2**2)
            if not nomask:
                mask = ((x_array - (obj.x - stamp.x)).abs() <= center_mask) & (
                    (y_array - (obj.y - stamp.y)).abs() <= center_mask)
                lap = torch.where(mask, lap, 0.)
            grid_integral = grid_integral + f * lap * (step**4 / 24)
        grid_integral = grid_integral.reshape(*grid_integral.shape[:-1], stamp.h * 5, stamp.w * 5)
        # pixel_integral = np.add.reduceat(np.add.reduceat(grid_integral, np.arange(0, stamp.h * 5, 5), axis=0), np.arange(0, stamp.w * 5, 5), axis=1)
        pixel_integral = grid_integral.unfold(-2, 5, 5).unfold(-2, 5, 5).sum(dim=(-2,-1))

        if withmag:
            if obj.mag.device != self.device:
                obj.mag = obj.mag.to(self.device)
            pixel_integral = self.paint_with_mag(pixel_integral, obj.mag)
        newstamp = Stamp(pixel_integral, stamp.x, stamp.y)
        if obj_load_stamp:
            obj.load_stamp(newstamp)

        if output_value:
            return pixel_integral
        else:
            return newstamp
    
    def core_pixel_taylor_integrator(self, obj: Mockobject, stamp, opts, **kwargs):
        x_array = torch.linspace(stamp.x + 0.1, stamp.x + stamp.w - 0.1, stamp.w * 5, device=self.device)
        y_array = torch.linspace(stamp.y + 0.1, stamp.y + stamp.h - 0.1, stamp.h * 5, device=self.device)
        x_array,y_array = torch.meshgrid(x_array, y_array, indexing='xy')
        x_array = x_array.reshape(-1)
        y_array = y_array.reshape(-1)

        # psf center location correction
        a, mu1, mu2, sigma1, sigma2 = opts
        mu1 = obj.x - 128.5 + mu1
        mu2 = obj.y - 128.5 + mu2
        f = gaussian2D_s2xt(x_array, y_array, *(a, mu1, mu2, sigma1, sigma2))
        partial_f_x_1 = f * (-(x_array - mu1)/sigma1**2)
        partial_f_y_1 = f * (-(y_array - mu2)/sigma2**2)
        partial_f_x_2 = f * ((-(x_array - mu1)/sigma1**2)**2 + (-1/sigma1**2))
        partial_f_y_2 = f * ((-(y_array - mu2)/sigma2**2)**2 + (-1/sigma2**2))

        x_start, x_end = x_array - 0.1, x_array + 0.1
        y_start, y_end = y_array - 0.1, y_array + 0.1
        
        def undefinite_integral(x,y):
            F1 = f*x*y
            F2 = (x-x_array)**2/2 * y * partial_f_x_1
            F3 = (y-y_array)**2/2 * x * partial_f_y_1
            F4 = (x-x_array)**3/6 * y * partial_f_x_2
            F5 = (y-y_array)**3/6 * x * partial_f_y_2
            return F1+F2+F3+F4+F5
        
        grid_integral = undefinite_integral(x_start,y_start) + undefinite_integral(x_end,y_end) \
                        - undefinite_integral(x_start,y_end) - undefinite_integral(x_end, y_start)
        grid_integral = grid_integral.reshape(*grid_integral.shape[:-1], stamp.h * 5, stamp.w * 5)
        # pixel_integral = np.add.reduceat(np.add.reduceat(grid_integral, np.arange(0, stamp.h * 5, 5), axis=0), np.arange(0, stamp.w * 5, 5), axis=1)
        pixel_integral = grid_integral.unfold(-2, 5, 5).unfold(-2, 5, 5).sum(dim=(-2,-1))

        # paint with mag
        pixel_integral = self.standard_flux / (10 ** (obj.mag.unsqueeze(-1)/2.5)) * pixel_integral
    
        # pixel_integral = self.paint_with_mag(pixel_integral, obj.mag)
        # newstamp = Stamp(pixel_integral, stamp.x, stamp.y)

        return pixel_integral
    
    def core_pixel_fft_integrator(self, obj: Mockobject, stamp: Stamp, opts, oversample=32, psf_func=gaussian2D_s2xt, withmag=True, **kwargs):
        # 图像按 [y, x] 排列，直接从张量读取高和宽
        h, w = stamp.value.shape[-2:]
        
        # 超分采样
        h_super, w_super = h * oversample, w * oversample
        
        # PSF
        grid_offset = 0.5  # 超分采样中心偏移到超分像素中心
        a, mu1, mu2, sigma1, sigma2 = opts
        a = a / oversample**2
        # 将星坐标转换到 stamp 的超采样网格
        mu1 = (obj.x - stamp.x + (mu1 - 128.5)) * oversample - grid_offset
        mu2 = (obj.y - stamp.y + (mu2 - 128.5)) * oversample - grid_offset
        mu1 = mu1.unsqueeze(-1)
        mu2 = mu2.unsqueeze(-1)
        sigma1 = sigma1 * oversample
        sigma2 = sigma2 * oversample
        xx_super, yy_super = torch.meshgrid(torch.arange(w_super), torch.arange(h_super), indexing='xy')
        psf_super = psf_func(xx_super, yy_super, *(a, mu1, mu2, sigma1, sigma2))
        
        # pixel
        pi = torch.zeros((h_super, w_super))
        pcy_super, pcx_super = h_super // 2, w_super // 2
        hw = oversample // 2
        pi[pcy_super - hw : pcy_super + hw + oversample%2, pcx_super - hw : pcx_super + hw + oversample%2] = 1.0
        
        # fft-multipy-ifft
        fft_g = torch.fft.fft2(psf_super)
        fft_p = torch.fft.fft2(torch.fft.ifftshift(pi))
        S_spatial = torch.fft.ifft2(fft_g * fft_p).real
        
        # downsample
        start_idx = oversample // 2 - (1 if oversample % 2 == 0 else 0)
        ccd_output = S_spatial[..., start_idx::oversample, start_idx::oversample]
        pixel_image = ccd_output[..., :h, :w]
        if withmag:
            pixel_image = self.paint_with_mag(origin=pixel_image, mag=obj.mag)
        return pixel_image

    def core_pixel_fft_separable_integrator(self, obj: Mockobject, stamp: Stamp, opts, oversample=64, withmag=True, **kwargs):
        h, w = stamp.value.shape[-2:]
        a, mu_x, mu_y, sigma_x, sigma_y = opts

        def axis_average(position, origin, offset, sigma, pixels):
            grid = torch.arange(pixels * oversample, device=position.device)
            center = (position - origin + (offset - 128.5)) * oversample - 0.5
            z = (grid - center) / (sigma * oversample)
            samples = torch.exp(-0.5 * z.square())
            return samples.unflatten(-1, (pixels, oversample)).mean(-1)

        # 沿两轴分别计算 FFT 像素积分对应的中点平均，再做外积
        x = axis_average(obj.x, stamp.x, mu_x, sigma_x, w)
        y = axis_average(obj.y, stamp.y, mu_y, sigma_y, h)
        pixel_integral = a * y.unsqueeze(-1) * x.unsqueeze(-2)
        if withmag:
            pixel_integral = self.paint_with_mag(pixel_integral, obj.mag)
        return pixel_integral

    def core_pixel_taylor_separable_integrator(self, obj: Mockobject, stamp: Stamp, opts, oversample=5, withmag=True, **kwargs):
        h, w = stamp.value.shape[-2:]
        a, mu_x, mu_y, sigma_x, sigma_y = opts

        def axis_averages(position, origin, offset, sigma, pixels):
            center = position - origin + (offset - 128.5)
            grid = torch.arange(pixels * oversample, device=center.device, dtype=center.dtype)
            z = ((grid + 0.5) / oversample - center) / sigma
            gaussian = torch.exp(-0.5 * z.square())
            second_derivative = gaussian * (z.square() - 1) / sigma.square()
            return (
                gaussian.unflatten(-1, (pixels, oversample)).mean(-1),
                second_derivative.unflatten(-1, (pixels, oversample)).mean(-1),
            )

        x, partial_f_x_2 = axis_averages(obj.x, stamp.x, mu_x, sigma_x, w)
        y, partial_f_y_2 = axis_averages(obj.y, stamp.y, mu_y, sigma_y, h)
        x, partial_f_x_2 = x.unsqueeze(-2), partial_f_x_2.unsqueeze(-2)
        y, partial_f_y_2 = y.unsqueeze(-1), partial_f_y_2.unsqueeze(-1)

        # 子像素内对称积分，一阶项抵消，二阶项系数为步长平方 / 24
        pixel_integral = a * (y * x + (y * partial_f_x_2 + partial_f_y_2 * x) / (24 * oversample**2))
        if withmag:
            pixel_integral = self.paint_with_mag(pixel_integral, obj.mag)
        return pixel_integral

    def core_pixel_erf_integrator(self, obj: Mockobject, stamp: Stamp, opts=None, withmag=True, **kwargs):
        h, w = stamp.h, stamp.w
        A, mu_x, mu_y, sigma_x, sigma_y = opts
        x_edges = torch.arange(0, w + 1)
        y_edges = torch.arange(0, h + 1)
        # 将星坐标转换到 stamp 的局部坐标
        mu_x = obj.x - stamp.x + (mu_x - 128.5)
        mu_y = obj.y - stamp.y + (mu_y - 128.5)
        
        erf_x = erf((x_edges - mu_x) / (math.sqrt(2) * sigma_x))
        erf_y = erf((y_edges - mu_y) / (math.sqrt(2) * sigma_y))
        
        diff_x = torch.diff(erf_x, dim=-1)  # shape: (nobjs, W)
        diff_y = torch.diff(erf_y, dim=-1)  # shape: (nobjs, H)
        images_broadcast = A * sigma_x * sigma_y * math.pi / 2 * diff_y.unsqueeze(-1) * diff_x.unsqueeze(-2)

        if withmag:
            images_broadcast = self.paint_with_mag(images_broadcast, obj.mag)
        return images_broadcast

    def pixel_fft_integrator(self, obj: Mockobject, stamp: Stamp, opts=None, oversample=32, psf_func=gaussian2D_s2xt, withmag=True, obj_load_stamp=False, output_value=False):
        opts = opts if opts is not None else self.goptsS
        image = self.core_pixel_fft_integrator(obj, stamp, opts, oversample, psf_func, withmag)
        result_stamp = Stamp(image, stamp.x, stamp.y)
        if obj_load_stamp:
            obj.load_stamp(result_stamp)
        if output_value:
            return image
        else:
            return result_stamp

    def pixel_erf_integrator(self, obj: Mockobject, stamp: Stamp, opts=None, withmag=True, obj_load_stamp=False, output_value=False):
        opts = opts if opts is not None else self.goptsS
        image = self.core_pixel_erf_integrator(obj, stamp, opts, withmag)
        result_stamp = Stamp(image, stamp.x, stamp.y)
        if obj_load_stamp:
            obj.load_stamp(result_stamp)
        if output_value:
            return image
        else:
            return result_stamp

    def prepare_batch(self, method, shape, opts=None, dtype=torch.float32, **kwargs):
        """Adapt peak-amplitude Gaussian fits to a total-flux batch renderer."""
        from .integrators import GaussianPSF, prepare
        if opts is None:
            opts = self.goptsT
        rows = torch.as_tensor(opts, dtype=torch.float64).reshape(-1, 5).tolist()
        renderer = prepare(method, GaussianPSF.from_fit(rows), shape, self.device, dtype, **kwargs)
        renderer.fit_flux = 2 * math.pi * math.fsum(a*sx*sy for a, _, _, sx, sy in rows)
        return renderer

    def render_batch(self, renderer, obj, stamp, withmag=True, obj_load_stamp=False):
        """Render Star, StarList or StarBatch, preserving grouping and native photometry."""
        if stamp.value.shape[-2:] != renderer.shape:
            raise ValueError("Stamp size differs from prepared renderer")
        # Subtract before reducing precision: a small offset can vanish at CCD scale.
        x = (obj.x - stamp.x).reshape(-1)
        y = (obj.y - stamp.y).reshape(-1)
        flux = torch.full_like(x, renderer.fit_flux, dtype=renderer.dtype)
        if withmag:
            flux = flux * (self.standard_flux / (10 ** (obj.mag.reshape(-1) / 2.5)))
        stars = torch.stack((x, y, flux), dim=1).to(renderer.device, renderer.dtype)
        values = renderer(stars)
        if isinstance(obj, StarBatch):
            values = values.reshape(obj.nimg, obj.nstar, *renderer.shape)
        elif obj.x.ndim == 0:
            values = values[0]
        result = Stamp(values, stamp.x, stamp.y)
        if obj_load_stamp:
            obj.load_stamp(result)
        return result

    def pixel_integrator_trible(self, obj, stamp, method='taylor', opts=None, withmag=True, obj_load_stamp=False, output_value=False, ifcore=False):
        """按指定方法对三高斯分量做像素积分并求和。

        fft_separable 每轴取 64 个子像素中点，taylor_separable 每轴取 5 个子像素并保留二阶项。
        """
        if method in ('fft_xy', 'fft_2d', 'fft_sampled', 'midpoint_xy', 'midpoint_2d',
                      'taylor_2d', 'taylor_xy'):
            dtype = obj.x.dtype if obj.x.is_floating_point() else torch.float32
            render = self.prepare_batch(method, stamp.value.shape[-2:], opts, dtype)
            result = self.render_batch(render, obj, stamp, withmag, obj_load_stamp)
            return result.value if output_value else result
        # self.logger.t4('pixel integrator trible')
        if opts is None:
            opts = self.goptsT
        if opts.device != self.device:
            opts = opts.to(self.device)
        if obj.device != self.device:
            obj.to(self.device)
        if stamp.value.device != self.device:
            stamp.to(self.device)
        # a, mu1, mu2, sigma1, sigma2, \
        # ap, mu1p, mu2p, sigma1p, sigma2p, \
        # app, mu1pp, mu2pp, sigma1pp, sigma2pp = opts
        if (opts == 0).any():
            self.logger.warning('opts is all zero, most likely you are using pyro.sample with multi-chain and batched data, calculation is out of control.')
            # opts = self.initial_psf()
        opts1, opts2, opts3 = opts.reshape(3, -1)
        if method == 'taylor':
            if ifcore:
                integrator = self.core_pixel_taylor_integrator
            else:
                integrator = self.pixel_taylor_integrator
            # integrator = self.pixel_taylor_integrator
        elif method == 'scipy':
            integrator = self.pixel_scipy_integrator
        elif method == 'fft':
            integrator = self.core_pixel_fft_integrator
        elif method in ('fft_separable', 'midpoint_separable', 'separable'):
            integrator = self.core_pixel_fft_separable_integrator
        elif method == 'taylor_separable':
            integrator = self.core_pixel_taylor_separable_integrator
        elif method == 'erf':
            integrator = self.core_pixel_erf_integrator
        else:
            raise ValueError(f'Unknown pixel integrator: {method!r}')
                
        # integrate_stamp = integrator(obj, stamp, opts=(a, mu1, mu2, sigma1, sigma2))
        # integrate_stamp = integrate_stamp + integrator(obj, stamp, opts=(ap, mu1p, mu2p, sigma1p, sigma2p))
        # integrate_stamp = integrate_stamp + integrator(obj, stamp, opts=(app, mu1pp, mu2pp, sigma1pp, sigma2pp))
        integrate_value1 = integrator(obj, stamp, opts=opts1, output_value=True, withmag=False)  # avoid stamp change causing wrong calculation
        integrate_value2 = integrator(obj, stamp, opts=opts2, output_value=True, withmag=False)
        integrate_value3 = integrator(obj, stamp, opts=opts3, output_value=True, withmag=False)
        integrate_value = integrate_value1 + integrate_value2 + integrate_value3

        if withmag:
            if obj.mag.device != self.device:
                obj.mag = obj.mag.to(self.device)
            integrate_value = self.paint_with_mag(integrate_value, obj.mag)
        newstamp = Stamp(integrate_value, stamp.x, stamp.y)
        if obj_load_stamp:
            obj.load_stamp(newstamp)

        if output_value:
            return integrate_value
        else:
            return newstamp

    @overload
    def paint_with_mag(self, origin: np.ndarray, mag: float): ...

    @overload
    def paint_with_mag(self, origin: torch.Tensor, mag: float): ...

    def paint_with_mag(self, origin: Star, mag=None):
        if type(origin) is Star:
            if origin.stamp.value.ndim == 3:
                mag = origin.mag.reshape(-1, 1, 1)
            else:
                mag = origin.mag
            flux_ratio = self.standard_flux / (10 ** (mag/2.5))
            origin.stamp.value = origin.stamp.value * flux_ratio
            return origin.stamp
        elif mag is not None:
            if origin.ndim > 2:
                assert origin.ndim - mag.ndim == 1, "input value and mag are not in size as [..., w, h] and [..., 1]"
                mag = mag.unsqueeze(-1)
            elif origin.ndim == 2:
                pass
            else:
                raise ValueError("Input value has a dim less than 2. Input is expected to be a 2D or higher dimension image data.")
            return self.standard_flux / (10 ** (mag/2.5)) * origin
        
    def delete_psf_file(self, psfinfo=None, psffile=None, shannon_rebuild=True, trible_gaussian=True):
        if psffile is not None:
            os.system(f'del {psffile}')
        elif type(psfinfo) is list:
            shannon_stat = ('s' if shannon_rebuild else '')
            gaussian_num = (3 if trible_gaussian else 1)
            psf_id = re.findall(r'\d+', '_'.join(psfinfo))
            psf_id.pop(1)
            opts_file = 'psf' + '_'.join(psf_id) + f'_fit_{shannon_stat}{gaussian_num}.npy'
            opts_file = os.path.join(FILE_DIR['psf_fit_dir'], opts_file)
            self.logger.info(f'DEL: opt file path: {opts_file}')
            os.system(f'del {opts_file}')
        
    '''
    def interp_psf(self):
        self.psf = RegularGridInterpolator((torch.linspace(-64,64,257),torch.linspace(-64,64,257)), self.psf, method='cubic')  # rescale
        pass

    def psf_pixint(self, obj):
        stamp_cx = obj.x // 1
        stamp_cy = obj.y // 1
        stamp_dx = obj.x % 1
        stamp_dy = obj.y % 1
        stamp = torch.zeros(64, 64)
        for i in torch.linspace(-32, 32, 65)[:-1]:
            for j in torch.linspace(-32, 32, 65)[:-1]:
                interpvalues = self.psf((torch.linspace(
                    i-stamp_dx, i+1-stamp_dx, 10), torch.linspace(j-stamp_dy, j+1-stamp_dy, 10)))
                stamp[i+32, j+32] = self.sum_up(interpvalues)
        self.stamp /= self.sum_up(stamp)

    def stamp_sampler(self, obj):
        sample = torch.random.choice(torch.arange(
            64*64), obj.flux, weight=self.stamp.view(-1))
        stamp = torch.unique(sample, return_counts=True).reshape(64, 64)
        return stamp
    '''


if __name__ == '__main__':
    telescope = TelescopeOptics()
    telescope.load_psf(
        psf_path=r'D:\work\new\crowdedfield\simulation\psf8_1_1.csv')
    popts, pcov = telescope.fitting_gaussian()
    print(popts)
    print(pcov)

import torch
import pandas as pd
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import curve_fit
from scipy.integrate import dblquad
from _utils import *
import os


os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
class TelescopeOptics:
    def __init__(self):
        # self.load_psf(self)
        pass

    def _calculate_psf(self, x, y):
        r = torch.sqrt(x**2 + y**2)
        k = 2 * torch.pi / self.wavelength
        psf = (2 * torch.jn(1, k * self.diameter * r / (2 * self.focal_length)
                            ) / (k * self.diameter * r / (2 * self.focal_length)))**2
        for shape in self.reflector_shapes:
            psf *= shape.calculate_impact(r)
        return psf

    def load_psf(self, psf_path='./psf8_1_1.csv'):
        self.psf = pd.read_csv(psf_path, index_col=0)
        self.psf = self.psf.to_numpy()
        return self.psf

    def fitting_gaussian(self):
        x, y = np.meshgrid(np.arange(self.psf.shape[0]), np.arange(self.psf.shape[1]))
        loc = np.concatenate([x.reshape(1,-1),y.reshape(1,-1)], axis=0)
        psf = np.array(self.psf).reshape(-1)
        bounds = ([0, 120, 120, 0.5, 0.5], [1, 136, 136, 2, 2])
        p0 = (0.5, 128, 128, 1, 1)
        popts, pcov = curve_fit(
            gaussian2D_s2, loc, psf, bounds=bounds, p0=p0)
        return popts, pcov
    
    def fitting_gaussian_trible(self):
        psf = self.psf
        opts, cov = self.fitting_gaussian()

        x,y = np.meshgrid(np.arange(psf.shape[0]), np.arange(psf.shape[1]))
        loc = np.concatenate([x.reshape(1,-1),y.reshape(1,-1)], axis=0)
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
        for i in range(100):
            _p0 = np.random.choice(p0_list_index, 3, replace=True)
            _p0 = p0_list[_p0]
            try:
                _opts, cov = curve_fit(gaussian2D_trible, loc, psf.reshape(-1), p0=_p0.reshape(-1))
                _fit = gaussian2D_trible(loc, *_opts).reshape(256,256)
                _mse = (psf-_fit) ** 2
                _mse = _mse[118:138,118:138]
                _mse = _mse.mean() ** 0.5
                if _mse < best_mse:
                    best_mse = _mse
                    best_opts = _opts
                    best_fit = _fit
                    if best_mse < 1.1e-4:
                        break
            except Exception:
                continue
        print(f"INFO:: fitting_gaussian_trible:: \n_p0: {_p0}\nmse: {best_mse}\nbest opts: {best_opts}")
        return best_opts, cov
    
    def gauss_pixint(self, obj):
        side = 16
        x0 = int(obj.x // 1 - side // 2)
        y0 = int(obj.y // 1 - side // 2)
        x, y = np.meshgrid(np.arange(x0, x0+side), np.arange(y0, y0+side))
        x = x.reshape(-1)[np.newaxis,:]
        y = y.reshape(-1)[np.newaxis,:]
        dx = obj.x - x
        dy = obj.y - y
        dx = dx.reshape(-1)
        dy = dy.reshape(-1)
        pix = []
        for idx in range(len(dx)):
            integral, error = dblquad(gaussian2D_s2p, dy[idx], dy[idx]+1, dx[idx], dx[idx]+1, args=self.popts)
            pix.append(integral)
        pix = np.array(pix).reshape(side, side)
        pix *= np.array(obj.flux)
        pix = pix.astype(np.int32)
        stamp = Stamp(pix, x0, y0)
        obj.load_stamp(stamp)
        return stamp
    
    def pixel_taylor_integrator(self, loc, stamp, opts):
        x_array = np.linspace(stamp.x + 0.1, stamp.x + stamp.w - 0.1, stamp.w * 5)
        y_array = np.linspace(stamp.y + 0.1, stamp.y + stamp.h - 0.1, stamp.h * 5)
        x_array,y_array = np.meshgrid(x_array,y_array)
        x_array = x_array.reshape(-1)
        y_array = y_array.reshape(-1)

        a, mu1, mu2, sigma1, sigma2 = opts
        x_array_g = x_array - loc[0] + 128
        y_array_g = y_array - loc[1] + 128
        f = gaussian2D_s2x(x_array_g, y_array_g, *opts)
        partial_f_x_1 = f * (-(x_array_g - mu1)/sigma1**2)
        partial_f_x_2 = f * ((-(x_array_g - mu1)/sigma1**2)**2 + (-1/sigma1**2))
        partial_f_y_1 = f * (-(y_array_g - mu2)/sigma2**2)
        partial_f_y_2 = f * ((-(y_array_g - mu2)/sigma2**2)**2 + (-1/sigma2**2))

        x_start, x_end = x_array - 0.1, x_array + 0.1
        y_start, y_end = y_array - 0.1, y_array + 0.1

        def undefinite_integral(x,y):
            F = f*x*y + \
                (x-x_array)**2/2 * y * partial_f_x_1 + \
                (y-y_array)**2/2 * x * partial_f_y_1 + \
                (x-x_array)**3/6 * y * partial_f_x_2 + \
                (y-y_array)**3/6 * x * partial_f_y_2
            return F
        
        grid_integral = undefinite_integral(x_start,y_start) + undefinite_integral(x_end,y_end) \
                        - undefinite_integral(x_start,y_end) - undefinite_integral(x_end, y_start)
        
        grid_integral = grid_integral.reshape(stamp.h * 5, stamp.w * 5)
        pixel_integral = np.add.reduceat(np.add.reduceat(grid_integral, np.arange(0, stamp.h * 5, 5), axis=0), np.arange(0, stamp.w * 5, 5), axis=1)
        stamp.flush(pixel_integral, stamp.x, stamp.y)
        return stamp

    def pixel_taylor_integrator_trible(self, loc, stamp, opts):
        a, mu1, mu2, sigma1, sigma2, \
        ap, mu1p, mu2p, sigma1p, sigma2p, \
        app, mu1pp, mu2pp, sigma1pp, sigma2pp = opts
        return self.pixel_taylor_integrator(loc, stamp, *(a, mu1, mu2, sigma1, sigma2)) + \
               self.pixel_taylor_integrator(loc, stamp, *(ap, mu1p, mu2p, sigma1p, sigma2p)) + \
               self.pixel_taylor_integrator(loc, stamp, *(app, mu1pp, mu2pp, sigma1pp, sigma2pp))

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

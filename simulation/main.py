import numpy as np
import pandas as pd
import torch
from _utils import *
from object import Star, Galaxy
from config import *
from optics import TelescopeOptics
from chip import CCDchip
from astropy.io import fits
from os import path
import re
import time


# set torch auto grad
torch.set_grad_enabled(False)

number_setting = {
    "star-star": [2, 3, 4, 5, 6],
    # "star-galaxy": [[i,j] for i,j in range(5)],
}

# distance_base_setting = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
distance_base_setting = torch.tensor([0, 1])
distance_base = torch.cat([distance_base_setting, -distance_base_setting]).unique(sorted=True)

# distance_cwd_setting = torch.tensor([0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5])
distance_cwd_setting = torch.tensor([0, 0.001])
distance_cwd = torch.cat([distance_cwd_setting, -distance_cwd_setting]).unique(sorted=True)

maxtheta_setting = 180 - 360 / (torch.arange(10)+1)
maxtheta_setting = maxtheta_setting.clamp(0)

# mag_setting = torch.linspace(18, 26, 11).sort(descending=True).values
mag_setting = torch.linspace(18, 26, 2).sort(descending=True).values

gal_sets = {
    'hlr'       : [0.5, 1, 2, 4, 6, 8, 10, 15, 20, 25, 30],
    'n_bulge'   : [0.5, 1, 1.5, 2],
    'n_disk'    : [1.5, 3, 4.5, 6, 7.5, 9, 10],
    'axis_ratio': [0, 0.2, 0.4, 0.6, 0.8, 1.0],
    'bar_strength'  : [0, 0.2, 0.4, 0.6, 0.8, 1],
    'number_arms'   : [2, 3, 4],
    'pitch_angle'   : [9, 14, 19, 24],
    'pitch_angle_dc': [0, 0.25, 0.5],
    'arm_ratio' : [0.2, 0.4, 0.6, 0.8, 1],
    'arm_angle'  : [0.3, 1.2, 2.1, 3],
    'width_slope'   : [0.05, 0.075, 0.1, 0.125],
    'clumpiness'    : [0, 0.5, 1],
    'bulge_ratio'   : [0.2, 0.5, 0.8],
    'rotate_angle'  : [0, 30, 60, 90, 120, 150, 180],
    'mirror'    : [0, 1]
}


class Image_Archiver:
    def __init__(self, auto_archive=False, auto_save=False, save_path=None, logger=Logger()):
        self.logger = logger
        self.logger.t2('Image Archiver')
        self.optic = TelescopeOptics()
        if auto_archive:
            self.archive(auto_save, save_path)
        pass

    def __getitem__(self, index):
        return (self.loc_table[index], self.img_archive[index])

    def archive(self, auto_save=False, save_path=None):
        self.logger.t3('image archiver: archive running')
        # load if exists
        if not save_path:
            save_path = 'psf' + '_'.join(re.findall(r'\d+', '_'.join(CHIP_SIM['psf']))) + f'_imgArchv_s3.pt'
            save_path = os.path.join(FILE_DIR['image_archive'], save_path)
        if os.path.exists(save_path) and save_path.endswith('.pt'):
            self.img_archive = torch.load(save_path)
            return

        # optic psf load
        self.optic.initial_psf()

        # loc
        x = torch.linspace(0,1,1001)[:-1]
        # x = torch.linspace(0,1,6)[:-1]  # for test
        loc = torch.stack(torch.meshgrid([x,x])).reshape(2,-1).T
        self.loc_table = torch.round(loc*1000)  # avoid numerical offset

        # paint and save
        self.img_archive = []
        time_start = time.time()
        for i, _loc in enumerate(loc):
            _star = Star(torch.tensor(CHIP_SIM['chip_single_size'])+_loc, mag=26)
            _stamp = self.optic.pixel_integrator_trible(_star, Stamp(np.empty(tuple(np.array(CHIP_SIM['chip_single_size'])*2)),0,0), method='taylor')
            _img = torch.tensor(_stamp.value)
            self.img_archive.append(_img)
            if i % 10 == 0:
                self.logger.progressbar('%d/%d, %.02f' %(i, len(loc), i/len(loc)*100) + \
                                        'time cost: %dmin%ds'.ljust(35) %((time.time()-time_start)//60, (time.time()-time_start)%60), end='')
        
        # auto save
        if auto_save:
            img_archive_data = torch.stack(self.img_archive)
            torch.save(img_archive_data, save_path)

    def read_image(self, obj, replace=False):
        loc = torch.tensor(obj.loc)
        loc_frac = torch.frac(loc)
        # loc = torch.round(loc*1000)  # avoid numerical offset in compare
        # match = torch.all(loc == self.loc_table, dim=1)
        # idx = torch.where(match)
        loc_frac = torch.round(loc_frac*1000)
        idx = torch.floor(loc_frac[0]*1000 + loc_frac[1])
        idx = idx.int()
        img = self.img_archive[idx]
        if replace:
            loc_floor = torch.floor(loc)
            left = 16 - loc_floor[0]
            right = left + 16
            bottom = 16 - loc_floor[1]
            top = bottom + 16
            obj.load_stamp(Stamp(img[left:right, bottom:top], 0, 0))

        return img


class SimRandGenerator():
    def __init__(self) -> None:
        pass
        
    def rand_star(self):
        pass

    def rand_list(self):
        pass

class SimIterator():
    def __init__(self, toptic=TelescopeOptics(), logger=None) -> None:
        self.loc0 = torch.tensor(CHIP_SIM['start_loc'])
        self.toptic = toptic
        self.logger = logger
        self.Archive = Image_Archiver(auto_archive=True, auto_save=True)
        self.objset = {}

    def run(self, num_star, num_galaxy, mode='name'):
        star_galaxy_num = [num_star, num_galaxy]
        num_total = num_galaxy + num_star
        self.objset[f's{num_star}g{num_galaxy}'] = torch.Tensor()
        self.step(star_galaxy_num=star_galaxy_num,
                  objloclist=torch.empty(0),
                  numid=1,
                  maxnum=num_total,
                  loc_grid=self.loc0.unsqueeze(0),
                  mode=mode)
        print(len(self.objset[f's{num_star}g{num_galaxy}']))
        return self.objset[f's{num_star}g{num_galaxy}']

    def step(self, star_galaxy_num, objloclist, numid, maxnum, loc_grid, mode='name'):
        if star_galaxy_num:
            pass

        # loc grid selection for obj0 and obj1
        if numid == 2:
            loc_grid_use = loc_grid[loc_grid[:,1] == self.loc0[1]]
        else:
            loc_grid_use = loc_grid
        # mag grid generation at maxnum
        if numid == maxnum:
            setname = f's{star_galaxy_num[0]}g{star_galaxy_num[1]}'
            mag_grid = torch.stack(torch.meshgrid([mag_setting]*maxnum)).reshape(maxnum,-1).T

        # iteration    
        for _loc in loc_grid_use:
            # update obj loc list
            objloclist_new = torch.cat([objloclist, _loc])
            if numid == maxnum:
                # add mag grid and generate obj params list
                objparamslist = torch.cat([objloclist_new.repeat(mag_grid.size(0),1), mag_grid], dim=1)
                self.objset[setname] = torch.cat([self.objset[setname], objparamslist])
                if mode == 'name':
                    pass
                elif mode == 'paint':
                    for objps in objparamslist:
                        objlist = list()
                        for obji in range(int(len(objps)/3)):
                            objlist.append(Star(objps[int(obji*2), int((obji+1)*2)], objps[int(obji-len(objps)/3)]))
                        filename = self.savename_parse(objlist)
                        filepath = path.join(FILE_DIR['output_root'], FILE_DIR['output_series'], filename)
                        self.painting(objlist, filepath, archive = self.Archive)
            elif numid < maxnum:
                # update loc grid
                if numid == 1:
                    base_grid = self.loc0 + torch.cat(torch.meshgrid([distance_base,distance_base_setting])).reshape(2,-1).T
                    loc_grid_new = torch.cat([loc_grid, base_grid])
                else:
                    loc_grid_new = loc_grid.clone()
                cwd_grid = _loc + torch.cat(torch.meshgrid([distance_cwd,distance_cwd_setting])).reshape(2,-1).T
                loc_grid_new = torch.cat([loc_grid_new, cwd_grid])
                loc_grid_new = loc_grid_new[(loc_grid_new[:,0] > 0) & (loc_grid_new[:,1] > 0)]
                
                # angle restriction of loc grid
                maxtheta = maxtheta_setting[int(maxnum-1)]
                loc_grid_new = loc_grid_new[(-loc_grid_new[:,0]/(loc_grid_new[:,1]+1e-20)) <= torch.tan(torch.tensor(maxtheta-90)/180*torch.pi)]

                # no repeat restriction of loc grid
                loc_grid_new = loc_grid_new[(loc_grid_new[:,1] > _loc[1]) | ((loc_grid_new[:,1] == _loc[1]) & (loc_grid_new[:,0] > _loc[0]))]

                # unique restriction of loc grid
                loc_grid_new = loc_grid_new.unique(sorted=True, dim=0)

                self.step(star_galaxy_num, objloclist_new, numid+1, maxnum, loc_grid_new, mode)
            elif numid > maxnum:
                self.logger.error('SimIterator.step: loop error: numid > maxnum')
            else:
                self.logger.error(f'SimIterator.step: loop error: unknown error: numid:{numid}')

    def savename_parse(self, objs):
        prefix = 'SINGLE'
        savename = prefix
        num_star, num_galaxy = 0,0
        id = 0
        for o in objs:
            id += 1
            if o.type == 'star':
                num_star += 1
            elif o.type == 'galaxy':
                num_galaxy += 1
                savename += f'_{id}{o.kind}'
            savename += f'_{id}x{number2title(o.x)}'
            savename += f'_{id}y{number2title(o.y)}'
            savename += f'_{id}m{number2title(o.mag)}'
        savename = savename[:len(prefix)] + f'_s{num_star}g{num_galaxy}' + savename[len(prefix):]
        return savename

    def painting(self, objs, savepath=None, archive=None):
        self.logger.t3("gaussian pixel integral")
        if archive is not None:
            for obj in objs:
                self.Archive.read_image(obj, replace=True)
        else:
            for obj in objs:
                self.toptic.pixel_integrator_trible(obj, Stamp(np.empty(CHIP_SIM['chip_single_size']), 0, 0), method='taylor', replace=True)

        self.logger.t3("CCD chip effect adding")
        chip = CCDchip([0,0])
        stamp = chip.run(objs)

        if savepath:
            self.logger.t3("save stamp")
            checkdir(savepath)
            self.save_stamp(stamp, savepath)
        return stamp
    
    def save_stamp(self, stamp, filepath):
        hdu0 = fits.PrimaryHDU()
        hdu1 = fits.ImageHDU(data=stamp.value)
        hdul = fits.HDUList([hdu0, hdu1])
        if os.path.exists(filepath):
            self.logger.warning(f"fits save path already exists, a new file will overwrite: {filepath}")
        hdul.writeto(filepath,overwrite=True)
        self.logger.info(f'save stamp to path: {filepath}')
        
'''
class Simulation():
    def __init__(self, toptic=None, logger=None) -> None:
        self.toptic = toptic
        self.logger = logger
    
    def binary_painting(self, distance_setting, mag_setting, number_star_galaxy=None, galaxyShape_setting=None):
        """_summary_

        Args:
            distance_setting (_type_): _description_
            flux_setting (_type_): _description_
            number_star_galaxy (_type_, optional): _description_. Defaults to None.
            galaxyShape_setting (_type_, optional): _description_. Defaults to None.
            set_galaxy_type (str, optional): "ellipse" or "spiral". Defaults to None.
        """
        # if len(distance_setting) != len(mag_setting):
        #     raise CheckInputError('Input distance_setting and flux_setting have different length')
        loc0 = torch.tensor([4, 4])
        objid = 0
        chipid = 0
        objlist = list()
        infolist = list()
        if not number_star_galaxy:
            for d in distance_setting:
                for ma_idx, ma in enumerate(mag_setting):
                    for mb in mag_setting[:ma_idx+1]:
                        self.logger.t3("parameter determine")
                        star1 = Star(pixloc=loc0, mag=ma)
                        star1.id = objid
                        objid += 1
                        star2 = Star(loc0 + torch.tensor([0, d]), mb)
                        star2.id = objid
                        objid += 1
                        objlist.append([star1, star2])
                        infolist.append([d,ma,mb])

                        if self.toptic:
                            self.logger.t3("gaussian pixel integral")
                            self.toptic.gauss_pixint(star1)
                            self.toptic.gauss_pixint(star2)

                            self.logger.t3("CCD chip effect adding")
                            chip = CCDchip([0,0])
                            stamp = chip.run([star1, star2])

                            self.logger.t3("save stamp")
                            filename = f'SINGLE_s2g0_d{number2title(d)}_ma{number2title(ma)}_mb{number2title(mb)}.fits'
                            filepath = path.join(FILE_DIR['output_root'], FILE_DIR['output_series'], filename)
                            checkdir(filepath)
                            save_stamp(stamp, filepath)
                        chipid += 1
        return objlist, infolist


def save_stamp(self, stamp, filepath):
    hdu0 = fits.PrimaryHDU()
    hdu1 = fits.ImageHDU(data=stamp.value)
    hdul = fits.HDUList([hdu0, hdu1])
    if os.path.exists(filepath):
        self.logger.warning(f"fits save path already exists, a new file will overwrite: {filepath}")
    hdul.writeto(filepath,overwrite=True)
    self.logger.info(f'save stamp to path: {filepath}')
'''

if __name__ == "__main__":
    # logger = Logger()
    # logger.t1("Simulation v0.0")
    # logger.t2("TelescopeOptics")
    # toptic = TelescopeOptics()
    # logger.t3("load psf")
    # toptic.load_psf()
    # logger.t3("fit gauss")
    # toptic.fitting_gaussian()
    # sim = Simulation(toptic, logger)
    # for number in number_setting['star-star']:
    #     stamplist = list()
    #     if number == 2:
    #         logger.t2("MockObject")
    #         objlist, infolist = sim.binary_painting(toptic, distance_setting, mag_setting, logger=logger)
    pass
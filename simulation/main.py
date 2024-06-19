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

    def rand_objs(self):
        pass

    def rand_objlist(self):
        pass

    def paint(self):
        pass

    def save_stamp(self):
        pass

class SimIterator():
    def __init__(self, toptic=TelescopeOptics(), archiver=Image_Archiver(auto_archive=True, auto_save=True), logger=Logger()) -> None:
        self.loc0 = torch.tensor(CHIP_SIM['start_loc'])
        self.toptic = toptic
        self.archiver = archiver
        self.logger = logger
        self.objset = {}
        self.logger.t2("Simulation Iterator initial")
        self.num_prediction()

    def num_prediction(self):
        num_pred = []
        for i, num in enumerate([2,3,4,5,6,7]):
            if num == 2:
                locnum = len(distance_base_setting)-1 + len(distance_cwd_setting)-1
            else:
                locbase = len(distance_base)*len(distance_base_setting)
                loccwd = len(distance_cwd)**2/2
                locnum = locbase * 1.5**(-1) * loccwd * (1 - (1.5*loccwd)**(num-2)) / (1 - 1.5*loccwd)
            magnum = len(mag_setting) ** num
            objnum = locnum * magnum
            num_pred.append(objnum)
        self.num_pred = num_pred
        return num_pred

    def run(self, num_star, num_galaxy, mode='name'):
        self.time_start = time.time()
        self.logger.t3('Simulation Iterator running. TIME: ' + time.strftime('%Y.%m.%d %H:%M:%S', time.localtime(self.time_start)))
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
                        self.painting(objlist, filepath, from_archive=True)
                        self.logger.progressbar(f"{len(self.objset[setname])}/{self.num_pred[len(star_galaxy_num[0])]}  " + "time cost: %02dh %02dm %02ds"%s2hms(time.time()-self.time_start))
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

    def painting(self, objs, savepath=None, from_archive=False):
        self.logger.t4("gaussian pixel integral")
        if from_archive:
            for obj in objs:
                self.archiver.read_image(obj, replace=True)
        else:
            for obj in objs:
                self.toptic.pixel_integrator_trible(obj, Stamp(np.empty(CHIP_SIM['chip_single_size']), 0, 0), method='taylor', replace=True)

        self.logger.t4("CCD chip effect adding")
        chip = CCDchip([0,0])
        stamp = chip.run(objs)

        if savepath is not None:
            self.logger.t3("save stamp")
            checkdir(savepath)
            self.save_stamp(stamp, savepath)
        return stamp
    
    def save_stamp(self, stamp, filepath):
        self.logger.t4(f"saveing stamp: {filepath}")
        hdu0 = fits.PrimaryHDU()
        hdu1 = fits.ImageHDU(data=stamp.value)
        hdul = fits.HDUList([hdu0, hdu1])
        if os.path.exists(filepath):
            self.logger.warning(f"fits save path already exists, a new file will overwrite: {filepath}")
        hdul.writeto(filepath,overwrite=True)
        self.logger.info(f'saved stamp to path: {filepath}')
        

if __name__ == "__main__":
    logger = Logger()
    logger.t1("Simulation v0.0")
    toptic = TelescopeOptics(logger=logger)
    toptic.initial_psf()
    archiver = Image_Archiver(auto_archive=True, auto_save=True, logger=logger)
    simite = SimIterator(toptic=toptic, archiver=archiver, logger=logger)
    simite.run(num_star=5, num_galaxy=0, mode='paint')

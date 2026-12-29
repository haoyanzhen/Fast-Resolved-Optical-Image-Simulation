import numpy as np
import torch
from os import path
from ._utils import *
from .object import Star, Galaxy, StarList, StarBatch
from .config import *
from .optics import TelescopeOptics
from .chip import CCDchip
import re
import time


number_setting = {"star-star": [2, 3, 4, 5, 6],
                # "star-galaxy": [[i,j] for i,j in range(5)],
                 }

def base_value_setting(starnum):
    global distance_base_setting, distance_cwd_setting, mag_setting, distance_base, distance_cwd
    if starnum < 2:
        return
    if starnum == 2:
        # 2 -- 1936
        distance_base_setting = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        distance_cwd_setting = torch.tensor([0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5])
        mag_setting = torch.linspace(18, 26, 11).sort(descending=True).values
    elif starnum == 3:
        # 3 -- 256w
        distance_base_setting = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        distance_cwd_setting = torch.tensor([0, 0.01, 0.1])
        mag_setting = torch.linspace(18, 26, 11).sort(descending=True).values
    elif starnum == 4:
        # 4 -- 174w
        distance_base_setting = torch.tensor([0, 1, 2, 3, 4, 5, 7.5, 10])
        distance_cwd_setting = torch.tensor([0, 0.1])
        mag_setting = torch.linspace(18, 26, 5).sort(descending=True).values
    elif starnum == 5:
        # 5 -- 72w
        distance_base_setting = torch.tensor([0, 1, 2, 3, 4, 5, 7.5, 10])
        distance_cwd_setting = torch.tensor([0])
        mag_setting = torch.linspace(18, 26, 6).sort(descending=True).values
    elif starnum == 6:
        # 6 -- 171w
        distance_base_setting = torch.tensor([0, 1, 2, 3, 4, 5, 7.5, 10])
        distance_cwd_setting = torch.tensor([0])
        mag_setting = torch.linspace(18, 26, 5).sort(descending=True).values
    # total: 660w

    distance_base_setting = distance_base_setting.float()
    distance_cwd_setting = distance_cwd_setting.float()
    distance_base = torch.cat([distance_base_setting, -distance_base_setting]).unique(sorted=True)
    distance_cwd = torch.cat([distance_cwd_setting, -distance_cwd_setting]).unique(sorted=True)
    return

# base_value_setting(2)

maxtheta_setting = 180 - 360 / (torch.arange(10)+1)
maxtheta_setting = maxtheta_setting.clamp(0)

# for test
# distance_base_setting = torch.tensor([0, 1])
# distance_base = torch.cat([distance_base_setting, -distance_base_setting]).unique(sorted=True)
# distance_cwd_setting = torch.tensor([0, 0.001])
# distance_cwd = torch.cat([distance_cwd_setting, -distance_cwd_setting]).unique(sorted=True)
# mag_setting = torch.linspace(18, 26, 2).sort(descending=True).values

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


class Image_Archiver():
    def __init__(self, telescopeOptics=None, auto_archive=False, auto_save=False, save_path=None, logger=Logger()):
        self.logger = logger
        self.logger.t2('Image Archiver')
        self.optic = telescopeOptics
        if auto_archive:
            self.archive(auto_save, save_path)
        
        x = torch.linspace(0,1,1001)[:-1]
        loc = torch.stack(torch.meshgrid([x,x])).reshape(2,-1).T
        self.loc_table = torch.round(loc*1000)

    def __getitem__(self, index):
        return (self.loc_table[index], self.img_archive[index])

    def __len__(self):
        return len(self.loc_table)

    def archive(self, auto_save=False, save_path=None):
        self.logger.t3('image archiver: archive running')
        # load if exists
        if not save_path:
            psf_id = re.findall(r'\d+', '_'.join(CHIP_SIM['psf']))
            psf_id.pop(1)
            self.logger.info(f"psf_id: {psf_id}")
            save_path = 'psf' + '%02d%01d%03d'%tuple(np.array(psf_id, dtype=int)) + f'_imgArchv_s3'+ '_size%dx%d'%CHIP_SIM['object_single_size'] + '.pt'
            save_path = os.path.join(FILE_DIR['image_archive'], save_path)
        if os.path.exists(save_path) and save_path.endswith('.pt'):
            self.logger.info(f"load archive from file: {save_path}")
            self.img_archive = torch.load(save_path, weights_only=False)
            return

        # optic psf load
        if self.optic is None:
            self.optic = TelescopeOptics()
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
            _star = Star(torch.tensor(CHIP_SIM['object_single_size'])/2+_loc, mag=26)
            _stamp = self.optic.pixel_integrator_trible(_star, Stamp(np.empty(CHIP_SIM['object_single_size']),0,0), method='taylor', withmag=False, obj_load_stamp=False)
            _img = torch.tensor(_stamp.value)
            self.img_archive.append(_img)
            if i % 10 == 0:
                self.logger.progressbar('%d/%d, %.02f' %(i, len(loc), i/len(loc)*100) + \
                                        'time cost: %dmin%ds'.ljust(35) %((time.time()-time_start)//60, (time.time()-time_start)%60), end='')
        self.logger.progressbar('%d/%d, %.02f' %(i, len(loc), i/len(loc)*100) + \
                                'time cost: %dmin%ds'.ljust(35) %((time.time()-time_start)//60, (time.time()-time_start)%60))
        
        # auto save
        if auto_save:
            img_archive_data = torch.stack(self.img_archive)
            torch.save(img_archive_data, save_path)

    def read_image(self, obj, load=False):
        loc = obj.loc
        loc_frac = torch.frac(loc)
        # loc = torch.round(loc*1000)  # avoid numerical offset in compare
        # match = torch.all(loc == self.loc_table, dim=1)
        # idx = torch.where(match)
        loc_frac = torch.round(loc_frac*1000)
        if loc_frac[0] == 1000:
            loc_frac[0] = 0
        if loc_frac[1] == 1000:
            loc_frac[1] = 0
        idx = torch.floor(loc_frac[0]*1000 + loc_frac[1])
        idx = idx.int()
        img = self.img_archive[idx]
        if load:
            loc_floor = torch.floor(loc).int()
            if self.optic is not None:
                obj.load_stamp(Stamp(img, int(loc_floor[0]-CHIP_SIM['object_single_size'][0]/2), int(loc_floor[1]-CHIP_SIM['object_single_size'][1]/2)))
                img = self.optic.paint_with_mag(obj)
                img = img.value
            else:
                img = params['standard_flux'] / (10 ** (obj.mag/2.5)) * img.float()
                # # only for chip size = 16 and object size = 16*2. Every 32*32 star stamp is clipped to the final 16*16 stamp.
                # left = 16 - loc_floor[0]
                # right = left + 16
                # bottom = 16 - loc_floor[1]
                # top = bottom + 16
                # obj.load_stamp(Stamp(img[left:right, bottom:top], 0, 0))
                obj.load_stamp(Stamp(img, int(loc_floor[0]-CHIP_SIM['object_single_size'][0]/2), int(loc_floor[1]-CHIP_SIM['object_single_size'][1]/2)))
        return img


class SimRandGenerator():
    def __init__(self, toptic=None, archiver=None, logger=None) -> None:
        self.toptic = (toptic if toptic is not None else TelescopeOptics())
        self.archiver = (archiver if archiver is not None else Image_Archiver(auto_archive=True, auto_save=True))
        self.logger = (logger if logger is not None else Logger())
        self.loc0 = torch.tensor(CHIP_SIM['chip_single_size']) / 2
        self.rand_base_num = 100000
        self.base_d = torch.rand(self.rand_base_num) * 5
        self.base_mag = torch.rand(self.rand_base_num) * 8 + 18

        self.toptic = toptic
        self.archiver = archiver
        self.logger = logger

    def _create_data_dir(self, starnum=None):
        data_dir = os.path.join(FILE_DIR['output_root'], FILE_DIR['output_series'])
        if not os.path.exists(data_dir):
            os.mkdir(data_dir)
        if starnum is not None:
            set_dir = os.path.join(data_dir, r'RAND%03d'%starnum)
            if not os.path.exists(set_dir):
                os.mkdir(set_dir)

    @staticmethod
    def p_sample(base, probability, num):
        return base[torch.multinomial(probability(base), num, replacement=True)]
    
    def mag_p(self, mag):
        mag_num = 75 * 10 ** (6/16 * mag)
        totle_num = 1e3 * (1-10**(6/16*(params['bg_mag']-2))) / (1-10**(6/16))
        return  mag_num/totle_num
    
    def distance_p(self, distance):
        return -1 * (torch.log10(distance) - 1) * 2

    def rand_star(self):
        theta = torch.rand(1) * 360
        d = self.p_sample(self.base_d, self.distance_p, 1)
        mag = self.p_sample(self.base_mag, self.mag_p, 1)
        y = d * torch.sin(torch.deg2rad(theta)) + self.loc0[1]
        x = d * torch.cos(torch.deg2rad(theta)) + self.loc0[0]
        loc = torch.cat([x,y])
        return Star(loc, mag)

    def rand_objs(self, num, listmode=False, loc_mode='center', stamp_size=torch.tensor(CHIP_SIM['chip_single_size'])-6):
        mag = self.p_sample(self.base_mag, self.mag_p, num)
        if loc_mode=='center':
            theta = torch.rand(num) * 360
            d = self.p_sample(self.base_d, self.distance_p, num)
            y = d * torch.sin(torch.deg2rad(theta))
            x = d * torch.cos(torch.deg2rad(theta))
            loc = torch.cat([x.unsqueeze(1),y.unsqueeze(1)],dim=1) + self.loc0.repeat(num, 1)
        elif loc_mode=='random':
            loco = self.loc0-stamp_size/2
            loc = torch.rand((num,2))*stamp_size + loco.repeat(num, 1)
        if listmode:
            return torch.cat([loc, mag.unsqueeze(1)], dim=1)
        else:
            star_list = []
            for i,loci in enumerate(loc):
                star_list.append(Star(loci,mag[i]))
            return star_list

    def rand_objlist(self, starnum, stampnum, listmode=False, loc_mode=None, stamp_size=torch.tensor(CHIP_SIM['chip_single_size'])-6):
        mag = self.p_sample(self.base_mag, self.mag_p, stampnum*starnum).reshape(stampnum, starnum)
        if loc_mode=='center':
            theta = torch.rand((stampnum, starnum)) * 360
            d = self.p_sample(self.base_d, self.distance_p, stampnum*starnum).reshape(stampnum, starnum)
            y = d * torch.sin(torch.deg2rad(theta)) + self.loc0[1]
            x = d * torch.cos(torch.deg2rad(theta)) + self.loc0[0]
        elif loc_mode=='random':
            loco = self.loc0-stamp_size/2
            x = torch.rand((stampnum, starnum))*stamp_size[0] + loco[0]
            y = torch.rand((stampnum, starnum))*stamp_size[1] + loco[1]

        # star_params = torch.empty((stampnum, starnum*3))
        # star_params[:, 0::3] = x
        # star_params[:, 1::3] = y
        # star_params[:, 2::3] = mag
        star_params = torch.stack([x.T,y.T,mag.T],dim=1).reshape(-1, stampnum).T
        if listmode:
            return star_params
        else:
            objs_list = []
            for objs in star_params:
                _objs = []
                for i in objs.reshape(-1, 3):
                    _objs.append(Star(i[:2], i[2]))
                objs_list.append(_objs)
            return objs_list

    def run(self, starnum, stampnum, from_archive=True, options=SIMOPTIONS, loc_mode=None):
        # load options as class attribute
        self.options = options
        if loc_mode is None:
            self.loc_mode = options['rand_loc_mode']
        elif loc_mode in ['center', 'random']:
            self.loc_mode = loc_mode
        else:
            self.logger.error("input loc_mode is not in Option ['center', 'random']")
        
        if self.options['if_catdatafile']:
            self._temp_img = torch.empty(self.options['size_catdatafile'], CHIP_SIM['chip_single_size'][0], CHIP_SIM['chip_single_size'][1])
            self._temp_cat = torch.empty(self.options['size_catdatafile'], starnum, 3)

        star_params = self.rand_objlist(starnum, stampnum, listmode=True, loc_mode=self.loc_mode)
        
        self.time_start = time.time()
        if self.options['mode'] == 'param':
            return star_params
        else:
            self.overwrite = self.options['file_overwrite']
            # self._create_data_dir(starnum)  # no use
            self.id = 0
            for line in star_params:
                if self.id % 1000 == 0:
                    self.logger.progressbar(f"{self.id}/{stampnum}" + 
                                            "  %.02f" % (self.id/stampnum*100) + r"%  " +
                                            "time cost: %02dh %02dm %02ds"%s2hms(time.time()-self.time_start), end='')
                self.paint(line, from_archive=from_archive)
                self.id += 1
        self.logger.progressbar(f"{self.id}/{stampnum} 100%" + 
                                "time cost: %02dh %02dm %02ds"%s2hms(time.time()-self.time_start))

    def name_parse(self, objs_params):
        objs_params = objs_params.reshape(-1, 3)
        num_star = objs_params.shape[0]
        num_gal = 0
        clump_mag = torch.std(objs_params[:,2])
        if clump_mag > 1.5:
            clump_index_mag = 'A'
        elif clump_mag > 1:
            clump_index_mag = 'B'
        elif clump_mag > 0.5:
            clump_index_mag = 'C'
        elif clump_mag <= 0.5:
            clump_index_mag = 'D'
        clump_loc = (torch.std(torch.log10(objs_params[:,0])-1) ** 2 + 
                    torch.std(torch.log10(objs_params[:,1])-1) ** 2) ** 0.5
        if clump_loc <= 0.05:
            clump_index_loc = 'A'
        elif clump_loc <= 0.1:
            clump_index_loc = 'B'
        elif clump_loc <= 0.5:
            clump_index_loc = 'C'
        elif clump_loc > 0.5:
            clump_index_loc = 'D'
        filename = "Random_S%02dG%02d_%06d_M%s_L%s" % \
                    (num_star, num_gal, self.id, clump_index_mag, clump_index_loc)
        return filename

    def paint(self, params, from_archive=False):
        objlist = []
        starnum = len(params.reshape(-1,3))
        for _, i in enumerate(params.reshape(-1, 3)):
            obj = Star(i[:2], i[2])
            objlist.append(obj)
            # progressbar
            if starnum > 10000 and _ % 1000 == 0:
                self.logger.progressbar(f"{_}/{starnum}" + 
                                        "  %.02f" % (_/starnum*100) + r"%  " +
                                        "time cost: %02dh %02dm %02ds"%s2hms(time.time()-self.time_start), end='')
            if from_archive:
                self.archiver.read_image(obj, load=True)
            else:
                self.toptic.pixel_integrator_trible(obj, Stamp(np.empty(CHIP_SIM['object_single_size']), int(torch.floor(obj.x)-CHIP_SIM['object_single_size'][0]/2), int(torch.floor(obj.y)-CHIP_SIM['object_single_size'][1]/2)),
                                                    method='taylor', withmag=True, obj_load_stamp=True)
        if starnum > 10000:
            self.logger.progressbar(f"{_}/{starnum}" + "  100% " +
                                "time cost: %02dh %02dm %02ds"%s2hms(time.time()-self.time_start))

        # self.logger.t4("CCD chip effect adding")
        chip = CCDchip([0,0])
        stamp = chip.run(objlist)

        if self.options['stamp_format'] == 'torch' and self.options['if_catdatafile']:
            subid = self.id % self.options['size_catdatafile']
            self._temp_img[subid] = stamp.value
            self._temp_cat[subid] = params.reshape(-1, 3)
            if subid + 1 != self.options['size_catdatafile']:
                return stamp
            else:
                filename = 'CATDATA{:0>6d}'.format(self.id // self.options['size_catdatafile'])
                filepath = path.join(FILE_DIR['output_root'], FILE_DIR['output_series'], r'RAND%03d'%len(params.reshape(-1,3)))
                temp_img, temp_cat = self._temp_img, self._temp_cat
                
        else:
            filename = self.name_parse(params)
            filepath = path.join(FILE_DIR['output_root'], FILE_DIR['output_series'], r'RAND%08d'%len(params.reshape(-1,3)))
            temp_img, temp_cat = stamp.value, params.reshape(-1, 3)
            
        if self.options['if_numsubdir']:
            filepath = path.join(filepath, '{:0>6d}'.format(self.id // self.options['size_numsubdir']), filename+'.fits')
        else:
            filepath = path.join(filepath, filename+'.fits')

        checkdir(filepath)
        self.save_stamp(temp_img, filepath)
        if self.options['save_catalog']:
            self.save_catalog(temp_cat, filepath)

        return stamp

    def save_stamp(self, img, filepath):
        # self.logger.t4(f"saveing stamp: {filepath}")
        if self.options['stamp_format'] == 'fits':
            from astropy.io import fits
            hdu0 = fits.PrimaryHDU()
            hdu1 = fits.ImageHDU(data=img)
            hdul = fits.HDUList([hdu0, hdu1])
            # if os.path.exists(filepath):
            #     return
                # self.logger.warning(f"fits save path already exists, a new file will overwrite: {filepath}")
            try:
                hdul.writeto(filepath, overwrite=self.overwrite)
            except OSError:
                pass
            # self.logger.info(f'saved stamp to path: {filepath}')
        elif self.options['stamp_format'] == 'torch':
            try:
                torch.save(img, filepath[:-5] + '_img.pt')
            except RuntimeError as e:
                self.logger.warning(str(e))
    
    def save_catalog(self, params, savepath):
        if self.options['stamp_format'] == 'fits':
            import pandas as pd
            cat = pd.DataFrame(params, columns=['x','y','mag'])
            cat.to_csv(savepath[:-5] + '_cat.csv', sep=' ', index=False)
        elif self.options['stamp_format'] == 'torch':
            try:
                torch.save(params, savepath[:-5] + '_cat.pt')
            except RuntimeError as e:
                self.logger.warning(str(e))
        

class SimIterator():
    def __init__(self, toptic=None, archiver=None, logger=None) -> None:
        self.loc0 = torch.tensor(CHIP_SIM['start_loc'])
        self.toptic = (toptic if toptic is not None else TelescopeOptics())
        self.archiver = (archiver if archiver is not None else Image_Archiver(auto_archive=True, auto_save=True))
        self.logger = (logger if logger is not None else Logger())
        self.objset = {}
        self.logger.t2("Simulation Iterator initial")
    
    def _create_data_dir(self, subdir=False):
        data_dir = os.path.join(FILE_DIR['output_root'], FILE_DIR['output_series'])
        checkdir(data_dir, makenew=True)
        if subdir:
            set_dir = os.path.join(data_dir, 'ITERs%dg%d' %tuple(self.num_star_galaxy))
            checkdir(set_dir, makenew=True)

    def num_prediction(self):
        num_pred = []
        for i, num in enumerate([0,1,2,3,4,5,6,7]):
            if num < 2:
                locnum = 0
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
        num_experience = [0, 1, 1936, 1818000, 20503000, 200000000, 2000000000]
        return num_pred

    def check_breakpoint(self):
        """find out the breakpoint parameters"""
        datadir = path.join(FILE_DIR['output_root'], FILE_DIR['output_series'], 'ITERs%dg%d' %tuple(self.num_star_galaxy))
        filelist = []
        
        for dirpath, dirnames, filenames in os.walk(datadir):
            for filename in filenames:
                filename = path.join(dirpath, filename)
                if self.options['stamp_format'] == 'torch' and filename.endswith('pt'):
                    filelist.append(filename)
                elif self.options['stamp_format'] == 'fits' and filename.endswith("fits"):
                    filelist.append(filename)
        
        # sort according created time, get the lastest datafile
        latest_datafile = max(filelist, key=os.path.getctime)
        latest_datafile = path.join(FILE_DIR['output_root'], FILE_DIR['output_series'], 'ITERs%dg%d' %tuple(self.num_star_galaxy), latest_datafile)

        if self.options['stamp_format'] == 'torch':
            lastest_cat = torch.load(latest_datafile[:-7] + '_cat.pt')
            if len(lastest_cat.size()) == 3:
                lastest_cat = lastest_cat[-1]
        elif self.options['stamp_format'] == 'fits':
            import pandas as pd
            lastest_cat = pd.read_csv(latest_datafile[:-5] + '.csv', sep=' ')
            lastest_cat = torch.tensor(lastest_cat.to_numpy())
        
        self.logger.info("breakpoint parameter: \n%s" % str(lastest_cat))
        self.lastest_cat = lastest_cat
        if self.options['if_catdatafile']:
            file_id = int(re.findall(r'\d+', latest_datafile)[-1])
            self.id += (file_id + 1) * self.options['size_catdatafile']
        self.logger.info("id initial for breakpoint: %d" %self.id)
        return lastest_cat

    def run(self, num_star, num_galaxy, options=SIMOPTIONS, from_archive=True, from_breakpoint=False):
        if SIMOPTIONS['if_catdatafile']:
            self._temp_img = torch.zeros(SIMOPTIONS['size_catdatafile'], CHIP_SIM['chip_single_size'][0], CHIP_SIM['chip_single_size'][1])
            self._temp_cat = torch.zeros(SIMOPTIONS['size_catdatafile'], num_star, 3)

        self.id = 0
        star_galaxy_num = [num_star, num_galaxy]
        self.num_star_galaxy = star_galaxy_num
        # load options as class attributes
        self.options = options
        self.num_prediction()
        if self.options['mode'] == 'paint':
            self._create_data_dir(subdir=True)
        self.time_start = time.time()
        self.logger.t3('Simulation Iterator running. TIME: ' + time.strftime('%Y.%m.%d %H:%M:%S', time.localtime(self.time_start)))
        
        if from_breakpoint:
            self.logger.t4('from breakpoint...')
            self.check_breakpoint()
            self.iterating_breakpoint = True
        else:
            self.iterating_breakpoint = False
        
        num_total = num_galaxy + num_star
        self.objset[f's{num_star}g{num_galaxy}'] = torch.Tensor()
        self.step(star_galaxy_num=star_galaxy_num,
                  objloclist=torch.empty(0),
                  numid=1,
                  maxnum=num_total,
                  loc_grid=self.loc0.unsqueeze(0),
                  from_archive=from_archive)
        # print(len(self.objset[f's{num_star}g{num_galaxy}']))
        return self.objset[f's{num_star}g{num_galaxy}']

    def step(self, star_galaxy_num, objloclist, numid, maxnum, loc_grid, from_archive=True):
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
        for _loc in loc_grid_use:  # loc_grad_use: (possible_num_of_this_obj, 2) [[xy],[xy],...]
            # iterate for finding breakpoint
            if self.iterating_breakpoint:
                if _loc[0] < self.lastest_cat[numid-1, 0]:
                    # self.id += mag_grid.size(0) * int(loc_grid_use.size(0)**0.75)
                    continue
                elif _loc[0] == self.lastest_cat[numid-1, 0] and _loc[1] < self.lastest_cat[numid-1, 1]:
                    # self.id += mag_grid.size(0)
                    continue
                elif torch.all(_loc == self.lastest_cat[numid-1, 0:2]):
                    pass
                else:
                    print("itering checkpoint error 1")
            # update obj loc list
            objloclist_new = torch.cat([objloclist, _loc])  # objloclist_new: (num_of_previous_obj,2) [xyxy...]
            if numid == maxnum:
                # add mag grid and generate obj params list
                objparamslist = torch.cat([objloclist_new.repeat(mag_grid.size(0),1), mag_grid], dim=1)  # objparamslist: (mag_grid_size0, starnum*3), [xyxyxy...mmm...]
                if self.options['mode'] == 'param':
                    self.objset[setname] = torch.cat([self.objset[setname], objparamslist])
                    for objps in objparamslist:
                        # iterate for finding breakpoint
                        if self.iterating_breakpoint:
                            skip_status = 0
                            for _id in range(maxnum):
                                if objps[_id-maxnum] > self.lastest_cat[_id,2]:
                                    skip_status = 1
                                    self.id += 1 * len(mag_setting) ** (4-_id)
                                    break
                                elif objps[_id-maxnum] == self.lastest_cat[_id,2]:
                                    continue
                                else:
                                    print("itering checkpoint error 2")
                            if skip_status == 0:
                                self.logger.info("iterating breakpoint down: %s\nid: %d" % (str(objps), self.id))
                                self.iterating_breakpoint = False
                                self.id += 1
                                continue
                            elif skip_status == 1:
                                continue
                            else:
                                print("iterating checkpoint error 3")
                        if self.id % 1000 == 0:
                            self.logger.progressbar(f"{self.id}/{self.num_pred[star_galaxy_num[0]]}" + 
                                                    "  %.02f" % (self.id/self.num_pred[star_galaxy_num[0]]) + "% " +
                                                    "time cost: %02dh %02dm %02ds"%s2hms(time.time()-self.time_start), end='')
                        self.id += 1
                    self.logger.progressbar(f"{self.id}/{self.num_pred[star_galaxy_num[0]]}" + "  100% " +
                                            "time cost: %02dh %02dm %02ds"%s2hms(time.time()-self.time_start))
                elif self.options['mode'] == 'paint':
                    for objps in objparamslist:  #TODO: change this iteration to a once-done paint by StarBatch
                        # iterate for finding breakpoint
                        if self.iterating_breakpoint:
                            skip_status = 0
                            for _id in range(maxnum):
                                if objps[_id-maxnum] > self.lastest_cat[_id,2]:
                                    skip_status = 1
                                    # self.id += 1 * len(mag_setting) ** (4-_id)
                                    break
                                elif objps[_id-maxnum] == self.lastest_cat[_id,2]:
                                    continue
                                else:
                                    print("itering checkpoint error 2")
                            if skip_status == 0:
                                self.logger.info("iterating breakpoint down: %s\nid: %d" % (str(objps), self.id))
                                self.iterating_breakpoint = False
                                # self.id += 1
                                continue
                            elif skip_status == 1:
                                continue
                            else:
                                print("iterating checkpoint error 3")
                        # progressbar
                        if self.id % 1000 == 0:
                            self.logger.progressbar(f"{self.id}/{self.num_pred[star_galaxy_num[0]]}" + 
                                                    "  %.02f" % (self.id/self.num_pred[star_galaxy_num[0]]*100) + r"%  " +
                                                    "time cost: %02dh %02dm %02ds"%s2hms(time.time()-self.time_start), end='')
                        self.paint(objps, from_archive=from_archive)
                        self.id += 1
                    self.logger.progressbar(f"{self.id}/{self.num_pred[star_galaxy_num[0]]}" + f"  {self.id/self.num_pred[star_galaxy_num[0]]*100:.02f}% " +
                                            "time cost: %02dh %02dm %02ds"%s2hms(time.time()-self.time_start))
            elif numid < maxnum:
                # update loc grid
                if numid == 1:
                    base_grid = self.loc0 + torch.cat(torch.meshgrid([distance_base,distance_base_setting])).reshape(2,-1).T
                    loc_grid_new = torch.cat([loc_grid, base_grid])
                else:
                    loc_grid_new = loc_grid.clone()
                cwd_grid = _loc + torch.cat(torch.meshgrid([distance_cwd,distance_cwd_setting])).reshape(2,-1).T  # [[xxx],[yyy]] -> [[xy],[xy],[xy]]
                loc_grid_new = torch.cat([loc_grid_new, cwd_grid])
                loc_grid_new = loc_grid_new[(loc_grid_new[:,0] > 0) & (loc_grid_new[:,1] > 0)]
                
                # angle restriction of loc grid
                maxtheta = maxtheta_setting[int(maxnum-1)]
                if not torch.is_tensor(maxtheta):
                    maxtheta = torch.tensor(maxtheta)
                loc_grid_new = loc_grid_new[(-loc_grid_new[:,0]/(loc_grid_new[:,1]+1e-20)) <= torch.tan((maxtheta-90)/180*torch.pi)]

                # no repeat restriction of loc grid
                loc_grid_new = loc_grid_new[(loc_grid_new[:,1] > _loc[1]) | ((loc_grid_new[:,1] == _loc[1]) & (loc_grid_new[:,0] > _loc[0]))]

                # unique restriction of loc grid
                loc_grid_new = loc_grid_new.unique(sorted=True, dim=0)

                self.step(star_galaxy_num, objloclist_new, numid+1, maxnum, loc_grid_new, from_archive)
                return
            elif numid > maxnum:
                self.logger.error('SimIterator.step: loop error: numid > maxnum')
            else:
                self.logger.error(f'SimIterator.step: loop error: unknown error: numid:{numid}')
        
        self.iter_complete()

    def savename_parse(self, objs):
        prefix = 'Iterate'
        savename = prefix
        num_star, num_galaxy = 0,0
        id = 0
        for o in objs:
            id += 1
            if o.type == 'star':
                num_star += 1
                savename += f'_s{id}'
            elif o.type == 'galaxy':
                num_galaxy += 1
                savename += f'_{id}{o.kind}'
            savename += f'_x{number2title(o.x)}'
            savename += f'_y{number2title(o.y)}'
            savename += f'_m{number2title(o.mag)}'
        savename = savename[:len(prefix)] + f'_s{num_star}g{num_galaxy}' + savename[len(prefix):]
        return savename

    def paint(self, params, from_archive=True):
        paramslen = len(params)                 # params: x,y,x,y,...,mag,mag,...
        xy = params[:int(paramslen*2/3)]        # xy: x,y,x,y,...
        mag = params[int(paramslen*2/3):]
        x, y = xy.reshape(-1,2).T               # x: x,x,... y: y,y,...
        params = torch.stack([x,y,mag]).T       # params: [[x,y,m],[x,y,m],...]

        # because each obj has a different obj loc and stamp loc, they can't be simulated simply by StarList or StarBatch which assume all obj were in a same stamp.
        objlist = list()
        for objpi in params:
            obj = Star(objpi[:2], objpi[2])
            objlist.append(obj)
            if from_archive:
                self.archiver.read_image(obj, load=True)
            else:
                self.toptic.pixel_integrator_trible(obj, Stamp(CHIP_SIM['object_single_size'], int(torch.floor(obj.x)-CHIP_SIM['object_single_size'][0]/2), int(torch.floor(obj.y)-CHIP_SIM['object_single_size'][1]/2)), method='taylor', withmag=True, obj_load_stamp=True)

        # self.logger.t4("CCD chip effect adding")
        chip = CCDchip()
        stamp = chip.run(objlist)
        
        if self.options['stamp_format'] == 'fits' and self.options['if_conferenceStar']:
            conferenceSingleStar = Star(params[0:2], params[int(-len(params)/3)])
            conferenceSSL = [conferenceSingleStar]
            if from_archive:
                self.archiver.read_image(conferenceSingleStar, load=True)
            else:
                self.toptic.pixel_integrator_trible(conferenceSingleStar, Stamp(np.empty(CHIP_SIM['object_single_size']), int(torch.floor(obj.x)-CHIP_SIM['object_single_size'][0]/2), int(torch.floor(obj.y)-CHIP_SIM['object_single_size'][1]/2)), method='taylor', withmag=True, obj_load_stamp=True)
            chip._initial()
            stampConference = chip.run(conferenceSSL)
            stamp.flush(torch.concat([stamp.value, stampConference.value], dim=1), x=stamp.x0, y=stamp.y0)


        if self.options['stamp_format'] == 'torch' and self.options['if_catdatafile']:
            subid = self.id % self.options['size_catdatafile']
            self._temp_img[subid] = stamp.value
            self._temp_cat[subid] = params
            if subid + 1 != self.options['size_catdatafile']:
                return stamp
            else:
                filename = 'CATDATA{:0>6d}'.format(self.id // self.options['size_catdatafile'])
                filepath = path.join(FILE_DIR['output_root'], FILE_DIR['output_series'],  'ITERs%dg%d' %tuple(self.num_star_galaxy))
                saveimg, savecat = self._temp_img, self._temp_cat
            
        else:
            filename = self.savename_parse(objlist)
            filepath = path.join(FILE_DIR['output_root'], FILE_DIR['output_series'], 'ITERs%dg%d' %tuple(self.num_star_galaxy))
            saveimg, savecat = stamp.value, params
            
        if self.options['if_numsubdir']:
            filepath = path.join(filepath, '{:0>6d}'.format(self.id // self.options['size_numsubdir']), filename+'.fits')
        else:
            filepath = path.join(filepath, filename+'.fits')

        # self.logger.t3("save stamp")
        checkdir(filepath)
        if os.path.isfile(filepath) and not self.options['file_overwrite']:
            return stamp
        self.save_stamp(saveimg, filepath)
        if self.options['save_catalog']:
            self.save_catalog(savecat, filepath)

        return stamp

    def iter_complete(self):
        self.logger.info("sim-iteration completed.\n")
        filename = 'CATDATA{:0>6d}'.format(self.id // self.options['size_catdatafile'])
        filepath = path.join(FILE_DIR['output_root'], FILE_DIR['output_series'],  'ITERs%dg%d' %tuple(self.num_star_galaxy))
        subid = self.id % self.options['size_catdatafile']
        saveimg, savecat = self._temp_img[:subid], self._temp_cat[:subid]

        if self.options['if_numsubdir']:
            filepath = path.join(filepath, '{:0>6d}'.format(self.id // self.options['size_numsubdir']), filename+'.fits')
        else:
            filepath = path.join(filepath, filename+'.fits')
        
        # self.logger.t3("save stamp")
        checkdir(filepath)
        self.save_stamp(saveimg, filepath)
        if self.options['save_catalog']:
            self.save_catalog(savecat, filepath)

    def save_stamp(self, img, filepath):
        # self.logger.t4(f"saveing stamp: {filepath}")
        if self.options['stamp_format'] == 'fits':
            from astropy.io import fits
            hdu0 = fits.PrimaryHDU()
            hdu1 = fits.ImageHDU(data=img)
            hdul = fits.HDUList([hdu0, hdu1])
            # if os.path.exists(filepath):
                # self.logger.warning(f"fits save path already exists, a new file will overwrite: {filepath}")
            try:
                hdul.writeto(filepath, overwrite=self.options['file_overwrite'])
            except OSError:
                pass
            # self.logger.info(f'saved stamp to path: {filepath}')
        elif self.options['stamp_format'] == 'torch':
            try:
                torch.save(img, filepath[:-5] + '_img.pt')
            except RuntimeError as e:
                self.logger.warning(str(e))
    
    def save_catalog(self, params, savepath):
        if self.options['stamp_format'] == 'fits':
            import pandas as pd
            cat = pd.DataFrame(params, columns=['x','y','mag'])
            cat.to_csv(savepath[:-5] + '_cat.csv', sep=' ', index=False)
        elif self.options['stamp_format'] == 'torch':
            try:
                torch.save(params, savepath[:-5] + '_cat.pt')
            except RuntimeError as e:
                self.logger.warning(str(e))
        

class SimReference():
    def __init__(self, frame_num:int=None, shape=CHIP_SIM['chip_single_size'], logger=None):
        self.shape = shape
        self.logger = (logger if logger is not None else Logger())
        self.logger.t2("Simulation Reference initial")
        self.frame_num = int(1e8) // (self.shape[0]*self.shape[1]) if frame_num is None else frame_num
        if CHIP_SIM['reference_chip_maxnum'] is not None:
            self.frame_num = min(self.frame_num, CHIP_SIM['reference_chip_maxnum'])
        self.logger.info(f"number of frame is: {self.frame_num}")

    def sim_flat(self, shape=None):
        eff_options = EFF_OPTIONS.copy()
        eff_options['background'] = False  # especially defined
        eff_options['shot_noise'] = False
        eff_options['qe'] = False
        shape = self.shape if shape is None else shape
        chip = CCDchip(logger=self.logger, shape=shape, eff_options=eff_options)
        chip.background(slope=0, mag=18.5)  # especially define flat mag
        chip.run()
        return chip.Stamp

    def sim_dark(self, shape=None, exp_time=None):
        eff_options = EFF_OPTIONS.copy()
        eff_options['background'] = False
        eff_options['shot_noise'] = False
        eff_options['qe'] = False
        eff_options['badpixel'] = False
        eff_options['flat'] = False

        obs_options = OBS_OPTIONS.copy()
        if exp_time is not None:
            obs_options['exp_time'] = exp_time

        shape = self.shape if shape is None else shape
        chip = CCDchip(logger=self.logger, shape=shape, eff_options=eff_options, obs_options=obs_options)
        chip.run()
        return chip.Stamp

    def sim_bias(self, shape=None):
        return self.sim_dark(shape=shape, exp_time=0)
    
    def save_stamp(self, img, filepath):
        # self.logger.t4(f"saveing stamp: {filepath}")
        if self.options['stamp_format'] == 'fits':
            from astropy.io import fits
            hdu0 = fits.PrimaryHDU()
            hdu1 = fits.ImageHDU(data=img)
            hdul = fits.HDUList([hdu0, hdu1])
            # if os.path.exists(filepath):
                # self.logger.warning(f"fits save path already exists, a new file will overwrite: {filepath}")
            try:
                checkdir(filepath, makenew=True)
                hdul.writeto(filepath, overwrite=self.options['file_overwrite'])
            except OSError:
                pass
            # self.logger.info(f'saved stamp to path: {filepath}')
        elif self.options['stamp_format'] == 'torch':
            try:
                checkdir(filepath, makenew=True)
                torch.save(img, filepath[:-5] + '.pt')
            except RuntimeError as e:
                self.logger.warning(str(e))
    
    def run(self, num_flat=None, num_dark=None, num_bias=None, options=SIMOPTIONS):
        num_flat = self.frame_num if num_flat is None else num_flat
        num_bias = self.frame_num if num_bias is None else num_bias
        num_dark = self.frame_num if num_dark is None else num_dark
        num_darks = num_dark//2
        num_darkL = num_dark - num_dark//2
        self.options = options
        path_root = path.join(FILE_DIR['output_root'], FILE_DIR['output_series'])

        flat_set, darks_set, darkl_set, bias_set = torch.empty(0, *self.shape), torch.empty(0, *self.shape), torch.empty(0, *self.shape), torch.empty(0, *self.shape)
        time_start = time.time()
        for i in range(num_flat):
            flat_set = torch.cat([flat_set, self.sim_flat().value.unsqueeze(0)], dim=0)
            self.logger.progressbar(f"flat::  {i}/{num_flat}"+f"  {i/num_flat*100:.2f}%  "+"time cost: %02dh %02dm %02ds"%s2hms(time.time()-time_start), end='')
        for i in range(num_darks):
            darks_set = torch.cat([darks_set, self.sim_dark(exp_time=OBS_OPTIONS['exp_time']).value.unsqueeze(0)], dim=0)
            self.logger.progressbar(f"dark-short::  {i}/{num_darks}"+f"  {i/num_darks*100:.2f}%  "+"time cost: %02dh %02dm %02ds"%s2hms(time.time()-time_start), end='')
        for i in range(num_darkL):
            darkl_set = torch.cat([darkl_set, self.sim_dark(exp_time=OBS_OPTIONS['exp_time']*10).value.unsqueeze(0)], dim=0)
            self.logger.progressbar(f"dark-long::  {i}/{num_darkL}"+f"  {i/num_darkL*100:.2f}%  "+"time cost: %02dh %02dm %02ds"%s2hms(time.time()-time_start), end='')
        for i in range(num_bias):
            bias_set = torch.cat([bias_set, self.sim_bias().value.unsqueeze(0)], dim=0)
            self.logger.progressbar(f"bias::  {i}/{num_bias}"+f"  {i/num_bias*100:.2f}%  "+"time cost: %02dh %02dm %02ds"%s2hms(time.time()-time_start), end='')

        self.save_stamp(flat_set,  os.path.join(path_root, 'reference', 'flat%d.fits'%flat_set.size(0)))
        self.save_stamp(darks_set, os.path.join(path_root, 'reference', 'dark_t%d_%d.fits'%(OBS_OPTIONS['exp_time'],darks_set.size(0))))
        self.save_stamp(darkl_set, os.path.join(path_root, 'reference', 'dark_t%d_%d.fits'%(OBS_OPTIONS['exp_time']*10,darkl_set.size(0))))
        self.save_stamp(bias_set,  os.path.join(path_root, 'reference', 'bias%d.fits'%bias_set.size(0)))


def save_config(dir=FILE_DIR):
    readpath = os.path.join(current_dir, "config.py")
    savepath = os.path.join(FILE_DIR['output_root'], FILE_DIR['output_series'], "config_backup.py")
    with open(readpath, 'r') as read_f:
        content = read_f.read()
        with open(savepath, 'w') as write_f:
            write_f.write(content)
    return


if __name__ == "__main__":
    if len(RUN_OPTIONS['iter_star']) == 0 and len(RUN_OPTIONS['rand_star']) == 0 and RUN_OPTIONS['reference_num']==0 and not RUN_OPTIONS['config'] and not RUN_OPTIONS['psf_fit'] and not RUN_OPTIONS['archiver_generate']:
        raise ValueError("No effective simulation option.")
    
    # set torch auto grad
    with torch.no_grad():
        logger = Logger()
        logger.t1("Simulation v1.1")

        # fit a series psf
        if RUN_OPTIONS['psf_fit']:
            logger.t2("generate psf fitting series")
            psf_fit_list = [[8], [1,2,3,4], [1,15,30,421,435,450,871,885,900]]
            toptic = TelescopeOptics(logger=logger)
            for chipid in psf_fit_list[0]:
                for w in psf_fit_list[1]:
                    for locid in psf_fit_list[2]:
                        psfinfo = [os.path.join(FILE_DIR['psf_dir'], f'psfCube_ccd{chipid}.h5'), f'w_{w}', f'psf_{locid}', 'psfMat']
                        best_opts, best_mse = toptic.initial_psf(psfinfo=psfinfo, auto_save=True, require_mse=True)
                        logger.info(f"fit id: {chipid, w, locid} best opts: {best_opts}, mse: {best_mse}")
        else:
            toptic = TelescopeOptics(logger=logger)
            toptic.initial_psf(read_fit_file=True, auto_save=True)
            # toptic.initial_psf(read_fit_file=True, auto_save=False, opts_file=os.path.join(FILE_DIR['psf_fit_dir'], 'psf8_1_1_fit_s3_t1.npy'))

        # generate archiver
        if RUN_OPTIONS['archiver_generate']:
            logger.t2("generate archiver")
            archiver_generate_list = [[8], [1], [1]]
            for chipid in archiver_generate_list[0]:
                for w in archiver_generate_list[1]:
                    for locid in archiver_generate_list[2]:
                        psfinfo = [os.path.join(FILE_DIR['psf_dir'], f'psfCube_ccd{chipid}.h5'), f'w_{w}', f'psf_{locid}', 'psfMat']
                        toptic.initial_psf(psfinfo=psfinfo)
                        archiver = Image_Archiver(telescopeOptics=toptic, auto_archive=True, auto_save=True, logger=logger)
        else:
            archiver = Image_Archiver(auto_archive=False, auto_save=False, logger=logger)
            logger.t2("data dir create & config save")

        # iteration
        for i in RUN_OPTIONS['iter_star']:
            logger.t2(f"Iterator Simulation: ITERs{i}")
            base_value_setting(i)
            simite = SimIterator(toptic=toptic, archiver=archiver, logger=logger)
            simite.run(num_star=i, num_galaxy=0, from_archive=RUN_OPTIONS['from_archive'], from_breakpoint=RUN_OPTIONS['from_breakpoint'])

        # random
        # for i in 100*2**np.linspace(9,10,2,dtype=np.int32):
        # for i in 2**np.linspace(17,23,7,dtype=np.int32):
        for i in RUN_OPTIONS['rand_star']:
            logger.t2("Random Simulation")
            simrand = SimRandGenerator(toptic, archiver, logger)
            simrand.run(i, CHIP_SIM['simrand_stamp_num'], from_archive=RUN_OPTIONS['from_archive'])

        # reference
        if RUN_OPTIONS['reference_num'] != 0:
            assert type(RUN_OPTIONS['reference_num']) == int, "reference_num should be int."
            logger.t2("Reference Simulation")
            simRefrence = SimReference(frame_num=RUN_OPTIONS['reference_num'], logger=logger)
            simRefrence.run()

        # save config file
        if RUN_OPTIONS['config']:
            logger.t2("Save config file")
            save_config()

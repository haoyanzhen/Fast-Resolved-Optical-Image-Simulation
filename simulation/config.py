import os


current_dir = os.path.dirname(os.path.abspath(__file__))

################################
# file directory
################################
FILE_DIR = {
  'psf_dir':          os.path.join(current_dir, r'data', r'psf'),
  'psf_fit_dir':      os.path.join(current_dir, r'data', r'gaussian_fitting'),
  'image_archive':    os.path.join(current_dir, r'data', r'image_archive'),
  'output_root':      os.path.join(current_dir, r'data', r'output'),          # local dir save
  # 'output_root':      r'd:\\data\\crowdedfield',                                 # self workspace save
  'output_series':    r'DATA16_V1_psf8_1_1_id001',
  'temp_root':        os.path.join(current_dir, r'data', r'temp'),
  'qe_file':          '',
}

################################
# chip setting
################################
CHIP_SIM = {
  'chip_single_size':       (16, 16),
  'object_single_size':     (16, 16),  # length of side when simulating a single object.
  'start_loc':              (3.1, 3.1),
  # 'psf':                    [os.path.join(FILE_DIR['psf_dir'], 'psfCube_ccd8.h5'), 'w_1', 'psf_1', 'psfMat'],
  'psf':                    './psf8_1_1.csv',
  'time_restrict':          5,
  'simrand_stamp_num':      200000,
}

################################
# simulation options
################################
SIMOPTIONS = {
    'mode':                 'paint',    # paint or param
    'stamp_format':         'fits',     # !! fits or torch. if fits, catalog will be csv; if torch, catalog will be torch.
    'if_conferenceStar':    True,       # When stamp_format is fits, this option will effect. If True, a conference single star will show at a new left stamp concated with original.
    'save_catalog':         True,       # if save catalog file for each stamp
    'fits_overwrite':       False,      # if overwrite fits
    'if_numsubdir':         False,      # if create sub dir for saving files
    'size_numsubdir':       100000,     # size of sub dir for distribute files
    'if_catdatafile':       False,       # When stamp_format is torch, this option will effect. If concanate data from different simulation to one file
    'size_catdatafile':     10000,      # number of single simulations into a concatnated datafile
}

################################
# parameters setting
################################
params = {
  'standard_flux':          14715482031934.375,
  'bg_slope_max':           0.01,
  'bg_mag':                 26,
  'flat_range':             (0.95, 1),
  'bias':                   30,
  'dark_temp_A':            2e-2,
  'dark_temp_slope':        0.001,
  'cti_range':              (0.99990, 0.99995),
  'readout_noise_mean':     2,
  'readout_noise_sigma':    0.5,
  'gain':                   1.1,
  'pixelvalue_max':         65535,
}


################################
# observation options
################################
obs_options = {
  'exp_time':               150,
  'chip_full_size':         (9232, 9216),
  'exp_T':                  50,
}


################################
# effect option
################################
eff_options = {
  'background':   True,
  'shot_noise':   True,
  'qe':           False,
  'flat':         True,
  'bias':         True,
  'dark':         True,
  'cti':          False,
  'cti_trail':    False,
  'readout_noise':True,
  'gain':         True,
}


################################
# log title
################################
LOG_TITLE = {
    '1': '#'*60,
    '2': '#'*30,
    '3': '-'*30,
    '4': '*'*30,
}
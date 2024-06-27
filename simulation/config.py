import os
################################
# file directory
################################
FILE_DIR = {
  'psf_dir':          r'D:\work\new\crowdedfield\simulation\data\psf',
  'psf_fit_dir':      r'D:\work\new\crowdedfield\simulation\data\gaussian_fitting',
  'image_archive':    r'D:\work\new\crowdedfield\simulation\data\image_archive',
  'output_root':      r'D:\work\new\crowdedfield\simulation\data\output',
  'output_series':    r'DEV16_V1_psf8_1_1_id001',
  'temp_root':        r'D:\work\new\crowdedfield\simulation\data\temp',
  'qe_file':          '',
}

################################
# chip setting
################################

CHIP_SIM = {
  'chip_single_size':       (16, 16),
  'object_single_size':     (16, 16),  # length of side when simulating a single object.
  'start_loc':              (3.1, 3.1),
  'psf':                    [os.path.join(FILE_DIR['psf_dir'], 'psfCube_ccd8.h5'), '/w_1/psf_1/psfMat'],
  'time_restrict':          5,
  'simrand_stamp_num':      100000,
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
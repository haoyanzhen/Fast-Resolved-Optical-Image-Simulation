################################
# file directory
################################
FILE_DIR = {
  'psf_dir':          r'D:\work\new\crowdedfield\simulation\data\psf',
  'qe_file':          '',
  'output_root':      r'D:\work\new\crowdedfield\simulation\data\output',
  'output_series':    r'DEV128_001',
  'temp_root':        r'D:\work\new\crowdedfield\simulation\data\temp',
}


################################
# parameters setting
################################

params = {
  'chip_single_size':       (128, 128),
  'standard_flux':          14715482031934.375,
  'sample_noise_ratio':     0.01,
  'flat_range':             (0.9, 1),
  'bias':                   30,
  'dark_temp_A':            10e-3,
  'dark_temp_slope':        0.0005,
  'cti_range':              (0.99990, 0.99995),
  'readout_range':          (30, 50),
  'gain':                   2,
}


################################
# observation options
################################

obs_options = {
  'exp_time':               150,
  'chip_full_size':         (9232,9216),
  'exp_T':                  200,
}


################################
# effect option
################################
eff_options = {
  'sample_noise': True,
  'qe':           False,
  'flat':         True,
  'bias':         True,
  'dark':         True,
  'cti':          False,
  'cti_trail':    False,
  'readout':      True,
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
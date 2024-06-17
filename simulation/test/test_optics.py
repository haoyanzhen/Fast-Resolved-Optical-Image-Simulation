import initial
from optics import TelescopeOptics
from config import *
from main import *
from matplotlib import pyplot as plt


# test optics
def test_three_gaussian_return_best_result():
    optic = TelescopeOptics()
    chipid = [6,7,8,9,11,12,13,14,15,16,17,18,19,20,22,23,24,25]
    band = [1,2,3,4]
    psfcid = np.arange(900) + 1
    psfcid = psfcid.astype(np.int16)
    rc_chip = np.random.choice(chipid, 5)
    rc_band = np.random.choice(band, 3)
    rc_psfcid = np.random.choice(psfcid, 10)
    _chip, _band, _psfc = np.array(np.meshgrid(rc_chip, rc_band, rc_psfcid)).reshape(3,-1)
    mse_list = list()
    for i, _ in enumerate(_chip):
        psfconfig = [os.path.join(FILE_DIR['psf_dir'], f'psfCube_ccd{_chip[i]}.h5'), f'/w_{_band[i]}/psf_{_psfc[i]}/psfMat']
        optic.initial_psf(psfinfo=psfconfig, auto_save=True)
        try:
            optic.psf
        except AttributeError:
            optic.load_psf(psfconfig)
        fit = optic.pixel_integrator_trible(Star((128,128),20), Stamp(np.empty((256,256)),0,0))
        mse = (np.sum((optic.psf-fit.value.detach().numpy())**2)/np.prod(optic.psf.shape))**0.5
        mse_list.append(mse)
    print(mse_list)
    plt.plot(mse_list,'x')
    plt.savefig(r"D:\work\new\crowdedfield\media\test_three_gaussian_return_best_result.png")

def test_three_gaussian_res():
    optic = TelescopeOptics()
    chipid = [6,7,8,9,11,12,13,14,15,16,17,18,19,20,22,23,24,25]
    band = [1,2,3,4]
    psfcp = np.array([5,15,25])
    x,y = np.meshgrid(psfcp,psfcp)
    psfcid = (y-1)*30 + x
    psfcid = psfcid.reshape(-1)
    _chip, _band, _psfc = np.array(np.meshgrid(chipid, band, psfcid)).reshape(3,-1)
    mse_list = list()
    for i, _ in enumerate(_chip):
        psfconfig = [os.path.join(FILE_DIR['psf_dir'], f'psfCube_ccd{_chip[i]}.h5'), f'/w_{_band[i]}/psf_{_psfc[i]}/psfMat']
        opts, _mse = optic.initial_psf(psfinfo=psfconfig, auto_save=True, require_mse=True)
        mse_list.append(_mse)
    print(mse_list)
    idx = np.where(np.array(mse_list)>7e-4)[0]
    print(idx)

    for i in idx:
        i = int(i)
        print(f'name: {_chip[i]}_{_band[i]}_{_psfc[i]}, mse: {mse_list[i]}')
    plt.plot(mse_list, 'bx')
    plt.title('test_three_gaussian_res')
    plt.savefig(r"D:\work\new\crowdedfield\media\test_three_gaussian_res.png")
    plt.show()

def test_taylor_integrator_res():
    optic = TelescopeOptics()
    # chipid = [6,7,8,9,11,12,13,14,15,16,17,18,19,20,22,23,24,25]
    # band = [1,2,3,4]
    # psfcp = np.array([5,15,25])
    chipid = [6]
    band = [1]
    psfcp = np.array([5,15,25])
    x,y = np.meshgrid(psfcp,psfcp)
    psfcid = (y-1)*30 + x
    psfcid = psfcid.reshape(-1)
    _chip, _band, _psfc = np.array(np.meshgrid(chipid, band, psfcid)).reshape(3,-1)
    mse_list = list()
    for i, _ in enumerate(_chip):
        psfconfig = [os.path.join(FILE_DIR['psf_dir'], f'psfCube_ccd{_chip[i]}.h5'), f'/w_{_band[i]}/psf_{_psfc[i]}/psfMat']
        opts_s = optic.initial_psf(psfinfo=psfconfig, auto_save=True)
        psf = optic.load_psf(psfconfig)

        print(opts_s)
        # pixel center location anti-correction
        # opts_s[1], opts_s[2] = opts_s[1] + 0.5, opts_s[2] + 0.5
        # opts_s[6], opts_s[7] = opts_s[6] + 0.5, opts_s[7] + 0.5
        # opts_s[11], opts_s[12] = opts_s[11] + 0.5, opts_s[12] + 0.5
        # opts_s[1], opts_s[2] = opts_s[1] - 0.5, opts_s[2] - 0.5
        # opts_s[6], opts_s[7] = opts_s[6] - 0.5, opts_s[7] - 0.5
        # opts_s[11], opts_s[12] = opts_s[11] - 0.5, opts_s[12] - 0.5
        # variance anti-correction
        opts_s[3], opts_s[4] = opts_s[3] * 3/2, opts_s[4] * 3/2
        opts_s[8], opts_s[9] = opts_s[8] * 3/2, opts_s[9] * 3/2
        opts_s[13], opts_s[14] = opts_s[13] * 3/2, opts_s[14] * 3/2

        reint = optic.pixel_integrator_trible(Star((128,128),20), Stamp(np.empty((256,256)),0,0), method='taylor', opts=opts_s)
        _mse = (psf-reint.value.detach().numpy())**2
        _mse = _mse[118:138,118:138]
        fig, (ax1, ax2, ax3) = plt.subplots(1,3)
        fig.set_size_inches(12,4)
        im1 = ax1.imshow(psf[118:138,118:138])
        plt.colorbar(im1, ax=ax1)
        im2 = ax2.imshow(reint.value.detach().numpy()[118:138,118:138])
        plt.colorbar(im2, ax=ax2)
        im3 = ax3.imshow(_mse)
        plt.colorbar(im3, ax=ax3)
        plt.show()
        _mse = _mse.mean() ** 0.5
        mse_list.append(_mse)
        
    idx = np.where(np.array(mse_list)>7e-4)[0]
    print(idx)
    for i in idx:
        i = int(i)
        print(f'name: {_chip[i]}_{_band[i]}_{_psfc[i]}, mse: {mse_list[i]}')
    print(mse_list)
    plt.plot(mse_list,'cx')
    plt.title('test_taylor_integrator_res')
    plt.savefig(r"D:\work\new\crowdedfield\media\test_taylor_integrator_res_centerRestriction.png")
    plt.show()

def test_integrators_diff():
    optics = TelescopeOptics()
    res_list = list()
    mse_list = list()
    x, y = np.random.rand(2,10)
    x = x.reshape(-1) + 10
    y = y.reshape(-1) + 10
    optics.initial_psf()
    for i,_ in enumerate(x):
        obj = Star((x[i],y[i]), 19, 0, 0)
        stamp_taylor = optics.pixel_integrator_trible(obj, Stamp(np.empty(20,20),0,0),method='taylor')
        stamp_scipy  = optics.pixel_integrator_trible(obj, Stamp(np.empty(20,20),0,0),method='scipy')
        res_list.append(stamp_taylor.value-stamp_scipy.value)
        mse = (np.sum((stamp_taylor.value-stamp_scipy.value)**2)/np.prod(stamp_taylor))**0.5
        mse_list.append(mse)
    plt.scatter(mse_list)
    plt.show()
    fig, ((p1,p2,p3,p4,p5),(p6,p7,p8,p9,p10)) = plt.subplots(2,5)
    subps = ((p1,p2,p3,p4,p5),(p6,p7,p8,p9,p10))
    for i,subi in enumerate(subps):
        imi = subi.imshow(res_list[i])
        plt.colorbar(imi, ax=subi)
    fig.show()
    
if __name__ == '__main__':
    # test_three_gaussian_return_best_result()
    # test_three_gaussian_res()
    test_taylor_integrator_res()
    # test_integrators_diff()
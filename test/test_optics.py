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

def test_taylor_integrator_res_debug():
    optic = TelescopeOptics()
    # oral
    chipid = [6,7,8,9,11,12,13,14,15,16,17,18,19,20,22,23,24,25]
    band = [1,2,3,4]
    psfcp = np.array([5,15,25])
    psfcp = np.array([5,15,25])
    x,y = np.meshgrid(psfcp,psfcp)
    psfcid = (y-1)*30 + x
    psfcid = psfcid.reshape(-1)
    _chip, _band, _psfc = np.array(np.meshgrid(chipid, band, psfcid)).reshape(3,-1)
    # bug test
    # chipid = [6,7,8]
    # band = [1]
    # psfcid = [1,435,135]
    # single test
    # _chip, _band, _psfc = [6,7], [1,1], [135,135]
    # _chip, _band, _psfc = [20], [2], [435]
    # bad test
    bad_id = [117, 137, 160, 183, 283, 309, 347, 398, 406, 455, 456, 481, 596, 636]
    _chip, _band, _psfc = _chip[bad_id], _band[bad_id], _psfc[bad_id]
    _chip
    mse_list = list()
    for i, _ in enumerate(_chip):
        psfconfig = [os.path.join(FILE_DIR['psf_dir'], f'psfCube_ccd{_chip[i]}.h5'), f'/w_{_band[i]}/psf_{_psfc[i]}/psfMat']
        # optic.delete_psf_file(psfconfig)
        
        opts_s = optic.initial_psf(psfinfo=psfconfig, auto_save=True)
        psf = optic.load_psf(psfconfig)

        x,y = np.meshgrid(np.arange(psf.shape[0]), np.arange(psf.shape[1]))
        loc = np.concatenate([x.reshape(1,-1),y.reshape(1,-1)], axis=0)
        # pixel center location anti-correction
        opts_s[1], opts_s[2] = opts_s[1] - 0.5, opts_s[2] - 0.5
        opts_s[6], opts_s[7] = opts_s[6] - 0.5, opts_s[7] - 0.5
        opts_s[11], opts_s[12] = opts_s[11] - 0.5, opts_s[12] - 0.5
        # variance anti-correction
        opts_s[3], opts_s[4] = opts_s[3] * 3/2, opts_s[4] * 3/2
        opts_s[8], opts_s[9] = opts_s[8] * 3/2, opts_s[9] * 3/2
        opts_s[13], opts_s[14] = opts_s[13] * 3/2, opts_s[14] * 3/2
        # fit value
        _fit = gaussian2D_trible(loc, *opts_s).reshape(256,256)
        _mse_fit = psf-_fit
        _mse_fit = _mse_fit[118:138,118:138]
        # _mse_fit = _mse_fit.mean() ** 0.5

        print(opts_s)
        # pixel center location anti-correction
        opts_s[1], opts_s[2] = opts_s[1] + 0.5, opts_s[2] + 0.5
        opts_s[6], opts_s[7] = opts_s[6] + 0.5, opts_s[7] + 0.5
        opts_s[11], opts_s[12] = opts_s[11] + 0.5, opts_s[12] + 0.5
        # opts_s[1], opts_s[2] = opts_s[1] - 0.5, opts_s[2] - 0.5
        # opts_s[6], opts_s[7] = opts_s[6] - 0.5, opts_s[7] - 0.5
        # opts_s[11], opts_s[12] = opts_s[11] - 0.5, opts_s[12] - 0.5
        # variance anti-correction
        # opts_s[3], opts_s[4] = opts_s[3] * 3/2, opts_s[4] * 3/2
        # opts_s[8], opts_s[9] = opts_s[8] * 3/2, opts_s[9] * 3/2
        # opts_s[13], opts_s[14] = opts_s[13] * 3/2, opts_s[14] * 3/2
        # opts_s = np.abs(opts_s)
        # print(opts_s)

        reint = optic.pixel_integrator_trible(Star((128,128),20), Stamp(np.empty((256,256)),0,0), method='taylor', opts=opts_s)
        # reint.value /= torch.tensor(2)
        _mse_reint = psf-reint.value.detach().numpy()
        _mse_reint = _mse_reint[118:138,118:138]

        _mse_reint_fit = _mse_reint - _mse_fit

        fig, ((ax1, ax2, ax3),(ax4,ax5,ax6)) = plt.subplots(2,3)
        fig.set_size_inches(9,6)
        im1 = ax1.imshow(psf[118:138,118:138])
        plt.colorbar(im1, ax=ax1)
        im2 = ax2.imshow(_fit[118:138,118:138])
        plt.colorbar(im2, ax=ax2)
        im3 = ax3.imshow(reint.value.detach().numpy()[118:138,118:138])
        plt.colorbar(im3, ax=ax3)
        im4 = ax4.imshow(_mse_fit)
        plt.colorbar(im4, ax=ax4)
        im5 = ax5.imshow(_mse_reint)
        plt.colorbar(im5, ax=ax5)
        im6 = ax6.imshow(_mse_reint_fit)
        plt.colorbar(im6, ax=ax6)
        plt.show()
        _mse_reint = _mse_reint.mean()
        mse_list.append(_mse_reint)
        
    idx = np.where(np.array(mse_list)>7e-4)[0]
    print(idx)
    for i in idx:
        i = int(i)
        print(f'name: {_chip[i]}_{_band[i]}_{_psfc[i]}, mse: {mse_list[i]}')
    print(mse_list)
    # plt.plot(mse_list,'cx')
    # plt.title('test_taylor_integrator_res')
    # plt.savefig(r"D:\work\new\crowdedfield\media\test_taylor_integrator_res_centerRestriction.png")
    # plt.show()

def test_taylor_integrator_res():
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
        opts_s = optic.initial_psf(psfinfo=psfconfig, auto_save=True)
        psf = optic.load_psf(psfconfig)

        # pixel center location anti-correction  ## for int + 0.5, so this anti-correction is canceled here.
        # opts_s[1], opts_s[2] = opts_s[1] - 0.5, opts_s[2] - 0.5
        # opts_s[6], opts_s[7] = opts_s[6] - 0.5, opts_s[7] - 0.5
        # opts_s[11], opts_s[12] = opts_s[11] - 0.5, opts_s[12] - 0.5
        # variance anti-correction
        opts_s[3], opts_s[4] = opts_s[3] * 3/2, opts_s[4] * 3/2
        opts_s[8], opts_s[9] = opts_s[8] * 3/2, opts_s[9] * 3/2
        opts_s[13], opts_s[14] = opts_s[13] * 3/2, opts_s[14] * 3/2

        reint = optic.pixel_integrator_trible(Star((128,128),20), Stamp(np.empty((256,256)),0,0), method='taylor', opts=opts_s)
        _mse_reint = (psf-reint.value.detach().numpy()) ** 2
        _mse_reint = _mse_reint[118:138,118:138]
        _mse_reint = (_mse_reint.mean())**0.5
        # print(_mse_reint)
        mse_list.append(_mse_reint)
        
    idx = np.where(np.array(mse_list)>7e-4)[0]
    print(idx)
    for i in idx:
        i = int(i)
        print(f'name: {_chip[i]}_{_band[i]}_{_psfc[i]}, mse: {mse_list[i]}')
    print(mse_list)
    plt.plot(mse_list,'cx')
    plt.title('test_taylor_integrator_res')
    plt.savefig(r"D:\work\new\crowdedfield\media\test_taylor_integrator_res.png")
    plt.show()

def test_integrators_diff():
    optics = TelescopeOptics()
    res_list = list()
    mse_list = list()
    x, y = np.random.rand(2,1000)
    x = x.reshape(-1) + 10
    y = y.reshape(-1) + 10
    optics.initial_psf()
    for i,_ in enumerate(x):
        obj = Star((x[i],y[i]), 19)
        stamp_taylor = optics.pixel_integrator_trible(obj, Stamp(np.empty((20,20)),0,0), method='taylor')
        stamp_scipy  = optics.pixel_integrator_trible(obj, Stamp(np.empty((20,20)),0,0), method='scipy')
        res_list.append(stamp_taylor.value-stamp_scipy.value)
        mse = (torch.mean((stamp_taylor.value-stamp_scipy.value)**2))**0.5
        mse_list.append(mse)
    print(mse_list)
    plt.plot(mse_list, 'cx')
    plt.savefig(r"D:\work\new\crowdedfield\media\test_integrators_diff.png")
    plt.show()
    # fig, ((p1,p2,p3,p4,p5),(p6,p7,p8,p9,p10)) = plt.subplots(2,5)
    # subps = (p1,p2,p3,p4,p5,p6,p7,p8,p9,p10)
    # for i,subi in enumerate(subps):
    #     imi = subi.imshow(res_list[i])
    #     plt.colorbar(imi, ax=subi)
    # plt.show()

def test_three_gaussian_cuda_cpu_benchmark(repetitions=1000):
    def _benchmark(tO):
        # 创建测试数据
        test_obj = Star(pixloc = torch.rand(2)*10+3, mag=torch.rand(1)*8+16)
        test_stamp = Stamp(torch.empty((16,16)), x=0, y=0) 
        
        # Warm-up
        for _ in range(100):
            _ = tO.pixel_integrator_trible(test_obj, test_stamp, replace=True)
        
        # 正式测试
        starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        timings = []
        
        for _ in range(repetitions):
            starter.record()
            _ = tO.pixel_integrator_trible(test_obj, test_stamp, replace=True)
            ender.record()
            torch.cuda.synchronize()
            timings.append(starter.elapsed_time(ender))
    
        print(f"device: {tO.device}, Average time for {repetitions} repetitions: {np.mean(timings)} ms")
    
    tO = TelescopeOptics(device='cuda')
    tO.initial_psf(psfinfo = CHIP_SIM['psf'])
    _benchmark(tO)
    
    tO = TelescopeOptics(device='cpu')
    tO.initial_psf(psfinfo = CHIP_SIM['psf'])
    _benchmark(tO)

if __name__ == '__main__':
    # test_three_gaussian_return_best_result()
    # test_three_gaussian_res()
    # test_taylor_integrator_res_debug()
    # test_taylor_integrator_res()
    test_integrators_diff()
    # test_three_gaussian_cuda_cpu_benchmark()  # result: cpu: 3.0 cuda: 4.3
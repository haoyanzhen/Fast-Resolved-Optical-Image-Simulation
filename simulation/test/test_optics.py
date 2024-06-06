from ..optics import *
from ..object import Star
from matplotlib import pyplot as plt


# test optics
def test_three_gaussian_return_best_result():
    pass

def test_three_gaussian_res():
    top = TelescopeOptics()
    psf_chip = [6,7,8,9,10]
    psfid = ['psf8']
    mse_list = list()
    for id in psfid:
        psf = top.load_psf('./'+id)
        fit = top.fitting_gaussian_trible(psf)
        mse = (np.sum((psf-fit)**2)/len(psf))**0.5
        mse_list.append(mse)
    plt.scatter(mse_list,'x')

def test_taylor_integrator_res():
    optics = TelescopeOptics()
    res_list = list()
    mse_list = list()
    x, y = np.meshgrid(np.linspace(0, 1, 11), np.linspace(0, 1, 11))
    x = x.reshape(-1) + 10
    y = y.reshape(-1) + 10
    optics.load_psf()
    optics.fitting_gaussian_trible()
    for i,_ in enumerate(x):
        obj = Star((x[i],y[i]), 19, 0, 0)
        stamp_taylor = optics.pixel_integrator_trible(obj, Stamp(np.empty(20,20),0,0),method='taylor')
        stamp_scipy  = optics.pixel_integrator_trible(obj, Stamp(np.empty(20,20),0,0),method='scipy')
        res_list.append(stamp_taylor.value-stamp_scipy.value)
        mse = (np.sum((stamp_taylor.value-stamp_scipy.value)**2)/len(stamp_taylor))**0.5
        mse_list.append(mse)
    plt.scatter(mse_list)
    plt.show()
    fig, ((p1,p2,p3,p4,p5),(p6,p7,p8,p9,p10)) = plt.subplots(2,5)
    subps = ((p1,p2,p3,p4,p5),(p6,p7,p8,p9,p10))
    for i,subi in enumerate(subps):
        imi = subi.imshow(res_list[i])
        plt.colorbar(imi, ax=subi)
    fig.show()
    

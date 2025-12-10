from initial import *
from main import *
from matplotlib import pyplot as plt
import pandas as pd


logger = Logger()
logger.t1("Simulation Test")

# test iterator
logger.t2("test iterator")
logger.t3("old iterator")


def test_iterator_more():
    stats = [0,0,0,0,0,0]
    objlist_num = list()
    theory_appro_num = list()
    for i, num in enumerate([2,3,4,5,6,7]):
        if num == 2:
            locnum = len(distance_base_setting)-1 + len(distance_cwd_setting)-1
        else:
            # base网格 + 第一点的cwd网格 + 只在前一点密集场里的cwd网格 + 在前n点密集场里的cwd网格
            # locnum = len(distance_base)*len(distance_base_setting)**2 * maxtheta_setting[int(num-1)]/90 + \
            #         len(distance_cwd)**2/2 * 0.5*maxtheta_setting[int(num-1)]/90 + \
            #         len(distance_cwd)**2/2 * (len(distance_base_setting) + len(distance_cwd_setting)) + \
            #         (len(distance_cwd)**2/2) ** num
            locbase = len(distance_base)*len(distance_base_setting)
            loccwd = len(distance_cwd)**2/2
            locnum = locbase * 1.5**(-1) * loccwd * (1 - (1.5*loccwd)**(num-2)) / (1 - 1.5*loccwd)
        magnum = len(mag_setting) ** num
        objnum = locnum * magnum
        sim = SimIterator(toptic=TelescopeOptics)
        objlist = sim.run(num, 0, mode='name')

        objlist_np = objlist.numpy()
        fmt = '%.03f,'*int(objlist_np.shape[1]*2/3)+'%.01f,'*int(objlist_np.shape[1]/3)
        fmt = fmt.split(',')[:-1]
        # np.savetxt(parent_dir + f'/temp/simiteratorV2_{num}.txt', objlist_np, fmt=fmt)
        # objlist_pd = pd.DataFrame(objlist_np)
        # objlist_pd.to_csv(parent_dir + f'/temp/simiteratorV2_{num}.csv', index=False)
        # with open(parent_dir + f'/temp/simiteratorV2_{num}.txt','w') as f:
        #     f.write(str(objlist))

        objlist_num.append(len(objlist))
        theory_appro_num.append(objnum)
        if np.abs((len(objlist)-objnum)/len(objlist)) < 0.2:
            stats[i] = 1
    print(f'state: {stats}')
    print(objlist_num)
    print(theory_appro_num)
    return objlist_num, theory_appro_num

def test_image_archiver_correct():
    # optic sim
    optic = TelescopeOptics()
    optic.initial_psf()
    
    # archive read
    img_archv = Image_Archiver(auto_archive=True, auto_save=True)

    loc_list = torch.rand(1000,2)
    loc_list = torch.round(loc_list*1000)/1000 + 16
    diff_mean = torch.empty((0))
    diff_mse = torch.empty((0))
    for loc in loc_list:
        obj = Star(loc, 26)
        stamp = Stamp(torch.empty(32,32), 0,0)
        stamp = optic.pixel_integrator_trible(obj, stamp, method='taylor')
        stamp = torch.tensor(stamp.value)
        read_stamp = img_archv.read_image(obj)
        _diff = stamp - read_stamp
        diff_mean = torch.cat([diff_mean, _diff.mean().unsqueeze(0)],dim=0)
        diff_mse = torch.cat([diff_mse, torch.mean(_diff**2).unsqueeze(0)], dim=0)
    fig, (ax1, ax2) = plt.subplots(1,2)
    fig.set_size_inches(12,6)
    ax1.set_title('diff mean')
    im1 = ax1.scatter(loc_list[:,0].numpy(), loc_list[:,1].numpy(), c=diff_mean)
    plt.colorbar(im1, ax=ax1)
    ax2.set_title('diff mse')
    im2 = ax2.scatter(loc_list[:,0].numpy(), loc_list[:,1].numpy(), c=diff_mse)
    plt.colorbar(im2, ax=ax2)
    plt.savefig(r"D:\work\new\crowdedfield\media\test_image_archiver_correct.png")
    plt.show()

def test_randgenerator_params_distribution():
    simrand = SimRandGenerator()
    params = simrand.rand_objlist(5, 1000, listmode=True)
    params = params.reshape(-1, 3)
    fig, (ax1, ax2) = plt.subplots(1, 2)
    fig.set_size_inches(8,4)
    ax1.hist(params.T[:2], bins=50, alpha=0.5, label=['x','y'])
    ax1.set_title('x,y')
    ax1.legend()
    ax2.hist(params.T[2], bins=50, label='mag')
    ax2.set_title('mag')
    ax2.legend()
    plt.savefig(r"D:\work\new\crowdedfield\media\test_randgenerator_params_distribution.png")


if __name__ == '__main__':
    # test iterator more
    # simnum, theonum = test_iterator_more()
    # plt.plot(np.log10(np.array(simnum)+1e-20), 'ok', label='sim')
    # plt.plot(np.log10(theonum), '*b', label='theory')
    # plt.legend()
    # plt.show()

    # test image archiver
    # test_image_archiver_correct()

    test_randgenerator_params_distribution()

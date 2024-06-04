from initial import *
from main import *
from matplotlib import pyplot as plt


logger = Logger()
logger.t1("Simulation Test")

# test iterator
logger.t2("test iterator")
logger.t3("old iterator")


def test_iterator_more():
    stats = [0,0,0,0,0]
    objlist_num = list()
    theory_appro_num = list()
    for i, num in enumerate([2,3,4,5,6]):
        if num == 2:
            locnum = len(distance_base_setting) + len(distance_cwd_setting)
        else:
            # base网格 + 第一点的cwd网格 + 只在前一点密集场里的cwd网格 + 在前n点密集场里的cwd网格
            locnum = len(distance_base)*len(distance_base_setting)**2 * maxtheta_setting[int(num-1)]/90 + \
                    len(distance_cwd)**2/2 * 0.5*maxtheta_setting[int(num-1)]/90 + \
                    len(distance_cwd)**2/2 * (len(distance_base_setting) + len(distance_cwd_setting)) + \
                    (len(distance_cwd)**2/2) ** num
        magnum = len(mag_setting) ** num
        objnum = locnum * magnum
        sim = SimIterator(toptic=TelescopeOptics)
        objlist = sim.run(num, 0, mode='name')
        with open(parent_dir + f'/temp/simiteratorV2_{num}.txt','w') as f:
            f.write(str(objlist))
        objlist_num.append(len(objlist))
        theory_appro_num.append(objnum)
        if np.abs((len(objlist)-objnum)/len(objlist)) < 0.5:
            stats[i] = 1
    print(f'state: {stats}')
    print(objlist_num)
    print(theory_appro_num)
    return objlist_num, theory_appro_num

if __name__ == '__main__':
    simnum, theonum = test_iterator_more()
    plt.plot(np.log10(np.array(simnum)+1e-20), 'ok', label='sim')
    plt.plot(np.log10(theonum), '*b', label='theory')
    plt.legend()
    plt.show()

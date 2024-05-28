from main import *


logger = Logger()
logger.t1("Simulation Test")

# test iterator
logger.t2("test iterator")
logger.t3("old iterator")

def test_iterator_two():
    sim_old = Simulation()
    objlist_old, infolist = sim_old.binary_painting()
    sim_new = SimIterator()
    objlist_new = []
    for _list in sim_new.step(['star','star'], mode=1, objlist=[], maxmode=2):
        objlist_new.append(_list)
    print(objlist_old, objlist_new)
    if objlist_old == objlist_new:
        print('pass')
    else:
        print('error')

def test_iterator_more():
    stats = [0,0,0,0]
    for id, i in enumerate([3,4,5,6]):
        objnum = loc*ma*mb*mc...
        objlist = iterator_new()
        with open('objlist_name') as f:
            f.write(objlist)
        if objnum != len(objlist):
            stats[id] = 1
    print(f'state: {stats}')



# test optics
logger.t2("TelescopeOptics")
toptic = TelescopeOptics()
logger.t3("load psf")
toptic.load_psf()
logger.t3("fit gauss")
toptic.fitting_gaussian()
sim = Simulation(toptic, logger)
for number in number_setting['star-star']:
    stamplist = list()
    if number == 2:
        logger.t2("MockObject")
        objlist, infolist = sim.binary_painting(toptic, distance_setting, mag_setting, logger=logger)

# test chip
def test_chip_bk_pass():
    bk_all = []
    for i in range(10000):
        bk = chip.bk().reshape(-1)
        bk_all.append(bk)
    bk_all = np.concatenate(bk_all)


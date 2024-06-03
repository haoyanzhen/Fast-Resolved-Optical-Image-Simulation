from initial import *
from main import *


logger = Logger()
logger.t1("Simulation Test")

# test iterator
logger.t2("test iterator")
logger.t3("old iterator")
'''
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
'''

def test_iterator_more():
    stats = [0,0,0,0]
    for i, num in enumerate([2,3,4,5,6]):
        objnum = len(distance_setting) ** (num-1) * 6 ** (num-2)  * len(mag_setting) ** num
        objlist = []
        for ol in SimIterator().run(num, 0, True):
            objlist.append(ol)
        print(objlist)
        with open(parent_dir + f'/temp/simiterator_{num}.txt','w') as f:
            f.write(str(objlist))
        if objnum != len(objlist):
            stats[id] = 1
    print(f'state: {stats}')

if __name__ == '__main__':
    sim = SimIterator()
    neme = sim.run(3,0,'name')
    print(neme, len(neme))
    with open('../temp/simiterator_3.txt', 'w') as f:
        f.write("/n".join(neme))
    
    # test_iterator_more()


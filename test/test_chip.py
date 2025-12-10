import initial
from chip import CCDchip
from config import *
import torch
from matplotlib import pyplot as plt


# test chip
def test_chip_bk_pass():
    chip = CCDchip()
    bk_all = []
    for i in range(1000):
        bk = chip.background()
        bk_all.append(bk.unsqueeze(0))
    bk_all = torch.cat(bk_all, dim=0)

    stats = [0,0]
    if bk_all.min() > 0:
        stats[0] = 1
    if bk_all.max() <= 200:
        stats[1] = 1
    print(stats)
    plt.hist(bk_all.flatten(), bins=50)
    plt.savefig(r"D:\work\new\crowdedfield\media\test_background_value_distribution2.png")
    plt.show()


if __name__ == '__main__':
    test_chip_bk_pass()

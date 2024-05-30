
# test chip
def test_chip_bk_pass():
    bk_all = []
    for i in range(10000):
        bk = chip.bk().reshape(-1)
        bk_all.append(bk)
    bk_all = np.concatenate(bk_all)

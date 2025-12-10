from matplotlib import pyplot as plt
import torch

def image_paint(imgdata, scale='norm', base=None, figsize=(10,10), ax=None):
    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = plt.axes()
    ticks_setting, ticklabels_setting = None, None
    num_ticklabels = 6
    if scale == 'norm':
        paintdata = imgdata
    elif scale == 'log10':
        paintdata = torch.log10(imgdata)
        ticks_setting = torch.linspace(0,1,num_ticklabels) * (paintdata.max() - paintdata.min()) + paintdata.min()
        ticklabels_setting = 10**ticks_setting
        ticklabels_setting = ticklabels_setting.int().tolist()
    elif scale == 'log' and base is not None:
        paintdata = torch.log(imgdata) / torch.log(torch.tensor(base))
        ticks_setting = torch.linspace(0,1,num_ticklabels) * (paintdata.max() - paintdata.min()) + paintdata.min()
        ticklabels_setting = torch.pow(base, ticks_setting)
        ticklabels_setting = ticklabels_setting.int().tolist()
    elif scale == 'exp10':
        paintdata = torch.pow(10, imgdata)
        ticks_setting = torch.linspace(0,1,num_ticklabels) * (paintdata.max() - paintdata.min()) + paintdata.min()
        ticklabels_setting = torch.log10(ticks_setting)
        ticklabels_setting = ticklabels_setting.int().tolist()
    elif scale == 'sinh':
        paintdata = torch.sinh(imgdata)
        ticks_setting = torch.linspace(0,1,num_ticklabels) * (paintdata.max() - paintdata.min()) + paintdata.min()
        ticklabels_setting = torch.asinh(ticks_setting)
        ticklabels_setting = ticklabels_setting.int().tolist()
    elif scale == 'asinh':
        paintdata = torch.asinh(imgdata)
        ticks_setting = torch.linspace(0,1,num_ticklabels) * (paintdata.max() - paintdata.min()) + paintdata.min()
        ticklabels_setting = torch.sinh(ticks_setting)
        ticklabels_setting = ticklabels_setting.int().tolist()
    elif scale == 'sqrt':
        paintdata = torch.sqrt(imgdata)
        ticks_setting = torch.linspace(0,1,num_ticklabels) * (paintdata.max() - paintdata.min()) + paintdata.min()
        ticklabels_setting = ticks_setting**2
        ticklabels_setting = ticklabels_setting.int().tolist()
    elif scale == 'square':
        paintdata = torch.square(imgdata)
        ticks_setting = torch.linspace(0,1,num_ticklabels) * (paintdata.max() - paintdata.min()) + paintdata.min()
        ticklabels_setting = torch.sqrt(ticks_setting)
        ticklabels_setting = ticklabels_setting.int().tolist()
    im = ax.imshow(paintdata, cmap='Greys_r', origin='lower')
    cbar = plt.colorbar(im, ax=ax)
    if ticks_setting is not None and ticklabels_setting is not None:
        cbar.set_ticks(ticks_setting)  # 设置刻度
        cbar.set_ticklabels(ticklabels_setting)  # 设置刻度标签

def image_paintset(imglist, figsize=(10,10), scale='norm', col=2):
    num_img = len(imglist)
    row = num_img//col + num_img % col
    axlist = [None] * (col*row)
    axlist = [axlist[i*col: (i+1)*col] for i in range(row)]
    fig, axlist = plt.subplots(nrows=row, ncols=col)
    axlist = [i for line in axlist for i in line]
    fig.set_size_inches(figsize)
    for i, ax in enumerate(axlist):
        if i > num_img:
            continue
        if len(scale) == len(imglist):
            scale_paint = scale[i]
        else:
            scale_paint = scale
        image_paint(imglist[i], scale_paint, base=10, ax=ax)
"""Optional nearest-cell cache for repeatedly rendering a fixed central pixel."""
import torch


class PhaseArchive:
    """Unit-flux templates at cell centers. Integer offsets belong to the caller.

    The nominal pixel is (width//2, height//2). Only fractional positions
    affect lookup. Storage is grid**2 * height * width floating point values.
    """

    @torch.no_grad()
    def __init__(self, render, grid, batch_size=1024):
        if any(type(v) is not int or v < 1 for v in (grid, batch_size)):
            raise ValueError("Expected positive integer grid and batch size")
        self.grid = grid
        self.render = render
        h, w = render.shape
        self.bank = torch.empty((grid**2, h, w), device=render.device, dtype=render.dtype)
        for chunk in range(0, grid**2, batch_size):
            stop = min(chunk + batch_size, grid**2)
            index = torch.arange(chunk, stop, device=render.device)
            u = ((index % grid).to(render.dtype) + .5) / grid
            v = ((index // grid).to(render.dtype) + .5) / grid
            stars = torch.stack((w//2 + u, h//2 + v, torch.ones_like(u)), dim=1)
            render(stars, out=self.bank[chunk:stop])

    def __call__(self, stars, out=None):
        if (stars.ndim != 2 or stars.shape[1] != 3 or stars.device != self.bank.device
                or stars.dtype != self.bank.dtype):
            raise ValueError("Expected [N,3] stars matching archive dtype and device")
        phase = stars[:, :2] - stars[:, :2].floor()
        x, y = (phase * self.grid).long().clamp_(0, self.grid-1).unbind(1)
        if out is not None and (out.shape != (len(stars), *self.render.shape)
                                or out.dtype != self.bank.dtype):
            raise ValueError("Invalid output shape or dtype")
        images = self.bank[y * self.grid + x] * stars[:, 2, None, None]
        return images if out is None else out.copy_(images)

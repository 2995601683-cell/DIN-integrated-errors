"""Stable coordinates for the seven-input study's compactly supported pulse."""
import numpy as np
from scipy.integrate import solve_ivp

ON = .45
OFF = .75


def local_coordinates(obj, x0, grad, beta, gamma, horizon):
    """Find the basin from an unforced prefix, then restart at t=0 in that frame.

    The unknowns are x-x*, z and the unnormalized filtered displacement.
    The identities below subtract the exact stationary gradient analytically.
    The preliminary solve is used only to choose the integer period.
    """
    def rhs(t, y):
        x, z = y.reshape(2, *x0.shape)
        g = grad(x)
        return np.stack([z - beta*g, -gamma*z - (1-beta*gamma)*g]).ravel()

    y0 = np.stack([x0, beta*grad(x0)]).ravel()
    end = min(80., ON*horizon)
    warm = solve_ivp(rhs, (0, end), y0, method="DOP853", rtol=1e-11,
                     atol=1e-13, max_step=.5, t_eval=[end])
    if not warm.success:
        raise RuntimeError(warm.message)
    centre = warm.y[:, -1].reshape(2, *x0.shape)[0]
    pi = np.pi
    if obj == 'R':
        periods = np.rint(centre)
        phase = np.zeros_like(periods)
        for _ in range(10):
            angle = 2*pi*phase
            phase -= ((2*(periods+phase)+20*pi*np.sin(angle)) /
                      (2+40*pi*pi*np.cos(angle)))

        def shifted(r, i=None):
            d = phase if i is None else phase[i]
            diff = 40*pi*np.cos(2*pi*d+pi*r)*np.sin(pi*r)
            return (2*r+diff)/(2+40*pi*pi)
    elif obj == 'C':
        periods = 2*pi*np.rint(centre/(2*pi))
        mean = periods.mean(axis=-1, keepdims=True)
        phase = np.zeros_like(mean)
        for _ in range(10):
            phase -= (.4*np.sin(phase)+mean+phase-.03)/(1+.4*np.cos(phase))

        def shifted(r, i=None):
            d = phase if i is None else phase[i]
            return .8*np.cos(d+.5*r)*np.sin(.5*r)+r.mean(axis=-1, keepdims=True)
    else:
        raise ValueError(obj)
    star = periods+phase
    if np.max(np.abs(centre-star)) > .01 or np.max(np.abs(grad(star))) > 1e-13:
        raise ValueError("Unresolved local stationary branch")
    np.testing.assert_allclose(shifted(x0-star), grad(x0), rtol=0, atol=2e-14)
    return x0-star, shifted, warm.nfev


def best_in_window(norm, i, lo, hi, spacing):
    """Search the sampled local minima and both boundary cells of a closed interval."""
    grid = np.linspace(lo, hi, int(np.ceil((hi-lo)/spacing))+1)
    # A smooth bump can have a narrow onset layer. Resolve both edges of
    # every window independently of the whole-horizon sampling grid.
    edge = min(2.,(hi-lo)/2)
    n_edge = 512 if spacing > .0625 else 1024
    local = np.linspace(0.,edge,n_edge+1)
    grid = np.unique(np.r_[grid,lo+local,hi-local])
    samples = norm(grid, i)
    mid = np.where((samples[1:-1] <= samples[:-2]) & (samples[1:-1] < samples[2:]))[0]+1
    mid = np.r_[0, mid, len(grid)-1]
    left, right = grid[np.maximum(0, mid-1)], grid[np.minimum(len(grid)-1, mid+1)]
    phi = (np.sqrt(5)-1)/2
    for _ in range(52):
        a = right-phi*(right-left)
        b = left+phi*(right-left)
        keep = norm(a, i) <= norm(b, i)
        right, left = np.where(keep, b, right), np.where(keep, left, a)
    ts = np.r_[grid[samples.argmin()], lo, hi, .5*(left+right)]
    values = norm(ts, i)
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite pulse residual")
    j = values.argmin()
    return values[j], ts[j]

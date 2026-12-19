import numpy as np, torch


def mask_from_lens(similarity, symbol_lens, mel_lens):
    _, t_enc, t_dec = similarity.size()
    x = torch.arange(t_enc, device=similarity.device)[None] < symbol_lens[:, None]
    y = torch.arange(t_dec, device=similarity.device)[None] < mel_lens[:, None]
    return (x.unsqueeze(-1) & y.unsqueeze(1)).float()


def _path1(path, value, t_x, t_y, max_neg_val=-1e9):
    """Vectorised port of core.pyx maximum_path_each; value [t_x, t_y] is modified in place."""
    for y in range(t_y):
        xs = np.arange(max(0, t_x + y - t_y), min(t_x, y + 1))
        if len(xs) == 0: continue
        if y == 0:
            v_cur = np.full(len(xs), max_neg_val, np.float32)
            v_prev = np.where(xs == 0, 0.0, max_neg_val)
        else:
            v_cur = np.where(xs == y, max_neg_val, value[xs, y - 1])
            v_prev = np.where(xs == 0, max_neg_val, value[np.maximum(xs - 1, 0), y - 1])
        value[xs, y] += np.maximum(v_cur, v_prev)
    index = t_x - 1
    for y in range(t_y - 1, -1, -1):
        path[index, y] = 1
        if index != 0 and (index == y or value[index, y - 1] < value[index - 1, y - 1]):
            index -= 1


class core:
    @staticmethod
    def maximum_path_c(paths, values, t_xs, t_ys):
        for i in range(paths.shape[0]):
            _path1(paths[i], values[i], int(t_xs[i]), int(t_ys[i]))


def maximum_path(neg_cent, mask):
    device, dtype = neg_cent.device, neg_cent.dtype
    nc = neg_cent.data.cpu().numpy().astype(np.float32)
    path = np.zeros(nc.shape, dtype=np.int32)
    t_t_max = mask.sum(1)[:, 0].data.cpu().numpy().astype(np.int32)
    t_s_max = mask.sum(2)[:, 0].data.cpu().numpy().astype(np.int32)
    core.maximum_path_c(path, nc, t_t_max, t_s_max)
    return torch.from_numpy(path).to(device=device, dtype=dtype)

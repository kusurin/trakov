import pandas as pd
import numpy as np
from numba import njit, prange

import os

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data = pd.read_csv(os.path.join(root, 'data', 'price.csv'))
data['item_no'] = data['itemID'].astype('category').cat.codes

Imax = len(data['itemID'].unique()) # Item
Jmax = min(100, data.groupby('itemID')['limit'].sum().max()) # Limit
Kmax = 20 # Step

Mtotal = data.shape[0] + 1

matC = np.full((Imax, Kmax, Jmax), np.inf, dtype=np.float32)

buy_plan = {}

@njit(inline='always')
def opti_obj(x, m, j, k, price_np, matD):
    return x*price_np[m] + matD[m - 1, k - (x > 0), j - x]

@njit(fastmath=True)
def solve_one_item(item_idx, price_np, limit_np, matC, buy_plan):
    Mmax = len(price_np)

    matD = np.full((Mmax, Kmax + 1, Jmax + 1), np.inf, dtype=np.float32)

    Kmax_item = min(Kmax - 1, limit_np.sum())
    Jmax_item = min(Jmax, limit_np.sum())

    matD[0, :, :] = np.inf

    matD[:, 0, 0] = 0

    matX = np.zeros((Mmax, Kmax + 1, Jmax + 1), dtype=np.uint16)

    for m in range(1, Mmax):
        for k in range(Kmax_item + 1):
            for j in range(Jmax_item + 1):
                if k == 0:
                    matD[m, 0, j] = matD[m - 1, 0, j]
                    continue

                Xmax = min(limit_np[m], j)

                min_val = np.inf
                min_x = 0

                for next_should_buy in range(Xmax + 1):
                    val = opti_obj(next_should_buy, m, j, k, price_np, matD)

                    if val < min_val:
                        min_val = val
                        min_x = next_should_buy

                if min_val == np.inf:
                    continue

                matX[m, k, j] = min_x
                matD[m, k, j] = min_val

    matC[item_idx, :, :] = matD[Mmax - 1, 1:, 1:]
    
    for k in range(Kmax + 1):
        for j in range(Jmax + 1):
            rest_k = k
            rest_j = j
            m = Mmax - 1
            while rest_k > 0 and rest_j > 0 and m >= 1:
                next_should_buy = matX[m, rest_k, rest_j]
                buy_plan[m - 1, k, j] = next_should_buy

                rest_k -= next_should_buy > 0
                rest_j -= next_should_buy
                m -= 1

@njit(parallel=True, fastmath=True)
def solve_items(n_item, data_idx_start, data_idx_end, price_np_all, limit_np_all, matC, buy_plan_all):
    for _item_idxn in prange(n_item):
        data_idxn_start = data_idx_start[_item_idxn]
        data_idxn_end = data_idx_end[_item_idxn]
        price_np = np.concatenate((np.array([0],dtype=np.uint64), price_np_all[data_idxn_start:data_idxn_end + 1]))
        limit_np = np.concatenate((np.array([0],dtype=np.uint16), limit_np_all[data_idxn_start:data_idxn_end + 1]))

        solve_one_item(_item_idxn, price_np, limit_np, matC, buy_plan_all[data_idxn_start:data_idxn_end + 1, :, :])

buy_plan_all = np.zeros((Mtotal, Kmax + 1, Jmax + 1), dtype=np.uint16)

price_np_all = data['price'].to_numpy().astype(np.uint64)
limit_np_all = data['limit'].to_numpy().astype(np.uint16)

is_start = data['item_no'] != data['item_no'].shift(1)
data_idx_start = np.where(is_start)[0]
is_end = data['item_no'] != data['item_no'].shift(-1)
data_idx_end = np.where(is_end)[0]

n_item = len(data['itemID'].unique())

solve_items(n_item, data_idx_start, data_idx_end, price_np_all, limit_np_all, matC, buy_plan_all)

np.savez_compressed(os.path.join(root, 'data', 'bestBuy.npz'), matC=matC, buy_plan_all=buy_plan_all)
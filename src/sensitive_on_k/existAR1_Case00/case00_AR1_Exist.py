import random
import numpy as np
import statsmodels.api as sm
from scipy.stats import t
import pandas as pd
from scipy.stats import t
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy.stats import t
from scipy.stats import norm
from scipy.optimize import brentq
import argparse
from tqdm import tqdm
import multiprocessing
from joblib import Parallel, delayed
from plot_hist import calculate_stats,plot_hist
import os
Montnum = 3000

parser = argparse.ArgumentParser(description='Process some integers.')
parser.add_argument('m', type=int, help='An integer to be read')
parser.add_argument('q', type=int, help='An integer to be read')
parser.add_argument('percent', type=float, help='An integer to be read')
parser.add_argument('lag', type=float, help='An integer to be read')
args = parser.parse_args()




def equation(a, alpha, k=1):
    return 1 - (1 - 2 * (1 + a * norm.pdf(a) - norm.cdf(a))) ** k - (alpha)


def solve_for_a(alpha):
    a_low = -10
    a_high = 10
    a = brentq(equation, a_low, a_high, args=(alpha,))
    return a

alpha = args.percent
a = solve_for_a(alpha)
print('a=',a)


random.seed(47)
np.random.seed(47)
ar_param = 0.5  ### depending on your case
ma_param = 0.6  ### depending on your case
N = 2  ### change to t5




countfail = 0
serx = 0
sery = 1
m = args.m
q = args.q
n_samples = q * m + 5
selected_lag_order = int(args.lag)  ### depending on your test



bondtable = np.full(q * m, np.nan, dtype=np.float32)
def bondary_func(m, n, a=2.795):
    part1 = np.sqrt(m)
    part2 = (n - m) / m
    part3 = (n / (n - m)) * (a ** 2 + np.log(n / (n - m)))
    part4 = np.sqrt(part3)
    result = part1 * part2 * part4
    return result


for n in range(m + 1, q * m):
    bondtable[n] = bondary_func(m, n, a)

print('size test, m={}, q={}, a={}'.format(m, q, a))


def AR1generator(size):
    e_t = np.random.normal(size=size)
    f_t = np.zeros(size)
    for t in range(1, size):
        f_t[t] = 0.5 * f_t[t-1] + e_t[t]
    return f_t
## update way
# for _ in tqdm(range(Montnum)):
def process_size(k):

    f_t = AR1generator(size=n_samples)    ### depending on your case
    alphas = np.random.uniform(low=0.1, high=1.0, size=N)
    u_it = np.random.normal(size=(n_samples, N))   ### depending on your case
    correlated_errors = f_t[:, np.newaxis] * alphas[np.newaxis, :] + u_it
    series_list = []

    for i in range(N):
        arma_model = sm.tsa.ArmaProcess(ar=np.r_[1, -ar_param], ma=np.r_[1, ma_param])
        series = arma_model.generate_sample(nsample=n_samples, scale=1,
                                            distrvs=lambda size: correlated_errors[:size[0], i])
        series_list.append(series)
    df = (np.array(series_list, dtype=np.float32).T)
    model_VAR = VAR(df)

    results = model_VAR.fit(selected_lag_order)
    residuals = results.resid

    y = residuals[:m, sery]
    x = residuals[:m, serx]
    x_with_const = sm.add_constant(x)
    model = sm.OLS(y, x_with_const).fit()
    beta_m = model.params[1]
    Dm = model.cov_params()[1][1] * m

    for n in range(m + 1, q * m):
        y = residuals[:n, sery]
        x = residuals[:n, serx]
        x_with_const = sm.add_constant(x)
        model_n = sm.OLS(y, x_with_const).fit()
        beta_n = model_n.params[1]
        Zn = n * (Dm) ** (-1 / 2) * (beta_n - beta_m)
        if (np.abs(Zn) > bondtable[n]):
            return 1
    return 0

size_result = Parallel(n_jobs=multiprocessing.cpu_count() // 2, verbose=10)(delayed(process_size)(k) for k in range(Montnum))
countfail = sum(size_result)

names = os.path.splitext(os.path.basename(__file__))[0]
print('size test, countfail={}, size={}, m={}, q={}, a={}, lag={}'.format(countfail, countfail/Montnum, m, q, a, selected_lag_order))
with open(f'{names}.txt', 'a+') as f:
    f.writelines('size test, countfail={}, size={}, m={}, q={}, a={}, lag={}\n'.format(countfail, countfail/Montnum, m, q, a, selected_lag_order))





countfail = 0
serx = 0
sery = 1
m = args.m
q = args.q
n_samples = q * m + 5
selected_lag_order = int(args.lag)  ### depending on your test

np.random.seed(47)
ar_param = 0.5   ### depending on your case
ma_param = 0.6   ### depending on your case
N = 2
hit = 0




def bondary_func(m, n, a=2.795):
    part1 = np.sqrt(m)
    part2 = (n - m) / m
    part3 = (n / (n - m)) * (a ** 2 + np.log(n / (n - m)))
    part4 = np.sqrt(part3)
    result = part1 * part2 * part4
    return result


bondtable = np.full(q * m, np.nan, dtype=np.float32)
for n in range(m + 1, q * m):
    bondtable[n] = bondary_func(m, n, a)



import gc

# for k in tqdm(range(Montnum)):

def process_power(k):
    f_t1 = AR1generator(int(1.1*m))  ### depending on your case
    alphas1 = np.array([0, 1])
    u_it1 = np.random.normal(size=(int(1.1*m), N))  ### depending on your case
    correlated_errors1 = f_t1[:, np.newaxis] * alphas1[np.newaxis, :] + u_it1

    f_t2 = AR1generator(size=n_samples - int(1.1*m))  ### depending on your case
    alphas2 = np.array([1, 0])
    u_it2 = np.random.normal(size=(n_samples - int(1.1*m), N))  ### depending on your case
    correlated_errors2 = f_t2[:, np.newaxis] * alphas2[np.newaxis, :] + u_it2
    correlated_errors = np.concatenate((correlated_errors1, correlated_errors2), axis=0)
    series_list = []

    for i in range(N):
        arma_model = sm.tsa.ArmaProcess(ar=np.r_[1, -ar_param], ma=np.r_[1, ma_param])
        series = arma_model.generate_sample(nsample=n_samples, scale=1,
                                            distrvs=lambda size: correlated_errors[:size[0], i])
        series_list.append(series)
    df = np.array(series_list, dtype=np.float32).T
    model = VAR(df)
    results = model.fit(selected_lag_order)
    residuals = results.resid

    y = residuals[:m, sery]
    x = residuals[:m, serx]
    x_with_const = sm.add_constant(x)
    model = sm.OLS(y, x_with_const).fit()
    beta_m = model.params[1]
    Dm = model.cov_params()[1][1] * m

    for n in range(m + 1, q * m):
        y = residuals[:n, sery]
        x = residuals[:n, serx]
        x_with_const = sm.add_constant(x)
        model_n = sm.OLS(y, x_with_const).fit()
        beta_n = model_n.params[1]
        Zn = n * (Dm) ** (-1 / 2) * (beta_n - beta_m)
        if (np.abs(Zn) > bondtable[n]):
            return 1, n
    return 0, 0

power_result = Parallel(n_jobs=multiprocessing.cpu_count() // 2, verbose=10)(delayed(process_power)(k) for k in range(Montnum))
countfail = sum([result[0] for result in power_result])
hit = sum([result[1] for result in power_result])



hit_list = np.array([result[1] for result in power_result if result[1]!=0.0])
np.save(f"Hit_{names}_m{m}_q{q}_a{alpha}_lag{selected_lag_order}.npy", hit_list)
q1, median, q3, mean, std, cv, arl = calculate_stats(hit_list, m)
plot_hist(hit_list, m, f'Hit_{names}_m{m}_q{q}_a{alpha}_lag{selected_lag_order}.png')

ssPrint = 'power test, countfail={}, power={}, m={}, q={}, a={}, hit/countfail={}, lag={}, q1={}, median={}, q3={}, mean={}, std={}, cv={}, arl={}\n'.format(countfail, countfail/Montnum, m, q, a, hit/countfail, selected_lag_order, q1, median, q3, mean, std, cv, arl)
print(ssPrint)
with open(f'{names}.txt', 'a+') as f:
    f.writelines(ssPrint)


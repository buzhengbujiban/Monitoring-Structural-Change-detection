
import numpy as np
import matplotlib.pyplot as plt

# 假设hit数组已经生成并存储在变量hit中
# 这里我们随机生成一个长度为3000的数组作为示例
np.random.seed(0)
hit = np.random.exponential(scale=1.5, size=3000)*10 + 107
m = 107

# 计算统计量
def calculate_stats(data, m):
    q1 = np.percentile(data, 25)
    median = np.nanmedian(data)
    q3 = np.percentile(data, 75)
    mean = np.nanmean(data)
    std = np.nanstd(data)
    cv = std / mean if mean != 0 else 0
    arl = mean - 1.1*m
    return q1, median, q3, mean, std, cv, arl




def plot_hist(hit, m, save_name):
    # 生成直方图
    plt.figure(figsize=(10, 6))
    plt.hist(hit, bins=50, color='green', alpha=0.5, label='Original Hit Distribution')
    plt.hist(hit - 1.1*m, bins=50, color='blue', alpha=0.5, label='Hit - 1.1m Distribution')
    plt.axvline(x=1.1*m, color='red', linestyle='--', label='Breakpoint at 1.1m')
    plt.title('Distribution of Hit Times')
    plt.xlabel('Hit Time')
    plt.ylabel('Frequency')
    plt.legend()
    plt.savefig(save_name)
    # plt.show()


if __name__=='__main__':
    # 计算统计量和ARL
    q1, median, q3, mean, std, cv, arl = calculate_stats(hit, m)
    # 打印结果
    print(f"1st Q: {q1}, Median: {median}, 3rd Q: {q3}, Mean: {mean}, Std: {std}, CV: {cv}, ARL: {arl}")
    plot_hist(hit, m)
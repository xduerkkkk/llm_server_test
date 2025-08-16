import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. 读取数据
df = pd.read_csv("benchmark_results.csv")

# 2. 绘制延迟对比图 (例如，对比单双卡FP16的延迟)
df_latency = df[df['benchmark_mode'] == 'latency'].dropna(subset=['latency_avg_s'])
sns.barplot(data=df_latency, x='tp_size', y='latency_avg_s', hue='quantization')
plt.title("Latency Comparison")
plt.xlabel("Tensor Parallel Size (Num of GPUs)")
plt.ylabel("Average Latency (seconds)")
plt.savefig("latency_comparison.png")
plt.show()

# 3. 绘制吞吐量对比图 (例如，对比FP16和AWQ在单卡下的吞吐曲线)
df_throughput = df[df['benchmark_mode'] == 'throughput'].dropna(subset=['throughput_tokens_per_s'])
df_throughput_single_card = df_throughput[df_throughput['tp_size'] == 1]
sns.lineplot(data=df_throughput_single_card, x='concurrency', y='throughput_tokens_per_s', hue='quantization')
plt.title("Throughput vs. Concurrency (Single GPU)")
plt.xlabel("Concurrency Level")
plt.ylabel("Throughput (tokens/sec)")
plt.savefig("throughput_comparison.png")
plt.show()
#!/bin/bash

# 定义基础模型和量化模型路径
FP16_MODEL="../Qwen2-7B-Instruct"
AWQ_MODEL="../Qwen-7B-Instruct-AWQ"

# 定义输出结果的文件
RESULTS_FILE="vllm_results.csv"

# 运行所有实验，并将标准输出重定向到结果文件
# > 会创建并覆盖文件， >> 会追加到文件末尾
python -c "print('benchmark_mode,model,quantization,tp_size,kv_cache,concurrency,latency_avg_s,throughput_tokens_per_s')"> $RESULTS_FILE 

#echo "--- 开始vLLM FP16基准测试 ---" 1>&2
# # 延迟测试
# python vllm_test.py --model $FP16_MODEL --benchmark-mode latency --tensor-parallel-size 1 >> $RESULTS_FILE
# python vllm_test.py --model $FP16_MODEL --benchmark-mode latency --tensor-parallel-size 2 >> $RESULTS_FILE
# 吞吐量测试
# for concurrency in 4 8 16 32; do
#     python vllm_test.py --model $FP16_MODEL --benchmark-mode throughput --concurrency $concurrency --tensor-parallel-size 1 >> $RESULTS_FILE
#     python vllm_test.py --model $FP16_MODEL --benchmark-mode throughput --concurrency $concurrency --tensor-parallel-size 2 >> $RESULTS_FILE
# done

echo "--- 开始vLLM AWQ量化测试 ---" 1>&2
python vllm_test.py --model $AWQ_MODEL --benchmark-mode latency --tensor-parallel-size 1 >> $RESULTS_FILE
#python vllm_test.py --model $AWQ_MODEL --benchmark-mode latency --tensor-parallel-size 2 >> $RESULTS_FILE
# 吞吐量测试
for concurrency in 4 8 16 32; do
    python vllm_test.py --model $AWQ_MODEL --benchmark-mode throughput --concurrency $concurrency --tensor-parallel-size 1 >> $RESULTS_FILE
    #python vllm_test.py --model $AWQ_MODEL --benchmark-mode throughput --concurrency $concurrency --tensor-parallel-size 2 >> $RESULTS_FILE
done

# echo "--- 开始vLLM INT8 KV Cache测试 ---" 1>&2
# # ... 仿照上面，写开启 --kv-cache-dtype int8 的测试命令 ...
# # 延迟测试
# python vllm_test.py --model $FP16_MODEL --kv-cache-dtype int8 --benchmark-mode latency --tensor-parallel-size 1 >> $RESULTS_FILE
# #python vllm_test.py --model $FP16_MODEL --kv-cache-dtype int8 --benchmark-mode latency --tensor-parallel-size 2 >> $RESULTS_FILE
# # 吞吐量测试
# for concurrency in 4 8 16 32; do
#     python vllm_test.py --model $FP16_MODEL --kv-cache-dtype int8 --benchmark-mode throughput --concurrency $concurrency --tensor-parallel-size 1 >> $RESULTS_FILE
#     #python vllm_test.py --model $FP16_MODEL --kv-cache-dtype int8 --benchmark-mode throughput --concurrency $concurrency --tensor-parallel-size 2 >> $RESULTS_FILE
# done
echo "所有vLLM实验完成！结果保存在 $RESULTS_FILE" 1>&2
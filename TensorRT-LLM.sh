#!/bin/bash

# ==============================================================================
#                      TensorRT-LLM 性能测试总指挥脚本
# ==============================================================================

# --- 1. 配置区 (请根据你的实际路径进行修改) ---
echo "--- Step 1: 加载配置 ---" 1>&2
TOKENIZER_DIR="/workspace/Qwen2-7B-Instruct"
ENGINE_BASE_DIR="/workspace/engines"
RESULTS_FILE="/workspace/trt_results.csv" # 结果将保存在你挂载的云盘目录中

# --- 2. 初始化CSV结果文件 ---
# 这一步确保我们有一个干净的文件，并写入了正确的表头
echo "--- Step 2: 初始化结果文件 ${RESULTS_FILE} ---" 1>&2
python -c "print('benchmark_mode,model_name,precision,tp_size,pp_size,concurrency,latency_avg_s,throughput_tokens_per_s')" > $RESULTS_FILE

# ==============================================================================
#                      ↓↓↓ 实验区 ↓↓↓
# ==============================================================================

# --- 实验A: FP16 基准性能测试 (最全面的测试) ---
echo "--- 实验A: 开始FP16基准性能测试 ---" 1>&2

# A.1: 延迟测试 (Latency)
echo "    -> A.1: 测试 FP16 延迟..." 1>&2
# 单卡 (TP=1, PP=1)
python my_scripts/benchmark_trt.py --engine_dir $ENGINE_BASE_DIR/fp16_tp1 --tokenizer_dir $TOKENIZER_DIR --benchmark_mode latency --model_name Qwen2-7B --precision FP16 --tp_size 1 --pp_size 1 >> $RESULTS_FILE
# 张量并行 (TP=2, PP=1)
python my_scripts/benchmark_trt.py --engine_dir $ENGINE_BASE_DIR/fp16_tp2 --tokenizer_dir $TOKENIZER_DIR --benchmark_mode latency --model_name Qwen2-7B --precision FP16 --tp_size 2 --pp_size 1 >> $RESULTS_FILE
# 流水线并行 (TP=1, PP=2)
python my_scripts/benchmark_trt.py --engine_dir $ENGINE_BASE_DIR/fp16_pp2 --tokenizer_dir $TOKENIZER_DIR --benchmark_mode latency --model_name Qwen2-7B --precision FP16 --tp_size 1 --pp_size 2 >> $RESULTS_FILE

# A.2: 吞吐量测试 (Throughput)
echo "    -> A.2: 测试 FP16 吞吐量..." 1>&2
for concurrency in 1 2 4 8; do
    echo "        -> 并发量: $concurrency" 1>&2
    # 单卡 (TP=1, PP=1)
    python my_scripts/benchmark_trt.py --engine_dir $ENGINE_BASE_DIR/fp16_tp1 --tokenizer_dir $TOKENIZER_DIR --benchmark_mode throughput --concurrency $concurrency --model_name Qwen2-7B --precision FP16 --tp_size 1 --pp_size 1 >> $RESULTS_FILE
    # 张量并行 (TP=2, PP=1)
    python my_scripts/benchmark_trt.py --engine_dir $ENGINE_BASE_DIR/fp16_tp2 --tokenizer_dir $TOKENIZER_DIR --benchmark_mode throughput --concurrency $concurrency --model_name Qwen2-7B --precision FP16 --tp_size 2 --pp_size 1 >> $RESULTS_FILE
    # 流水线并行 (TP=1, PP=2)
    python my_scripts/benchmark_trt.py --engine_dir $ENGINE_BASE_DIR/fp16_pp2 --tokenizer_dir $TOKENIZER_DIR --benchmark_mode throughput --concurrency $concurrency --model_name Qwen2-7B --precision FP16 --tp_size 1 --pp_size 2 >> $RESULTS_FILE
done

# --- 实验B: INT4 GPTQ 量化性能测试 ---
echo "--- 实验B: 开始 INT4 GPTQ 量化性能测试 (对比基准: TP=1) ---" 1>&2

# B.1: 延迟测试
echo "    -> B.1: 测试 INT4 GPTQ 延迟..." 1>&2
python my_scripts/benchmark_trt.py --engine_dir $ENGINE_BASE_DIR/int4_gptq_tp1 --tokenizer_dir $TOKENIZER_DIR --benchmark_mode latency --model_name Qwen2-7B --precision INT4_GPTQ --tp_size 1 --pp_size 1 >> $RESULTS_FILE
# B.2: 吞吐量测试
echo "    -> B.2: 测试 INT4 GPTQ 吞吐量..." 1>&2
for concurrency in 1 2 4 8; do
    echo "        -> 并发量: $concurrency" 1>&2
    python my_scripts/benchmark_trt.py --engine_dir $ENGINE_BASE_DIR/int4_gptq_tp1 --tokenizer_dir $TOKENIZER_DIR --benchmark_mode throughput --concurrency $concurrency --model_name Qwen2-7B --precision INT4_GPTQ --tp_size 1 --pp_size 1 >> $RESULTS_FILE
done

# --- 实验C: INT8 SmoothQuant 量化性能测试 ---
echo "--- 实验C: 开始 INT8 SmoothQuant 量化性能测试 (对比基准: TP=1) ---" 1>&2

# C.1: 延迟测试
echo "    -> C.1: 测试 INT8 SQ 延迟..." 1>&2
python my_scripts/benchmark_trt.py --engine_dir $ENGINE_BASE_DIR/int8_sq_tp1 --tokenizer_dir $TOKENIZER_DIR --benchmark_mode latency --model_name Qwen2-7B --precision INT8_SmoothQuant --tp_size 1 --pp_size 1 >> $RESULTS_FILE
# C.2: 吞吐量测试
echo "    -> C.2: 测试 INT8 SQ 吞吐量..." 1>&2
for concurrency in 1 2 4 8; do
    echo "        -> 并发量: $concurrency" 1>&2
    python my_scripts/benchmark_trt.py --engine_dir $ENGINE_BASE_DIR/int8_sq_tp1 --tokenizer_dir $TOKENIZER_DIR --benchmark_mode throughput --concurrency $concurrency --model_name Qwen2-7B --precision INT8_SmoothQuant --tp_size 1 --pp_size 1 >> $RESULTS_FILE
done

# ==============================================================================
echo "--- 所有TensorRT-LLM实验完成！结果保存在 ${RESULTS_FILE} ---" 1>&2 
import time
import sys
import csv
import numpy as np
import asyncio
from transformers import AutoTokenizer 
from concurrent.futures import ThreadPoolExecutor
import tensorrt_llm
from tensorrt_llm.runtime import GenerationSession, SamplingConfig
import argparse
def main():
    # 1. 这是我们的总指挥部
    # 2. 负责解析命令行参数
    args = parse_arguments()
    print("benchmark_mode,model_name,precision,tp_size,pp_size,concurrency,latency_avg_s,throughput_tokens_per_s")
    # 3. 根据参数，决定是去测延迟还是测吞吐
    if args.benchmark_mode == 'latency':
        run_latency_benchmark(args)
    elif args.benchmark_mode == 'throughput':
        asyncio.run(run_throughput_benchmark(args))
    else:
        print("无效的模式，请选择 'latency' 或 'throughput'", file=sys.stderr)

def parse_arguments():
    parser = argparse.ArgumentParser(description='TensorRT-LLM 性能基准测试脚本')

    # --- 核心参数 ---
    parser.add_argument("--engine_dir", type=str, required=True, help="编译好的TensorRT-LLM引擎路径")
    parser.add_argument("--tokenizer_dir", type=str, required=True, help="Tokenizer的路径")
    parser.add_argument("--benchmark_mode", type=str, default="latency", choices=['latency', 'throughput'], help="测试模式")
    parser.add_argument("--concurrency", type=int, default=8, help="并发请求数 (仅用于吞吐量测试)")

    # --- 用于报告的元数据参数 ---
    parser.add_argument("--model_name", type=str, default="Qwen2-7B", help="用于报告的模型名称")
    parser.add_argument("--precision", type=str, default="FP16", help="用于报告的引擎精度 (例如: FP16, INT4_GPTQ)")
    parser.add_argument("--tp_size", type=int, default=1, help="用于报告的张量并行大小")
    parser.add_argument("--pp_size", type=int, default=1, help="用于报告的流水线并行大小") # 新增
    
    return parser.parse_args()




def run_latency_benchmark(args):
    '''
    延迟测试
    '''
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, trust_remote_code=True)
    session = GenerationSession.from_engine_dir(args.engine_dir)

    sampling_config = SamplingConfig(end_id=tokenizer.eos_token_id, pad_id=tokenizer.pad_token_id)
    prompt= 'Tell me a joke about a programmer'
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to("cuda")
    latencies=[]
    print('先预热一次',file=sys.stderr)
    session.generate(
    input_ids,
    sampling_config=sampling_config,
    max_new_tokens=200
    )

    print('预热完毕，开始测试',file=sys.stderr)
    for _ in range(10):
        start_time = time.perf_counter()
        session.generate(
        input_ids,
        sampling_config=sampling_config,
        max_new_tokens=200
        )
        end_time = time.perf_counter()
        latencies.append(end_time-start_time)

    avg_latency = np.mean(latencies)
    print(f"配置: 模型={args.model}, 量化={args.quantization}, TP={args.tensor_parallel_size}, KV Cache={args.kv_cache_dtype}",file=sys.stderr)
    print(f"平均单条推理延迟: {avg_latency:.4f} 秒",file=sys.stderr)
    print(f"latency,{args.model_name},{args.precision},{args.tp_size},{args.pp_size},1,{avg_latency:.4f},N/A")

prompts_dataset = [f"Tell me joke number {i}" for i in range(128)]

def run_throughput_benchmark(args):
    print("--- 开始吞-   吐量测试 ---")
    
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, trust_remote_code=True)
    session = GenerationSession.from_engine_dir(args.engine_dir)

    sampling_config = SamplingConfig(end_id=tokenizer.eos_token_id, pad_id=tokenizer.pad_token_id)

    # 1. 定义一个函数，代表单个请求的处理逻辑
    def generate_task(request_id):
        prompt = prompts_dataset[request_id]
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to("cuda")
        
        output_ids = session.generate(
            input_ids,
            sampling_config=sampling_config,
            max_new_tokens=200
        )
        
        # 为了计算吞吐，我们需要返回token数
        input_tokens = len(input_ids[0])
        # 注意：TRT-LLM的输出包含了输入，所以要减掉
        output_tokens = len(output_ids[0][0]) - input_tokens
        return input_tokens, output_tokens

    # 2. 使用线程池来并发执行
    print(f"正在发送 {args.concurrency} 个并发请求...",file=sys.stderr)
    start_time = time.perf_counter()

    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        # submit会立刻返回一个future对象，代表一个“未来的结果”
        futures = [executor.submit(generate_task, i) for i in range(args.concurrency)]
        
        # 等待所有future完成，并获取结果
        results = [future.result() for future in futures]

    end_time = time.perf_counter()

    # 3. 计算吞吐率
    total_time = end_time - start_time
    total_input_tokens = sum(r[0] for r in results)
    total_output_tokens = sum(r[1] for r in results)
    total_tokens = total_input_tokens + total_output_tokens
    throughput = total_tokens / total_time
    
    print(f"\n--- 吞吐量测试结果 ---",file=sys.stderr)
    print(f"配置: 模型={args.model_name}, 精度={args.precision}, TP={args.tp_size}, 并发量={args.concurrency}",file=sys.stderr)
    print(f"总耗时: {total_time:.4f} 秒",file=sys.stderr)
    print(f"总处理Token数 (输入+输出): {total_tokens}",file=sys.stderr)
    print(f"吞吐率: {throughput:.4f} tokens/秒",file=sys.stderr)
    
    print(f"throughput,{args.model_name},{args.precision},{args.tp_size},{args.pp_size},{args.concurrency},N/A,{throughput:.4f}")
        


if __name__ == "__main__":


    main()

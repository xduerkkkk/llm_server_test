import time
import logging
import sys
import csv
import numpy as np
import asyncio
from vllm import LLM,SamplingParams
from vllm import AsyncLLMEngine
from vllm.engine.arg_utils import AsyncEngineArgs
import argparse

logging.getLogger("vllm").setLevel(logging.WARNING)

def main():
    # 1. 这是我们的总指挥部
    # 2. 负责解析命令行参数
    args = parse_arguments()

    # 3. 根据参数，决定是去测延迟还是测吞吐
    if args.benchmark_mode == 'latency':
        run_latency_benchmark(args)
    elif args.benchmark_mode == 'throughput':
        asyncio.run(run_throughput_benchmark(args))
    else:
        print("无效的模式，请选择 'latency' 或 'throughput'")

def parse_arguments():
    # 定义和解析所有命令行参数,返回的东西就当作args
    
    parser = argparse.ArgumentParser(description='vLLM性能基准测试脚本')
    parser.add_argument("--model", type=str, required=True, help="要加载的模型路径或名称")
    parser.add_argument("--quantization", type=str, default=None, help="量化方法 (例如: awq)")
    parser.add_argument("--tensor-parallel-size", type=int, default=1, help="张量并行的GPU数量")
    parser.add_argument("--kv-cache-dtype", type=str, default="auto", help="KV Cache的数据类型 (例如: int8, fp8)")
    parser.add_argument("--benchmark-mode", type=str, default="latency", choices=['latency', 'throughput'], help="测试模式")
    parser.add_argument("--concurrency", type=int, default=16, help="并发请求数 (仅用于吞吐量测试)")
    return parser.parse_args()

def run_latency_benchmark(args):
    '''
    延迟测试
    '''
    llm = LLM(
        model = args.model,
        quantization=args.quantization if args.quantization and args.quantization.lower()!='None' else None,
        tensor_parallel_size=args.tensor_parallel_size,
        kv_cache_dtype=args.kv_cache_dtype,
        trust_remote_code=True,
        gpu_memory_utilization=0.9
    )
    sampling_params = SamplingParams(temperature=0.7, top_p=0.95,max_tokens=200)
    prompt= 'Tell me a joke about a programmer'

    latencies=[]
   # 所有“悄悄话”都应该发往stderr
    print('先预热一次', file=sys.stderr) 
    llm.generate(prompt,sampling_params)

    print('预热完毕，开始测试', file=sys.stderr)
    for _ in range(10):
        start_time = time.perf_counter()
        outputs = llm.generate(prompt,sampling_params,use_tqdm=True)
        end_time = time.perf_counter()
        latencies.append(end_time-start_time)

    avg_latency = np.mean(latencies)
    print(f"配置: 模型={args.model}, 量化={args.quantization}, TP={args.tensor_parallel_size}, KV Cache={args.kv_cache_dtype}",file=sys.stderr)
    print(f"平均单条推理延迟: {avg_latency:.4f} 秒",file=sys.stderr)
    quant_str = args.quantization if args.quantization else 'None'
    print(f"latency,{args.model},{quant_str},{args.tensor_parallel_size},{args.kv_cache_dtype},1,{avg_latency:.4f},N/A")



prompts_dataset = [f"Tell me joke number {i}" for i in range(128)]

async def run_throughput_benchmark(args):
    engine_args = AsyncEngineArgs(
        model=args.model,
        quantization=args.quantization if args.quantization and args.quantization.lower() != 'none' else None,
        tensor_parallel_size=args.tensor_parallel_size,
        kv_cache_dtype=args.kv_cache_dtype,
        trust_remote_code=True,
        gpu_memory_utilization=0.9 # 在AutoDL上可以调高到0.9
    )
    llm = AsyncLLMEngine.from_engine_args(engine_args)
    
    sampling_params = SamplingParams(temperature=0.7, top_p=0.95,max_tokens=200)

    async def get_final_output(generator):
        final_output = None
        async for out in generator:
            final_output = out  # 最后一个是最完整的
        return final_output  # ← 注意这里不再是 list

     # 2. 准备所有并发任务
    tasks = []
    for i in range(args.concurrency):
        prompt = prompts_dataset[i]
        tasks.append(
            get_final_output(llm.generate(prompt, sampling_params,request_id=f'req-{i}'))
        )
    
    print(f'现在要处理{args.concurrency}个并发请求', file=sys.stderr)
    

    start_time = time.perf_counter()

    results = await asyncio.gather(*tasks)

    end_time = time.perf_counter()
    total_time = end_time - start_time
    

    total_tokens = 0
    for output in results:
        total_tokens += len(output.outputs[0].token_ids)

    throughput = total_tokens / total_time

    quant_str = args.quantization if args.quantization else 'None'
    print(f"\n--- 吞吐量测试结果 ---", file=sys.stderr)
    print(f"配置: 模型={args.model}, 量化={quant_str}, TP={args.tensor_parallel_size}, KV Cache={args.kv_cache_dtype}, 并发量={args.concurrency}", file=sys.stderr)
    print(f"总耗时: {total_time:.4f} 秒", file=sys.stderr)
    print(f"总处理Token数 (输入+输出): {total_tokens}", file=sys.stderr)
    print(f"吞吐率: {throughput:.4f} tokens/秒", file=sys.stderr)
    
    # 新增：打印CSV格式的结果行
    
    # 注意延迟部分用'N/A'占位
    print(f"throughput,{args.model},{quant_str},{args.tensor_parallel_size},{args.kv_cache_dtype},{args.concurrency},N/A,{throughput:.4f}")

        

# 这使得我们的代码像一个组织良好的公司，各部门权责分明
if __name__ == "__main__":
    main()



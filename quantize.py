from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer
model_path = 'Qwen/Qwen2-7B-Instruct'
quant_path = 'Qwen/Qwen2-7B-Instruct-AWQ-4bit' # 量化后新模型的保存路径

# 1. 定义你的量化配置，这里你可以完全控制！
quant_config = { 
    "zero_point": True, 
    "q_group_size": 128, 
    "w_bit": 4,  # 在这里指定4位！
    "version": "GEMM" 
}

# 2. 加载模型
model = AutoAWQForCausalLM.from_pretrained(model_path, trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# 3. 执行量化
model.quantize(tokenizer, quant_config=quant_config)

# 4. 保存量化好的模型文件，vLLM之后会加载这个
model.save_quantized(quant_path)
tokenizer.save_pretrained(quant_path)
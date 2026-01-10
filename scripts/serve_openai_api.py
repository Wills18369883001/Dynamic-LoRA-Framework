import argparse
import json
import os
import sys

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import time
import torch
import warnings
import uvicorn

from threading import Thread
from queue import Queue
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, load_lora
from model.domain_classifier import DomainClassifier
from model.lora_manager import LoraManager

warnings.filterwarnings('ignore')

app = FastAPI()

# 全局模型与工具，在进程内复用
model = None
tokenizer = None
lora_manager = None
domain_classifier = None


def init_model(args):
    global lora_manager, domain_classifier

    tokenizer_local = AutoTokenizer.from_pretrained(args.load_from)
    if 'model' in args.load_from:
        moe_suffix = '_moe' if args.use_moe else ''
        ckp = f'../{args.save_dir}/{args.weight}_{args.hidden_size}{moe_suffix}.pth'
        base_model = MiniMindForCausalLM(MiniMindConfig(
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_hidden_layers,
            max_seq_len=args.max_seq_len,
            use_moe=bool(args.use_moe),
            inference_rope_scaling=args.inference_rope_scaling
        ))
        base_model.load_state_dict(torch.load(ckp, map_location=device), strict=True)

        # 初始化 LoRA 管理器：预挂载 LoRA 结构，并根据领域动态切换权重
        lora_base_dir = os.path.join('..', args.save_dir, 'lora')
        lora_manager = LoraManager(
            model=base_model,
            base_dir=lora_base_dir,
            hidden_size=args.hidden_size,
            default_domain='general',
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)

    # 初始化领域分类器（fastText + 规则兜底）
    classifier_model_path = os.path.join('..', 'out', 'classifier', 'domain_classifier.bin')
    classifier_train_path = os.path.join('..', 'dataset', 'classifier_training.txt')
    domain_classifier = DomainClassifier(
        model_path=classifier_model_path,
        train_data_path=classifier_train_path,
    )

    print(f'MiniMind模型参数量: {sum(p.numel() for p in base_model.parameters()) / 1e6:.2f} M(illion)')
    return base_model.eval().to(device), tokenizer_local


class ChatRequest(BaseModel):
    model: str
    messages: list
    temperature: float = 0.7
    top_p: float = 0.92
    max_tokens: int = 8192
    stream: bool = False
    tools: list = []
    mode: str = "dynamic"  # "base" 表示不使用LoRA，只使用基座模型；"dynamic" 表示根据领域自动切换LoRA


class CustomStreamer(TextStreamer):
    def __init__(self, tokenizer, queue):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.queue = queue
        self.tokenizer = tokenizer

    def on_finalized_text(self, text: str, stream_end: bool = False):
        self.queue.put(text)
        if stream_end:
            self.queue.put(None)


def _extract_last_user_content(messages):
    # 从消息列表中提取最后一条 user 文本，用于领域分类
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            content = m.get("content")
            if isinstance(content, str):
                return content
    return ""


def generate_stream_response(messages, temperature, top_p, max_tokens, mode="dynamic"):
    try:
        domain = "general"
        # 根据 mode 参数决定是否使用 LoRA
        if mode == "base":
            # Base 模式：不使用 LoRA，保持 general 领域
            domain = "general"
            if lora_manager is not None:
                lora_manager.switch_lora("general")  # 切换到 general，不使用领域特定 LoRA
        else:
            # Dynamic 模式：根据用户 query 选择合适的 LoRA
            if domain_classifier is not None and lora_manager is not None:
                user_text = _extract_last_user_content(messages)
                domain = domain_classifier.predict(user_text)
                lora_manager.switch_lora(domain)
        
        yield json.dumps({
            "domain": domain, 
            "choices": [{"delta": {"role": "assistant"}, "index": 0}]
        }, ensure_ascii=False)    
        new_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)[-max_tokens:]
        inputs = tokenizer(new_prompt, return_tensors="pt", truncation=True).to(device)

        queue = Queue()
        streamer = CustomStreamer(tokenizer, queue)

        def _generate():
            model.generate(
                inputs.input_ids,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                attention_mask=inputs.attention_mask,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                streamer=streamer
            )

        Thread(target=_generate).start()

        while True:
            text = queue.get()
            if text is None:
                yield json.dumps({
                    "choices": [{
                        "delta": {},
                        "finish_reason": "stop"
                    }]
                }, ensure_ascii=False)
                break

            yield json.dumps({
                "choices": [{"delta": {"content": text}}]
            }, ensure_ascii=False)

    except Exception as e:
        yield json.dumps({"error": str(e)})


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    try:
        if request.stream:
            return StreamingResponse(
                (f"data: {chunk}\n\n" for chunk in generate_stream_response(
                    messages=request.messages,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    max_tokens=request.max_tokens,
                    mode=request.mode
                )),
                media_type="text/event-stream"
            )
        else:
            domain = "general"  # 默认值
            # 根据 mode 参数决定是否使用 LoRA
            if request.mode == "base":
                # Base 模式：不使用 LoRA，保持 general 领域
                domain = "general"
                if lora_manager is not None:
                    lora_manager.switch_lora("general")  # 切换到 general，不使用领域特定 LoRA
            else:
                # Dynamic 模式：根据 query 切换 LoRA，再生成
                if domain_classifier is not None and lora_manager is not None:
                    user_text = _extract_last_user_content(request.messages)
                    domain = domain_classifier.predict(user_text)
                    lora_manager.switch_lora(domain)

            new_prompt = tokenizer.apply_chat_template(
                request.messages,
                tokenize=False,
                add_generation_prompt=True
            )[-request.max_tokens:]
            inputs = tokenizer(new_prompt, return_tensors="pt", truncation=True).to(device)
            with torch.no_grad():
                generated_ids = model.generate(
                    inputs["input_ids"],
                    max_length=inputs["input_ids"].shape[1] + request.max_tokens,
                    do_sample=True,
                    attention_mask=inputs["attention_mask"],
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    top_p=request.top_p,
                    temperature=request.temperature
                )
                answer = tokenizer.decode(generated_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            return {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "minimind",
                "domain": domain,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": answer},
                        "finish_reason": "stop"
                    }
                ]
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Server for MiniMind")
    parser.add_argument('--load_from', default='../model', type=str, help="模型加载路径（model=原生torch权重，其他路径=transformers格式）")
    parser.add_argument('--save_dir', default='out', type=str, help="模型权重目录")
    parser.add_argument('--weight', default='full_sft', type=str, help="权重名称前缀（pretrain, full_sft, dpo, reason, ppo_actor, grpo, spo）")
    parser.add_argument('--lora_weight', default='None', type=str, help="LoRA权重名称（None表示不使用，可选：lora_identity, lora_medical）")
    parser.add_argument('--hidden_size', default=512, type=int, help="隐藏层维度（512=Small-26M, 640=MoE-145M, 768=Base-104M）")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量（Small/MoE=8, Base=16）")
    parser.add_argument('--max_seq_len', default=8192, type=int, help="最大序列长度")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument('--inference_rope_scaling', default=False, action='store_true', help="启用RoPE位置编码外推（4倍，仅解决位置编码问题）")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help="运行设备")
    args = parser.parse_args()
    device = args.device
    model, tokenizer = init_model(args)
    uvicorn.run(app, host="0.0.0.0", port=8998)

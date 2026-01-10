# MiniMind LoRA 微调与动态切换指南

本文档介绍 MiniMind 项目中 LoRA（Low-Rank Adaptation）微调的数据配比方法和动态 LoRA 切换实现。

## 📋 目录

- [资源链接](#资源链接)
- [LoRA 数据配比](#lora-数据配比)
- [动态 LoRA 切换](#动态-lora-切换)
- [使用示例](#使用示例)
- [常见问题](#常见问题)

---

## 🔗 资源链接

### 数据集

- **MiniMind 数据集**：[minimind_dataset](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files)
  - 包含预训练、SFT、RLHF 等各阶段训练数据
  - 通用对话数据集，可用于 LoRA 训练的数据配比
  - 格式：`conversations` 格式，包含多轮对话

### 模型权重

- **MiniMind2-PyTorch 模型权重**：[MiniMind2-PyTorch](https://www.modelscope.cn/models/gongjy/MiniMind2-PyTorch/files)
  - 包含预训练、SFT、RLHF 等各阶段权重
  - 支持不同模型规模（Small-26M、Base-104M、MoE-145M）

---

## 🔄 LoRA 数据配比

### 为什么需要数据配比？

在垂直领域微调时，如果只使用领域特定数据，模型可能会：

- **过拟合**：过度适应领域数据，失去通用能力
- **灾难性遗忘**：忘记基础模型的通用知识

通过混合通用数据和领域数据，可以在保持通用能力的同时增强领域专业性。

### 数据配比策略

**推荐比例：领域数据 : 通用数据 = 8 : 2**

- **领域数据**：全部使用（如 `lora_medical.jsonl` 的 25276 条）
- **通用数据**：按比例采样（如从 `sft_512.jsonl` 中采样 20%）

**通用数据来源**：

- 可使用MiniMind中的 `sft_512.jsonl`（已清洗的数据集）
- [MiniMind 数据集](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files) 

### 数据配比实现

使用 `dataset.ipynb` 中的代码进行数据混合：

```python
# 配置参数
MEDICAL_RATIO = 8  # 领域数据比例
GENERAL_RATIO = 2   # 通用数据比例

# 总数据量 = 领域数据总数（固定）
target_total = len(medical_samples)  # 例如：25276

# 计算采样数量
medical_count = int(target_total * 0.8)  # 从领域数据中采样 80%
general_count = int(target_total * 0.2)   # 从通用数据中采样 20%

# 随机采样并混合
medical_selected = random.sample(medical_samples, medical_count)
general_selected = random.sample(general_samples, general_count)
mixed_samples = medical_selected + general_selected
random.shuffle(mixed_samples)  # 打乱顺序
```

### 数据格式要求

所有数据集必须使用 `conversations` 格式：

```json
{
  "conversations": [
    {"role": "user", "content": "问题内容"},
    {"role": "assistant", "content": "回答内容"}
  ]
}
```

### 训练混合数据集

```bash
python trainer/train_lora.py \
    --lora_name lora_medical_mixed \
    --data_path dataset/lora_medical_mixed.jsonl \
    --from_weight full_sft \
    --hidden_size 512 \
    --num_hidden_layers 8
```

---

## 🔀 动态 LoRA 切换

### 架构概述

动态 LoRA 切换系统包含三个核心组件：

1. **LoraManager**：管理多个 LoRA 权重的加载和切换
2. **DomainClassifier**：根据用户输入自动识别领域
3. **API 服务**：提供 OpenAI 兼容接口，支持 `mode` 参数

### 工作流程

```
用户请求 
  ↓
DomainClassifier 预测领域 (medical/law/general)
  ↓
LoraManager 切换到对应 LoRA 权重
  ↓
模型生成回答
```

### 核心组件

#### 1. LoraManager (`model/lora_manager.py`)

负责在运行时动态切换不同的 LoRA 权重：

```python
from model.lora_manager import LoraManager

# 初始化 LoRA 管理器
lora_manager = LoraManager(
    model=base_model,
    base_dir='out/lora',
    hidden_size=512,
    default_domain='general'
)

# 切换到医疗领域 LoRA
lora_manager.switch_lora('medical')  # 加载 lora_medical_512.pth

# 切换到法律领域 LoRA
lora_manager.switch_lora('law')      # 加载 lora_law_512.pth

# 切换回基础模型（不使用 LoRA）
lora_manager.switch_lora('general')  # 清空 LoRA 权重
```

**领域映射配置**：

```python
domain_to_weight = {
    "medical": "lora_medical_512.pth",
    "law": "lora_law_512.pth",
    "general": None  # 无 LoRA，使用基础模型
}
```

#### 2. DomainClassifier (`model/domain_classifier.py`)

使用 fastText 模型 + 规则兜底进行领域分类：

```python
from model.domain_classifier import DomainClassifier

classifier = DomainClassifier(
    model_path='out/classifier/domain_classifier.bin',
    train_data_path='dataset/classifier_training.txt'
)

# 预测领域
domain = classifier.predict("感冒了吃什么药？")  # 返回 "medical"
domain = classifier.predict("起诉离婚的流程")    # 返回 "law"
domain = classifier.predict("你好")              # 返回 "general"
```

**支持的领域**：

- `medical`：医疗领域
- `law`：法律领域
- `code`：代码领域
- `general`：通用领域

#### 3. API 服务 (`scripts/serve_openai_api.py`)

提供 OpenAI 兼容的 API，支持两种模式：

**Base 模式**：只使用基础模型，不使用 LoRA

```python
payload = {
    "model": "minimind",
    "messages": [{"role": "user", "content": "问题"}],
    "mode": "base"  # 不使用 LoRA
}
```

**Dynamic 模式**：根据问题自动切换 LoRA（默认）

```python
payload = {
    "model": "minimind",
    "messages": [{"role": "user", "content": "问题"}],
    "mode": "dynamic"  # 自动切换 LoRA
}
```

### 启动服务

**前提条件**：需要先下载模型权重到 `out/` 目录

模型权重下载地址：[MiniMind2-PyTorch](https://www.modelscope.cn/models/gongjy/MiniMind2-PyTorch/files)

```bash
# 下载模型权重后，启动服务
python scripts/serve_openai_api.py \
    --load_from model \
    --save_dir out \
    --weight full_sft \
    --hidden_size 512 \
    --num_hidden_layers 8
```

服务将在 `http://0.0.0.0:8998` 启动。

---

## 💡 使用示例

### 示例 1：对比 Base 和 Dynamic 模型

使用 `request.ipynb` 中的代码进行对比评估：

```python
from openai import OpenAI

client = OpenAI(api_key="1", base_url="http://localhost:8998/v1")

# Base 模型回答（不使用 LoRA）
base_res = client.chat.completions.create(
    model="minimind",
    messages=[{"role": "user", "content": "感冒了吃什么药？"}],
    mode="base"
)

# Dynamic 模型回答（自动使用医疗 LoRA）
dyn_res = client.chat.completions.create(
    model="minimind",
    messages=[{"role": "user", "content": "感冒了吃什么药？"}],
    mode="dynamic"
)

print("Base:", base_res.choices[0].message.content)
print("Dynamic:", dyn_res.choices[0].message.content)
print("Domain:", dyn_res.domain)  # 显示识别的领域
```

### 示例 2：训练混合数据集

1. **准备混合数据**（使用 `dataset.ipynb`）：
   - 医疗数据：25276 条
   - 通用数据：从 `sft_512.jsonl` 中采样 5055 条（20%）
   - 混合后：30331 条（80%:20%）

2. **训练 LoRA**：

```bash
python trainer/train_lora.py \
    --lora_name lora_medical_mixed \
    --data_path dataset/lora_medical_mixed.jsonl \
    --batch_size 32
```

1. **使用训练好的 LoRA**：

```bash
python scripts/serve_openai_api.py \
    --weight full_sft 
```

服务会自动加载 `out/lora/lora_medical_mixed_512.pth`

---

## ❓ 常见问题

### Q1: 如何调整数据配比？

修改 `dataset.ipynb` 中的比例参数：

```python
MEDICAL_RATIO = 8  # 改为其他值，如 7
GENERAL_RATIO = 2  # 改为其他值，如 3
```

### Q2: 如何添加新的领域 LoRA？

1. 准备领域数据集（`conversations` 格式）
2. 训练 LoRA：

```bash
python trainer/train_lora.py \
    --lora_name lora_finance \
    --data_path dataset/lora_finance.jsonl
```

1. 在 `LoraManager` 中添加映射：

```python
domain_to_weight = {
    "medical": "lora_medical_512.pth",
    "law": "lora_law_512.pth",
    "finance": "lora_finance_512.pth",  # 新增
    "general": None
}
```

### Q3: 动态切换的性能开销？

根据 `request.ipynb` 的测试结果：

- **同领域不切换**：平均 TTFT 13.22 ms
- **领域动态切换**：平均 TTFT 17.48 ms
- **切换开销**：约 4.25 ms

### Q4: 如何强制使用特定 LoRA？

在代码中直接调用：

```python
lora_manager.switch_lora('medical')  # 强制切换到医疗 LoRA
```

### Q5: Base 模式和 Dynamic 模式的区别？

- **Base 模式** (`mode="base"`)：
  - 只使用 `full_sft_512.pth` 基础模型
  - 不使用任何 LoRA 权重
  - 适合通用对话场景

- **Dynamic 模式** (`mode="dynamic"`)：
  - 使用基础模型 + 领域特定 LoRA
  - 根据问题自动选择 LoRA（medical/law）
  - 适合垂直领域专业问答

---

## 📚 相关文件

- **训练脚本**：`trainer/train_lora.py`
- **LoRA 管理器**：`model/lora_manager.py`
- **领域分类器**：`model/domain_classifier.py`
- **API 服务**：`scripts/serve_openai_api.py`
- **数据混合**：`dataset.ipynb`
- **评估脚本**：`request.ipynb`

---

## 🎯 最佳实践

1. **数据配比**：推荐 8:2（领域:通用），可根据效果调整
2. **训练轮数**：领域数据量小时建议 50+ 轮，数据量大时 20-30 轮即可
3. **学习率**：LoRA 训练建议使用 1e-4，比全参数微调稍高
4. **评估方法**：使用 `request.ipynb` 对比 Base 和 Dynamic 模型效果
5. **性能优化**：同领域连续请求时，LoRA 切换开销可忽略

---

## 📝 总结

MiniMind 的 LoRA 系统支持：

- ✅ 灵活的数据配比（保持通用能力 + 增强领域专业性）
- ✅ 运行时动态切换（无需重启服务）
- ✅ 低延迟切换（约 4ms 开销）
- ✅ 多领域支持（可扩展任意领域）

通过合理的数据配比和动态切换机制，可以在单个模型上实现多领域的专业能力。

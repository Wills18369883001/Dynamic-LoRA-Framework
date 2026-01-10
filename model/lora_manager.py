import os
import threading
from typing import Dict, Optional

import torch

from .model_lora import apply_lora, load_lora


class LoraManager:
    """Manage switching between different LoRA adapters on a single base model."""

    def __init__(
        self,
        model,
        base_dir: str,
        hidden_size: int = 512,
        default_domain: str = "general",
        domain_to_weight: Optional[Dict[str, Optional[str]]] = None,
    ) -> None:
        """
        Args:
            model: MiniMind base model instance.
            base_dir: Directory where LoRA weight .pth files are stored.
            hidden_size: Hidden size suffix used in filename.
            default_domain: Initial active domain.
            domain_to_weight: Mapping domain -> filename (or None for no LoRA).
        """
        self.model = model
        self.base_dir = base_dir
        self.hidden_size = hidden_size
        self.lock = threading.Lock()

        # 默认映射：可根据需要扩展
        self.domain_to_weight: Dict[str, Optional[str]] = domain_to_weight or {
            "medical": f"lora_medical_{hidden_size}.pth",
            "law": f"lora_law_{hidden_size}.pth",
            # mixed 版本可按需映射：
            # "medical_mixed": f"lora_medical_mixed_{hidden_size}.pth",
            # "law_mixed": f"lora_law_mixed_{hidden_size}.pth",
            "general": None,  # 无 LoRA，回到基础模型
        }

        # 确保模型已经挂载好 LoRA 结构
        apply_lora(self.model)

        # 当前生效的领域
        self.current_domain: Optional[str] = None
        # 切到默认领域
        self.switch_lora(default_domain)

    def _clear_lora(self) -> None:
        """清空所有 LoRA 权重，使其不对输出产生影响。"""
        with torch.no_grad():
            for _, module in self.model.named_modules():
                if hasattr(module, "lora"):
                    # A 随机初始化，B 置零 => LoRA 分支输出为 0
                    module.lora.A.weight.data.normal_(mean=0.0, std=0.02)
                    module.lora.B.weight.data.zero_()

    def switch_lora(self, domain: str) -> None:
        """Switch active LoRA adapter based on domain label."""
        domain = domain or "general"
        with self.lock:
            if domain == self.current_domain:
                return

            weight_name = self.domain_to_weight.get(domain)

            if weight_name:
                path = os.path.join(self.base_dir, weight_name)
                if os.path.exists(path):
                    load_lora(self.model, path)
                else:
                    # 权重缺失时退回基础模型
                    self._clear_lora()
            else:
                # 无 LoRA，对应基础模型
                self._clear_lora()

            self.current_domain = domain


__all__ = ["LoraManager"]



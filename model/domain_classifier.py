import os
from typing import Optional

try:
    import fasttext  # type: ignore
except Exception:  # pragma: no cover - fasttext is optional at runtime
    fasttext = None  # type: ignore


class DomainClassifier:
    """Tiny wrapper around fastText domain classifier with rule-based fallback.

    Domains:
      - 'medical'
      - 'law'
      - 'general'
    """

    def __init__(
        self,
        model_path: str,
        train_data_path: Optional[str] = None,
    ) -> None:
        self.model_path = model_path
        self.train_data_path = train_data_path
        self.model = None

        # Try to load fastText model if available
        if fasttext is not None and os.path.exists(self.model_path):
            try:
                self.model = fasttext.load_model(self.model_path)  # type: ignore[attr-defined]
            except Exception:
                self.model = None

    def _rule_based_predict(self, text: str) -> str:
        """Very simple keyword-based fallback classifier."""
        t = text.lower()

        medical_keywords = [
            "病", "症", "科室", "医院", "药", "手术", "治疗",
            "诊断", "用药", "血压", "血糖", "糖尿病", "高血压",
        ]
        law_keywords = [
            "合同", "诉讼", "仲裁", "刑法", "民法", "行政法",
            "律师", "法院", "检察院", "判决", "起诉", "违法",
        ]

        # 粗略匹配中文关键字（不做分词，足够用于兜底）
        if any(k in text for k in medical_keywords):
            return "medical"
        if any(k in text for k in law_keywords):
            return "law"
        return "general"

    def predict(self, text: str) -> str:
        """Return domain label for given text."""
        text = (text or "").strip()
        if not text:
            return "general"

        # Prefer fastText model when available
        if self.model is not None and fasttext is not None:
            try:
                labels, _ = self.model.predict(text)  # type: ignore[call-arg]
                if labels:
                    label = labels[0]
                    # fastText labels are like '__label__medical'
                    if label.startswith("__label__"):
                        return label.replace("__label__", "")
                    return label
            except Exception:
                # fall back to rule-based
                pass

        return self._rule_based_predict(text)


__all__ = ["DomainClassifier"]



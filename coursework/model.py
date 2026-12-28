import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "intfloat/multilingual-e5-small"
LABELS = ["Оплата", "Доставка", "Возврат", "Аккаунт"]
PROMPTS = [
    ["Оплата заказа картой, списание денег, чек", "Доставка посылки, курьер, сроки получения",
     "Возврат товара, обмен покупки, брак", "Личный кабинет, вход, регистрация и пароль"],
    ["С карты сняли деньги, как оплатить заказ?", "Где мой заказ и когда его привезут?",
     "Хочу вернуть или заменить товар", "Не могу войти в профиль, забыл пароль"]
]


class Annotator:
    """Compare support messages to two sets of category descriptions."""

    def __init__(self) -> None:
        torch.set_num_threads(4)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModel.from_pretrained(MODEL).eval()
        self.keys = self._encode(["passage: " + s for group in PROMPTS for s in group])

    @torch.inference_mode()
    def _encode(self, texts: list[str]) -> torch.Tensor:
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        hidden = self.model(**batch).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1)
        return torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1))

    def predict(self, text: str, threshold: float = .02) -> dict:
        """Route disagreements and small cosine margins to a human."""
        query = self._encode(["query: " + text])
        scores = (query @ self.keys.T).reshape(2, -1)
        best, check = scores.argmax(1).tolist()
        first, second = scores[0].topk(2).values.tolist()
        gap = first - second
        reason = "Расхождение" if best != check else "Малый отрыв" if gap < threshold else ""
        return dict(label=LABELS[best], check_label=LABELS[check], gap=gap, reason=reason,
                    review=bool(reason), tokens=0)

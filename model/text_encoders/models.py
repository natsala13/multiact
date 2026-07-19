from .factory import load_text_model
from torch import nn, Tensor


class MaskedTextEncoder(nn.Module):
    """Base class for text encoders."""
    def __init__(self, arch, latent_dim=512, cls_only=False, remove_sep_t5=False, device='cuda'):
        super().__init__()
        self.model_type = arch
        self.cls_only = cls_only
        self.remove_sep_t5 = remove_sep_t5
        self.model, self.tokenizer = load_text_model(arch)
        self.model = self.model.to(device)
        self.device = device
        # self.proj = nn.Linear(self.model.config.hidden_size, latent_dim).to(device)

        self.model.eval()
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, text: str | list[str]) -> Tensor:
        if isinstance(text, str):
            text = [text]
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True,
                                add_special_tokens=((not self.remove_sep_t5) or text[:1] == [''])).to(self.device)
        if not self.cls_only and self.model_type == 'distilbert':
            # replace cls with sep token
            inputs.data['input_ids'][:, :1] = self.tokenizer.sep_token_id
        elif self.model_type == 'clip':
            # remove eot token
            raise NotImplementedError

        outputs = self.model(**inputs)
        embeds = outputs.last_hidden_state
        attn_mask = inputs['attention_mask'].to(self.device)
        
        if self.cls_only:
            embeds = embeds[:, :1, :]
            attn_mask = inputs['attention_mask'][:, :1].unsqueeze(-1).to(self.device)
        return embeds, attn_mask.bool()

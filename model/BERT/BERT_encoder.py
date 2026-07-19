import os
from pathlib import Path

import torch.nn as nn


class BERT(nn.Module):
    def __init__(self, modelpath: Path, remove_bert_cls: bool = False):
        super().__init__()

        from transformers import AutoTokenizer, AutoModel
        from transformers import logging
        
        logging.set_verbosity_error()
        # Tokenizer
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        self.tokenizer = AutoTokenizer.from_pretrained(modelpath)
        self.remove_bert_cls = remove_bert_cls
        if remove_bert_cls:
            print("BERT CLS token is omitted.")
        # Text model
        self.text_model = AutoModel.from_pretrained(modelpath)

        self.eval()
        self.text_model.training = False
        for p in self.parameters():
            p.requires_grad = False

    # @staticmethod
    # def _remove_cls_token(tokens):
    #     for key, value in tokens.items():
    #         tokens[key] = value[:, 1:]

    #     return tokens

    def forward(self, texts):
        encoded_inputs = self.tokenizer(texts, return_tensors="pt", padding=True)
        # if self.remove_bert_cls:
        #     encoded_inputs.data['input_ids'] = encoded_inputs.data['input_ids'][:, 1:]
        #     encoded_inputs.data['attention_mask'] = encoded_inputs.data['attention_mask'][:, 1:]
        output = self.text_model(**encoded_inputs.to(self.text_model.device)).last_hidden_state
        mask = encoded_inputs.attention_mask.to(dtype=bool)
        # output = output * mask.unsqueeze(-1)
        return output, mask

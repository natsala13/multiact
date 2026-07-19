from torch import nn
from . import TEXT_ENCODERS


def load_text_model(model_type) -> nn.Module:
    model_path = TEXT_ENCODERS[model_type]['path']

    if model_type == 'clip':
        from transformers import CLIPTokenizer, CLIPTextModel
        model = CLIPTextModel.from_pretrained(model_path)
        tokenizer = CLIPTokenizer.from_pretrained(model_path, use_fast=True)
    elif model_type.startswith('t5'):
        if 'efficient' in model_type:
            # if using https://arxiv.org/pdf/2109.10686 implementation
            from transformers import AutoModelForSeq2SeqLM as T5Model, AutoTokenizer as T5Tokenizer
            model = T5Model.from_pretrained(str(model_path)).encoder
        else:
            from transformers import T5EncoderModel as T5Model, T5Tokenizer
            model = T5Model.from_pretrained(model_path)
        tokenizer = T5Tokenizer.from_pretrained(model_path, use_fast=True)
    elif model_type == 'distilbert':
        from transformers import DistilBertModel, DistilBertTokenizer
        model = DistilBertModel.from_pretrained(model_path)
        tokenizer = DistilBertTokenizer.from_pretrained(model_path, use_fast=True)
    else:
        raise ValueError(f'Unsupported text model type: {model_type}')    
    return model, tokenizer



if __name__ == "__main__":
    # Example usage
    model_type = 'clip'
    text_encoder = MaskedTextEncoder(model_type)
    sample_text = "Hello, world!"
    embeddings = text_encoder(sample_text)
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Embeddings: {embeddings.shape}")

from pathlib import Path


TEXT_ENCODERS = {
    'distilbert': {
        'dim': 768, 
        'path': Path('distilbert/distilbert-base-uncased')
    },
    'clip': {
        'dim': 512,
        'path': Path('openai/clip-vit-base-patch32')
    },
    't5-base': {
        'dim': 768,
        'path': Path('google-t5/t5-base')
    },
    't5-small': {
        'dim': 512,
        'path': Path('google-t5/t5-small')
    },
    't5-efficient-mini': {
        'dim': 384,
        'path': Path('google/t5-efficient-mini')
    },
    't5-efficient-tiny': {
        'dim': 256,
        'path': Path('google/t5-efficient-tiny')
    },
}
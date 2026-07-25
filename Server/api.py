from joblib import load
import re

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from contextlib import asynccontextmanager

from pydantic import BaseModel
from typing import Optional
from datetime import datetime

import warnings
from torch import load as torch_load
from torch import tensor
from torch import no_grad
import torch
import torch.nn as nn


warnings.filterwarnings("ignore")

class Request(BaseModel):
    timestamp: Optional[datetime] = datetime.now()
    text: str


class TextClassificationNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(TextClassificationNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc3 = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc3(out)
        return out


# class LSTMClassifier(nn.Module):
#     def __init__(self, vocab_size, embed_size, hidden_size, num_layers, output_size):
#         super(LSTMClassifier, self).__init__()
#         self.embedding = nn.Embedding(vocab_size, embed_size)
#         self.lstm = nn.LSTM(embed_size, hidden_size, num_layers=num_layers, batch_first=True)
#         self.fc = nn.Linear(hidden_size, output_size)

#     def forward(self, text):
#         embedded = self.embedding(text)
#         lstm_out, (hidden, cell) = self.lstm(embedded)
#         output = self.fc(hidden[-1])
#         return output
    

# class TransformerClassifier(nn.Module):
#     def __init__(self, vocab_size, embed_size, num_heads, num_layers, output_size):
#         super(TransformerClassifier, self).__init__()
#         self.embedding = nn.Embedding(vocab_size, embed_size)
#         # self.transformer = nn.Transformer(
#         #     d_model=embed_size, 
#         #     nhead=num_heads, 
#         #     num_encoder_layers=num_layers, 
#         #     batch_first=True
#         # )
#         encoder_layers = nn.TransformerEncoderLayer(d_model=embed_size, nhead=num_heads, batch_first=True)
#         self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
#         self.fc = nn.Linear(embed_size, output_size)

#     def forward(self, text):
#         embedded = self.embedding(text)
#         transformer_out = self.transformer_encoder(embedded)
#         output = self.fc(transformer_out[:, -1, :])
#         return output
    

clean_txt = lambda x: [re.sub(r'[^a-zA-Z\s]',  '',re.sub(r'[.,;:\']', ' ', text.lower())).strip() for text in x]


def initialize_nn():
    vectorizer = load('NN/NN_model_vectorizer.joblib')

    hp = load("NN/NN_model_hparams.joblib")
    input_size = hp['input_size']
    hidden_size = hp['hidden_size']
    output_size = hp['output_size']

    model = TextClassificationNN(input_size, hidden_size, output_size)
    model.load_state_dict(torch_load("NN/NN_model_state.pth"))

    return model, vectorizer


# def initialize_lstm():
#     vocab = torch_load('LSTM/LSTM_model_vocab.pth')

#     tokenizer = torch_load('LSTM/LSTM_model_tokenizer.pth')

#     hp = load('LSTM/LSTM_model_hparams.joblib')
#     vocab_size = hp['vocab_size']
#     embed_size = hp['embed_size']
#     hidden_size = hp['hidden_size']
#     output_size = hp['output_size']
#     num_layers = hp['num_layers']
#     model = LSTMClassifier(vocab_size, embed_size, hidden_size, num_layers, output_size)
#     model.load_state_dict(torch_load("LSTM/LSTM_model_state.pth", map_location=torch.device('cpu')))

#     return model, vocab, tokenizer


# def initialize_transformer():
#     vocab = torch_load('Transformer/Transformer_model_vocab.pth')

#     tokenizer = torch_load('Transformer/Transformer_model_tokenizer.pth')

#     hp = load('Transformer/Transformer_model_hparams.joblib')
#     vocab_size = hp['vocab_size']
#     embed_size = hp['embed_size']
#     num_heads = hp['num_heads']
#     output_size = hp['output_size']
#     num_layers = hp['num_layers']
#     # max_seq_length = hp['max_seq_length']
#     model = TransformerClassifier(vocab_size, embed_size, num_heads, num_layers, output_size)
#     model.load_state_dict(torch_load("Transformer/Transformer_model_state.pth", map_location=torch.device('cpu')))

#     return model, vocab, tokenizer

models = dict()


@asynccontextmanager
async def lifespan(app: FastAPI):
    models["depression_nb"] = load('depression_nb_model.joblib')
    # models["LSTM"] = {}
    # models["LSTM"]["model"], models["LSTM"]["vocab"], models["LSTM"]["tokenizer"] = initialize_lstm()
    # models["Transformer"] = {}
    # models["Transformer"]["model"], models["Transformer"]["vocab"], models["Transformer"]["tokenizer"] = initialize_transformer()
    models["NN"] = {}
    models["NN"]["model"], models["NN"]["vectorizer"] = initialize_nn()
    yield
    models.clear()

app = FastAPI(lifespan=lifespan)

origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"], 
    allow_headers=["*"], 
)


@app.get("/")
async def health_check():
    return {"status": "OK"}


@app.post("/predict/nb")
async def prediction_nb(request: Request):
    text = clean_txt([request.text])
    prediction = int(models["depression_nb"].predict(text)[0])
    return {"prediction": prediction}


@app.post("/predict/nn")
async def prediction_nn(request: Request):
    text = clean_txt([request.text])
    vectorized_text = tensor(models["NN"]["vectorizer"].transform(text).toarray(), dtype=torch.float32)
    output_layer = models["NN"]["model"](vectorized_text)
    # print(output_layer)
    output = torch.max(output_layer, 1)
    return {"prediction": output.indices.item()}


# @app.post("/predict/lstm")
# async def prediction_lstm(request: Request):
#     text = clean_txt([request.text])[0]

#     tokens = models["LSTM"]["tokenizer"](text)
#     token_indices = tensor([models["LSTM"]["vocab"][token] for token in tokens]).unsqueeze(0)

#     with no_grad():
#         output_layer = models["LSTM"]["model"](token_indices)
#         print(output_layer)
#         output = torch.max(output_layer, 1)
#         # print(output.indices)

#     return {"prediction": output.indices.item()}


# @app.post("/predict/transformer")
# async def prediction_transformer(request: Request):
#     text = clean_txt([request.text])[0]

#     tokens = models["Transformer"]["tokenizer"](text)
#     token_indices = tensor([models["Transformer"]["vocab"][token] for token in tokens]).unsqueeze(0)

#     with no_grad():
#         output_layer = models["Transformer"]["model"](token_indices)
#         print(output_layer)
#         output = torch.max(output_layer, 1)
#         # print(output.indices)

#     return {"prediction": output.indices.item()}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=80)
"""FastAPI ONNX service: one model session per application lifespan."""
import json
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .preprocessing import validate_normalized

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT.parent / 'lab08/results/models/baseline.onnx'


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    image: list[list[float]] = Field(description='28x28 grayscale pixels, float32-equivalent, normalized as (pixel/255 - .2860)/.3530')

    @field_validator('image', mode='before')
    @classmethod
    def check_image(cls, image):
        validate_normalized(image)
        return image


class PredictResponse(BaseModel):
    probabilities: list[float] = Field(min_length=10, max_length=10)


@asynccontextmanager
async def lifespan(app):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    app.state.model = ort.InferenceSession(str(MODEL_PATH), sess_options=options,
                                           providers=['CPUExecutionProvider'])
    app.state.input_name = app.state.model.get_inputs()[0].name
    # Startup warmup is outside request latency. The session is reused thereafter.
    sample = np.zeros((1, 1, 28, 28), dtype=np.float32)
    for _ in range(10):
        app.state.model.run(None, {app.state.input_name: sample})
    yield
    app.state.model = None


app = FastAPI(title='Lab 10 Fashion-MNIST inference', lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(request, error):
    errors = [{'field': '.'.join(map(str, e['loc'])), 'message': e['msg']} for e in error.errors()]
    return JSONResponse(status_code=400, content={'detail': errors})


@app.get('/health')
def health(request: Request):
    return {'status': 'ok' if request.app.state.model is not None else 'unavailable'}


@app.post('/predict', response_model=PredictResponse)
def predict(body: PredictRequest, request: Request):
    array = validate_normalized(body.image)
    logits = request.app.state.model.run(None, {request.app.state.input_name: array})[0][0]
    scores = np.exp(logits - logits.max())
    probabilities = scores / scores.sum()
    return {'probabilities': probabilities.tolist()}

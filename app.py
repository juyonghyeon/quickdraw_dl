import keras
import numpy as np
from flask import Flask, request
from flask_cors import CORS
from PIL import Image

import io

app = Flask(__name__)

CORS(app)

# 분류목록 조회 
categories = np.load('category.npy')

# model 불러오기
model = keras.models.load_model("best-model.keras")

@app.route("/detect", methods=["POST"])
def detect():
    try:
        if 'file' not in request.files or not request.files['file']:
            return {"message": "파일을 업로드 하세요."}, 400

        file = request.files['file']

        image = Image.open(io.BytesIO(file.read()))
        # 이미지 전처리 - 224 X 224, 이미지 반전
        image = np.invert(np.array(image.resize((224, 224))))

        # 추론 하기
        predictions = model.predict(image[np.newaxis, :, :, :], verbose=0)[0]
        indexes = np.argsort(predictions).tolist()
        indexes.reverse()
        indexes = indexes[:5]

        items = np.column_stack((categories[indexes], np.round(predictions[indexes], decimals=3))).tolist()

        return items
    except Exception as e:
        return {"message", str(e)}, 500

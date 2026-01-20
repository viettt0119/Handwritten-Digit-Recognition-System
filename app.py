from flask import Flask, render_template, request, jsonify
from model.ocr_engine import OCRNeuralNetwork
import numpy as np

app = Flask(__name__)

# Khởi tạo mạng nơ-ron: Input 400 (20x20 pixel), Hidden 25, Output 10
nn = OCRNeuralNetwork(400, 25, 10)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    input_pixels = data['input']

    # Lấy mảng xác suất
    probabilities = nn.predict(input_pixels)

    # Tìm số có xác suất cao nhất
    prediction = int(np.argmax(probabilities))

    return jsonify({
        'prediction': prediction,
        'confidence': probabilities.tolist()  # Gửi cả danh sách xác suất để vẽ biểu đồ
    })


@app.route('/train', methods=['POST'])
def train():
    data = request.json
    input_pixels = data['input']
    target = data['output']

    nn.train(input_pixels, target)
    nn.save()  # Lưu lại ngay sau khi học

    return jsonify({'status': 'success', 'message': f'Trained for digit {target}'})


if __name__ == '__main__':
    app.run(debug=True)
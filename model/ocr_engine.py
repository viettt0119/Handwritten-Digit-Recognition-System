import numpy as np
import json
import os


class OCRNeuralNetwork:
    # Đường dẫn file lưu weights
    WEIGHTS_FILE = os.path.join(os.path.dirname(__file__), 'nn_weights.json')

    def __init__(self, num_input, num_hidden, num_output):
        self.num_input = num_input
        self.num_hidden = num_hidden
        self.num_output = num_output

        if os.path.isfile(self.WEIGHTS_FILE):
            self._load()
            print("Model loaded from disk.")
        else:
            # Khởi tạo ngẫu nhiên nếu chưa có file save
            np.random.seed(1)  # Cố định seed để dễ debug
            self.theta1 = 2 * np.random.random((self.num_hidden, self.num_input + 1)) - 1
            self.theta2 = 2 * np.random.random((self.num_output, self.num_hidden + 1)) - 1
            print("New model initialized.")

    def _sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-z))

    def _sigmoid_prime(self, z):
        return z * (1 - z)

    def predict(self, input_data):
        # Forward propagation
        x = np.array(input_data)
        a1 = np.concatenate(([1], x))  # Bias + input

        z2 = np.dot(self.theta1, a1)
        a2 = self._sigmoid(z2)
        a2 = np.concatenate(([1], a2))  # Bias + hidden

        z3 = np.dot(self.theta2, a2)
        a3 = self._sigmoid(z3)  # Output layer (Xác suất cho từng số từ 0-9)

        return a3  # Trả về mảng xác suất [0.1, 0.05, 0.9, ...]

    def train(self, input_data, target_value, learning_rate=0.2):
        # Chuẩn bị output chuẩn (One-hot encoding)
        y = np.zeros(self.num_output)
        y[int(target_value)] = 1

        # Forward
        x = np.array(input_data)
        a1 = np.concatenate(([1], x))
        z2 = np.dot(self.theta1, a1)
        a2 = self._sigmoid(z2)
        a2 = np.concatenate(([1], a2))
        z3 = np.dot(self.theta2, a2)
        a3 = self._sigmoid(z3)

        # Backpropagation
        error3 = a3 - y
        delta3 = error3 * self._sigmoid_prime(a3)  # Nếu dùng Cross-entropy thì khác, đây dùng MSE đơn giản

        # Sửa lại công thức delta cho đúng chuẩn hơn bản gốc một chút
        # (Bản gốc 500 lines hơi tắt, đây là tính toán tường minh hơn)
        delta2 = np.dot(self.theta2.T, error3) * self._sigmoid_prime(a2)
        delta2 = delta2[1:]  # Bỏ bias

        # Update weights
        self.theta2 -= learning_rate * np.outer(error3, a2)
        self.theta1 -= learning_rate * np.outer(delta2, a1)

    def save(self):
        data = {
            "theta1": self.theta1.tolist(),
            "theta2": self.theta2.tolist()
        }
        with open(self.WEIGHTS_FILE, 'w') as f:
            json.dump(data, f)

    def _load(self):
        with open(self.WEIGHTS_FILE, 'r') as f:
            data = json.load(f)
            self.theta1 = np.array(data['theta1'])
            self.theta2 = np.array(data['theta2'])
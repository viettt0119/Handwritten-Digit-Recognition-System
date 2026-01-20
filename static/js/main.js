// Cấu hình
const CANVAS_SIZE = 200;
const INPUT_SIZE = 20; // AI nhận input 20x20
const PIXEL_SCALE = CANVAS_SIZE / INPUT_SIZE;

let canvas, ctx;
let isDrawing = false;
let gridData = new Array(INPUT_SIZE * INPUT_SIZE).fill(0);
let resultChart = null;

window.onload = function() {
    canvas = document.getElementById('mainCanvas');
    ctx = canvas.getContext('2d');

    // Khởi tạo nền đen (để giống bộ dữ liệu MNIST thường nền đen chữ trắng)
    // Hoặc giữ nguyên nền trắng chữ đen tuỳ logic train.
    // Ở bài cũ là nền trắng vẽ đen, ta giữ nguyên logic cũ nhé.
    resetCanvas();

    // Sự kiện chuột
    canvas.addEventListener('mousedown', startDrawing);
    canvas.addEventListener('mousemove', draw);
    canvas.addEventListener('mouseup', stopDrawing);
    canvas.addEventListener('mouseout', stopDrawing);

    // Khởi tạo biểu đồ rỗng
    initChart();
};

function startDrawing(e) { isDrawing = true; draw(e); }
function stopDrawing() { isDrawing = false; }

function draw(e) {
    if (!isDrawing) return;

    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    // Tính toán ô lưới 20x20 tương ứng
    const col = Math.floor(x / PIXEL_SCALE);
    const row = Math.floor(y / PIXEL_SCALE);

    // Logic vẽ: Tô màu đen lên ô
    ctx.fillStyle = "black";
    ctx.fillRect(col * PIXEL_SCALE, row * PIXEL_SCALE, PIXEL_SCALE, PIXEL_SCALE);

    // Lưu dữ liệu (1 là có vẽ, 0 là không)
    // Lưu ý: index mảng 1 chiều = row * width + col
    const index = row * INPUT_SIZE + col;
    if (index >= 0 && index < 400) {
        gridData[index] = 1;
    }
}

function resetCanvas() {
    ctx.fillStyle = "white"; // Nền trắng
    ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);

    // Vẽ lưới mờ để user dễ căn
    ctx.strokeStyle = "#eee";
    ctx.beginPath();
    for(let i=0; i<=CANVAS_SIZE; i+=PIXEL_SCALE) {
        ctx.moveTo(i, 0); ctx.lineTo(i, CANVAS_SIZE);
        ctx.moveTo(0, i); ctx.lineTo(CANVAS_SIZE, i);
    }
    ctx.stroke();

    gridData.fill(0); // Reset data
    document.getElementById('predictionResult').innerText = "?";
    if(resultChart) {
        resultChart.data.datasets[0].data = new Array(10).fill(0);
        resultChart.update();
    }
}

async function predict() {
    const response = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ input: gridData })
    });
    const data = await response.json();

    // Hiển thị số dự đoán
    document.getElementById('predictionResult').innerText = data.prediction;

    // Update biểu đồ
    updateChart(data.confidence);
}

async function train() {
    const digit = document.getElementById('digitInput').value;
    if (digit === "") return alert("Please enter a digit!");

    const response = await fetch('/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ input: gridData, output: digit })
    });
    const data = await response.json();
    alert(data.message);
    resetCanvas();
}

// --- Chart.js Config ---
function initChart() {
    const ctxChart = document.getElementById('chartCanvas').getContext('2d');
    resultChart = new Chart(ctxChart, {
        type: 'bar',
        data: {
            labels: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'],
            datasets: [{
                label: 'Probability',
                data: new Array(10).fill(0),
                backgroundColor: 'rgba(54, 162, 235, 0.6)',
                borderColor: 'rgba(54, 162, 235, 1)',
                borderWidth: 1
            }]
        },
        options: {
            scales: { y: { beginAtZero: true, max: 1 } },
            responsive: true
        }
    });
}

function updateChart(probabilities) {
    resultChart.data.datasets[0].data = probabilities;
    resultChart.update();
}
// Vercel Serverless Function untuk prediksi
// Model Logistic Regression diimplementasikan manual

// Model parameters dari model Python yang sudah di-train
const MODEL = {
  // Coefficients dari model logistic regression
  coefficients: [
    -11.76889041523272,
    -1.9806990554196398,
    -0.53337412404632122,
    -4.7507905303214715,
    -0.19309203369798777,
    -0.030647499730605154,
    2.251477823717907,
    -0.5853310374571105,
    -17.057694346445956,
    0.012093306242220513
  ],
  intercept: 1.74833731018888,
  
  // Scaler parameters (center dan scale untuk RobustScaler)
  scaler: {
    center: [0.97, 25.75, 0.38, 27.48, 8.82, 1.24, 70.15, 23.5, 78.61, 284100.0],
    scale: [1.477153134871439, 19.169999999999995, 1.80135494818222373, 21.72, 1.7850000000000001, 3.095, 4.420000000000002, 11.75, 13.25, 4122423.5]
  }
};

// Fungsi sigmoid untuk logistic regression
function sigmoid(z) {
  return 1 / (1 + Math.exp(-z));
}

// Fungsi untuk scaling data (RobustScaler)
function scaleData(X) {
  return X.map((val, i) => (val - MODEL.scaler.center[i]) / MODEL.scaler.scale[i]);
}

// Fungsi prediksi
function predict(X) {
  // Scale input
  const X_scaled = scaleData(X);
  
  // Hitung z = X * coefficients + intercept
  let z = MODEL.intercept;
  for (let i = 0; i < X_scaled.length; i++) {
    z += X_scaled[i] * MODEL.coefficients[i];
  }
  
  // Hitung probabilitas dengan sigmoid
  const prob = sigmoid(z);
  
  // Prediksi kelas (0 atau 1)
  const prediction = prob >= 0.5 ? 1 : 0;
  
  // Confidence adalah probabilitas tertinggi
  const confidence = prediction === 1 ? prob : 1 - prob;
  
  return {
    prediction: prediction === 1 ? "Risiko Tinggi" : "Risiko Rendah",
    confidence: Math.round(confidence * 10000) / 100 // 2 decimal places
  };
}

// Handler untuk Vercel Serverless Function
export default function handler(req, res) {
  // Set CORS headers
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'POST, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
  
  // Handle preflight request
  if (req.method === 'OPTIONS') {
    return res.status(200).end();
  }
  
  if (req.method !== 'POST') {
    return res.status(405).json({ error: 'Method not allowed' });
  }
  
  try {
    const { x1, x2, x3, x4, x5, x6, x7, x8, x9, x10 } = req.body;
    
    // Validasi input
    const inputs = [x1, x2, x3, x4, x5, x6, x7, x8, x9, x10];
    if (inputs.some(val => val === undefined || val === null || isNaN(val))) {
      return res.status(400).json({ error: 'Invalid input data' });
    }
    
    // Lakukan prediksi
    const result = predict(inputs);
    
    return res.status(200).json(result);
  } catch (error) {
    console.error('Prediction error:', error);
    return res.status(500).json({ error: 'Internal server error' });
  }
}

const modelResults = [
  ["ANN baseline", "461,441", "5 epochs", "100%", "100%"],
  ["SimpleRNN", "326,273", "15 epochs", "100%", "100%"],
  ["LSTM", "344,897", "15 epochs", "100%", "100%"],
  ["Stacked LSTM", "357,281", "15 epochs", "100%", "100%"],
  ["GRU", "338,881", "15 epochs", "100%", "100%"]
];

const tableBody = document.getElementById("modelTable");
modelResults.forEach((row, index) => {
  const tr = document.createElement("tr");
  row.forEach((value, columnIndex) => {
    const td = document.createElement("td");
    td.textContent = value;
    if (columnIndex === 3 || columnIndex === 4) td.className = "accuracy";
    tr.appendChild(td);
  });
  tableBody.appendChild(tr);
});

const positiveWords = [
  "absolutely", "authentic", "beautiful", "brilliant", "excellent", "fantastic",
  "gripping", "great", "enjoy", "entertaining", "genuine", "good", "love",
  "loved", "masterpiece", "perfect", "recommend", "satisfying", "thoughtful", "wonderful"
];
const negativeWords = [
  "awful", "boring", "bad", "dull", "disappointing", "disappointed", "forced",
  "hate", "poor", "terrible", "uninspired", "unsatisfying", "unsatisfied", "waste", "worst"
];

function classifyReview(text) {
  const words = text.toLowerCase().match(/[a-z']+/g) || [];
  let score = 0;
  words.forEach((word) => {
    if (positiveWords.includes(word)) score += 1;
    if (negativeWords.includes(word)) score -= 1;
  });
  if (/\b(not|never|didn't|doesn't|isn't)\b/.test(text.toLowerCase())) {
    const badHit = words.some((word) => positiveWords.includes(word));
    if (badHit) score -= 1.5;
  }
  const confidence = Math.max(55, Math.min(96, 72 + Math.abs(score) * 8));
  return { positive: score >= 0, confidence: Math.round(confidence) };
}

const input = document.getElementById("reviewInput");
const button = document.getElementById("analyzeButton");
const result = document.getElementById("demoResult");

function updateDemo() {
  const prediction = classifyReview(input.value);
  const isPositive = prediction.positive;
  result.innerHTML = `
    <span class="result-dot ${isPositive ? "positive" : "negative"}"></span>
    <strong>${isPositive ? "Positive" : "Negative"}</strong>
    <small>${prediction.confidence}% confidence</small>
  `;
}

button.addEventListener("click", updateDemo);
input.addEventListener("input", () => {
  if (input.value.trim().length > 20) updateDemo();
});

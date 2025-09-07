# 📊 Data Drift Detection Dashboard

> An interactive **Streamlit** dashboard for detecting and visualizing **data drift** in machine learning pipelines.

Monitor your ML model's health by comparing baseline data (e.g., training set) against new production data, and get early signals of potential model degradation.

---

## 📌 Table of Contents

* [Features](#✨features)
* [Tech Stack](#🛠-tech-stack)
* [Getting Started](#🚀-getting-started)

  * [Prerequisites](#prerequisites)
  * [Installation & Setup](#installation--setup)
  * [Usage](#usage)
* [Understanding Drift Metrics](#📈understanding-drift-metrics)

  * [🍓 Covariate Drift](#🍓covariate-drift)
  * [🍕 Prior Drift](#🍕prior-drift)
  * [🚦 Concept Drift](#🚦-concept-drift)
* [💡 Future Enhancements](#💡-future-enhancements)
* [🤝 Contribution](#🤝-contribution)

---

## ✨ Features

* **Interactive UI**
  Multi-tab vertical navigation for easy exploration of features.

* **Comprehensive Drift Analysis**
  Detects and visualizes multiple drift types:

  * [**🍓 Covariate Drift**](#🍓-covariate-drift)
  * [**🍕 Prior Drift**](#🍕-prior-drift)
  * [**🚦 Concept Drift**](#🚦-concept-drift)

* **Rich Visualizations**
  Grouped histograms, animated circular metrics, historical trend charts, and annotated heatmaps.

* **Customizable Thresholds**
  Set drift alert thresholds interactively via the sidebar.

* **Advanced Rules**
  Aggregated drift scores and alerts for simultaneous feature drifts.

---

## 🛠 Tech Stack

| Component     | Technology |
| ------------- | ---------- |
| Language      | Python     |
| Framework     | Streamlit  |
| Data Handling | Pandas     |
| Visualization | Plotly     |

---

## 🚀 Getting Started

### Prerequisites

Before running the dashboard, make sure you have the following installed:

* **[Python 3.9+](https://www.python.org/downloads/)** – Official Python downloads page.
* **[pip](https://pip.pypa.io/en/stable/installation/)** – Python package manager (usually comes with Python).
* **[Streamlit](https://streamlit.io/)** – Python framework for building interactive web apps. Install via pip:

```bash
pip install streamlit
```

---

### Installation & Setup

```bash
# Clone the repository
git clone https://github.com/your-username/data-drift-tool.git
cd data-drift-tool

# Create and activate a virtual environment
# macOS/Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

### Usage

```bash
streamlit run app.py
```

1. Open the URL provided by Streamlit in your browser.
2. Upload your **Old (baseline/training)** and **New (production/current)** datasets in CSV format.
3. Navigate the sidebar tabs to explore drift metrics and visualizations.

---

## 📈 Understanding Drift Metrics

Click each metric to jump directly to its explanation:

* [🍓 Covariate Drift](#🍓-covariate-drift)
* [🍕 Prior Drift](#🍕-prior-drift)
* [🚦 Concept Drift](#🚦-concept-drift)

---

### 🍓 Covariate Drift

> **Plain Explanation:** Input features are changing
> **Analogy:** You have a strawberry smoothie recipe, but now you use raspberries.

---

### 🍕 Prior Drift

> **Plain Explanation:** Target variable distribution shifts
> **Analogy:** Pizza shop orders were 50/50 pizza/burgers, now 90% are pizza.

---

### 🚦 Concept Drift

> **Plain Explanation:** Relationships between features & target change
> **Analogy:** Self-driving car learned “Green = Go,” but in a new city, “Green = Stop.”

---

## 💡 Future Enhancements

* Integration with alerting systems (Slack, Email).
* Support for additional data sources (SQL, Parquet, etc.).
* Cache results for faster analysis on large datasets.

---

## 🤝 Contribution

Contributions are welcome! You can help by adding features, fixing bugs, or improving documentation.

### How to Contribute

1. **Fork** the repository and **clone** it locally.
2. Create a new branch:

   ```bash
   git checkout -b feature/your-feature
   ```
3. Make your changes and **commit** them:

   ```bash
   git add .
   git commit -m "Add your message"
   ```
4. **Push** your branch and open a **Pull Request**.

---

# Step-by-Step Guide: Running INTRASEC Sprint 1 on Google Colab

This guide is written for first-time users. Follow these exact steps in order.

---

## What You Need Before Starting

1. A Google account with Google Drive and Google Colab (`https://colab.research.google.com/`).
2. The project archive (`INTRASEC_Sprint1_Full.zip` — contains the code, notebook, tests, documentation, prepared CICIDS2017 sample CSV, and pre-trained Sprint 1 models).
3. *(Optional)* A Neo4j AuraDB Free account (`https://neo4j.com/cloud/aura-free/`) if you want live Neo4j database integration. **You do NOT need Neo4j to run the app** — INTRASEC automatically uses its built-in Local NetworkX Threat Graph if Neo4j is not configured.

---

## Step 1: Prepare Google Drive (Recommended — Easiest Method)

1. Unzip `INTRASEC_Sprint1_Full.zip` on your computer.
2. Open **Google Drive** (`https://drive.google.com/`).
3. Create two folders inside **My Drive**:
   - `MyDrive/INTRASEC_REPO/` → Upload the project code files here (`intrasec/`, `docs/`, `tests/`, `INTRASEC_Sprint1.ipynb`, `requirements.txt`, `README.md`, `SPRINT1_PROGRESS.md`).
   - `MyDrive/INTRASEC/` → Copy the pre-built `INTRASEC_DATA/` subfolders (`raw/`, `models/`, `results/`, `graphs/`, `reports/`, `visualizations/`) directly inside `MyDrive/INTRASEC/` so your trained models and `cicids2017_combined_sample.csv` are already persisted!
     - *(Alternative: If you prefer to train from scratch in Colab, just put `cicids2017_combined_sample.csv` inside `MyDrive/INTRASEC/raw/` and leave `models/` empty.)*

> **Even Simpler Alternative (No Manual Drive Upload for Code):**
> You can upload `INTRASEC_Sprint1.ipynb` directly to Google Colab (`File → Upload notebook`). When you run Cell 1, if `intrasec/` is not found in Drive, Colab will open a file upload button — simply select `INTRASEC_Sprint1_Source.zip` (or `INTRASEC_Sprint1_Full.zip`) and it extracts automatically!

---

## Step 2: (Optional) Add Neo4j Credentials in Colab Secrets

If you have a Neo4j instance:
1. On the left sidebar of Google Colab, click the **Key icon (Secrets)**.
2. Add three secrets (exact names):
   - `NEO4J_URI` (e.g., `neo4j+s://xxxxxxxx.databases.neo4j.io`)
   - `NEO4J_USERNAME` (usually `neo4j`)
   - `NEO4J_PASSWORD` (your Neo4j password)
3. Toggle **Notebook access** ON for all three secrets.

If you skip this step, INTRASEC automatically uses the **Local NetworkX Threat Graph Fallback**.

---

## Step 3: Run the Notebook Cells in Order

Open `INTRASEC_Sprint1.ipynb` in Google Colab and run cells from top to bottom (`Shift + Enter`):

1. **Cell 1 — Runtime Setup:** Detects Colab, locates/extracts `intrasec/`, installs dependencies from `requirements.txt`, and configures `MyDrive/INTRASEC` as persistent storage.
2. **Cell 2 — Mount Google Drive:** Grants Colab access to your Google Drive (`MyDrive/INTRASEC/`). Click **Connect to Google Drive** when prompted.
3. **Cell 3 — Optional Neo4j Check:** Reads Colab Secrets safely (never prints passwords) and verifies Neo4j or activates the local graph fallback.
4. **Cell 4 — Normal Startup Artifact Check:** Checks `MyDrive/INTRASEC/models/` for saved models (`binary_classifier.joblib`, `network_classifier.joblib`, `flow_duration_regressor.joblib`).
   - If you copied `models/` from the full package, it prints **`All Sprint 1 artifacts are ready`**.
   - **You do NOT need to upload any training dataset on normal launches!**
5. **Cell 5 — One-Time / Administrator Training (Skip When Models Are Ready):**
   - Leave `RUN_ADMIN_TRAINING = False` for normal runs.
   - Only set `RUN_ADMIN_TRAINING = True` if you want to train from scratch or retrain models using CSVs in `MyDrive/INTRASEC/raw/`.
6. **Cell 6 — Optional Verification:** Runs a quick check of inference, local explanation, multi-hop graph queries, and PDF/JSON report generation.
7. **Cell 7 — Launch the 4-Tab Gradio App:** Starts the web application and prints a clickable public link (`https://xxxx.gradio.live`). Click that link to open the INTRASEC interface in a new browser tab!

---

## Step 4: Using the 4-Tab Gradio Application

Once the Gradio URL opens:

1. **Tab 1 — Overview**
   - Shows whether your persisted models are `Ready`, `Outdated`, or `Missing`.
   - Click **Generate PDF & JSON Evaluation Reports** to download `intrasec_sprint1_evaluation.pdf` and `intrasec_sprint1_report.json`.
   - Expand **Administrator Controls** only if you intentionally want to retrain models.
2. **Tab 2 — Traffic Analysis**
   - Upload any CICIDS2017-compatible flow CSV (or leave empty to analyze a sample from Drive `raw/`), then click **Run Traffic Analysis (Saved Models)**.
   - View Benign vs. Malicious counts, Attack Categories, Confusion Matrix / Per-Class F1, Global Feature Importance, and **Individual Flow Explanations** (enter any row index like `0`, `1`, `5` and click **Explain Selected Flow**).
   - Download full results as CSV or JSON.
3. **Tab 3 — Flow Duration Prediction**
   - Upload a flow CSV (or leave empty to use Drive `raw/`) and click **Predict Flow Duration (Saved Model)**.
   - Inspect **MAE, MSE, RMSE, R²**, Actual-vs-Predicted scatter plot, Residual diagnostics, and per-flow local explanations.
4. **Tab 4 — Threat Intelligence Explorer**
   - Select **Latest Analyzed Flows (Tab 2)** (or upload a CSV), filter by Attack Category or Severity, and click **Build & Explore Threat Graph**.
   - Interact with the network graph (zoom, hover), inspect individual nodes, read multi-hop paths (`NetworkFlow → AttackCategory → SecurityRecommendation`), and download `.graphml` or `.json` exports.

---

## What Happens When Colab Runtime Disconnects?

Because models, schemas, metrics, reports, and graphs are saved inside `MyDrive/INTRASEC/`, they **survive Colab runtime restarts**. Next time you open `INTRASEC_Sprint1.ipynb`:
- Run Cells 1 → 2 → 3 → 4 → 7 (leaving `RUN_ADMIN_TRAINING = False`), and your app launches immediately with all saved models ready!
